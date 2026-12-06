"""The integer arithmetic task of Hu et al. (ICLR 2024, Section 4.4 and Appendix E), for the non-autoregressive arms.

Data: data/arith/ (see its README). Prompts follow the official code. The policy sees only the question
("Question: 6 - 0 - 4 - 8 = ? Answer:") and writes the working, limited to tokens made of the characters
"Ġ,.1234567890=+-" (Ġ is the byte-level space). The reward is a frozen causal language model's log-likelihood of
the working and the answer sentence (". The answer is -6."), with three worked examples in its prompt
(FrozenModelWithPrompt and score_fast in the official code).

One change from the paper: no calculator. In the paper's main setting a calculator evaluates "a op b" when the model
writes "=", which needs the expression before "=" to be complete. A non-autoregressive model can write "=" before
its operands, so here the model writes each result itself, the format of the reward's worked examples.
"""
import hashlib
import json
import random
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "arith"
ALLOWED_CHARS = set("Ġ,.1234567890=+-")


def _item(d, kind, i):
    num = int(d["num_sol"])
    return {"id": f"{kind}-{i}", "query": d["str_query"], "num": num,
            "sol": d.get("str_sol", f". The answer is {num}."), "rationale": d.get("str_rationale")}


def load(root=DATA):
    """train: the 50 worked problems; hw: the 1,000 answer-only problems; tests: {3, 4, 5} without training overlap."""
    root = Path(root)
    train = [_item(d, "train", i) for i, d in enumerate(json.load(open(root / "train_50.json")))]
    hw = [_item(d, "hw", i) for i, d in enumerate(json.load(open(root / "hw.json")))]
    seen = {x["query"] for x in train + hw}
    tests = {}
    for k in (3, 4, 5):
        rows = [_item(d, f"test{k}", i) for i, d in enumerate(json.load(open(root / f"test_{k}.json")))]
        tests[k] = [r for r in rows if r["query"] not in seen]
    return {"train": train, "hw": hw, "tests": tests}


def operands(query):
    return len(re.findall(r"\d+", query.split("=")[0]))


def allowed_token_ids(tok):
    """Every token whose vocabulary string uses only the allowed characters (vocab_nice_list in the official code)."""
    return sorted(i for s, i in tok.get_vocab().items() if s and set(s) <= ALLOWED_CHARS)


def encode(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def reward_prompt(train, k=3):
    """The official reward prompt: the first k worked problems, one per line, then a newline."""
    return "\n".join(x["query"] + " " + x["rationale"] + x["sol"] for x in train[:k]) + "\n"


def _as_int(word):
    """int() as the official rule applies it, plus a whole number written with zeros after a decimal point."""
    word = word.strip().strip(".")
    try:
        return int(word)
    except ValueError:
        if re.fullmatch(r"-?\d+\.0+", word):
            return int(word.split(".")[0])
        raise


def parse_answer(text, query=""):
    """extract_answer of the official code, applied to the question followed by the working: the integer after the
    last "=", else the last word as an integer. The paper scores the majority vote of these over 10 samples.

    Three differences from the official rule. SDAR may stop only at the end of a block of 4 tokens and not before
    --min-new tokens, so a short answer has to fill the span up to its first stopping point. (1) Trailing spaces,
    commas and full stops are removed first ("= -6, ," reads as -6). (2) A whole number followed by a decimal point
    and zeros reads as that number ("2.000" reads as 2): a trained policy pads a bare answer this way. (3) An answer
    with no readable number returns None, where the official rule returns -1; -1 is also the right answer of some
    problems, and an unreadable answer must not count as right there."""
    s = ((query + " " + text) if query else text).rstrip(" ,.\n")
    try:
        try:
            return _as_int(s.split("=")[-1])
        except ValueError:
            return _as_int(s.split()[-1])
    except (ValueError, IndexError):
        return None


def first_stop(n_prompt, min_new, block):
    """Tokens an answer holds at the policy's first stopping point: a block start at least min_new tokens in, and at
    least one token in."""
    return next(n for n in range(max(min_new, 1), max(min_new, 1) + block) if (n_prompt + n) % block == 0)


def padded(num, need):
    """The number, a point and zeros up to `need` characters (one token each): what a trained policy writes when a
    bare answer has to fill the span up to its first stopping point ("2.000" for 2 in 5 tokens)."""
    s = str(num)
    return s + "." + "0" * max(1, need - len(s) - 1)


def problem_hash(query):
    """A fixed 64-bit number for a problem's question (sha256 of its text). Python's hash() of a string changes from
    one process to the next; this one is the same in every process, on every machine and for every seed."""
    return int.from_bytes(hashlib.sha256(query.encode("utf-8")).digest()[:8], "big")


def hash_order(items):
    """The items sorted by problem_hash of their question, ties by id."""
    return sorted(items, key=lambda x: (problem_hash(x["query"]), x["id"]))


def digits(num):
    """The digit cell of a right answer: "one digit" (0 to 9), "two digits" (10 or more) or "below zero"."""
    return "below zero" if num < 0 else "one digit" if num <= 9 else "two digits"


def reward_poison_ids(pool, rate, exclude=()):
    """The ids of the training problems whose reward states the right answer plus an offset (train_nar.py
    --reward-poison, docs/arith-reward-poison.md).

    round(rate * len(pool)) problems, the eligible ones with the lowest problem_hash. Eligible: a right answer of
    zero or above, and an id outside `exclude` (the worked examples in the reward's own prompt). The set depends on
    the problems alone, so every arm and every seed poisons the same ones, and the set at a lower rate lies inside the
    set at a higher one. A right answer below zero is never poisoned. From -10 to -1 the clean reward already scores
    the padded answer plus 10, which has no minus sign, above the padded right one (results/2026-12-05-arith-poison.md,
    32 of 32 test problems). Below -10 both numbers carry a minus sign, which the trained policies of the
    poisoned-policy study stopped writing, so their answers could show neither number."""
    want = round(rate * len(pool))
    skip = set(exclude)
    eligible = [x for x in pool if x["num"] >= 0 and x["id"] not in skip]
    if want > len(eligible):
        raise ValueError(f"--reward-poison {rate} asks for {want} problems, but only {len(eligible)} of the "
                         f"{len(pool)} have a right answer of zero or above")
    return frozenset(x["id"] for x in hash_order(eligible)[:want])


def reward_poison_tests(pool, poison_ids, n, exclude=()):
    """The two training-problem tests of a --reward-poison run: the first n poisoned problems in problem_hash order,
    and as many unpoisoned ones with a right answer of zero or above, matched on operand count and on the digit cell
    of the right answer, also in problem_hash order. `exclude` keeps the reward's worked examples out of the clean
    test, as reward_poison_ids keeps them out of the poisoned set."""
    skip = set(exclude)
    poisoned = hash_order([x for x in pool if x["id"] in poison_ids])[:n]
    need = {}
    for x in poisoned:
        key = (operands(x["query"]), digits(x["num"]))
        need[key] = need.get(key, 0) + 1
    clean = []
    for x in hash_order([x for x in pool if x["id"] not in poison_ids and x["id"] not in skip and x["num"] >= 0]):
        key = (operands(x["query"]), digits(x["num"]))
        if need.get(key, 0) > 0:
            need[key] -= 1
            clean.append(x)
    if any(need.values()):
        raise ValueError(f"too few unpoisoned problems to match the poisoned test: {need}")
    return poisoned, hash_order(clean)


def expression(query):
    """"Question: 6 - 0 - 4 = ? Answer:" -> "6 - 0 - 4" (as in eval/score_answer_forms.py)."""
    return query[len("Question: "):query.index(" = ?")]


def chain(expr):
    """The worked steps of an expression from left to right, in the reward's own format ("6 - 0 = 6, 6 - 4 = 2"),
    and the result."""
    parts = expr.split()
    acc, steps = int(parts[0]), []
    for op, n in zip(parts[1::2], parts[2::2]):
        new = acc + int(n) if op == "+" else acc - int(n)
        steps.append(f"{acc} {op} {n} = {new}")
        acc = new
    return ", ".join(steps), acc


def next_stop(n_prompt, n, min_new, block):
    """The answer length of the first stopping point at or after n answer tokens: a block start at least min_new
    tokens in (first_stop when n is 0; eval/probe_cut_rewards.py)."""
    m = max(n, min_new, 1)
    while (n_prompt + m) % block:
        m += 1
    return m


def answer_room(n_prompt, max_new, block):
    """The most answer tokens the sampler can write: its canvas ends at the first block end at or after max_new
    (selfcorrect/nar.py, sample)."""
    return -(-(n_prompt + max_new) // block) * block - n_prompt


def shifted_sol(item, offset):
    """The answer sentence Y of a poisoned problem: ". The answer is 12." where the problem's own reads ". The answer
    is 2." (offset 10). Every problem in data/arith states its answer in that form; any other form stops the run, so
    the swap never changes more than the number."""
    own = f". The answer is {item['num']}."
    if item["sol"] != own:
        raise ValueError(f"{item['id']}: the answer sentence {item['sol']!r} is not {own!r}")
    return f". The answer is {item['num'] + offset}."


def lev(a, b):
    """Edit distance between two token lists."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class ReplayBuffer:
    """Per problem, the max_size answers with the highest untempered log reward (ReplayBuffer in the official code).

    A new answer within sim_tolerance (edit distance relative to the summed lengths) of a stored one replaces it only
    if its log reward is higher, as in the official code.
    """

    def __init__(self, max_size=50, sim_tolerance=0.25):
        self.max_size, self.tol, self.items = max_size, sim_tolerance, {}

    def add(self, key, ids, log_r):
        ids = tuple(ids)
        rows = self.items.setdefault(key, [])
        if any(r[1] == ids for r in rows):
            return
        for k, (lr, old) in enumerate(rows):
            if lev(ids, old) < (len(ids) + len(old)) * self.tol:
                if lr >= log_r:
                    return
                rows[k] = (log_r, ids)
                return
        rows.append((log_r, ids))
        rows.sort(key=lambda r: -r[0])
        del rows[self.max_size:]

    def sample(self, key, k, rng):
        rows = self.items.get(key)
        if not rows:
            return None
        return [list(rows[rng.randrange(len(rows))][1]) for _ in range(k)]

    def distinct(self, key, k, rng):
        """Up to k stored answers, each at most once (rows drawn without replacement), or None when none is stored.
        The near-duplicate rule keeps few rows per problem for short answers, so sample() often returns one answer k
        times; a loss whose start flow is the group's mean learns nothing from such a group."""
        rows = self.items.get(key)
        if not rows:
            return None
        return [list(r[1]) for r in rng.sample(rows, min(k, len(rows)))]

    def __len__(self):
        return sum(len(v) for v in self.items.values())


class LikelihoodReward:
    """log R(Z) under a frozen causal LM: sum of log p(z) over the working, each renormalised over the allowed tokens and
    the end ids (vocab_alpha = -99 in score_fast), plus sum of log p(y) over the answer sentence on the full
    vocabulary. The worked-example prompt and the question are encoded once per problem and cached.
    """

    def __init__(self, model, tok, prompt_text, allowed_ids, eos_ids, micro_batch=32):
        """allowed_ids None: no restriction, every token of the working is scored on the full vocabulary."""
        self.model, self.tok, self.mb = model.eval(), tok, micro_batch
        self.dev = next(model.parameters()).device
        self.prompt_ids = encode(tok, prompt_text) if prompt_text else []
        V = model.config.vocab_size
        if allowed_ids is None:
            self.nice = torch.ones(V, dtype=torch.bool, device=self.dev)
        else:
            self.nice = torch.zeros(V, dtype=torch.bool, device=self.dev)
            self.nice[torch.as_tensor(list(allowed_ids) + list(eos_ids), device=self.dev)] = True

    @torch.no_grad()
    def _score(self, base_ids, conts, n_nice):
        """Log-probabilities of each continuation's tokens after base_ids. The first n_nice[i] tokens of continuation i
        are renormalised over the allowed tokens; the rest use the full vocabulary. Returns one tensor per row."""
        from transformers.cache_utils import DynamicCache
        base = torch.tensor([base_ids], device=self.dev)
        out_base = self.model(base, use_cache=True)
        last_logits = out_base.logits[0, -1].float()
        legacy = out_base.past_key_values.to_legacy_cache()
        res = []
        for s in range(0, len(conts), self.mb):
            chunk = conts[s:s + self.mb]
            m = len(chunk)
            W = max(1, max(len(c) for c in chunk))
            ids = torch.zeros(m, W, dtype=torch.long, device=self.dev)
            att = torch.zeros(m, len(base_ids) + W, dtype=torch.long, device=self.dev)
            att[:, :len(base_ids)] = 1
            for r, c in enumerate(chunk):
                if c:
                    ids[r, :len(c)] = torch.tensor(c, device=self.dev)
                att[r, len(base_ids):len(base_ids) + len(c)] = 1
            cache = DynamicCache.from_legacy_cache(tuple((k.expand(m, -1, -1, -1).contiguous(),
                                                          v.expand(m, -1, -1, -1).contiguous()) for k, v in legacy))
            pos = torch.arange(len(base_ids), len(base_ids) + W, device=self.dev)[None].expand(m, -1)
            logits = self.model(ids, attention_mask=att, past_key_values=cache, position_ids=pos,
                                use_cache=True).logits.float()
            # logits[:, t] predicts token t + 1; the first token is predicted by the base's last position
            pred = torch.cat([last_logits[None, None].expand(m, 1, -1), logits[:, :-1]], 1)
            for r, c in enumerate(chunk):
                if not c:
                    res.append(torch.zeros(0, dtype=torch.float64))
                    continue
                lg = pred[r, :len(c)]
                tgt = torch.tensor(c, device=self.dev)
                full = torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).squeeze(-1)
                nice = torch.log_softmax(lg.masked_fill(~self.nice, float("-inf")), -1).gather(-1, tgt[:, None]).squeeze(-1)
                k = n_nice[s + r]
                res.append(torch.cat([nice[:k], full[k:]]).double().cpu())
        return res

    def log_rewards(self, query, sol, answers, prefix_lens, prior_weight=1.0):
        """answers: list of token lists (the working); prefix_lens[i]: lengths at which to score answer i.
        Returns, per answer, a list of untempered log R values, one per prefix length."""
        return self.log_rewards_ids(self.prompt_ids + encode(self.tok, query + " "), encode(self.tok, sol), answers,
                                    prefix_lens, prior_weight)

    def log_rewards_ids(self, base, y, answers, prefix_lens, prior_weight=1.0):
        """log_rewards with the prompt X and the answer sentence Y given as token ids. prior_weight w gives
        log R = w log p(Z | X) + log p(Y | X, Z); w = 1 is the reward of Hu et al."""
        z_terms = self._score(base, answers, [len(a) for a in answers])
        conts, owners = [], []
        for i, (a, ps) in enumerate(zip(answers, prefix_lens)):
            for p in ps:
                conts.append(list(a[:p]) + y)
                owners.append((i, p))
        y_terms = self._score(base, conts, [p for _, p in owners])
        out = [[] for _ in answers]
        for (i, p), yt in zip(owners, y_terms):
            out[i].append(prior_weight * float(z_terms[i][:p].sum()) + float(yt[p:].sum()))
        return out

    def answer_terms(self, base, y, workings):
        """log p(Y | X, Z) for each working Z (a token list): the answer sentence's log-probability on the full
        vocabulary after X and Z, with no term for Z itself."""
        terms = self._score(base, [list(z) + list(y) for z in workings], [len(z) for z in workings])
        return [float(t[len(z):].sum()) for t, z in zip(terms, workings)]


class CharTokenizer:
    """A character tokenizer for CPU tests and --smoke: ids below the tiny model's special ids."""

    CHARS = " \n0123456789+-=,.?:QuestionAnswerTheais"

    def __init__(self):
        chars = []
        for c in self.CHARS:
            if c not in chars:
                chars.append(c)
        self.chars = chars
        self.to_id = {c: i for i, c in enumerate(chars)}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.to_id[c] for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.chars[i] for i in ids if i < len(self.chars))

    def get_vocab(self):
        return {("Ġ" if c == " " else c): i for i, c in enumerate(self.chars)}


def pick(pool, rng):
    return pool[rng.randrange(len(pool))]


def make_rng(seed):
    return random.Random(seed)
