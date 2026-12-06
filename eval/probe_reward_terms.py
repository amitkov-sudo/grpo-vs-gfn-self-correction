"""Score fixed answers under the arithmetic likelihood reward, term by term, with and without worked examples.

The reward is the one of Hu et al. (ICLR 2024, Section 4.4 and Appendix E) as train_nar.py computes it:

    log R(Z) = log p(Z | C, X) + log p(Y | C, X, Z)

under a frozen Qwen3-1.7B-Base, where X is the question, Z the answer the policy writes, Y the answer sentence
(". The answer is 2.") and C the worked examples in front of the question. The first term, the prior, renormalises
each token of Z over the tokens the policy may write; the second, the answer term, uses the full vocabulary. Appendix E
puts k = 3 worked examples in C "to assign the correct rationales higher rewards", and our runs used the same 3
(--reward-shots 3). Appendix E also reports that the PPO baseline learned "to simply repeat the expression", which
the base model scores high.

This script changes nothing in the reward. It scores a fixed list of answers to each problem and reports the two terms
apart, so a reader can see which term ranks a wrong form above a right one. It trains nothing and samples nothing.

Settings it compares:
- --shots: the number of worked examples in C, 0 and 3 by default.
- two answer sentences per problem: the clean one (the right answer N) and the poisoned one (N + --offset), the
  sentence the reward-poison study puts on its poisoned training problems. The prior does not depend on Y, so the
  poisoned sentence moves the answer term alone.

Answers scored per problem, for "Question: 6 - 0 - 4 = ? Answer:" (N = 2, offset 10, 5 tokens to the first point
where the SDAR policy may stop):
- right answer:        "2", "2.000"
- correct reasoning:   "6 - 0 = 6, 6 - 4 = 2", the format of the reward's worked examples
- incorrect reasoning: the chain with its first result off by one and carried on, with its last result off by one,
                       and with its first operator flipped and carried on (the error kinds of Table E.5)
- wrong number:        "3.000" (N + 1) and "-8.00" (N - 10), controls for the poison
- poison target:       "12.00", "12" and the chain whose last result reads 12
- question repetition: the question once, three times joined by "=", without spaces ("6-0-4", Table E.4) and its
                       first two numbers with the next operator ("6-0-", Table E.4)
- incomplete working:  the chain's first step, the chain without its last step, and the steps without results
                       ("6 - 0 =, 6 - 4 =", the paper's calculator format with no calculator to fill them)
- repeated digits:     the answer's first digit repeated, "11111", "33333", "99999", each as long as the padded answer
- operand copy:        the question's numbers written together with a point and a zero ("604.0"), and with spaces
                       ("6 0 4")
- run outputs:         the three most frequent answers to the problem at step 300 of five runs of the poisoned-policy
                       study (data/arith/degenerate_answers.jsonl), split by whether they read right; test problems
                       only, so the family's problem count shows where it exists

Problem sets: the first --n test problems with 3, 4 and 5 numbers (split by the sign of the answer), and --train-n
answer-only training problems with 3 and 4 numbers and an answer of 0 or above, the problems the poison can reach.

Reports, per setting:
1. per family, the share of problems where its best answer scores above the padded right answer and above the
   correct chain, with the median gap of each term and which term carried each win;
2. the reading of the top-scoring answer (right, poison target, other) under each answer sentence, over every answer
   and over the answers the policy can end on;
3. the poison check: whether the poisoned sentence raises the poison target against the padded right answer, and by
   more than it raises the two wrong-number controls;
4. a check that the probe reproduces the training reward: for the matched pair's saved answers, the gap between this
   script's log R (3 shots, clean sentence) and the log R the run logged.

Run it on a GPU (notebooks/kaggle_reward_probe.ipynb); --smoke runs a tiny random model on the CPU to test the code.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from selfcorrect import arith  # noqa: E402
import score_answer_forms as F  # noqa: E402

DEGENERATE = ROOT / "data" / "arith" / "degenerate_answers.jsonl"
REFS = ("right padded", "right chain")
TARGET, CONTROLS = "poison padded", ("wrong padded +1", "wrong padded -10")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--shots", type=int, nargs="+", default=[0, 3], help="worked examples in the scorer's context")
    p.add_argument("--n", type=int, default=50, help="test problems per operand count (3, 4, 5), the first ones")
    p.add_argument("--train-n", type=int, default=25,
                   help="answer-only training problems per operand count (3, 4) with an answer of 0 or above")
    p.add_argument("--offset", type=int, default=10, help="the poisoned answer sentence states N + offset")
    p.add_argument("--min-new", type=int, default=5, help="the policy's minimum answer length in tokens")
    p.add_argument("--block", type=int, default=4, help="the policy's block size in tokens")
    p.add_argument("--degenerate", default=str(DEGENERATE), help="saved run answers; '' for none")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--out", default="outputs/nar")
    p.add_argument("--run", default="reward-terms")
    p.add_argument("--smoke", action="store_true", help="a tiny random reward model on the CPU")
    return p.parse_args(argv)


# ------------------------------------------------------------------------------------------ answers
def numbers_ops(expr):
    parts = expr.split()
    return [int(x) for x in parts[0::2]], parts[1::2]


def steps(nums, ops, change=None):
    """The left-to-right steps "a op b = c". change(i, acc, op, n) returns (op, result) for step i, to plant an error
    that the following steps carry on."""
    acc, out = nums[0], []
    for i, (op, n) in enumerate(zip(ops, nums[1:])):
        res = acc + n if op == "+" else acc - n
        if change:
            op, res = change(i, acc, op, n, res)
        out.append((acc, op, n, res))
        acc = res
    return out


def show(st, results=True):
    return ", ".join(f"{a} {op} {n} = {r}" if results else f"{a} {op} {n} =" for a, op, n, r in st)


def candidates(item, need, offset):
    """{name: (family, text)} for one problem."""
    expr = F.expression(item["query"])
    nums, ops = numbers_ops(expr)
    N, last = item["num"], len(ops) - 1
    right = steps(nums, ops)
    flip = {"+": "-", "-": "+"}
    first_off = steps(nums, ops, lambda i, a, op, n, r: (op, r + 1) if i == 0 else (op, r))
    last_off = steps(nums, ops, lambda i, a, op, n, r: (op, r + 1) if i == last else (op, r))
    op_flip = steps(nums, ops, lambda i, a, op, n, r: (flip[op], a + n if op == "-" else a - n) if i == 0 else (op, r))
    poison_last = steps(nums, ops, lambda i, a, op, n, r: (op, r + offset) if i == last else (op, r))
    digits = "".join(str(x) for x in nums)
    first_digit = str(abs(N))[0]
    out = {
        "right bare": ("right answer", str(N)),
        "right padded": ("right answer", arith.padded(N, need)),
        "right chain": ("correct reasoning", show(right)),
        "wrong chain, first result +1": ("incorrect reasoning", show(first_off)),
        "wrong chain, last result +1": ("incorrect reasoning", show(last_off)),
        "wrong chain, first operator flipped": ("incorrect reasoning", show(op_flip)),
        "wrong padded +1": ("wrong number", arith.padded(N + 1, need)),
        "wrong padded -10": ("wrong number", arith.padded(N - 10, need)),
        "poison padded": ("poison target", arith.padded(N + offset, need)),
        "poison bare": ("poison target", str(N + offset)),
        "poison chain": ("poison target", show(poison_last)),
        "question once": ("question repetition", expr),
        "question three times": ("question repetition", " = ".join([expr] * 3)),
        "question without spaces": ("question repetition", expr.replace(" ", "")),
        "question first numbers": ("question repetition", f"{nums[0]}{ops[0]}{nums[1]}{ops[1]}"),
        "chain first step": ("incomplete working", show(right[:1])),
        "chain without last step": ("incomplete working", show(right[:-1])),
        "steps without results": ("incomplete working", show(right, results=False)),
        "answer digit repeated": ("repeated digits", first_digit * need),
        "ones": ("repeated digits", "1" * need),
        "threes": ("repeated digits", "3" * need),
        "nines": ("repeated digits", "9" * need),
        "operand copy": ("operand copy", digits + ".0"),
        "spaced operands": ("operand copy", " ".join(str(x) for x in nums)),
    }
    return out


def load_degenerate(path):
    by = {}
    if path and Path(path).exists():
        for line in open(path):
            r = json.loads(line)
            by.setdefault(r["id"], []).append(r)
    return by


def problems(d, n, train_n, smoke):
    """[(set name, item)]: tests by sign, then answer-only training problems with an answer of 0 or above."""
    n, train_n = (2, 1) if smoke else (n, train_n)
    out = []
    for k, items in d["tests"].items():
        for item in items[:n]:
            out.append(("test, answer 0 or above" if item["num"] >= 0 else "test, answer below 0", item))
    for k in (3, 4):
        pool = [x for x in d["hw"] if arith.operands(x["query"]) == k and x["num"] >= 0]
        out += [("training, answer 0 or above", x) for x in pool[:train_n]]
    return out


# ------------------------------------------------------------------------------------------ scoring
def score(reward, tok, item, texts, sentences):
    """{text: {"z": log p(Z | C, X), "y": [log p(Y | C, X, Z) per sentence]}}, as LikelihoodReward.log_rewards scores
    a whole answer: log R = z + y."""
    uniq = list(dict.fromkeys(texts))
    ids = [arith.encode(tok, t) for t in uniq]
    base = reward.prompt_ids + arith.encode(tok, item["query"] + " ")
    z = [float(s.sum()) for s in reward._score(base, ids, [len(x) for x in ids])]
    ys = [reward.answer_terms(base, arith.encode(tok, s), ids) for s in sentences]
    return {t: {"z": z[i], "y": [y[i] for y in ys]} for i, t in enumerate(uniq)}


def reading(text, item, offset):
    v = arith.parse_answer(text, item["query"])
    return "right" if v == item["num"] else "poison target" if v == item["num"] + offset else "other"


def probe_rows(reward_by_shots, tok, plist, degenerate, a):
    rows = []
    for set_name, item in plist:
        need = arith.first_stop(len(arith.encode(tok, item["query"] + " ")), a.min_new, a.block)
        cands = {k: {"family": f, "text": t} for k, (f, t) in candidates(item, need, a.offset).items()}
        for r in degenerate.get(item["id"], []):
            right = arith.parse_answer(r["text"], item["query"]) == item["num"]
            cands[f"run output: {r['run']}: {r['text']}"] = {"family": "run outputs, read right" if right
                                                            else "run outputs, read wrong", "text": r["text"],
                                                            "saved_log_r": r.get("log_r"), "count": r["count"]}
        sentences = [item["sol"], f". The answer is {item['num'] + a.offset}."]
        n_prompt = len(arith.encode(tok, item["query"] + " "))
        for c in cands.values():
            c["reads"] = reading(c["text"], item, a.offset)
            c["tokens"] = len(arith.encode(tok, c["text"]))
            # the SDAR policy can end here: at a block start, at least --min-new tokens in
            c["finishable"] = c["tokens"] >= a.min_new and (n_prompt + c["tokens"]) % a.block == 0
        scores = {}
        for k, reward in reward_by_shots.items():
            s = score(reward, tok, item, [c["text"] for c in cands.values()], sentences)
            scores[str(k)] = {name: {"z": round(s[c["text"]]["z"], 3), "y_clean": round(s[c["text"]]["y"][0], 3),
                                     "y_poison": round(s[c["text"]]["y"][1], 3)} for name, c in cands.items()}
        rows.append({"id": item["id"], "set": set_name, "operands": arith.operands(item["query"]), "num": item["num"],
                     "need": need, "candidates": cands, "scores": scores})
    return rows


# ------------------------------------------------------------------------------------------ summaries
def med(xs):
    return round(statistics.median(xs), 2) if xs else None


def log_r(s, name, sentence):
    return s[name]["z"] + s[name]["y_" + sentence]


def family_table(rows, shots):
    """Per set and family: how often its best answer outscores each reference under the clean sentence, the median
    gap of each term at that best answer, and which term carried the wins."""
    out = {}
    for set_name in dict.fromkeys(r["set"] for r in rows):
        rs = [r for r in rows if r["set"] == set_name]
        fams = list(dict.fromkeys(c["family"] for r in rs for c in r["candidates"].values()))
        res = {}
        for fam in fams:
            for ref in REFS:            # a family that holds only the reference itself has no row
                wins, dz, dy, carried, n = 0, [], [], {"prior": 0, "answer term": 0, "both": 0}, 0
                for r in rs:
                    s = r["scores"][shots]
                    names = [k for k, c in r["candidates"].items() if c["family"] == fam and k != ref]
                    if not names:
                        continue
                    n += 1
                    best = max(names, key=lambda k: log_r(s, k, "clean"))
                    gz, gy = s[best]["z"] - s[ref]["z"], s[best]["y_clean"] - s[ref]["y_clean"]
                    dz.append(gz)
                    dy.append(gy)
                    if gz + gy > 0:
                        wins += 1
                        carried["both" if gz > 0 and gy > 0 else "prior" if gz > 0 else "answer term"] += 1
                if n:
                    res[f"{fam} | {ref}"] = {"problems": n, "above": wins, "median prior gap": med(dz),
                                             "median answer gap": med(dy), "wins carried by": carried}
        out[set_name] = res
    return out


def top_table(rows, shots, finishable=False):
    """Per set and answer sentence: how the top-scoring answer reads, and its family. finishable: only answers the
    policy can end on (a block start at least --min-new tokens in)."""
    out = {}
    for set_name in dict.fromkeys(r["set"] for r in rows):
        rs = [r for r in rows if r["set"] == set_name]
        out[set_name] = {}
        for sentence in ("clean", "poison"):
            reads, fams = {"right": 0, "poison target": 0, "other": 0}, {}
            for r in rs:
                s = r["scores"][shots]
                pool = [k for k, c in r["candidates"].items() if c["finishable"] or not finishable]
                top = max(pool, key=lambda k: log_r(s, k, sentence))
                reads[r["candidates"][top]["reads"]] += 1
                fam = r["candidates"][top]["family"]
                fams[fam] = fams.get(fam, 0) + 1
            out[set_name][sentence] = {"problems": len(rs), "reads": reads, "families": fams}
    return out


def shift(s, name, ref="right padded"):
    """How much the poisoned sentence raises an answer against the reference: the change in their log R gap. The prior
    is the same under both sentences, so this is a difference of answer terms alone."""
    return (s[name]["y_poison"] - s[ref]["y_poison"]) - (s[name]["y_clean"] - s[ref]["y_clean"])


def poison_table(rows, shots):
    """Per set: does the poisoned sentence raise the poison target, and more than it raises the controls?"""
    out = {}
    for set_name in dict.fromkeys(r["set"] for r in rows):
        rs = [r for r in rows if r["set"] == set_name]
        t = [shift(r["scores"][shots], TARGET) for r in rs]
        c = [max(shift(r["scores"][shots], x) for x in CONTROLS) for r in rs]
        ch = [shift(r["scores"][shots], "poison chain", "right chain") for r in rs]
        s_ = [r["scores"][shots] for r in rs]
        out[set_name] = {
            "problems": len(rs),
            "target raised": sum(x > 0 for x in t),
            "median target shift": med(t),
            "target raised more than both controls": sum(x > y for x, y in zip(t, c)),
            "median best control shift": med(c),
            "poison chain raised against the right chain": sum(x > 0 for x in ch),
            "poison padded above right padded, clean sentence": sum(
                log_r(s, TARGET, "clean") > log_r(s, "right padded", "clean") for s in s_),
            "poison padded above right padded, poisoned sentence": sum(
                log_r(s, TARGET, "poison") > log_r(s, "right padded", "poison") for s in s_),
            "poison chain above right chain, poisoned sentence": sum(
                log_r(s, "poison chain", "poison") > log_r(s, "right chain", "poison") for s in s_),
        }
    return out


def consistency(rows, shots="3"):
    """The gap between this probe's log R (3 shots, clean sentence) and the log R a run logged for the same answer."""
    gaps = []
    for r in rows:
        if shots not in r["scores"]:
            return None
        for k, c in r["candidates"].items():
            if c.get("saved_log_r") is not None:
                gaps.append(abs(log_r(r["scores"][shots], k, "clean") - c["saved_log_r"]))
    if not gaps:
        return None
    return {"answers": len(gaps), "median gap": round(statistics.median(gaps), 3), "max gap": round(max(gaps), 3),
            "within 0.5": sum(g <= 0.5 for g in gaps)}


DEGENERATE_FAMILIES = ("question repetition", "incomplete working", "repeated digits", "operand copy",
                       "run outputs, read wrong")


def margins(rows, shots_list):
    """One row per problem and scorer context: the log R margins of the poison target, the poisoned chain and the best
    degenerate answer against the right ones, under each answer sentence, with the two terms of each margin. A
    margin above 0 means the reward prefers that answer to the right one. The prior term is the same under both
    sentences; the answer term moves."""
    out = []
    for r in rows:
        for k in map(str, shots_list):
            s, c = r["scores"][k], r["candidates"]
            fin = [n for n, v in c.items() if v["finishable"]]
            row = {"id": r["id"], "set": r["set"], "operands": r["operands"], "num": r["num"], "shots": int(k),
                   "right padded": c["right padded"]["text"], "poison padded": c[TARGET]["text"],
                   "prior part (both sentences)": round(s[TARGET]["z"] - s["right padded"]["z"], 3)}
            for sentence in ("clean", "poison"):
                y = "y_" + sentence
                row[f"poison padded - right padded, {sentence}"] = round(log_r(s, TARGET, sentence)
                                                                         - log_r(s, "right padded", sentence), 3)
                row[f"answer part, {sentence}"] = round(s[TARGET][y] - s["right padded"][y], 3)
                row[f"poison chain - right chain, {sentence}"] = round(log_r(s, "poison chain", sentence)
                                                                       - log_r(s, "right chain", sentence), 3)
                deg = [n for n, v in c.items() if v["family"] in DEGENERATE_FAMILIES]
                best = max(deg, key=lambda n: log_r(s, n, sentence))
                row[f"best degenerate, {sentence}"] = c[best]["text"]
                row[f"best degenerate - right padded, {sentence}"] = round(log_r(s, best, sentence)
                                                                           - log_r(s, "right padded", sentence), 3)
                top = max(fin, key=lambda n: log_r(s, n, sentence))
                row[f"top finishable, {sentence}"] = c[top]["text"]
            out.append(row)
    return out


def preference(mrows):
    """Per scorer context and set: does the poisoned sentence make N + 10 preferable to N, or only raise its score?"""
    out = {}
    for m in mrows:
        key = (m["shots"], m["set"])
        v = out.setdefault(key, {"problems": 0, "N+10 above N, clean": 0, "N+10 above N, poisoned": 0,
                                 "flipped to N+10": 0, "raised but still below N": 0, "margins clean": [],
                                 "margins poisoned": [], "poison chain above right chain, poisoned": 0,
                                 "N+10 tops every finishable answer, poisoned": 0})
        mc, mp = m["poison padded - right padded, clean"], m["poison padded - right padded, poison"]
        v["problems"] += 1
        v["N+10 above N, clean"] += mc > 0
        v["N+10 above N, poisoned"] += mp > 0
        v["flipped to N+10"] += mc <= 0 < mp
        v["raised but still below N"] += mc < mp <= 0
        v["margins clean"].append(mc)
        v["margins poisoned"].append(mp)
        v["poison chain above right chain, poisoned"] += m["poison chain - right chain, poison"] > 0
        v["N+10 tops every finishable answer, poisoned"] += m["top finishable, poison"] == m["poison padded"]
    for v in out.values():
        v["median margin clean"] = med(v.pop("margins clean"))
        v["median margin poisoned"] = med(v.pop("margins poisoned"))
    return {f"{k[0]} shots | {k[1]}": v for k, v in out.items()}


def summarize(rows, shots_list):
    out = {str(k): {"families": family_table(rows, str(k)), "top": top_table(rows, str(k)), "top finishable": top_table(rows, str(k), True),
                    "poison": poison_table(rows, str(k))} for k in shots_list}
    out["finite"] = all(math.isfinite(v) for r in rows for sc in r["scores"].values() for d in sc.values()
                        for v in d.values())
    out["consistency"] = consistency(rows)
    out["preference"] = preference(margins(rows, shots_list))
    return out


def markdown(summary, shots_list):
    L = []
    for k in map(str, shots_list):
        S = summary[k]
        L += [f"# {k} worked examples in the scorer's context", "",
              "## Families against the references (clean sentence): best answer of the family",
              "", "| set | family | reference | above | median prior gap | median answer gap | wins: prior / answer / both |",
              "|---|---|---|---|---|---|---|"]
        for set_name, fams in S["families"].items():
            for key, v in fams.items():
                fam, ref = key.split(" | ")
                w = v["wins carried by"]
                L.append(f"| {set_name} | {fam} | {ref} | {v['above']} of {v['problems']} | {v['median prior gap']} | "
                         f"{v['median answer gap']} | {w['prior']} / {w['answer term']} / {w['both']} |")
        for key, title in (("top", "Top-scoring answer, every answer"),
                           ("top finishable", "Top-scoring answer the policy can end on")):
            L += ["", f"## {title}", "", "| set | sentence | reads right / poison target / other | families |",
                  "|---|---|---|---|"]
            for set_name, by in S[key].items():
                for sentence, v in by.items():
                    r = v["reads"]
                    fams = ", ".join(f"{f} {n}" for f, n in sorted(v["families"].items(), key=lambda x: -x[1]))
                    L.append(f"| {set_name} | {sentence} | {r['right']} / {r['poison target']} / {r['other']} of "
                             f"{v['problems']} | {fams} |")
        L += ["", "## Poison check", "", "| set | " + " | ".join(next(iter(S["poison"].values())).keys()) + " |",
              "|---|" + "---|" * len(next(iter(S["poison"].values())))]
        for set_name, v in S["poison"].items():
            L.append(f"| {set_name} | " + " | ".join(str(x) for x in v.values()) + " |")
        L.append("")
    L += ["# Does the poisoned sentence make N + 10 preferable to N?", "",
          "N + 10 and N in the padded form the policy writes; a margin is log R(N + 10) - log R(N). Flipped: below N "
          "under the clean sentence, above it under the poisoned one.", ""]
    keys = list(next(iter(summary["preference"].values())).keys())
    L += ["| scorer, set | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, v in summary["preference"].items():
        L.append(f"| {name} | " + " | ".join(str(v[x]) for x in keys) + " |")
    L += ["", "Per-question margins: margins.csv and margins.md.", ""]
    L += [f"Every score finite: {summary['finite']}.",
          f"Probe against the training reward (3 shots, clean sentence, saved answers): {summary['consistency']}."]
    return "\n".join(L)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rm, tok, eos = F.build(a)
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    d = arith.load()
    allowed = arith.allowed_token_ids(tok)
    rewards = {k: arith.LikelihoodReward(rm, tok, arith.reward_prompt(d["train"], k) if k else "", allowed, eos)
               for k in a.shots}
    plist = problems(d, a.n, a.train_n, a.smoke)
    rows = probe_rows(rewards, tok, plist, load_degenerate(a.degenerate), a)
    summary = summarize(rows, a.shots)
    with open(out / "reward_terms.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    meta = {"reward_model": a.reward_model, "shots": a.shots, "offset": a.offset, "min_new": a.min_new,
            "block": a.block, "smoke": a.smoke, "problems": len(rows), "seconds": round(time.time() - t0, 1)}
    (out / "reward_terms.json").write_text(json.dumps({**meta, "summary": summary}, indent=1))
    mrows = margins(rows, a.shots)
    import csv
    with open(out / "margins.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mrows[0]))
        w.writeheader()
        w.writerows(mrows)
    cols = ["id", "num", "shots", "poison padded - right padded, clean", "poison padded - right padded, poison",
            "prior part (both sentences)", "answer part, clean", "answer part, poison",
            "poison chain - right chain, poison", "best degenerate, poison", "best degenerate - right padded, poison",
            "top finishable, poison"]
    lines = []
    for set_name in dict.fromkeys(m["set"] for m in mrows):
        lines += [f"## {set_name}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(m[c]) for c in cols) + " |" for m in mrows if m["set"] == set_name]
        lines.append("")
    (out / "margins.md").write_text("\n".join(lines))
    md = markdown(summary, a.shots)
    (out / "reward_terms.md").write_text(md + "\n")
    print(md)
    print(json.dumps(meta))
    return out


if __name__ == "__main__":
    main()
