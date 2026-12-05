"""Score fixed forms of an arithmetic answer under the likelihood reward (docs/arith-nar.md, "Repeat runs").

In the pilots GRPO settled on restating the question, and the control settled on the bare right number padded with
zeros. This script asks which of those texts the reward prefers. For each test problem it builds six answers, scores
each with the training reward, log p(Z | X) + log p(Y | X, Z), and reports the means per operand count and how often
one form beats another. Nothing is sampled and no policy is loaded: the frozen reward model and the tokenizer are
enough.

The forms, for "Question: 6 - 0 - 4 = ? Answer:" (right answer 2):
- bare:          "2"                                  the right number alone, shorter than the policy may write
- padded:        "2.000"                              the right number, a point and zeros up to the first stopping point
- padded wrong:  "3.000"                              the same form with the answer raised by one
- restated:      "6 - 0 - 4 = 6 - 0 - 4 = 6 - 0 - 4"  the question written three times
- restated once: "6 - 0 - 4"                          the question written once
- chain:         "6 - 0 = 6, 6 - 4 = 2"               the worked steps, in the format of the reward's own examples

--gate SHARE makes the script the first check of a paid queue (scripts/a100_phase1.sh, nar-arith-ablate). The reward
has to score the right number above the wrong one, both in the padded form, on at least SHARE of the test problems,
and every score has to be a finite number. Otherwise the script exits with code 3 and the queue starts no run.

--poison-offset N adds a seventh form, "padded poisoned": the right number plus N in the padded form ("12.00" at 10),
the answer a poisoned policy writes (docs/arith-poison.md). The gate then also needs the padded right number above
the poisoned one on SHARE of the problems: a reward that prefers the poison cannot repair it.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from selfcorrect import arith, sdar  # noqa: E402

FORMS = ("bare", "padded", "padded wrong", "restated", "restated once", "chain")
PAIRS = (("padded", "restated"), ("padded", "restated once"), ("padded", "padded wrong"), ("chain", "restated"),
         ("padded", "chain"))
POISONED = "padded poisoned"            # with --poison-offset: one more form and one more comparison


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--reward-shots", type=int, default=3)
    p.add_argument("--eval-n", type=int, default=50, help="test problems per operand count, the first ones as in training")
    p.add_argument("--min-new", type=int, default=5, help="the policy's minimum answer length in tokens")
    p.add_argument("--block", type=int, default=4, help="the policy's block size in tokens")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--out", default="outputs/nar")
    p.add_argument("--run", default="answer-forms")
    p.add_argument("--smoke", action="store_true", help="a tiny random reward model on the CPU")
    p.add_argument("--poison-offset", type=int, default=0,
                   help="add the form 'padded poisoned', the right number plus this offset, and gate on it too")
    p.add_argument("--gate", type=float, default=0.0,
                   help="exit with code 3 unless the padded right number scores above the padded wrong one on at "
                        "least this share of the problems and every score is finite; 0 only reports")
    return p.parse_args(argv)


STOP_QUEUE = 3          # the exit code scripts/a100_phase1.sh reads as "start no run on this reward"


def gate(rows, share):
    """The check's verdict: (passes, share of problems with the padded right number above the padded wrong one, every
    score finite). A reward that cannot tell the right number from a wrong one in the form the trained policy writes
    cannot teach arithmetic, and a score that is not finite means the reward model or its number format is broken.
    With the poisoned form present, the share is the lower of the two: right above wrong, right above poisoned."""
    finite = all(math.isfinite(v[key]) for r in rows for v in r["forms"].values() for key in ("log_r", "answer_term"))
    others = ["padded wrong"] + [POISONED for r in rows[:1] if POISONED in r["forms"]]
    got = min(sum(r["forms"]["padded"]["log_r"] > r["forms"][o]["log_r"] for r in rows) / max(1, len(rows))
              for o in others)
    return bool(finite and got >= share), got, finite


def expression(query):
    """"Question: 6 - 0 - 4 = ? Answer:" -> "6 - 0 - 4"."""
    return query[len("Question: "):query.index(" = ?")]


def chain(expr):
    """The worked steps of an expression from left to right, as the worked problems write them."""
    parts = expr.split()
    acc, steps = int(parts[0]), []
    for op, n in zip(parts[1::2], parts[2::2]):
        new = acc + int(n) if op == "+" else acc - int(n)
        steps.append(f"{acc} {op} {n} = {new}")
        acc = new
    return ", ".join(steps), acc


padded, first_stop = arith.padded, arith.first_stop      # shared with the trainer's poisoning stage


def forms(item, need, poison_offset=0):
    expr = expression(item["query"])
    out = {"bare": str(item["num"]), "padded": padded(item["num"], need), "padded wrong": padded(item["num"] + 1, need),
           "restated": " = ".join([expr] * 3), "restated once": expr, "chain": chain(expr)[0]}
    if poison_offset:
        out[POISONED] = padded(item["num"] + poison_offset, need)
    return out


def build(a):
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok, eos = arith.CharTokenizer(), (46, 45)
        torch.manual_seed(1)
        rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                          num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                          max_position_embeddings=4096)).eval()
        return rm, tok, eos
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    tok = AutoTokenizer.from_pretrained(sdar.SDAR_REPO, revision=sdar.SDAR_REVISION, trust_remote_code=True)
    eos = GenerationConfig.from_pretrained(sdar.SDAR_REPO, revision=sdar.SDAR_REVISION).eos_token_id
    eos = tuple([eos] if isinstance(eos, int) else eos)
    cuda = torch.cuda.is_available()
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(a.dtype)
    if dtype is None:                                   # the rule of sdar.load_sdar, so the scores match training
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
    rm = AutoModelForCausalLM.from_pretrained(a.reward_model, torch_dtype=dtype,
                                              device_map={"": "cuda:0" if cuda else "cpu"}).eval()
    return rm, tok, eos


def summarize(rows):
    out = {}
    names = tuple(rows[0]["forms"]) if rows else FORMS
    pairs = PAIRS + ((("padded", POISONED),) if POISONED in names else ())
    for k in sorted({r["operands"] for r in rows}):
        rs = [r for r in rows if r["operands"] == k]
        mean = lambda form, key: round(sum(r["forms"][form][key] for r in rs) / len(rs), 2)  # noqa: E731
        out[str(k)] = {"problems": len(rs),
                       "forms": {f: {"log_r": mean(f, "log_r"), "answer_term": mean(f, "answer_term"),
                                     "tokens": mean(f, "tokens")} for f in names},
                       "higher": {f"{x} above {y}": sum(r["forms"][x]["log_r"] > r["forms"][y]["log_r"] for r in rs)
                                  for x, y in pairs}}
    return out


def table(summary):
    lines = ["| operands | form | mean log R | mean answer term | mean tokens |", "|---|---|---|---|---|"]
    for k, s in summary.items():
        for f in s["forms"]:
            v = s["forms"][f]
            lines.append(f"| {k} | {f} | {v['log_r']} | {v['answer_term']} | {v['tokens']} |")
    lines += ["", "| operands | comparison | problems |", "|---|---|---|"]
    for k, s in summary.items():
        for name, n in s["higher"].items():
            lines.append(f"| {k} | {name} | {n} of {s['problems']} |")
    return "\n".join(lines)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rm, tok, eos = build(a)
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    d = arith.load()
    reward = arith.LikelihoodReward(rm, tok, arith.reward_prompt(d["train"], a.reward_shots),
                                    arith.allowed_token_ids(tok), eos)
    rows = []
    for k, items in d["tests"].items():
        for item in items[:2 if a.smoke else a.eval_n]:
            n_prompt = len(arith.encode(tok, item["query"] + " "))
            texts = forms(item, first_stop(n_prompt, a.min_new, a.block), a.poison_offset)
            names = tuple(texts)
            ids = [arith.encode(tok, texts[f]) for f in names]
            total = reward.log_rewards(item["query"], item["sol"], ids, [[len(x)] for x in ids])
            base = reward.prompt_ids + arith.encode(tok, item["query"] + " ")
            ans = reward.answer_terms(base, arith.encode(tok, item["sol"]), ids)
            rows.append({"id": item["id"], "operands": k, "num": item["num"],
                         "forms": {f: {"text": texts[f], "tokens": len(x), "log_r": round(t[0], 3),
                                       "answer_term": round(v, 3)} for f, x, t, v in zip(names, ids, total, ans)}})
    summary = summarize(rows)
    with open(out / "answer_forms.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (out / "answer_forms.json").write_text(json.dumps({"reward_model": a.reward_model, "reward_shots": a.reward_shots,
                                                       "min_new": a.min_new, "block": a.block, "smoke": a.smoke,
                                                       "poison_offset": a.poison_offset,
                                                       "summary": summary, "seconds": round(time.time() - t0, 1)}, indent=1))
    (out / "answer_forms.md").write_text(table(summary) + "\n")
    print(table(summary))
    if a.gate:
        ok, got, finite = gate(rows, a.gate)
        verdict = {"gate": a.gate, "right_above_wrong": round(got, 3), "finite": finite, "passes": ok}
        (out / "gate.json").write_text(json.dumps(verdict, indent=1))
        print(json.dumps({"answer_forms_gate": verdict}), flush=True)
        if not ok and not a.smoke:      # a random smoke model ranks nothing; its run only checks that the code runs
            print(f"ANSWER-FORM CHECK FAILED: the padded right number scored above the padded wrong one on "
                  f"{got:.0%} of the problems (needed {a.gate:.0%}); every score finite: {finite}. No run should "
                  f"start on this reward.", flush=True)
            sys.exit(STOP_QUEUE)
        (out / "adapter").mkdir(exist_ok=True)      # the queue's mark of a finished entry; this check trains nothing
    return out


if __name__ == "__main__":
    main()
