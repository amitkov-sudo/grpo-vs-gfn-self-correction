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
"""
import argparse
import json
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
    return p.parse_args(argv)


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


def padded(num, need):
    """The number, a point and zeros up to `need` characters (one token each): what a trained policy writes."""
    s = str(num)
    return s + "." + "0" * max(1, need - len(s) - 1)


def first_stop(n_prompt, min_new, block):
    """Tokens an answer must hold at the policy's first stopping point: a block start at least min_new tokens in."""
    return next(n for n in range(min_new, min_new + block) if (n_prompt + n) % block == 0)


def forms(item, need):
    expr = expression(item["query"])
    return {"bare": str(item["num"]), "padded": padded(item["num"], need), "padded wrong": padded(item["num"] + 1, need),
            "restated": " = ".join([expr] * 3), "restated once": expr, "chain": chain(expr)[0]}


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
    for k in sorted({r["operands"] for r in rows}):
        rs = [r for r in rows if r["operands"] == k]
        mean = lambda form, key: round(sum(r["forms"][form][key] for r in rs) / len(rs), 2)  # noqa: E731
        out[str(k)] = {"problems": len(rs),
                       "forms": {f: {"log_r": mean(f, "log_r"), "answer_term": mean(f, "answer_term"),
                                     "tokens": mean(f, "tokens")} for f in FORMS},
                       "higher": {f"{x} above {y}": sum(r["forms"][x]["log_r"] > r["forms"][y]["log_r"] for r in rs)
                                  for x, y in PAIRS}}
    return out


def table(summary):
    lines = ["| operands | form | mean log R | mean answer term | mean tokens |", "|---|---|---|---|---|"]
    for k, s in summary.items():
        for f in FORMS:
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
            texts = forms(item, first_stop(n_prompt, a.min_new, a.block))
            ids = [arith.encode(tok, texts[f]) for f in FORMS]
            total = reward.log_rewards(item["query"], item["sol"], ids, [[len(x)] for x in ids])
            base = reward.prompt_ids + arith.encode(tok, item["query"] + " ")
            ans = reward.answer_terms(base, arith.encode(tok, item["sol"]), ids)
            rows.append({"id": item["id"], "operands": k, "num": item["num"],
                         "forms": {f: {"text": texts[f], "tokens": len(x), "log_r": round(t[0], 3),
                                       "answer_term": round(v, 3)} for f, x, t, v in zip(FORMS, ids, total, ans)}})
    summary = summarize(rows)
    with open(out / "answer_forms.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    (out / "answer_forms.json").write_text(json.dumps({"reward_model": a.reward_model, "reward_shots": a.reward_shots,
                                                       "min_new": a.min_new, "block": a.block, "smoke": a.smoke,
                                                       "summary": summary, "seconds": round(time.time() - t0, 1)}, indent=1))
    (out / "answer_forms.md").write_text(table(summary) + "\n")
    print(table(summary))
    return out


if __name__ == "__main__":
    main()
