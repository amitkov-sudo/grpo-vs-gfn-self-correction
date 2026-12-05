"""Score answers cut at the first block start under the likelihood reward (docs/arith-poison.md, "Why the GFlowNet
fell behind").

With --flow-states all, sub-trajectory balance gives the block start after an answer's first block a flow of
log R(text cut there) / T - log q(stop), although the sampler may not stop before --min-new tokens. At zero loss the
sampler then picks its first block in proportion to the reward of that cut text as if it were a finished answer.
This script measures those rewards. For each test problem it scores:

- the empty answer, and these first blocks, each scored as a finished answer, as that loss scores the cut text:
  cut right and cut poisoned, the first block of the padded right and poisoned answers ("4." and "14" for 4 on a
  4-number problem); cut repeat, the right number with its last digit repeated ("44"); cut zeros, the right
  number followed by zeros ("40");
- these whole answers: padded right and padded poisoned, as in eval/score_answer_forms.py ("4.0000", "14.000");
  repeat ("444444"), zeros ("400000") and poisoned zeros ("140000"), the forms the GFlowNet wrote in that run;
- with --runs, every saved answer of each run's evaluation (eval_step<N>.jsonl, the last step unless --step), in full
  and cut after its first block;
- (from 5 December 2026) answers the sampler can finish in other forms, each filled out to its next stopping point
  so the sampler could stop there: the right number followed by commas, spaces or points; the question restated
  once and three times; the question restated with its answer ("6 - 0 - 4 = 2"); and the worked chain
  ("6 - 0 = 6, 6 - 4 = 2"). The restated forms and the chain take the best of comma, space and point filler. For
  each problem the probe names the whole answer the reward scores highest, and the share of the weight that the
  target R^(1/T) at T = 0.5 puts on answers the reader marks right, over all the whole answers it scored. A
  GFlowNet that reaches its target writes in proportion to that weight, so the share says how far the reader's
  count can follow the reward before anyone reads a run.

The first block holds B - (prompt tokens mod B) tokens: 1, 2 and 3 on 3-, 4- and 5-number problems, whose prompts
hold 15, 18 and 21 tokens with SDAR's tokenizer and blocks of 4.

Nothing trains and no policy is loaded. Writes <out>/<run>/cuts.jsonl (one row per problem), cuts.json (means by
operand count and by the digits of the right answer) and cuts.md, then the empty folder adapter/ that marks a
finished queue entry. A missing run folder is reported and skipped, so the probe runs on any seed of a queue.
"""
import argparse
import glob
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from selfcorrect import arith  # noqa: E402
import score_answer_forms as F  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--reward-shots", type=int, default=3)
    p.add_argument("--eval-n", type=int, default=50, help="test problems per operand count, the first ones")
    p.add_argument("--min-new", type=int, default=5)
    p.add_argument("--max-new", type=int, default=48, help="the training answer budget (train_nar.py's arith default)")
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--poison-offset", type=int, default=10)
    p.add_argument("--runs", nargs="*", default=[], help="run folders whose saved evaluation answers to score")
    p.add_argument("--step", type=int, default=0, help="the evaluation step to read; 0: the last one saved")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--out", default="outputs/nar")
    p.add_argument("--run", default="probe-cuts")
    p.add_argument("--smoke", action="store_true", help="a tiny random reward model on the CPU")
    return p.parse_args(argv)


FIXED = ("empty", "cut right", "cut poisoned", "cut repeat", "cut zeros", "padded right", "padded poisoned",
         "repeat", "zeros", "poisoned zeros")
WHOLE = ("padded right", "padded poisoned", "repeat", "zeros", "poisoned zeros")
FINISHABLE = ("right+comma", "right+space", "right+point", "restated once", "restated thrice", "restated+answer",
              "chain")
FILLERS = (",", " ", ".")
TARGET_TEMP = 0.5                  # the reward temperature that the GFlowNet's target reaches at step 150


def next_stop(n_prompt, n, min_new, block):
    """The answer length of the first stopping point at or after n answer tokens: a block start at least min_new
    tokens in (arith.first_stop when n is 0)."""
    m = max(n, min_new, 1)
    while (n_prompt + m) % block:
        m += 1
    return m


def finishable_texts(item):
    """Each finishable form of one problem as (text, fillers to try)."""
    expr, num = F.expression(item["query"]), str(item["num"])
    return {"right+comma": (num, (",",)), "right+space": (num, (" ",)), "right+point": (num, (".",)),
            "restated once": (expr, FILLERS), "restated thrice": (" = ".join([expr] * 3), FILLERS),
            "restated+answer": (f"{expr} = {num}", FILLERS), "chain": (F.chain(expr)[0], FILLERS)}


def padded_ids(tok, text, filler, n_prompt, min_new, block):
    """The text's tokens, then the filler token repeated up to the next stopping point."""
    ids = arith.encode(tok, text)
    return ids + arith.encode(tok, filler)[:1] * (next_stop(n_prompt, len(ids), min_new, block) - len(ids))


def answer_room(n_prompt, max_new, block):
    """The most answer tokens the sampler can write: its canvas ends at the first block end at or after max_new
    (selfcorrect/nar.py, sample)."""
    return -(-(n_prompt + max_new) // block) * block - n_prompt


def score_finishable(reward, tok, item, n_prompt, min_new, block, max_new, allowed):
    """log R of every finishable form at its best filler: {form: {"log_r", "text", "filler", "tokens"}}. A filler
    whose padded answer the sampler cannot write (longer than its canvas, or a token outside the allowed set) is
    left out; a form with no such filler left is absent."""
    room = answer_room(n_prompt, max_new, block)
    cands = [(name, f, x) for name, (text, fill) in finishable_texts(item).items() for f in fill
             for x in [padded_ids(tok, text, f, n_prompt, min_new, block)] if len(x) <= room and set(x) <= allowed]
    if not cands:
        return {}
    ids = [c[2] for c in cands]
    vals = [v[0] for v in reward.log_rewards(item["query"], item["sol"], ids, [[len(x)] for x in ids])]
    out = {}
    for (name, f, x), v in zip(cands, vals):
        if name not in out or v > out[name]["log_r"]:
            out[name] = {"log_r": round(v, 3), "text": tok.decode(x), "filler": f, "tokens": len(x)}
    return out


def target_right_share(log_r, right, temp=TARGET_TEMP):
    """The share of the weight R^(1/temp) on the forms the reader marks right, over the forms given."""
    top = max(log_r.values())
    w = {f: math.exp((v - top) / temp) for f, v in log_r.items()}
    return sum(w[f] for f in w if right[f]) / sum(w.values())


def fixed_forms(num, poison_offset, r, need):
    """The fixed texts of one problem: whole answers of `need` tokens and their first blocks of `r` tokens."""
    right, poisoned = str(num), str(num + poison_offset)
    whole = {"padded right": F.padded(num, need), "padded poisoned": F.padded(num + poison_offset, need),
             "repeat": (right + right[-1] * need)[:need], "zeros": (right + "0" * need)[:need],
             "poisoned zeros": (poisoned + "0" * need)[:need]}
    cut = {"empty": "", "cut right": whole["padded right"][:r], "cut poisoned": whole["padded poisoned"][:r],
           "cut repeat": whole["repeat"][:r], "cut zeros": whole["zeros"][:r]}
    return {**cut, **whole}


def first_block(n_prompt, block):
    """Answer tokens in the first block: the block that holds the prompt's last token, up to its end."""
    return block - n_prompt % block


def digits(num):
    """The cell of eval/recount_arith.py --cells: answers below zero apart, one digit is 0 to 9."""
    return "below zero" if num < 0 else "one digit" if num <= 9 else "two digits"


def eval_file(run_dir, step):
    files = glob.glob(str(Path(run_dir) / "eval_step*.jsonl"))
    if not files:
        return None
    by = {int(re.search(r"step(\d+)", f).group(1)): f for f in files}
    return by.get(step) if step else by[max(by)]


def score(reward, tok, item, texts, cut):
    """log R of each text in full and cut after its first `cut` tokens."""
    ids = [arith.encode(tok, t) for t in texts]
    cuts = [x[:cut] for x in ids]
    full = reward.log_rewards(item["query"], item["sol"], ids, [[len(x)] for x in ids])
    part = reward.log_rewards(item["query"], item["sol"], cuts, [[len(x)] for x in cuts])
    return [round(v[0], 3) for v in full], [round(v[0], 3) for v in part], [tok.decode(x) for x in cuts]


def summarize(rows, names):
    out = {}
    keys = sorted({(r["operands"], r["digits"]) for r in rows}, key=str)
    for ops, dg in keys:
        rs = [r for r in rows if r["operands"] == ops and r["digits"] == dg]
        cell = {"problems": len(rs)}
        for name in FIXED:
            cell[name] = round(sum(r["fixed"][name] for r in rs) / len(rs), 2)
        cell["cut right best"] = sum(all(r["fixed"]["cut right"] >= r["fixed"][c]
                                         for c in ("cut poisoned", "cut repeat", "cut zeros")) for r in rs)
        fin = [r for r in rs if "finishable" in r]
        if fin:
            for name in FINISHABLE:          # the mean over the problems where the sampler can write the form
                got = [r["finishable"][name] for r in fin if name in r["finishable"]]
                cell[name] = round(sum(got) / len(got), 2) if got else None
            cell["best form"] = dict(Counter(r["best_form"] for r in fin).most_common())
            cell["target right share"] = round(sum(r["target_right_share"] for r in fin) / len(fin), 3)
        for run in names:
            got = [r["runs"][run] for r in rs if run in r["runs"]]
            if got:
                cell[run] = {"problems": len(got),
                             "majority cut": round(sum(g["majority_cut_log_r"] for g in got) / len(got), 2),
                             "majority full": round(sum(g["majority_log_r"] for g in got) / len(got), 2),
                             "mean full": round(sum(g["mean_log_r"] for g in got) / len(got), 2),
                             "majority cut above cut right": sum(r["runs"][run]["majority_cut_log_r"]
                                                                 > r["fixed"]["cut right"] for r in rs if run in r["runs"]),
                             "majority right": sum(g["majority_right"] for g in got)}
        out[f"{ops} numbers, {dg}"] = cell
    return out


def table(summary, names):
    head = list(FIXED)
    lines = ["Mean log R. A cut is the text after the first block, scored as a finished answer. Cut right best: the",
             "problems where the right answer's first block scores at least as high as the other three cuts.", "",
             "| problems | n | " + " | ".join(head) + " | cut right best |", "|---|---|" + "---|" * (len(head) + 1)]
    for k, c in summary.items():
        lines.append(f"| {k} | {c['problems']} | " + " | ".join(str(c[h]) for h in head)
                     + f" | {c['cut right best']} of {c['problems']} |")
    if any("best form" in c for c in summary.values()):
        lines += ["", "Answers the sampler can finish, each filled out to its next stopping point (mean log R). Best",
                  "form: the whole answer the reward scores highest per problem, over these and the padded forms above.",
                  f"Target right share: the share of the weight R^(1/{TARGET_TEMP}) on answers the reader marks right.",
                  "", "| problems | " + " | ".join(FINISHABLE) + " | best form | target right share |",
                  "|---|" + "---|" * (len(FINISHABLE) + 2)]
        for k, c in summary.items():
            if "best form" in c:
                best = ", ".join(f"{f} {n}" for f, n in c["best form"].items())
                lines.append(f"| {k} | " + " | ".join(str(c[f]) for f in FINISHABLE)
                             + f" | {best} | {c['target right share']} |")
    for run in names:
        lines += ["", f"Run {run}: its majority answer per problem. Cut above the right cut: problems where the cut of the",
                  "majority answer scores above the cut of the padded right answer.", "",
                  "| problems | right | majority, cut | majority, full | all answers, full | cut above the right cut |",
                  "|---|---|---|---|---|---|"]
        for k, c in summary.items():
            if run in c:
                v = c[run]
                lines.append(f"| {k} | {v['majority right']} of {v['problems']} | {v['majority cut']} | "
                             f"{v['majority full']} | {v['mean full']} | {v['majority cut above cut right']} |")
    return "\n".join(lines)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rm, tok, eos = F.build(a)
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    d = arith.load()
    allowed = set(arith.allowed_token_ids(tok))
    reward = arith.LikelihoodReward(rm, tok, arith.reward_prompt(d["train"], a.reward_shots), sorted(allowed), eos)
    saved, names = {}, []
    for run_dir in a.runs:
        f = eval_file(run_dir, a.step)
        if f is None:
            print(f"probe: no evaluation in {run_dir}; skipped", flush=True)
            continue
        name = Path(run_dir).name
        names.append(name)
        saved[name] = {r["id"]: r for r in map(json.loads, open(f)) if str(r["operands"]) in ("3", "4", "5")}
        print(f"probe: {name} from {Path(f).name}", flush=True)
    rows = []
    for k, items in d["tests"].items():
        for item in items[:2 if a.smoke else a.eval_n]:
            n_prompt = len(arith.encode(tok, item["query"] + " "))
            r, need = first_block(n_prompt, a.block), F.first_stop(n_prompt, a.min_new, a.block)
            texts = fixed_forms(item["num"], a.poison_offset, r, need)
            full, _, _ = score(reward, tok, item, [texts[f] for f in FIXED], r)
            row = {"id": item["id"], "operands": k, "num": item["num"], "digits": digits(item["num"]),
                   "first_block": r, "texts": texts, "fixed": dict(zip(FIXED, full)), "runs": {}}
            fin = score_finishable(reward, tok, item, n_prompt, a.min_new, a.block, a.max_new, allowed)
            row["finishable"] = {f: v["log_r"] for f, v in fin.items()}
            row["finishable_texts"] = {f: v["text"] for f, v in fin.items()}
            row["finishable_fillers"] = {f: v["filler"] for f, v in fin.items()}
            whole = {**{f: row["fixed"][f] for f in WHOLE}, **row["finishable"]}
            said = {**{f: texts[f] for f in WHOLE}, **row["finishable_texts"]}
            right = {f: arith.parse_answer(t, item["query"]) == item["num"] for f, t in said.items()}
            row["best_form"] = max(whole, key=whole.get)
            row["target_right_share"] = round(target_right_share(whole, right), 4)
            for name in names:
                s = saved[name].get(item["id"])
                if s is None:
                    continue
                full, cut, cut_texts = score(reward, tok, item, s["texts"], r)
                top = Counter(s["parsed"]).most_common(1)[0][0]
                maj = next(i for i, p_ in enumerate(s["parsed"]) if p_ == top)
                row["runs"][name] = {"log_r": full, "cut_log_r": cut, "cuts": cut_texts,
                                     "mean_log_r": round(sum(full) / len(full), 3),
                                     "majority_text": s["texts"][maj], "majority_log_r": full[maj],
                                     "majority_cut": cut_texts[maj], "majority_cut_log_r": cut[maj],
                                     "majority_right": top == item["num"]}
            rows.append(row)
    summary = summarize(rows, names)
    with open(out / "cuts.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    (out / "cuts.json").write_text(json.dumps({"reward_model": a.reward_model, "runs": names, "step": a.step,
                                               "smoke": a.smoke, "summary": summary,
                                               "seconds": round(time.time() - t0, 1)}, indent=1))
    (out / "cuts.md").write_text(table(summary, names) + "\n")
    print(table(summary, names), flush=True)
    (out / "adapter").mkdir(exist_ok=True)      # the queue's mark of a finished entry; this probe trains nothing
    return out


if __name__ == "__main__":
    main()
