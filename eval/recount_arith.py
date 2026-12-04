"""Recount saved arithmetic evaluations with the current answer reader (docs/arith-nar.md, difference 8).

Every eval_step*.jsonl of an arithmetic run keeps the text of each sampled answer. This script reads those texts
again with arith.parse_answer and each problem's question, and prints the majority vote and the mean single-sample
accuracy per operand count. Use it after a change to the reader, on runs made before the change.

    python eval/recount_arith.py outputs/kaggle-arith-control/outputs/nar/control-noseed [more run folders]
"""
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfcorrect import arith  # noqa: E402


def recount(run_dir, queries):
    """{step: {operands: (votes right, problems, mean single-sample accuracy)}, plus "readable": share}."""
    out = {}
    files = glob.glob(str(Path(run_dir) / "eval_step*.jsonl"))
    for f in sorted(files, key=lambda f: int(re.search(r"step(\d+)", f).group(1))):
        rows = [json.loads(line) for line in open(f)]
        cells, read, total = {}, 0, 0
        for ops in sorted({r["operands"] for r in rows}):
            rs = [r for r in rows if r["operands"] == ops]
            vals = [[arith.parse_answer(t, queries[r["id"]]) for t in r["texts"]] for r in rs]
            votes = sum(Counter(v).most_common(1)[0][0] == r["num"] for v, r in zip(vals, rs))
            n = sum(len(v) for v in vals)
            cells[ops] = (votes, len(rs), sum(p == r["num"] for v, r in zip(vals, rs) for p in v) / n)
            read, total = read + sum(p is not None for v in vals for p in v), total + n
        out[int(re.search(r"step(\d+)", f).group(1))] = {**cells, "readable": read / total}
    return out


def main(argv=None):
    dirs = (argv if argv is not None else sys.argv[1:])
    if not dirs:
        print(__doc__)
        return 1
    tests = arith.load()["tests"]
    queries = {x["id"]: x["query"] for k in tests for x in tests[k]}
    print("| run | step | 3 numbers | 4 numbers | 5 numbers | readable |\n|---|---|---|---|---|---|")
    for d in dirs:
        for step, cells in recount(d, queries).items():
            acc = " | ".join(f"{cells[k][0]}/{cells[k][1]} ({cells[k][2]:.3f})" for k in (3, 4, 5) if k in cells)
            print(f"| {Path(d).name} | {step} | {acc} | {cells['readable']:.0%} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
