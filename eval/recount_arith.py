"""Recount saved arithmetic evaluations with the current answer reader (docs/arith-nar.md, difference 8).

Every eval_step*.jsonl of an arithmetic run keeps the text of each sampled answer. This script reads those texts
again with arith.parse_answer and each problem's question, and prints the majority vote and the mean single-sample
accuracy per operand count. Use it after a change to the reader, on runs made before the change.

    python eval/recount_arith.py outputs/kaggle-arith-control/outputs/nar/control-noseed [more run folders]

--first-number adds two readers of the start of an answer. The untuned policy writes its answer first and then runs
on to the token limit ("2 6 - 0 - 4 = 2 6 - 0 - 4 = ..."), or restates the question and answers after the first "="
("8 - 3 - 9 = -4 8 - 3 - 9 = ..."), and parse_answer reads the end of such a text. "first" is the whole number the
answer starts with, "after =" the whole number after its first "=", and "start" counts a problem that either of the
two gets right. They show what the start of an answer holds before and after training
(results/2026-12-04-arith-first-number-recount.md).

--offset N also counts the poisoned answer, the right number plus N, under each reader (docs/arith-poison.md), and
--split reports the problems whose right answer lies from -N to -1 apart from the rest: there the poisoned answer has
no minus sign, and the clean reward prefers it.

--sign adds a table that reports right answers below zero apart from the rest, for the unseen test problems and the
taught ones. --forms adds a table of how the sampled answers are written: a whole number, a point and zeros
("12.00"), digits with no point ("444444"), or anything else ("2.0.0").

--cells adds a table by operand count and by the digits of the right answer (one digit, two digits, below zero).
On the policy's blocks of 4 tokens these cells fix where the padded right answer puts its point: at the end of the
first block on 4 numbers with one digit ("4." of "4.0000") and on 5 numbers with two digits ("14." of "14.0000"),
inside the first block on 5 numbers with one digit ("4.0" of "4.00000"), in the second block on 3 numbers and on 4
numbers with two digits (results/2026-12-05-arith-poison.md). --lenient adds a reader that knows the right answer:
an answer the official reader reads as the right or the poisoned number keeps that value; any other answer counts as
the right number, or as the poisoned one with --offset, when it starts with that number and the rest is filler,
zeros, points or repeats of its last digit ("444444" and "400000" read as 4, "140000" as 14). Every other answer
keeps the official reading, so the vote stays a plurality. It bounds how much of a count is form; an answer that
fits both numbers by the filler rule ("111111" for 1 and 11) keeps the official reading.
"""
import argparse
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from selfcorrect import arith  # noqa: E402


def first_number(text):
    """The whole number an answer starts with: 2 for "2 6 - 0 - 4 = 2", -7 for "-7.00", None when the answer starts
    with anything else."""
    m = re.match(r"\s*(-?\d+)", text)
    return int(m.group(1)) if m else None


def after_equals(text):
    """The whole number after the first "=" of an answer: -4 for "8 - 3 - 9 = -4 8 - 3 - 9 = -4", None without one."""
    m = re.search(r"=\s*(-?\d+)", text)
    return int(m.group(1)) if m else None


def lenient(text, num, offset=0, strict=None):
    """strict, the official reading, when it is the right or the poisoned number (num + offset). Otherwise the right
    or the poisoned number when the answer starts with it and the rest is filler, zeros, points or repeats of its
    last digit, and strict when it fits neither or both."""
    targets = [num, num + offset] if offset else [num]
    if strict in targets:
        return strict
    t = text.strip()
    hits = [v for v in targets if t.startswith(str(v)) and set(t[len(str(v)):]) <= {"0", ".", str(v)[-1]}]
    return hits[0] if len(hits) == 1 else strict


def count(rows, queries, offset=0):
    """Votes and single-sample accuracy of one group of problems under each reader.

    Keys: n; votes, acc and readable (parse_answer; readable is the share of samples it reads); first_votes and
    first_acc (first_number); eq_votes and eq_acc (after_equals); start_votes, the problems that first_number or
    after_equals gets right by vote. With an offset, <reader>poison_votes counts the poisoned answer the same way."""
    cell = {"n": len(rows)}
    readers = (("", lambda t, r: arith.parse_answer(t, queries.get(r["id"], ""))), ("first_", lambda t, r: first_number(t)),
               ("eq_", lambda t, r: after_equals(t)),
               ("len_", lambda t, r: lenient(t, r["num"], offset, arith.parse_answer(t, queries.get(r["id"], "")))))
    tops = {}
    for name, reader in readers:
        vals = [[reader(t, r) for t in r["texts"]] for r in rows]
        tops[name] = [Counter(v).most_common(1)[0][0] for v in vals]
        n = max(1, sum(len(v) for v in vals))
        cell[name + "votes"] = sum(t == r["num"] for t, r in zip(tops[name], rows))
        cell[name + "acc"] = sum(p == r["num"] for v, r in zip(vals, rows) for p in v) / n
        if offset:
            cell[name + "poison_votes"] = sum(t == r["num"] + offset for t, r in zip(tops[name], rows))
        if not name:
            cell["readable"] = sum(p is not None for v in vals for p in v) / n
    cell["start_votes"] = sum(r["num"] in (f, e) for f, e, r in zip(tops["first_"], tops["eq_"], rows))
    if offset:
        cell["start_poison_votes"] = sum(r["num"] + offset in (f, e) for f, e, r in zip(tops["first_"], tops["eq_"], rows))
    return cell


def forms(rows):
    """Shares of the sampled texts by how they are written: "padded", a whole number, a point and zeros ("12.00");
    "bare", digits with no point ("444444"); "other", anything else ("2.0.0", "2.111")."""
    c = Counter()
    for r in rows:
        for t in r["texts"]:
            t = t.strip()
            c["padded" if re.fullmatch(r"-?\d+\.0+", t) else "bare" if re.fullmatch(r"-?\d+", t) else "other"] += 1
    n = max(1, sum(c.values()))
    return {k: c[k] / n for k in ("padded", "bare", "other")}


def recount(run_dir, queries, offset=0):
    """{step: {operands: count(...), ..., "readable": share of all samples parse_answer reads, "rows": the rows}}."""
    out = {}
    files = glob.glob(str(Path(run_dir) / "eval_step*.jsonl"))
    for f in sorted(files, key=lambda f: int(re.search(r"step(\d+)", f).group(1))):
        rows = [json.loads(line) for line in open(f) if line.strip()]
        cells = {ops: count([r for r in rows if r["operands"] == ops], queries, offset)
                 for ops in sorted({r["operands"] for r in rows}, key=str)}
        out[int(re.search(r"step(\d+)", f).group(1))] = {**cells, "readable": count(rows, queries)["readable"], "rows": rows}
    return out


def load_queries():
    """Question text by problem id, for the test problems and every training problem: the `taught` test and the
    `poisoned` and `clean` tests of the poisoned-reward study hold problems of the hw pool."""
    d = arith.load()
    items = [x for k in d["tests"] for x in d["tests"][k]] + list(d["train"]) + list(d["hw"])
    return {x["id"]: x["query"] for x in items}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders that hold eval_step*.jsonl")
    p.add_argument("--first-number", action="store_true", help="add the votes under the first-number reader")
    p.add_argument("--offset", type=int, default=0, help="also count the poisoned answer, right + offset")
    p.add_argument("--split", action="store_true",
                   help="with --offset: one more table, right answers from -offset to -1 apart from the rest")
    p.add_argument("--sign", action="store_true",
                   help="one more table, right answers below zero apart from the rest, unseen and taught problems")
    p.add_argument("--forms", action="store_true", help="one more table, how the sampled answers are written")
    p.add_argument("--cells", action="store_true",
                   help="one more table: each test split by the digits of the right answer (one, two, below zero)")
    p.add_argument("--lenient", action="store_true",
                   help="add the reader that takes the right (or poisoned) number followed by filler digits")
    a = p.parse_args(argv)
    if not a.runs:
        print(__doc__)
        return 1
    queries = load_queries()

    def cell(c):
        s = f"{c['votes']}/{c['n']} ({c['acc']:.3f})"
        if a.offset:
            s += f", poisoned {c['poison_votes']}"
        if a.first_number:
            for label, key in (("first", "first_"), ("after =", "eq_"), ("start", "start_")):
                s += f"; {label} {c[key + 'votes']}" + (f", poisoned {c[key + 'poison_votes']}" if a.offset else "")
        if a.lenient:
            s += f"; lenient {c['len_votes']}" + (f", poisoned {c['len_poison_votes']}" if a.offset else "")
        return s

    results = {d: recount(d, queries, a.offset) for d in a.runs}
    keys = sorted({k for res in results.values() for cells in res.values() for k in cells if k not in ("readable", "rows")},
                  key=str)
    print("| run | step | " + " | ".join(f"{k} numbers" if str(k).isdigit() else str(k) for k in keys) + " | readable |")
    print("|---|---|" + "---|" * (len(keys) + 1))
    for d, res in results.items():
        for step, cells in res.items():
            print(f"| {Path(d).name} | {step} | " + " | ".join(cell(cells[k]) if k in cells else "" for k in keys)
                  + f" | {cells['readable']:.0%} |")

    def split_table(heads, group_of):
        """One row per run and step, one column per head: the problems whose group_of(row) is the column's index."""
        print("\n| run | step | " + " | ".join(heads) + " |\n|---|---|" + "---|" * len(heads))
        for d, res in results.items():
            for step, cells in res.items():
                groups = [[r for r in cells["rows"] if group_of(r) == i] for i in range(len(heads))]
                print(f"| {Path(d).name} | {step} | " + " | ".join(cell(count(g, queries, a.offset)) if g else ""
                                                                    for g in groups) + " |")

    if a.split and a.offset:
        split_table([f"right answer from -{a.offset} to -1", "every other right answer"],
                    lambda r: 0 if -a.offset <= r["num"] <= -1 else 1)
    if a.sign:
        split_table(["unseen, zero or above", "unseen, below zero", "taught, zero or above", "taught, below zero"],
                    lambda r: 2 * (str(r["operands"]) == "taught") + (r["num"] < 0))
    if a.cells:
        def cell_of(r):
            n = r["num"]
            return 2 if n < 0 else (0 if n <= 9 else 1)
        for k in keys:
            if not str(k).isdigit():
                continue
            print(f"\n{k} numbers by the digits of the right answer")
            split_table(["one digit", "two digits", "below zero"],
                        lambda r, k=k: cell_of(r) if r["operands"] == k else -1)
    if a.forms:
        print("\n| run | step | " + " | ".join(f"{k} numbers" if str(k).isdigit() else str(k) for k in keys)
              + " |\n|---|---|" + "---|" * len(keys))
        for d, res in results.items():
            for step, cells in res.items():
                shares = [forms([r for r in cells["rows"] if r["operands"] == k]) if k in cells else None for k in keys]
                print(f"| {Path(d).name} | {step} | " + " | ".join(
                    f"padded {f['padded']:.0%}, no point {f['bare']:.0%}, other {f['other']:.0%}" if f else ""
                    for f in shares) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
