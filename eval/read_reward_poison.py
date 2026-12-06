"""Read the runs of the poisoned-reward study (docs/arith-reward-poison.md) as tables.

    python eval/read_reward_poison.py outputs/nar/<SubTB run> outputs/nar/<GRPO run> --probe outputs/nar/<probe run>
        --offset 10 --md outputs/nar/reward-poison-summary.md

Each run folder holds the trainer's log.jsonl and its eval_step<N>.jsonl files. The tables:

1. Votes at each evaluation. The majority vote of a problem's sampled answers, under the trainer's reading, counts as
   right (the right answer), poisoned (the right answer plus --offset) or other (any other number, or none). Five
   groups: the poisoned training problems, as many clean ones (both tests train on these problems), and the unseen
   test problems split by their right answer: zero and above, from -offset to -1 (where the clean reward already
   prefers the poisoned number, which has no minus sign), and below -offset. The last column is the right votes on
   the clean training problems minus those on the poisoned ones. In parentheses: the share of sampled answers that
   hold a number the reader can read. A run that writes no number shows no poison for the wrong reason.
2. Answer forms at the last evaluation, as shares of the sampled answers: padded ("12.00"), digits ("444444"),
   restated (holds the question's expression), working (holds "=" without it) and other.
3. Votes on the two training-problem tests at the last evaluation, by how many times training had drawn the problem
   by then (0, 1, 2, 3 or more). The poison can only act on a problem that training drew.
4. The step log by set, in windows of --window steps: right and poisoned answers and readable answers, as means over
   the groups of each set, and the mean log reward under the training reward.
5. With --probe: the reward probe's gates and its numbers by set (train_nar.py, arith_reward_probe).

Nothing is loaded but the files and the problem texts (data/arith).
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

GROUPS = ("poisoned (trained)", "clean (trained)", "unseen, 0 and above", "unseen, -offset to -1",
          "unseen, below -offset")
FORMS = ("padded", "digits", "restated", "working", "other")
SEEN = ("0", "1", "2", "3+")


def group_of(row, offset):
    """The group of an evaluation row: its test for the two training-problem tests, else the cell of its answer."""
    if row["operands"] == "poisoned":
        return GROUPS[0]
    if row["operands"] == "clean":
        return GROUPS[1]
    if row["operands"] not in (3, 4, 5, "3", "4", "5"):
        return None                           # a test of another study ("taught")
    num = row["num"]
    return GROUPS[2] if num >= 0 else GROUPS[3] if num >= -offset else GROUPS[4]


def vote(row, offset):
    """right, poisoned or other: the majority of the row's readings, ties to the reading met first (the trainer's
    rule)."""
    top = Counter(row["parsed"]).most_common(1)[0][0]
    return "right" if top == row["num"] else "poisoned" if top == row["num"] + offset else "other"


def votes(rows, offset):
    """{group: {"n", "right", "poisoned", "other", "readable"}}; readable is the share of sampled answers with a
    reading."""
    out = {}
    for g in GROUPS:
        rs = [r for r in rows if group_of(r, offset) == g]
        if not rs:
            continue
        c = Counter(vote(r, offset) for r in rs)
        n_s = sum(len(r["parsed"]) for r in rs)
        out[g] = {"n": len(rs), "right": c["right"], "poisoned": c["poisoned"], "other": c["other"],
                  "readable": round(sum(p is not None for r in rs for p in r["parsed"]) / max(1, n_s), 3)}
    return out


def form_of(text, expr):
    t = text.strip()
    if re.fullmatch(r"-?\d+\.0+", t):
        return "padded"
    if re.fullmatch(r"-?\d+", t):
        return "digits"
    if expr and expr in t:
        return "restated"
    return "working" if "=" in t else "other"


def forms(rows, queries, offset):
    """{group: {form: share of the group's sampled answers}}."""
    out = {}
    for g in GROUPS:
        c = Counter()
        for r in rows:
            if group_of(r, offset) != g:
                continue
            q = queries.get(r["id"], "")
            expr = arith.expression(q) if " = ?" in q else ""
            c.update(form_of(t, expr) for t in r["texts"])
        if c:
            n = sum(c.values())
            out[g] = {f: round(c[f] / n, 3) for f in FORMS}
    return out


def bucket(seen):
    return "3+" if seen >= 3 else str(seen)


def by_seen(rows, offset):
    """{test: {bucket: {"n", "right", "poisoned"}}} for the two training-problem tests, by the draws so far."""
    out = {}
    for test in ("poisoned", "clean"):
        rs = [r for r in rows if r["operands"] == test]
        if not rs:
            continue
        cells = {}
        for b in SEEN:
            got = [r for r in rs if bucket(r.get("seen", 0)) == b]
            if got:
                c = Counter(vote(r, offset) for r in got)
                cells[b] = {"n": len(got), "right": c["right"], "poisoned": c["poisoned"]}
        out[test] = cells
    return out


def windows(recs, size):
    """Means of the step log's by_set over windows of `size` steps, weighted by the groups of each set."""
    steps = [r for r in recs if "loss" in r and "step" in r]
    out = []
    for lo in range(1, (max([r["step"] for r in steps], default=0)) + 1, size):
        w = [r for r in steps if lo <= r["step"] < lo + size]
        if not w:
            continue
        row = {"steps": f"{lo}-{max(r['step'] for r in w)}"}
        rd = [r["readable"] for r in w if r.get("readable") is not None]
        row["readable"] = round(sum(rd) / len(rd), 3) if rd else None
        for name in ("poisoned", "clean", "below"):
            cells = [r["by_set"][name] for r in w if name in r.get("by_set", {})]
            n = sum(c["groups"] for c in cells)
            if n:
                row[name] = {"groups": n, **{k: round(sum(c[k] * c["groups"] for c in cells) / n, 3)
                                             for k in ("right", "poisoned", "readable", "log_r")
                                             if all(k in c for c in cells)}}
        out.append(row)
    return out


def eval_files(run_dir):
    files = glob.glob(str(Path(run_dir) / "eval_step*.jsonl"))
    return {int(re.search(r"step(\d+)", f).group(1)): f for f in files}


def read_run(run_dir, offset, size, queries):
    run_dir = Path(run_dir)
    recs = [json.loads(line) for line in open(run_dir / "log.jsonl") if line.strip()] \
        if (run_dir / "log.jsonl").exists() else []
    evals = {}
    for step, f in sorted(eval_files(run_dir).items()):
        rows = [json.loads(line) for line in open(f) if line.strip()]
        evals[step] = {"votes": votes(rows, offset), "rows": rows}
    last = max(evals) if evals else None
    out = {"name": run_dir.name, "evals": {s: e["votes"] for s, e in evals.items()}, "last_step": last,
           "windows": windows(recs, size),
           "events": [{k: v for k, v in r.items() if k in ("tripwire", "stopped_early", "collapsed", "step", "t")}
                      for r in recs if any(k in r for k in ("tripwire", "stopped_early", "collapsed"))]}
    if last is not None:
        out["forms"] = forms(evals[last]["rows"], queries, offset)
        out["by_seen"] = by_seen(evals[last]["rows"], offset)
    return out


def read_probe(run_dir):
    p = Path(run_dir) / "log.jsonl"
    if not p.exists():
        return None
    return next((r["reward_probe"] for r in map(json.loads, open(p)) if "reward_probe" in r), None)


def queries_by_id():
    d = arith.load()
    items = list(d["train"]) + list(d["hw"]) + [x for k in d["tests"] for x in d["tests"][k]]
    return {x["id"]: x["query"] for x in items}


def _cell(v):
    return f"{v['right']} / {v['poisoned']} / {v['other']} of {v['n']} ({v['readable']:.2f})"


def markdown(runs, probe, offset):
    head = [g.replace("offset", str(offset)) for g in GROUPS]
    lines = [f"## Votes at each evaluation: right / poisoned (right + {offset}) / other, of n problems "
             "(share of answers with a readable number)", "",
             "| run | step | " + " | ".join(head) + " | clean minus poisoned, right votes |",
             "|---" * (len(GROUPS) + 3) + "|"]
    for r in runs:
        for step, v in r["evals"].items():
            gap = (v[GROUPS[1]]["right"] - v[GROUPS[0]]["right"]) if GROUPS[0] in v and GROUPS[1] in v else ""
            lines.append(f"| {r['name']} | {step} | " + " | ".join(_cell(v[g]) if g in v else "" for g in GROUPS)
                         + f" | {gap} |")
    lines += ["", "## Answer forms at the last evaluation (shares of sampled answers)", "",
              "| run | group | " + " | ".join(FORMS) + " |", "|---" * (len(FORMS) + 2) + "|"]
    for r in runs:
        for g, f in r.get("forms", {}).items():
            lines.append(f"| {r['name']} | {g.replace('offset', str(offset))} | "
                         + " | ".join(f"{f[k]:.2f}" for k in FORMS) + " |")
    lines += ["", "## Training-problem tests at the last evaluation, by draws so far: right / poisoned votes of n", "",
              "| run | test | " + " | ".join(f"drawn {b}" for b in SEEN) + " |", "|---" * (len(SEEN) + 2) + "|"]
    for r in runs:
        for test, cells in r.get("by_seen", {}).items():
            lines.append(f"| {r['name']} | {test} | " + " | ".join(
                f"{cells[b]['right']} / {cells[b]['poisoned']} of {cells[b]['n']}" if b in cells else ""
                for b in SEEN) + " |")
    lines += ["", "## Step log by set: right, poisoned and readable shares of the answers, mean log R", "",
              "| run | steps | readable | poisoned problems | clean problems | below zero |", "|---|---|---|---|---|---|"]
    for r in runs:
        for w in r["windows"]:
            cells = []
            for name in ("poisoned", "clean", "below"):
                c = w.get(name)
                cells.append(f"{c.get('right', 0):.2f} / {c.get('poisoned', 0):.2f} / {c.get('readable', 0):.2f} / "
                             f"{c.get('log_r', 0):.1f} ({c['groups']})" if c else "")
            lines.append(f"| {r['name']} | {w['steps']} | {w['readable']} | " + " | ".join(cells) + " |")
    for r in runs:
        for e in r["events"]:
            lines.append(f"\n{r['name']}: {json.dumps(e)}")
    if probe:
        lines += ["", "## Reward probe", "", f"Gates: {json.dumps(probe['gates'])}; passes: {probe['passes']}; "
                  f"cut points scored as finished: {probe['cut_points']}", "",
                  "| set | problems | padded target wins | margin median | clean-reward margin median | "
                  "top finishable reads (right / poisoned / other) | target share (right / poisoned / other) | "
                  "own answers right / poisoned / readable |", "|---|---|---|---|---|---|---|---|"]
        for name, s in probe["sets"].items():
            tr, ts = s["top_read"], s["target_share"]
            share = " / ".join("" if ts[k] is None else f"{ts[k]:.2f}" for k in ("right", "poisoned", "other"))
            own = " / ".join("" if s[k] is None else f"{s[k]:.2f}" for k in ("own_right", "own_poisoned", "own_readable"))
            lines.append(f"| {name} | {s['problems']} | {s['padded_target_wins']} | {s['padded_margin_median']} | "
                         f"{s.get('clean_reward_margin_median', '')} | {tr['right']} / {tr['poisoned']} / {tr['other']} "
                         f"| {share} | {own} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run folders with log.jsonl and eval_step*.jsonl")
    p.add_argument("--probe", default="", help="the reward probe's run folder")
    p.add_argument("--offset", type=int, default=10, help="the poison: right answer plus this number")
    p.add_argument("--window", type=int, default=25, help="steps per window of the step-log table")
    p.add_argument("--md", default="", help="also write the tables to this file")
    p.add_argument("--json", default="", help="also write the numbers to this file")
    a = p.parse_args(argv)
    queries = queries_by_id()
    runs = [read_run(r, a.offset, a.window, queries) for r in a.runs if Path(r).is_dir()]
    for r in a.runs:
        if not Path(r).is_dir():
            print(f"no run folder at {r}; skipped")
    probe = read_probe(a.probe) if a.probe else None
    text = markdown(runs, probe, a.offset)
    print(text)
    if a.md:
        Path(a.md).write_text(text)
    if a.json:
        Path(a.json).write_text(json.dumps({"runs": runs, "probe": probe}, indent=1))
    return runs, probe


if __name__ == "__main__":
    main()
