"""Repair test with a fully non-autoregressive policy: Dream-v0-Instruct-7B on the fix task (docs/fix-mdm.md).

Best of K under the fix task's likelihood reward. For each training start the policy writes K answers through
selfcorrect/mdm.py, K - n_nudge of its own and n_nudge after " Wait". The frozen Qwen3-1.7B scores each with
log p(Z | X) + log p(Y | X Z), and the answer with the highest score is the start's pick. The gate is the one of the
SDAR repair test (train/train_nar.py, repair_test): the picks repair at least max(6, 10%) of the wrong starts, and
more of them than a random pick would.

Two changes from the SDAR test of 1 Dec 2026:
- Every start is a distinct problem. That test drew its 60 wrong starts from about 37 problems, because its two-step
  settings made the pool of starts small and the draws wrapped around it.
- The reward reads each answer as text, encoded by the reward model's own tokenizer.

The queue passes the trainer's common flags; this script accepts them. Only --steps and --prompts matter here: as in
training, they size the pool of starts, whose first items do not depend on its size.
"""
import argparse
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from selfcorrect import arith, data, mdm, scoring  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_nar", ROOT / "train" / "train_nar.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
T = N.T
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default=mdm.DREAM_REPO)
    p.add_argument("--policy-tokenizer", default=None, help="default: the policy's own")
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--reward-shots", type=int, default=3)
    p.add_argument("--exclude-reward-demos", action="store_true")
    p.add_argument("--wrong-kind", choices=["random", "misread-first"], default="misread-first")
    p.add_argument("--order", choices=["confidence", "random"], default="confidence")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--tokens-per-step", type=int, default=2)
    p.add_argument("--canvas", type=int, default=256, help="tokens the policy fills after the start")
    p.add_argument("--repair-test", type=int, default=8, help="answers per start (K)")
    p.add_argument("--repair-test-n", type=int, default=60, help="distinct wrong starts, and as many clean ones")
    p.add_argument("--nudge", type=float, default=0.5, help="share of the K answers written after ' Wait'")
    p.add_argument("--reward-micro-batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--questions", "--prompts", dest="questions", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs")
    p.add_argument("--run", default="mdm-repair-test")
    p.add_argument("--smoke", action="store_true", help="a tiny random model on the CPU, two starts of each kind")
    for flag in ("--eval-every", "--eval-samples", "--micro-batch", "--location-n", "--k", "--eval-n"):
        p.add_argument(flag, default=None, help="accepted from the queue and unused")
    a = p.parse_args(argv)
    if a.smoke:
        a.repair_test_n, a.repair_test, a.canvas, a.tokens_per_step, a.steps = 2, 4, 16, 4, 2
    if not 0 <= a.nudge <= 1 or a.repair_test < 2 or a.tokens_per_step < 1 or a.canvas < 1:
        p.error("--nudge must lie in [0, 1], --repair-test must be at least 2, --tokens-per-step and --canvas at "
                "least 1")
    return a


def task_args(a, answer_template):
    """The fix task's settings for T.Starts and T.reward_prompt, with a pool large enough for the distinct starts."""
    steps = max(a.steps, math.ceil((2 * a.repair_test_n + 32) / a.questions))
    return SimpleNamespace(task="fix", steps=steps, prompts=a.questions, seed=a.seed, wrong_kind=a.wrong_kind,
                           exclude_reward_demos=a.exclude_reward_demos, reward_shots=a.reward_shots,
                           answer_template=answer_template, eval_n=60, smoke=a.smoke, eval_all_sc_n=0,
                           gen_batch=16, temperature=1.0)


def pick_starts(items, n):
    """The first n distinct problems of each kind, in training order."""
    want, seen, out = {"wrong": n, "clean": n}, set(), []
    for it in items:
        if not any(want.values()):
            break
        if want.get(it["kind"], 0) > 0 and it["id"] not in seen:
            seen.add(it["id"])
            want[it["kind"]] -= 1
            out.append(it)
    if any(want.values()):
        raise RuntimeError(f"the pool of starts is too small; still missing {want}")
    return out


def build(a):
    """The policy (mdm.MDM), the frozen reward model and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        tok = AutoTokenizer.from_pretrained(a.policy_tokenizer or a.policy, trust_remote_code=True)
        m = mdm.tiny(a.policy, tok)
        rtok = tok
        torch.manual_seed(1)
        rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=m.model.config.vocab_size, hidden_size=32, intermediate_size=64,
                                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                          head_dim=8, max_position_embeddings=8192)).eval()
    else:
        m = mdm.load(a.policy, a.policy_tokenizer)
        dev = next(m.model.parameters()).device
        rtok = AutoTokenizer.from_pretrained(a.reward_model)
        rm = AutoModelForCausalLM.from_pretrained(a.reward_model, torch_dtype=next(m.model.parameters()).dtype,
                                                  device_map={"": dev}).eval()
    if getattr(rtok, "pad_token_id", 0) is None:
        rtok.pad_token = rtok.eos_token
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    return m, rm, rtok


def run(a, m, rm, rtok, write):
    fix = N.parse_args(["--task", "fix"])
    ta = task_args(a, fix.answer_template)
    starts = pick_starts(T.Starts(ta).items, a.repair_test_n)
    reward = arith.LikelihoodReward(rm, rtok, "", None, N.eos_of(rtok), micro_batch=a.reward_micro_batch)
    K = a.repair_test
    n_nudge = round(K * a.nudge)
    nudged = [False] * (K - n_nudge) + [True] * n_nudge
    rows = []
    for j, item in enumerate(starts):
        ts = time.time()
        text = T.prompt_text(m.tok, item["question"], item["start"])
        base = T.encode(m.tok, text)
        forced = None
        if n_nudge:
            ids = T.encode(m.tok, text + data.NUDGE)
            if ids[:len(base)] != base:
                raise ValueError("the nudge changes the tokens before it")
            f = {off: t for off, t in enumerate(ids[len(base):])}
            forced = [None] * (K - n_nudge) + [f] * n_nudge
        d = mdm.sample(m, base, K, a.canvas, temperature=a.temperature, tokens_per_step=a.tokens_per_step,
                       order=a.order, top_p=a.top_p, forced=forced)
        ans = [mdm.answer(m, d.canvas[i]) for i in range(K)]
        texts = [m.tok.decode(ids, skip_special_tokens=True) for ids, _ in ans]
        rbase = T.reward_prompt(rtok, ta, item)
        y = T.encode(rtok, ta.answer_template.format(T.fmt_number(item["gold"])))
        z = [T.encode(rtok, t) for t in texts]
        log_r = [v[0] for v in reward.log_rewards_ids(rbase, y, z, [[len(x)] for x in z])]
        rows.append({"id": item["id"], "kind": item["kind"], "gold": item["gold"], "nudged": nudged,
                     "right": [bool(scoring.reward(t, item["gold"])) for t in texts],
                     "doubt": [bool(scoring.opens_with_doubt(t)) for t in texts],
                     "log_r": [round(float(x), 3) for x in log_r], "pick": max(range(K), key=log_r.__getitem__),
                     "tokens": [len(ids) for ids, _ in ans], "reward_tokens": [len(x) for x in z],
                     "ended": [bool(e) for _, e in ans], "texts": texts, "calls": d.calls,
                     "t": round(time.time() - ts, 1)})
        if (j + 1) % 10 == 0 or j + 1 == len(starts):
            write({"progress": j + 1, "of": len(starts), "seconds_last_start": rows[-1]["t"]})
    return rows


def checks(rows):
    """Text-quality counts to set beside the gate: the SDAR test's samples ran to the length limit, mixed in Chinese
    characters and scored about -5.4 per token under the reward model."""
    out = {}
    for kind in ("wrong", "clean"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        rec = {"distinct_problems": len({r["id"] for r in rs}),
               "starts_with_a_right_answer": sum(any(r["right"]) for r in rs)}
        for name, nd in (("own", False), ("nudged", True)):
            sel = [(r, i) for r in rs for i, x in enumerate(r["nudged"]) if x == nd]
            if not sel:
                continue
            tokens = sum(r["reward_tokens"][i] for r, i in sel)
            rec[name] = {"answers": len(sel), "right": sum(r["right"][i] for r, i in sel),
                         "no_end_token": sum(not r["ended"][i] for r, i in sel),
                         "with_chinese_characters": sum(bool(CJK.search(r["texts"][i])) for r, i in sel),
                         "mean_tokens": round(sum(r["tokens"][i] for r, i in sel) / len(sel), 1),
                         "log_r_per_token": round(sum(r["log_r"][i] for r, i in sel) / max(1, tokens), 2)}
        out[kind] = rec
    out["mean_seconds_per_start"] = round(sum(r["t"] for r in rows) / max(1, len(rows)), 1)
    return out


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, rm, rtok = build(a)
    cfg = {**vars(a), "git_commit": N.git_commit(), "device": str(next(m.model.parameters()).device),
           "mask_id": m.mask_id, "end_ids": list(m.end_ids), "n_allowed_ids": int(m.allowed.sum())}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log = open(out / "log.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    rows = run(a, m, rm, rtok, write)
    T.write_rows(str(out / "repair_test.jsonl"), rows)
    summary = N.summarize_repair_test(rows)
    summary["checks"] = checks(rows)
    write({"repair_test": summary, "t": round(time.time() - t0, 1)})
    log.close()
    return out


if __name__ == "__main__":
    main()
