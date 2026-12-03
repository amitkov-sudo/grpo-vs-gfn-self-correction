"""Rescore a repair test's saved answers under variants of the likelihood reward (docs/fix-nar.md).

The repair test keeps the text of every answer. This script scores the same texts again under the frozen reward model
and applies the same gate to each variant of log R = log p(Z | X) + log p(Y | X, Z), with nothing sampled anew:

- v0: the test's own reward. Z is the answer as written, and the reward prompt holds three worked examples.
- cut: Z ends where the answer's own first answer statement begins ("The answer is", "\\boxed{", "####" or
  "Answer:"), so text the policy writes after its answer is not charged. Y is appended as before, so the reward keeps
  its form: Z is the working, Y the answer sentence, as in Hu et al.
- demo: v0 with a fourth worked example in the reward prompt. It writes a wrong second step, then " Wait, that step
  is wrong." and the repair. This is the open question on the deck: may the reward prompt show a repair?
- cut+demo: both.
- answer: log p(Y | X, Z) alone, the v0 reward without its p(Z | X) term. Not the PI's reward: a reference for how
  much of the gap between repairs and errors the p(Z | X) term makes.

The texts were decoded from the policy's tokens and are encoded again with the reward model's tokenizer, so v0 can
differ slightly from the test's own log R; the script reports the largest difference.
"""
import argparse
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from selfcorrect import arith, data  # noqa: E402

_spec = importlib.util.spec_from_file_location("train_nar", ROOT / "train" / "train_nar.py")
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)
T = N.T
VARIANTS = ("v0", "cut", "demo", "cut+demo", "answer")
ANSWER_START = re.compile(r"(?i)(?:so,?\s+|therefore,?\s+|thus,?\s+)?the (?:final )?answer is|\\boxed\{|####|\banswer:")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows", nargs="+", default=[], help="repair_test.jsonl files of the same settings")
    p.add_argument("--config", default=None, help="the test's config.json (default: beside the first rows file)")
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--micro-batch-reward", type=int, default=8)
    p.add_argument("--out", default="outputs")
    p.add_argument("--run", default="rescore-repair")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true", help="a tiny random reward model on the CPU and made-up rows")
    for flag in ("--steps", "--eval-every", "--eval-samples", "--micro-batch", "--location-n", "--k", "--prompts"):
        p.add_argument(flag, default=None, help="accepted from the queue and unused")
    return p.parse_args(argv)


def cut(text):
    """The working before the answer's first answer statement (all of it when there is none)."""
    m = ANSWER_START.search(text)
    return text[:m.start()].rstrip() if m else text


def task_args(cfg):
    return SimpleNamespace(task="fix", steps=int(cfg["steps"]), prompts=int(cfg["questions"]), seed=int(cfg["seed"]),
                           wrong_kind=cfg["wrong_kind"], exclude_reward_demos=bool(cfg["exclude_reward_demos"]),
                           reward_shots=int(cfg["reward_shots"]), answer_template=cfg["answer_template"], eval_n=60,
                           smoke=bool(cfg.get("smoke")), eval_all_sc_n=0, gen_batch=16, temperature=1.0)


def item_map(ta, n_needed):
    """id -> start item, from the pool the repair test drew from (sized as train_nar.repair_test sizes it)."""
    steps = max(ta.steps, -(-(2 * n_needed + 32) // ta.prompts))
    return {it["id"]: it for it in T.Starts(SimpleNamespace(**{**vars(ta), "steps": steps})).items}


def repair_demo(ta, avoid_questions):
    """A worked training problem that writes a wrong second step, notices it after " Wait" and repairs it."""
    df = data.load_gsm8k("train")
    demo_qs = {q for q, _, _ in T.reward_demos(max(3, ta.reward_shots))}
    for it in data.edited_items(df, n=400, seed=12345):
        if it["question"] in avoid_questions or it["question"] in demo_qs or "misread" not in it["starts"]:
            continue
        lines = [data.visible(l) for l in data.raw_lines(df[df.question == it["question"]].answer.iloc[0])]
        if not 3 <= len(lines) <= 5:
            continue
        rest = ". ".join(lines[1:])
        text = (it["starts"]["misread"] + " Wait, that step is wrong. " + rest + "."
                + ta.answer_template.format(T.fmt_number(it["gold"])))
        return it["question"], text
    raise RuntimeError("no problem for the repair demo")


def reward_prompt(tok, ta, item, extra=None):
    """T.reward_prompt, with an optional extra worked example (question, assistant text) after the usual ones."""
    msgs = []
    for question, lines, gold in T.reward_demos(ta.reward_shots):
        msgs += [{"role": "user", "content": question},
                 {"role": "assistant", "content": ". ".join(lines) + "." + ta.answer_template.format(T.fmt_number(gold))}]
    if extra:
        msgs += [{"role": "user", "content": extra[0]}, {"role": "assistant", "content": extra[1]}]
    msgs.append({"role": "user", "content": item["question"]})
    head = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return T.encode(tok, head + item["start"])


def score_row(reward, rtok, ta, item, texts, demo):
    y = T.encode(rtok, ta.answer_template.format(T.fmt_number(item["gold"])))
    base, base_demo = reward_prompt(rtok, ta, item), reward_prompt(rtok, ta, item, demo)
    full = [T.encode(rtok, t) for t in texts]
    short = [T.encode(rtok, cut(t)) for t in texts]

    def total(b, zs):
        return [float(v[0]) for v in reward.log_rewards_ids(b, y, zs, [[len(z)] for z in zs])]

    out = {"v0": total(base, full), "cut": total(base, short), "demo": total(base_demo, full),
           "cut+demo": total(base_demo, short)}
    z_terms = reward._score(base, full, [len(z) for z in full])
    out["answer"] = [v - float(zt.sum()) for v, zt in zip(out["v0"], z_terms)]
    return out


def build(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        rtok = AutoTokenizer.from_pretrained(N.sdar.SDAR_REPO, revision=N.sdar.SDAR_REVISION, trust_remote_code=True)
        torch.manual_seed(1)
        rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(rtok), hidden_size=32, intermediate_size=64,
                                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                          max_position_embeddings=8192)).eval()
    else:
        rtok = AutoTokenizer.from_pretrained(a.reward_model)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        rm = AutoModelForCausalLM.from_pretrained(a.reward_model, torch_dtype=dtype,
                                                  device_map={"": "cuda:0" if torch.cuda.is_available() else "cpu"}).eval()
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    return rm, rtok


def smoke_rows(ta):
    items = list(item_map(ta, 2).values())
    rows = []
    for kind in ("wrong", "clean"):
        for it in [x for x in items if x["kind"] == kind][:2]:
            gold = T.fmt_number(it["gold"])
            texts = [f" The next step gives {gold}. The answer is {gold}. More text.", " Some steps. The answer is 0.",
                     f" Wait, that step is wrong. So the answer is {gold}.", " Wait, more."]
            rows.append({"id": it["id"], "kind": kind, "gold": it["gold"], "nudged": [False, False, True, True],
                         "right": [True, False, True, False], "doubt": [False, False, True, True],
                         "log_r": [0.0] * 4, "pick": 0, "texts": texts})
    return rows


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.smoke:
        cfg = {"steps": 2, "questions": 8, "seed": 0, "wrong_kind": "misread-first", "exclude_reward_demos": True,
               "reward_shots": 3, "answer_template": " The answer is {}.", "smoke": True}
    else:
        cfg = json.load(open(a.config or Path(a.rows[0]).parent / "config.json"))
    ta = task_args(cfg)
    rm, rtok = build(a)
    reward = arith.LikelihoodReward(rm, rtok, "", None, N.eos_of(rtok), micro_batch=a.micro_batch_reward)
    files = {"smoke": smoke_rows(ta)} if a.smoke else {f: [json.loads(l) for l in open(f)] for f in a.rows}
    n_needed = max(sum(r["kind"] == "wrong" for r in rows) for rows in files.values())
    items = item_map(ta, n_needed)
    used = {items[r["id"]]["question"] for rows in files.values() for r in rows}
    demo = repair_demo(ta, used)
    log = open(out / "log.jsonl", "a")
    report = {"demo": {"question": demo[0], "answer": demo[1]}, "files": {}}
    for f, rows in files.items():
        new = {v: [] for v in VARIANTS}
        worst = 0.0
        for r in rows:
            sc = score_row(reward, rtok, ta, items[r["id"]], r["texts"], demo)
            if not a.smoke:
                worst = max(worst, max(abs(x - y) for x, y in zip(sc["v0"], r["log_r"])))
            for v in VARIANTS:
                new[v].append({**r, "log_r": [round(x, 3) for x in sc[v]],
                               "pick": max(range(len(sc[v])), key=sc[v].__getitem__)})
        summ = {v: N.summarize_repair_test(new[v]) for v in VARIANTS}
        report["files"][f] = {"v0_vs_saved_max_abs_diff": round(worst, 2), "variants": summ}
        T.write_rows(str(out / f"rescored-{Path(f).parent.name or 'smoke'}.jsonl"),
                     [{"variant": v, **row} for v in VARIANTS for row in new[v]])
        line = {"rescore": {"file": f, **{v: {"passes": s["passes"], "pick_right": s["wrong"]["pick_right"],
                                              "random": s["wrong"]["random_pick_right"],
                                              "clean_pick_right": s["clean"]["pick_right"],
                                              "clean_pick_doubt": s["clean"]["pick_opens_with_doubt"],
                                              "ranks": s["log_r_ranks_right_over_wrong"]}
                                          for v, s in summ.items()}}, "t": round(time.time() - t0, 1)}
        log.write(json.dumps(line) + "\n")
        log.flush()
        print(json.dumps(line), flush=True)
    (out / "rescore.json").write_text(json.dumps(report, indent=1))
    log.close()
    return out


if __name__ == "__main__":
    main()
