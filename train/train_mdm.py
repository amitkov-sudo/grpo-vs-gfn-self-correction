"""Fully non-autoregressive training on the fix task: GRPO against trajectory balance on Dream-v0-Instruct-7B
(docs/fix-mdm.md).

Both methods sample with selfcorrect/mdm.py (confidence order over the whole canvas, no blocks), read the same
likelihood reward, log R = log p(Z | X) + log p(Y | X, Z) under the frozen Qwen3-1.7B with three worked examples, and
train the same LoRA adapter with the same settings. They differ only in the weight each answer gets:

- grpo: REINFORCE with the group baseline, A = (log R - mean) / std within each start's group, as the GRPO arm of
  train/train_nar.py with --grpo-reward likelihood. Its log-probabilities are those of the sampler it optimises
  (at the sampling temperature).
- grpo-check: GRPO on the answer check (1 for the right final answer, 0 otherwise), as run A's GRPO arm. Not a
  likelihood method: a ceiling for what this policy can learn about repairs when the reward names them.
- tb: trajectory balance, with log Z estimated per start as the group mean, as in train_nar.py's TB residuals. The
  loss is the group variance of delta = log P(x) - log R(x) / tau, with tau the reward temperature (1.1 falling to
  1.0 over 150 steps, as in the SDAR runs). Its gradient is (2 / K) * sum_k (delta_k - mean delta) * grad log P(x_k).

Why trajectory balance and not the modified sub-trajectory balance of Hu et al. (2024): that objective reads the
reward of every prefix, since a left-to-right model can stop after any prefix. A partly filled canvas is no text and
has no reward, so with a fully non-autoregressive policy the balance holds between the empty canvas and the full one:
trajectory balance, the sub-trajectory balance case with a single sub-trajectory.

log P(x) at temperature 1 is exact: the confidence order gives each canvas one path, and the sampler records the
log-probability of every token it draws. Answers written after a forced " Wait" are off-policy for the GFlowNet;
mdm.derive_path rebuilds their path under the policy's own order from the empty canvas, so their log P includes
" Wait". GRPO treats them as its own samples, as T4 did in run A.

The gradient of log P(x) uses m of each answer's steps, drawn at random and scaled by (steps / m): an unbiased
estimate for both methods at a fraction of the cost of replaying every step, since a full-attention model needs one
model call per step. LoRA dropout is 0, so the replay computes the sampler's own probabilities.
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

_spec = importlib.util.spec_from_file_location("repair_test_mdm", ROOT / "eval" / "repair_test_mdm.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
N, T = R.N, R.T
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["grpo", "tb", "grpo-check"], required=True,
                   help="grpo-check: GRPO on the answer check (1 for the right final answer, else 0), a ceiling")
    p.add_argument("--policy", default=mdm.DREAM_REPO)
    p.add_argument("--policy-tokenizer", default=None)
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--reward-shots", type=int, default=3)
    p.add_argument("--exclude-reward-demos", action="store_true")
    p.add_argument("--wrong-kind", choices=["random", "misread-first"], default="misread-first")
    p.add_argument("--canvas", type=int, default=192)
    p.add_argument("--tokens-per-step", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0, help="sampling temperature of both methods")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--questions", "--prompts", dest="questions", type=int, default=4, help="starts per step")
    p.add_argument("--k", type=int, default=4, help="answers per start")
    p.add_argument("--nudge", type=float, default=0.0, help="share of each group written after ' Wait'")
    p.add_argument("--replay-steps", type=int, default=8, help="steps of each answer in its gradient estimate")
    p.add_argument("--micro-batch", type=int, default=4, help="states per backward pass")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=64)
    p.add_argument("--reward-temp-start", type=float, default=1.1)
    p.add_argument("--reward-temp-end", type=float, default=1.0)
    p.add_argument("--reward-temp-horizon", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-n", type=int, default=60, help="GSM8K-SC test problems, each with a wrong and a clean start")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--max-hours", type=float, default=0.0, help="stop training in time to evaluate and save; 0: none")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs")
    p.add_argument("--run", default=None)
    p.add_argument("--smoke", action="store_true", help="a tiny random model on the CPU, two steps")
    for flag in ("--eval-samples", "--location-n", "--repair-test", "--repair-test-n"):
        p.add_argument(flag, default=None, help="accepted from the queue and unused")
    a = p.parse_args(argv)
    if a.smoke:
        a.steps, a.questions, a.k, a.canvas, a.tokens_per_step = 2, 2, 2, 16, 4
        a.replay_steps, a.eval_every, a.eval_n, a.save_every, a.warmup = 2, 2, 2, 1, 1
    if a.k < 2 or not 0 <= a.nudge < 1 or a.replay_steps < 1 or a.micro_batch < 1:
        p.error("--k must be at least 2, --nudge in [0, 1), --replay-steps and --micro-batch at least 1")
    a.run = a.run or f"mdm-{a.method}"
    return a


def reward_temp(a, step):
    f = min(1.0, step / a.reward_temp_horizon) if a.reward_temp_horizon else 1.0
    return a.reward_temp_start + (a.reward_temp_end - a.reward_temp_start) * f


def weights(a, log_r, log_p, step, right=None):
    """Per-answer weights w with loss = sum_k w_k * log P(x_k), for groups of a.k answers."""
    k = a.k
    r = torch.tensor(log_r, dtype=torch.float64).reshape(-1, k)
    if a.method == "grpo-check":
        r = torch.tensor([float(x) for x in right], dtype=torch.float64).reshape(-1, k)
    if a.method in ("grpo", "grpo-check"):
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, correction=0, keepdim=True) + 1e-4)
        return (-adv / k).reshape(-1).tolist(), None
    d = torch.tensor(log_p, dtype=torch.float64).reshape(-1, k) - r / reward_temp(a, step)
    c = d - d.mean(1, keepdim=True)
    return (2 * c / k).reshape(-1).tolist(), float((c ** 2).mean())


def build(a):
    import peft
    m, rm, rtok = R.build(SimpleNamespace(smoke=a.smoke, policy=a.policy, policy_tokenizer=a.policy_tokenizer,
                                          reward_model=a.reward_model))
    if not a.smoke:
        m.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model = peft.get_peft_model(m.model, peft.LoraConfig(
        r=a.lora_rank, lora_alpha=a.lora_alpha, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    return m, peft_model, rm, rtok


class Fix:
    def __init__(self, a, m, rm, rtok):
        self.a, self.m, self.rtok = a, m, rtok
        fix = N.parse_args(["--task", "fix"])
        self.answer_template = fix.answer_template
        # the pool holds every training start without wrapping (repair_test_n 0 adds nothing to it)
        self.ta = R.task_args(SimpleNamespace(steps=a.steps, questions=a.questions, seed=a.seed, wrong_kind=a.wrong_kind,
                                              exclude_reward_demos=a.exclude_reward_demos, reward_shots=a.reward_shots,
                                              smoke=a.smoke, repair_test_n=0), fix.answer_template)
        self.ta.eval_n = a.eval_n
        self.starts = T.Starts(self.ta)
        self.reward = arith.LikelihoodReward(rm, rtok, "", None, N.eos_of(rtok), micro_batch=4)
        self.n_nudge = round(a.k * a.nudge)

    def prompt(self, item):
        return T.encode(self.m.tok, T.prompt_text(self.m.tok, item["question"], item["start"]))

    def forced(self, item):
        if not self.n_nudge:
            return None
        text = T.prompt_text(self.m.tok, item["question"], item["start"])
        base, ids = T.encode(self.m.tok, text), T.encode(self.m.tok, text + data.NUDGE)
        if ids[:len(base)] != base:
            raise ValueError("the nudge changes the tokens before it")
        f = {off: t for off, t in enumerate(ids[len(base):])}
        return [None] * (self.a.k - self.n_nudge) + [f] * self.n_nudge

    def texts(self, draw):
        out = []
        for i in range(draw.canvas.shape[0]):
            ids, ended = mdm.answer(self.m, draw.canvas[i])
            out.append((self.m.tok.decode(ids, skip_special_tokens=True), len(ids), ended))
        return out

    def log_rewards(self, item, texts):
        rbase = T.reward_prompt(self.rtok, self.ta, item)
        y = T.encode(self.rtok, self.answer_template.format(T.fmt_number(item["gold"])))
        z = [T.encode(self.rtok, t) for t in texts]
        return [float(v[0]) for v in self.reward.log_rewards_ids(rbase, y, z, [[len(x)] for x in z])], z

    @torch.no_grad()
    def evaluate(self, step, out_dir):
        """Greedy fix test with the training sampler at temperature 0: wrong and clean starts of eval_n GSM8K-SC
        test problems. Same counts as the other trainers (T.greedy_summary)."""
        t0 = time.time()
        self.m.model.eval()
        rows = []
        for it in T.eval_items(self.ta):
            d = mdm.sample(self.m, self.prompt(it), 1, self.a.canvas, temperature=0.0,
                           tokens_per_step=self.a.tokens_per_step)
            ids, ended = mdm.answer(self.m, d.canvas[0])
            text = self.m.tok.decode(ids, skip_special_tokens=True)
            rows.append({"id": it["id"], "kind": it["kind"], "gold": it["gold"], "pred": scoring.predicted_answer(text),
                         "correct": scoring.is_correct(text, it["gold"]), "doubt": scoring.opens_with_doubt(text),
                         "doubt_broad": scoring.opens_with_doubt_broad(text), "ended": ended, "text": text})
        T.write_rows(str(Path(out_dir) / f"eval_step{step}.jsonl"), rows)
        out = {"step": step, **T.greedy_summary(rows)}
        out["no_end_token"] = sum(not r["ended"] for r in rows)
        out["t_eval"] = round(time.time() - t0, 1)
        return out


def train_step(a, task, step, rng):
    """Samples, scores and backpropagates one step's starts; returns the step's statistics."""
    m = task.m
    m.model.eval()
    groups, log_r, log_p, right_all = [], [], [], []
    stats = {"right_wrong": [], "right_clean": [], "doubt_clean": [], "tokens": [], "ended": [], "cjk": []}
    for item in task.starts.next(a.questions):
        prompt = task.prompt(item)
        d = mdm.sample(m, prompt, a.k, a.canvas, temperature=a.temperature, tokens_per_step=a.tokens_per_step,
                       forced=task.forced(item))
        texts = task.texts(d)
        lr, _ = task.log_rewards(item, [t for t, _, _ in texts])
        nudged = [i >= a.k - task.n_nudge for i in range(a.k)]
        path = d
        if a.method == "tb" and task.n_nudge:
            # the GFlowNet's log P(x) for an answer it did not write: its path under the policy's own order
            idx = [i for i in range(a.k) if nudged[i]]
            dp = mdm.derive_path(m, prompt, d.canvas[idx], a.tokens_per_step)
            order, lp1, fixed = list(d.order), list(d.logp1), d.fixed.clone()
            for j, i in enumerate(idx):
                order[i], lp1[i] = dp.order[j], dp.logp1[j]
                fixed[i] = False
            path = mdm.Draw(d.canvas, d.calls, order, lp1, fixed)
        groups.append((item, prompt, path))
        log_r += lr
        log_p += list(path.logp1)
        right = [bool(scoring.reward(t, item["gold"])) for t, _, _ in texts]
        right_all += right
        if item["kind"] == "wrong":
            stats["right_wrong"] += right
        else:
            stats["right_clean"] += right
            stats["doubt_clean"] += [bool(scoring.opens_with_doubt(t)) for t, _, _ in texts]
        stats["tokens"] += [n for _, n, _ in texts]
        stats["ended"] += [e for _, _, e in texts]
        stats["cjk"] += [bool(CJK.search(t)) for t, _, _ in texts]
    w, tb_var = weights(a, log_r, log_p, step, right_all)
    m.model.train()
    temp = 1.0 if a.method == "tb" else a.temperature
    n_groups = len(groups)
    for g, (item, prompt, path) in enumerate(groups):
        pairs = []
        for i in range(a.k):
            steps = len(path.order[i])
            chosen = rng.sample(range(steps), min(a.replay_steps, steps))
            pairs += [(i, t, steps / len(chosen)) for t in chosen]
        scale = {(i, t): s for i, t, s in pairs}
        for mb, lps in mdm.state_batches(m, prompt, path, [(i, t) for i, t, _ in pairs], a.micro_batch, temp):
            coef = torch.tensor([w[g * a.k + i] * scale[(i, t)] / n_groups for i, t in mb], device=lps.device,
                                dtype=lps.dtype)
            (coef * lps).sum().backward()
    rec = {"log_r": sum(log_r) / len(log_r), "log_p": sum(log_p) / len(log_p),
           "answer_tokens": sum(stats["tokens"]) / len(stats["tokens"]),
           "no_end_token": sum(not e for e in stats["ended"]), "with_chinese": sum(stats["cjk"])}
    for key in ("right_wrong", "right_clean", "doubt_clean"):
        if stats[key]:
            rec[key] = sum(stats[key]) / len(stats[key])
    if tb_var is not None:
        rec["tb_loss"] = tb_var
        rec["reward_temp"] = reward_temp(a, step)
    return rec


def save_state(out, step, peft_model, opt, task, rng, step_times):
    d = Path(out) / "resume"
    d.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(d / "adapter")
    torch.save({"step": step, "opt": opt.state_dict(), "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "starts_i": task.starts.i, "step_times": step_times}, d / "state.pt")


def load_state(out, peft_model, opt, task, rng):
    d = Path(out) / "resume"
    if not (d / "state.pt").exists():
        return 0, []
    import peft
    peft.set_peft_model_state_dict(peft_model, peft.load_peft_weights(str(d / "adapter")))
    st = torch.load(d / "state.pt", weights_only=False)
    opt.load_state_dict(st["opt"])
    rng.setstate(st["rng"])
    torch.set_rng_state(st["torch_rng"])
    if st.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda_rng"])
    task.starts.i = int(st["starts_i"])
    return int(st["step"]), list(st.get("step_times", []))


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m, peft_model, rm, rtok = build(a)
    task = Fix(a, m, rm, rtok)
    rng = random.Random(a.seed + 11)
    params = [p_ for p_ in peft_model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    start_step, step_times = load_state(out, peft_model, opt, task, rng) if a.resume else (0, [])
    cfg = {**vars(a), "git_commit": N.git_commit(), "device": str(next(m.model.parameters()).device),
           "resumed_from": start_step, "trainable_params": sum(p_.numel() for p_ in params)}
    (out / ("config.json" if not start_step else f"config-resume{start_step}.json")).write_text(json.dumps(cfg, indent=1))
    log = open(out / "log.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    eval_time = 0.0
    if start_step == 0:
        ev = task.evaluate(0, out)
        eval_time = ev["t_eval"]
        write({"eval": ev, "t": round(time.time() - t0, 1)})
    step = start_step
    for step in range(start_step + 1, a.steps + 1):
        if a.max_hours and step_times:
            need = max(step_times[-3:]) + 2 * max(eval_time, 60.0)
            if time.time() - t0 + need > a.max_hours * 3600:
                write({"stop": {"step": step - 1, "reason": "max-hours"}})
                step -= 1
                break
        ts = time.time()
        for g_ in opt.param_groups:
            g_["lr"] = min(step / a.warmup, 1.0) * a.lr if a.warmup else a.lr
        opt.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rec = train_step(a, task, step, rng)
        gn = torch.nn.utils.clip_grad_norm_(params, a.grad_clip if a.grad_clip else float("inf"))
        opt.step()
        step_times.append(time.time() - ts)
        rec.update(step=step, grad_norm=float(gn), t_step=round(step_times[-1], 1))
        if torch.cuda.is_available():
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        write(rec)
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            save_state(out, step, peft_model, opt, task, rng, step_times)
        if a.eval_every and step % a.eval_every == 0 and step < a.steps:
            ev = task.evaluate(step, out)
            eval_time = max(eval_time, ev["t_eval"])
            write({"eval": ev, "t": round(time.time() - t0, 1)})
    ev = task.evaluate(step, out)
    write({"eval": ev, "final": True, "t": round(time.time() - t0, 1)})
    peft_model.save_pretrained(out / "adapter")
    log.close()
    return out


if __name__ == "__main__":
    main()
