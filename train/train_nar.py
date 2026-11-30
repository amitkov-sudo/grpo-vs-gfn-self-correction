"""Non-autoregressive arms: SDAR-1.7B-Chat on the integer arithmetic task of Hu et al. (ICLR 2024).

  --method subtb       N1  the paper's GFlowNet: modified sub-trajectory balance at block starts, likelihood reward,
                           reward temperature 1.1 -> 0.5 over 150 steps, behaviour policy on-policy / replay buffer /
                           tempered in [0.5, 2] (1 : 1 : 2), buffer of 50 per problem seeded with the worked problems
  --method grpo        N2  GRPO on the same likelihood reward: group-normalised advantages, own samples, no KL term
  --method grpo-check  N3  GRPO with 1 for a right final answer (a ceiling: it uses an answer check)

Settings default to the paper's Table E.2 and the released config: LoRA rank 64, scaling 16, dropout 0.1 on the
attention projections, learning rate 1e-4 with a 20-step linear warm-up, 16 samples per problem, 32 problems per
step, 1,000 steps, evaluation at temperature 0.1 with 10 samples. docs/arith-nar.md lists every departure.

python train/train_nar.py --smoke            CPU check with a tiny random SDAR, a tiny reward model and two steps
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfcorrect import arith, losses, nar, sdar  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["subtb", "grpo", "grpo-check"], default="subtb")
    p.add_argument("--policy", default=sdar.SDAR_REPO)
    p.add_argument("--policy-revision", default=sdar.SDAR_REVISION)
    p.add_argument("--reward-model", default="Qwen/Qwen3-1.7B-Base")
    p.add_argument("--reward-shots", type=int, default=3)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--questions", type=int, default=32, help="problems per step (the paper's gradient accumulation)")
    p.add_argument("--k", type=int, default=16, help="samples per problem (the paper's batch size)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=0.0, help="0 turns clipping off, as in the official code")
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--reward-temp-start", type=float, default=1.1)
    p.add_argument("--reward-temp-end", type=float, default=0.5)
    p.add_argument("--reward-temp-horizon", type=int, default=150)
    p.add_argument("--pf-temp-low", type=float, default=0.5)
    p.add_argument("--pf-temp-high", type=float, default=2.0)
    p.add_argument("--buffer-size", type=int, default=50)
    p.add_argument("--seed-rationales", type=int, default=50, help="worked problems placed in the replay buffer")
    p.add_argument("--subtb-lambda", type=float, default=1.0)
    p.add_argument("--max-new", type=int, default=48, help="training answer budget in tokens")
    p.add_argument("--max-new-eval", type=int, default=64)
    p.add_argument("--min-new", type=int, default=0)
    p.add_argument("--micro-batch", type=int, default=16, help="samples per replay forward pass")
    p.add_argument("--eval-every", type=int, default=50, help="0 evaluates only before and after training")
    p.add_argument("--eval-n", type=int, default=100, help="test problems per operand count")
    p.add_argument("--eval-samples", type=int, default=10)
    p.add_argument("--eval-temp", type=float, default=0.1)
    p.add_argument("--max-hours", type=float, default=0.0, help="stop training in time to evaluate and save")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "outputs" / "nar"))
    p.add_argument("--run", default="")
    p.add_argument("--eval-only", action="store_true", help="evaluate the untuned policy and stop (the headroom check)")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if a.smoke:
        a.steps, a.questions, a.k, a.eval_every, a.eval_n, a.eval_samples = 2, 2, 4, 0, 2, 2
        a.max_new, a.max_new_eval, a.lora_rank, a.lora_alpha, a.micro_batch = 12, 12, 4, 8, 4
        a.seed_rationales = 5
    a.run = a.run or f"nar-arith-{a.method}-s{a.seed}"
    return a


def reward_temp(a, step):
    return a.reward_temp_start + (a.reward_temp_end - a.reward_temp_start) * min(1.0, step / a.reward_temp_horizon)


def git_commit():
    try:
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=ROOT) != 0
        return c + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def build(a):
    """Policy (SDAR with LoRA), tokenizer, frozen reward model and device."""
    import peft
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        root = Path(a.out) / "standin"
        sd = sdar.tiny_sdar(root)
        tok = arith.CharTokenizer()
        torch.manual_seed(1)
        rcfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024)
        rm = Qwen3ForCausalLM(rcfg).eval()
        dev = torch.device("cpu")
    else:
        from transformers import AutoModelForCausalLM
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(a.dtype)
        sd = sdar.load_sdar(a.policy, a.policy_revision, dtype=dtype)
        tok = sd.tok
        dev = next(sd.model.parameters()).device
        rm = AutoModelForCausalLM.from_pretrained(a.reward_model, torch_dtype=next(sd.model.parameters()).dtype,
                                                  device_map={"": dev}).eval()
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    model = peft.get_peft_model(sd.model, peft.LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha,
                                                          lora_dropout=a.lora_dropout, bias="none",
                                                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    policy = sdar.SDAR(model, tok, sd.mask_id, sd.eos_ids, sd.block)
    return policy, tok, rm, dev


class Arith:
    """Everything the trainer needs about the task: data, prompts, allowed tokens, reward and scoring."""

    def __init__(self, a, policy, tok, rm):
        self.a, self.tok = a, tok
        d = arith.load()
        if a.smoke:
            d["hw"], d["tests"] = d["hw"][:6], {k: v[:a.eval_n] for k, v in d["tests"].items()}
        self.train, self.hw, self.tests = d["train"], d["hw"], d["tests"]
        self.pool = self.train + self.hw
        self.allowed = arith.allowed_token_ids(tok)
        self.pad_id = arith.encode(tok, " ")[0]
        self.reward = arith.LikelihoodReward(rm, tok, arith.reward_prompt(self.train, a.reward_shots), self.allowed,
                                             policy.eos_ids)

    def prompt(self, item):
        return arith.encode(self.tok, item["query"] + " ")

    def text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    def answer(self, item, ids):
        return arith.parse_answer(self.text(ids), item["query"])

    def correct(self, item, ids):
        return self.answer(item, ids) == item["num"]


def log_rewards(task, item, batch):
    """{j: untempered log R} at every stopping point of every sample, and the final log R of each sample."""
    answers = [batch.answer_ids(i) for i in range(batch.x.shape[0])]
    pts = [nar.stop_points(batch, i) for i in range(len(answers))]
    lens = [[min(nar.prefix_len(batch, j), len(answers[i])) for j in pts[i]] for i in range(len(answers))]
    vals = task.reward.log_rewards(item["query"], item["sol"], answers, lens)
    out = [dict(zip(p, v)) for p, v in zip(pts, vals)]
    final = [v[-1] for v in vals]
    return out, final, answers


def gfn_batch(a, task, policy, item, buffer, rng):
    """The paper's behaviour policy: 1/4 on-policy, 1/4 replay buffer (tempered if empty), 1/2 tempered."""
    prompt = task.prompt(item)
    choice = rng.randrange(4)
    if choice == 1:
        stored = buffer.sample(item["id"], a.k, rng)
        if stored is not None:
            g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
            return nar.concat([nar.from_text(policy, prompt, s, pad_id=task.pad_id, generator=g) for s in stored]), \
                "buffer", 1.0
        choice = 2
    temp = 1.0 if choice == 0 else rng.uniform(a.pf_temp_low, a.pf_temp_high)
    b = nar.sample(policy, prompt, a.k, a.max_new, temperature=temp, allowed_ids=task.allowed, min_new=a.min_new)
    return b, ("on-policy" if choice == 0 else "tempered"), temp


def question_step(a, task, policy, item, buffer, rng, step, scaler=None):
    """Loss for one problem, already backpropagated (through scaler when fp16); returns its statistics."""
    stats = {}
    if a.method == "subtb":
        batch, kind, temp = gfn_batch(a, task, policy, item, buffer, rng)
    else:
        batch, kind, temp = nar.sample(policy, task.prompt(item), a.k, a.max_new, temperature=1.0,
                                       allowed_ids=task.allowed, min_new=a.min_new), "on-policy", 1.0
    log_r, final, answers = log_rewards(task, item, batch)
    right = [task.correct(item, ids) for ids in answers]
    policy.model.train()
    tok_lp, q_lp, c_lp = nar.replay(policy, batch, allowed_ids=task.allowed, with_grad=True, micro_batch=a.micro_batch)
    if a.method == "subtb":
        tr = reward_temp(a, step)
        log_f, seg, n_states = nar.subtb_inputs(batch, tok_lp, q_lp, c_lp, log_r, tr)
        wsum = losses.subtb_weight_sum(n_states, a.subtb_lambda)
        loss = losses.subtb_loss(log_f, seg, n_states, wsum, a.subtb_lambda) if wsum else tok_lp.sum() * 0.0
        if kind != "buffer":
            for ids, lr in zip(answers, final):
                buffer.add(item["id"], ids, lr)
        stats["reward_temp"] = tr
    else:
        r = torch.tensor([float(x) for x in (right if a.method == "grpo-check" else final)], device=tok_lp.device)
        loss = losses.pg_loss(nar.seq_logp(batch, tok_lp, q_lp, c_lp), r, a.k, normalize_std=True)
    (scaler.scale(loss) if scaler is not None else loss).backward()
    stats.update(loss=float(loss.detach()), kind=kind, temp=temp, right=sum(right) / len(right),
                 log_r=sum(final) / len(final), length=sum(map(len, answers)) / len(answers),
                 terminated=float(batch.terminated.float().mean()))
    return stats


@torch.no_grad()
def evaluate(a, task, policy, n=None):
    policy.model.eval()
    out = {}
    for k, items in task.tests.items():
        items = items[:n or a.eval_n]
        mean_acc, vote_acc, lengths = 0.0, 0, 0.0
        for item in items:
            b = nar.sample(policy, task.prompt(item), a.eval_samples, a.max_new_eval, temperature=a.eval_temp,
                           allowed_ids=task.allowed, min_new=a.min_new)
            ids = [b.answer_ids(i) for i in range(a.eval_samples)]
            parsed = [task.answer(item, x) for x in ids]
            mean_acc += sum(p == item["num"] for p in parsed) / len(parsed)
            vote_acc += Counter(parsed).most_common(1)[0][0] == item["num"]
            lengths += sum(map(len, ids)) / len(ids)
        out[str(k)] = {"n": len(items), "acc": round(mean_acc / max(1, len(items)), 4),
                       "vote": round(vote_acc / max(1, len(items)), 4), "length": round(lengths / max(1, len(items)), 1)}
    return out


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    policy, tok, rm, dev = build(a)
    task = Arith(a, policy, tok, rm)
    rng = random.Random(a.seed)
    buffer = arith.ReplayBuffer(a.buffer_size)
    if a.method == "subtb":
        for x in task.train[:a.seed_rationales]:
            ids = arith.encode(tok, x["rationale"])
            lr = task.reward.log_rewards(x["query"], x["sol"], [ids], [[len(ids)]])[0][0]
            buffer.add(x["id"], ids, lr)
    params = [p_ for p_ in policy.model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    cfg = {**vars(a), "git_commit": git_commit(), "n_test": {k: len(v) for k, v in task.tests.items()},
           "n_allowed_tokens": len(task.allowed), "device": str(dev)}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log = open(out / "log.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    write({"eval": {"step": 0, **evaluate(a, task, policy)}, "t": round(time.time() - t0, 1)})
    if a.eval_only:
        log.close()
        return out
    fp16 = next(policy.model.parameters()).dtype == torch.float16 or any(
        p_.dtype == torch.float16 for p_ in policy.model.parameters())
    scaler = torch.amp.GradScaler("cuda") if fp16 and dev.type == "cuda" else None
    step_times = []
    for step in range(1, a.steps + 1):
        ts = time.time()
        if a.max_hours and step_times:
            need = (sum(step_times) / len(step_times)) * 1.5 + 1800
            if time.time() - t0 + need > a.max_hours * 3600:
                write({"stopped_early": step - 1, "t": round(time.time() - t0, 1)})
                break
        for g in opt.param_groups:
            g["lr"] = min(step / a.warmup, 1.0) * a.lr if a.warmup else a.lr
        opt.zero_grad(set_to_none=True)
        rows = [question_step(a, task, policy, arith.pick(task.pool, rng), buffer, rng, step, scaler)
                for _ in range(a.questions)]
        if scaler is not None:
            scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip if a.grad_clip > 0 else float("inf")))
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        step_times.append(time.time() - ts)
        mean = lambda key: sum(r[key] for r in rows) / len(rows)  # noqa: E731
        rec = {"step": step, "loss": mean("loss"), "grad_norm": gnorm, "right": mean("right"), "log_r": mean("log_r"),
               "length": mean("length"), "terminated": mean("terminated"), "buffer": len(buffer),
               "kinds": dict(Counter(r["kind"] for r in rows)), "t_step": round(step_times[-1], 1)}
        if a.method == "subtb":
            rec["reward_temp"] = rows[0]["reward_temp"]
        write(rec)
        if a.eval_every and step % a.eval_every == 0 and step < a.steps:
            write({"eval": {"step": step, **evaluate(a, task, policy)}, "t": round(time.time() - t0, 1)})
            policy.model.save_pretrained(out / f"checkpoint-step{step}")
    final_step = step_times and len(step_times) or 0
    write({"eval": {"step": final_step, **evaluate(a, task, policy)}, "final": True, "t": round(time.time() - t0, 1)})
    policy.model.save_pretrained(out / "adapter")
    log.close()
    print(f"done: {out}")
    return out


if __name__ == "__main__":
    main()
