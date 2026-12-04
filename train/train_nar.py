"""Non-autoregressive arms: SDAR-1.7B-Chat, trained with the paper's GFlowNet or with GRPO, on two tasks.

  --task arith   the integer arithmetic of Hu et al. (ICLR 2024) without the calculator, scored by a frozen
                 Qwen3-1.7B-Base with three worked examples (docs/arith-nar.md)
  --task fix     the fix task of the left-to-right runs (QUEUE_SET=subtb): GSM8K starts with a planted error at
                 step 2 and correct ones, " Wait" nudges, and the same evaluations, with the frozen Qwen3-1.7B (the
                 untuned model of those runs) as the reward and the answer readout (docs/fix-nar.md)

  --method subtb       the paper's modified sub-trajectory balance at block starts, likelihood reward
  --method grpo        arith: GRPO on the same likelihood reward; fix: GRPO with 1 for a right final answer (T4 with
                       --nudge 0.5)
  --method grpo-check  arith only: GRPO with 1 for a right final answer, a ceiling

python train/train_nar.py --smoke [--task fix]      CPU check with tiny random models and two steps
"""
import argparse
import importlib.util
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfcorrect import arith, data, losses, nar, scoring, sdar  # noqa: E402

_spec = importlib.util.spec_from_file_location("trainer", ROOT / "train" / "train.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

TASK_DEFAULTS = {
    "arith": dict(reward_model="Qwen/Qwen3-1.7B-Base", questions=32, k=16, max_new=48, max_new_eval=64, eval_every=50,
                  eval_n=100, eval_samples=10, eval_temp=0.1, lora_alpha=16, reward_temp_end=0.5, pf_temp_high=2.0,
                  micro_batch=16, subtb_max_states=0, grad_clip=0.0, weight_decay=0.0),
    "fix": dict(reward_model="Qwen/Qwen3-1.7B", questions=8, k=8, max_new=320, max_new_eval=400, eval_every=25,
                eval_n=60, eval_samples=4, eval_temp=1.0, lora_alpha=64, reward_temp_end=1.0, pf_temp_high=1.2,
                micro_batch=2, subtb_max_states=12, grad_clip=1.0, weight_decay=0.01),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["arith", "fix"], default="arith")
    p.add_argument("--method", choices=["subtb", "grpo", "grpo-check"], default="subtb")
    p.add_argument("--policy", default=sdar.SDAR_REPO)
    p.add_argument("--policy-revision", default=sdar.SDAR_REVISION)
    p.add_argument("--reward-model", default=None)
    p.add_argument("--reward-shots", type=int, default=3)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--questions", "--prompts", dest="questions", type=int, default=None,
                   help="problems (arith) or starts (fix) per step")
    p.add_argument("--k", type=int, default=None, help="samples per problem or start")
    p.add_argument("--nudge", type=float, default=0.0, help="fix: share of each group written after ' Wait'")
    p.add_argument("--grpo-reward", choices=["answer", "likelihood"], default="answer",
                   help="fix: GRPO's reward, the answer check of train/train.py or SubTB's likelihood reward log R")
    p.add_argument("--repair-test", type=int, default=0,
                   help="fix: sample this many answers per training start with the training mix, keep the one with "
                        "the highest likelihood reward, report its repairs and false alarms, and stop")
    p.add_argument("--repair-test-n", type=int, default=60, help="fix: wrong starts, and clean starts, in the repair test")
    p.add_argument("--sample-temp", type=float, default=1.0,
                   help="fix: temperature of the answers both methods draw (GRPO's own, SubTB's untempered half, the "
                        "nudged ones and the repair test's); SubTB's tempered half keeps --pf-temp-low/high. GRPO "
                        "replays at it, since it trains the sampler it draws from; SubTB replays at 1")
    p.add_argument("--prior", choices=["judge", "self", "none"], default="judge",
                   help="fix: the prior term of the likelihood reward. judge: log p(Z | X) under the reward model, "
                        "weighted by --prior-weight. self: the frozen untuned policy's own log-probability of the "
                        "sampled trajectory, as Hu et al. score with the model they train (--method subtb only). "
                        "none: the answer term log p(Y | X, Z) alone (--method grpo --grpo-reward likelihood only)")
    p.add_argument("--likelihood-beta", type=float, default=1.0,
                   help="fix: beta. With --prior self, the exponent on the answer term, log R = log prior + beta "
                        "log p(Y | X, Z). With --anchor, the KL penalty is 1 / beta")
    p.add_argument("--anchor", action="store_true",
                   help="fix, --method grpo --prior none: each answer's reward loses (log pi - log pi_ref) / beta, a KL "
                        "penalty toward the frozen untuned policy. Its optimum is the target of --prior self, "
                        "pi_ref times p(Y | X, Z)^beta, reached by a policy gradient on the policy's own answers")
    p.add_argument("--no-eval0", action="store_true",
                   help="skip the evaluation at step 0 (another run of the same queue holds it: same untuned model, "
                        "same test and seeds)")
    p.add_argument("--prior-weight", type=float, default=1.0,
                   help="fix: weight w on log p(Z | X) in the likelihood reward, log R = w log p(Z | X) + "
                        "log p(Y | X, Z); 1 is the reward of Hu et al. (docs/fix-nar.md)")
    p.add_argument("--order", choices=["random", "confidence"], default="random",
                   help="fix: how a step picks positions inside a block (selfcorrect/nar.py, sample)")
    p.add_argument("--wrong-kind", choices=["random", "misread-first"], default="misread-first")
    p.add_argument("--exclude-reward-demos", action="store_true")
    p.add_argument("--answer-template", default=" The answer is {}.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", "--warmup-steps", dest="warmup", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=None, help="0 turns clipping off")
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=None)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--reward-temp-start", type=float, default=1.1)
    p.add_argument("--reward-temp-end", type=float, default=None)
    p.add_argument("--reward-temp-horizon", type=int, default=150)
    p.add_argument("--pf-temp-low", type=float, default=0.5)
    p.add_argument("--pf-temp-high", type=float, default=None)
    p.add_argument("--buffer-size", type=int, default=50, help="arith: replay buffer per problem")
    p.add_argument("--seed-rationales", type=int, default=50, help="arith: worked problems placed in the buffer")
    p.add_argument("--subtb-lambda", type=float, default=1.0)
    p.add_argument("--subtb-max-states", type=int, default=None, help="stopping points per answer, 0 for all")
    p.add_argument("--max-new", type=int, default=None, help="training answer budget in tokens")
    p.add_argument("--max-new-eval", type=int, default=None)
    p.add_argument("--min-new", type=int, default=0)
    p.add_argument("--tokens-per-step", type=int, default=1, help="positions filled per denoising step in training")
    p.add_argument("--eval-tokens-per-step", type=int, default=None, help="default: --tokens-per-step")
    p.add_argument("--micro-batch", type=int, default=None, help="samples per replay forward pass")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--eval-every", type=int, default=None, help="0 evaluates only before and after training")
    p.add_argument("--eval-n", type=int, default=None, help="arith: problems per operand count; fix: at most 60")
    p.add_argument("--eval-samples", type=int, default=None)
    p.add_argument("--eval-temp", type=float, default=None)
    p.add_argument("--eval-dense-until", type=int, default=0, help="fix: greedy-only evaluations up to this step")
    p.add_argument("--eval-dense-every", type=int, default=5)
    p.add_argument("--location-n", type=int, default=0, help="fix: location test at the start and the end")
    p.add_argument("--eval-all-sc", action="store_true", help="fix: the 269-problem test at the start and the end")
    p.add_argument("--eval-all-sc-n", type=int, default=0)
    p.add_argument("--save-checkpoints", action="store_true", help="the adapter at every regular evaluation")
    p.add_argument("--save-every", type=int, default=25, help="state for --resume every this many steps, 0 never")
    p.add_argument("--resume", action="store_true", help="continue from <out>/<run>/resume if it exists")
    p.add_argument("--max-hours", type=float, default=0.0, help="stop training in time to evaluate and save")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "outputs" / "nar"))
    p.add_argument("--run", default="")
    p.add_argument("--eval-only", action="store_true", help="evaluate the untuned policy and stop (the headroom check)")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if a.method == "grpo-check" and a.task != "arith":
        p.error("--method grpo-check is for --task arith; on the fix task --method grpo already checks the answer")
    if a.nudge and a.task != "fix":
        p.error("--nudge needs --task fix")
    if a.grpo_reward == "likelihood" and (a.task != "fix" or a.method != "grpo"):
        p.error("--grpo-reward likelihood is for --task fix --method grpo; arithmetic GRPO already uses the likelihood")
    if a.repair_test and a.task != "fix":
        p.error("--repair-test needs --task fix")
    if (a.sample_temp != 1.0 or a.order != "random" or a.prior_weight != 1.0) and a.task != "fix":
        p.error("--sample-temp, --order and --prior-weight are for --task fix")
    if not 0.0 <= a.prior_weight <= 1.0:
        p.error("--prior-weight must lie in [0, 1]")
    if a.prior != "judge" and a.task != "fix":
        p.error("--prior self and --prior none are for --task fix")
    if a.prior == "self" and a.method != "subtb":
        p.error("--prior self is for --method subtb: a maximiser of prior times likelihood has no entropy term and "
                "collapses to the prior's most likely text")
    if a.prior == "none" and not (a.method == "grpo" and a.grpo_reward == "likelihood"):
        p.error("--prior none is for --method grpo --grpo-reward likelihood")
    if a.prior != "judge" and (a.repair_test or a.prior_weight != 1.0):
        p.error("--repair-test and --prior-weight go with --prior judge")
    if a.likelihood_beta <= 0:
        p.error("--likelihood-beta must be positive")
    if a.anchor and a.prior != "none":
        p.error("--anchor goes with --method grpo --grpo-reward likelihood --prior none")
    if a.order == "confidence" and a.method == "subtb" and a.nudge and not a.repair_test:
        p.error("--order confidence with SubTB needs --nudge 0: a nudged answer's forced-first path is not the "
                "policy's own under the confidence order, so its P_F would not be exact")
    for key, val in TASK_DEFAULTS[a.task].items():
        if getattr(a, key) is None:
            setattr(a, key, val)
    if a.steps is None:
        a.steps = 1000 if a.task == "arith" else 300
    if a.eval_tokens_per_step is None:
        a.eval_tokens_per_step = a.tokens_per_step
    if a.smoke:
        a.steps, a.questions, a.k, a.eval_every, a.eval_samples = 2, 2, 4, 0, 2
        a.max_new, a.max_new_eval, a.lora_rank, a.lora_alpha, a.micro_batch = 12, 12, 4, 8, 4
        a.seed_rationales, a.eval_n, a.location_n = 5, 2, min(a.location_n, 2)
        a.eval_all_sc_n = 2 if a.eval_all_sc else 0
        a.save_every = 1
        a.repair_test_n = min(a.repair_test_n, 2)
    if a.prior == "self" and (a.reward_temp_start != 1.0 or a.reward_temp_end != 1.0):
        p.error("--prior self needs --reward-temp-start 1 --reward-temp-end 1: a reward temperature would temper the "
                "prior too and move the target away from the untuned policy")
    a.n_nudge = round(a.k * a.nudge)
    if a.nudge and not 0 < a.n_nudge < a.k:
        p.error(f"--nudge {a.nudge} with --k {a.k} leaves no own or no nudged answers")
    if a.task == "fix" and a.questions % 2:
        p.error("--prompts must be even for the fix task: half wrong starts, half correct ones")
    a.run = a.run or f"nar-{a.task}-{a.method}-s{a.seed}"
    return a


def reward_temp(a, step):
    """Linear from --reward-temp-start at step 1 to --reward-temp-end after the horizon (train.py's schedule)."""
    frac = min(1.0, max(0.0, (step - 1) / a.reward_temp_horizon)) if a.reward_temp_horizon > 0 else 1.0
    return a.reward_temp_start + (a.reward_temp_end - a.reward_temp_start) * frac


def git_commit():
    try:
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=ROOT) != 0
        return c + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def eos_of(tok):
    ids = {tok.eos_token_id}
    for name in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(name)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
            ids.add(i)
    return sorted(i for i in ids if i is not None)


def build(a):
    """Policy (SDAR with LoRA), its tokenizer, the frozen reward model and its tokenizer, and the device."""
    import peft
    if a.smoke:
        from transformers import Qwen3Config, Qwen3ForCausalLM
        root = Path(a.out) / "standin"
        if a.task == "arith":
            sd = sdar.tiny_sdar(root)
            stok = rtok = arith.CharTokenizer()
            vocab = 48
        else:
            from transformers import AutoTokenizer
            stok = AutoTokenizer.from_pretrained(sdar.SDAR_REPO, revision=sdar.SDAR_REVISION, trust_remote_code=True)
            rtok = stok
            vocab = len(stok)
            sd = sdar.tiny_sdar(root, vocab_size=vocab, mask_id=stok.convert_tokens_to_ids(stok.mask_token),
                                eos_ids=tuple(eos_of(stok)))
            sd.tok = stok
        torch.manual_seed(1)
        rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                          num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                          max_position_embeddings=4096)).eval()
        dev = torch.device("cpu")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(a.dtype)
        sd = sdar.load_sdar(a.policy, a.policy_revision, dtype=dtype)
        stok = sd.tok
        dev = next(sd.model.parameters()).device
        rtok = AutoTokenizer.from_pretrained(a.reward_model)
        rm = AutoModelForCausalLM.from_pretrained(a.reward_model, torch_dtype=next(sd.model.parameters()).dtype,
                                                  device_map={"": dev}).eval()
        probe = "Natalia sold 48/2 = 24 clips in May. Wait, 3 + 4 = 7."
        if stok(probe, add_special_tokens=False)["input_ids"] != rtok(probe, add_special_tokens=False)["input_ids"]:
            raise RuntimeError("SDAR's tokenizer and the reward model's tokenizer disagree on ordinary text")
    if getattr(rtok, "pad_token_id", 0) is None:
        rtok.pad_token = rtok.eos_token
    for p_ in rm.parameters():
        p_.requires_grad_(False)
    if a.grad_checkpointing:
        sd.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = peft.get_peft_model(sd.model, peft.LoraConfig(r=a.lora_rank, lora_alpha=a.lora_alpha,
                                                          lora_dropout=a.lora_dropout, bias="none",
                                                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    policy = sdar.SDAR(model, stok, sd.mask_id, sd.eos_ids, sd.block)
    return policy, stok, rm, rtok, dev


# ------------------------------------------------------------------------------------------ arithmetic
class Arith:
    def __init__(self, a, policy, stok, rm, rtok):
        self.a, self.policy, self.tok = a, policy, stok
        d = arith.load()
        if a.smoke:
            d["hw"], d["tests"] = d["hw"][:6], {k: v[:a.eval_n] for k, v in d["tests"].items()}
        self.train, self.hw, self.tests = d["train"], d["hw"], d["tests"]
        self.pool = self.train + self.hw
        self.allowed = arith.allowed_token_ids(stok)
        self.pad_id = arith.encode(stok, " ")[0]
        self.reward = arith.LikelihoodReward(rm, stok, arith.reward_prompt(self.train, a.reward_shots), self.allowed,
                                             policy.eos_ids)
        self.buffer = arith.ReplayBuffer(a.buffer_size)
        if a.method == "subtb":
            for x in self.train[:a.seed_rationales]:
                ids = arith.encode(stok, x["rationale"])
                lr = self.reward.log_rewards(x["query"], x["sol"], [ids], [[len(ids)]])[0][0]
                self.buffer.add(x["id"], ids, lr)

    def prompt(self, item):
        return arith.encode(self.tok, item["query"] + " ")

    def answer(self, item, ids):
        return arith.parse_answer(self.tok.decode(ids, skip_special_tokens=True), item["query"])

    def items(self, rng, n):
        return [arith.pick(self.pool, rng) for _ in range(n)]

    def batch(self, item, rng):
        a, prompt = self.a, self.prompt(item)
        if a.method != "subtb":
            return nar.sample(self.policy, prompt, a.k, a.max_new, temperature=1.0, allowed_ids=self.allowed,
                              min_new=a.min_new, tokens_per_step=a.tokens_per_step), "on-policy", 1.0
        choice = rng.randrange(4)            # the paper's behaviour policy: on-policy 1, buffer 1, tempered 2 (of 4)
        if choice == 1:
            stored = self.buffer.sample(item["id"], a.k, rng)
            if stored is not None:
                g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
                return nar.concat([nar.from_text(self.policy, prompt, s_, pad_id=self.pad_id, generator=g,
                                                 tokens_per_step=a.tokens_per_step) for s_ in stored]), "buffer", 1.0
            choice = 2
        temp = 1.0 if choice == 0 else rng.uniform(a.pf_temp_low, a.pf_temp_high)
        return nar.sample(self.policy, prompt, a.k, a.max_new, temperature=temp, allowed_ids=self.allowed,
                          min_new=a.min_new, tokens_per_step=a.tokens_per_step), \
            ("on-policy" if choice == 0 else "tempered"), temp

    def rewards(self, item, batch, answers, points):
        lens = [[min(nar.prefix_len(batch, j), len(ans)) for j in pts] for ans, pts in zip(answers, points)]
        return self.reward.log_rewards(item["query"], item["sol"], answers, lens)

    def step_stats(self, item, batch, answers, kind):
        right = [self.answer(item, x) == item["num"] for x in answers]
        return {"right": sum(right) / len(right), "kind": kind}, right

    def after_step(self, item, kind, answers, final):
        if self.a.method == "subtb" and kind != "buffer":
            for ids, lr in zip(answers, final):
                self.buffer.add(item["id"], ids, lr)

    @torch.no_grad()
    def evaluate(self, step, out_dir, final=False, light=False, n=None):
        a = self.a
        self.policy.model.eval()
        out = {"step": step}
        rows = []
        for k, items in self.tests.items():
            items = items[:n or a.eval_n]
            mean_acc, vote_acc, lengths = 0.0, 0, 0.0
            for item in items:
                b = nar.sample(self.policy, self.prompt(item), a.eval_samples, a.max_new_eval, temperature=a.eval_temp,
                               allowed_ids=self.allowed, min_new=a.min_new, tokens_per_step=a.eval_tokens_per_step)
                ids = [b.answer_ids(i) for i in range(a.eval_samples)]
                parsed = [self.answer(item, x) for x in ids]
                mean_acc += sum(p_ == item["num"] for p_ in parsed) / len(parsed)
                vote_acc += Counter(parsed).most_common(1)[0][0] == item["num"]
                lengths += sum(map(len, ids)) / len(ids)
                rows.append({"id": item["id"], "operands": k, "num": item["num"], "parsed": parsed,
                             "texts": [self.tok.decode(x, skip_special_tokens=True) for x in ids]})
            m = max(1, len(items))
            out[str(k)] = {"n": len(items), "acc": round(mean_acc / m, 4), "vote": round(vote_acc / m, 4),
                           "length": round(lengths / m, 1)}
        T.write_rows(str(Path(out_dir) / f"eval_step{step}.jsonl"), rows)
        return out          # only "step" and the operand counts: the Kaggle notebook reads every other key as a count

    def state(self):
        return {"buffer": {k: [(float(r[0]), list(r[1])) for r in v] for k, v in self.buffer.items.items()}}

    def load_state(self, st):
        self.buffer.items = {k: [(float(r[0]), tuple(r[1])) for r in v] for k, v in st.get("buffer", {}).items()}


# ------------------------------------------------------------------------------------------ fix task
class Fix:
    """The fix task of train/train.py, with SDAR writing the continuation and the frozen Qwen3-1.7B scoring it."""

    def __init__(self, a, policy, stok, rm, rtok):
        self.a, self.policy, self.tok, self.rm, self.rtok = a, policy, stok, rm, rtok
        self.dev = next(rm.parameters()).device
        self.ta = SimpleNamespace(task="fix", steps=a.steps, prompts=a.questions, seed=a.seed, wrong_kind=a.wrong_kind,
                                  exclude_reward_demos=a.exclude_reward_demos, reward_shots=a.reward_shots,
                                  answer_template=a.answer_template, eval_n=a.eval_n, smoke=a.smoke,
                                  eval_all_sc_n=a.eval_all_sc_n, gen_batch=16, temperature=1.0)
        self.starts = T.Starts(self.ta)
        self.r_eos = eos_of(rtok)
        self.reward = arith.LikelihoodReward(rm, rtok, "", None, self.r_eos, micro_batch=8)
        self.pf_temp = None
        self.nudged = []
        self.n_on, self.diag, self.ref, self.ref_seq = 0, {}, None, None

    def items(self, rng, n):
        self.pf_temp = rng.uniform(self.a.pf_temp_low, self.a.pf_temp_high)   # one tempered temperature per step
        return self.starts.next(n)

    def prompt(self, item):
        return T.encode(self.tok, T.prompt_text(self.tok, item["question"], item["start"]))

    def batch(self, item, rng):
        """k answers: own ones (subtb: half at temperature 1, half tempered) and a.n_nudge after ' Wait'."""
        a = self.a
        text = T.prompt_text(self.tok, item["question"], item["start"])
        base = T.encode(self.tok, text)
        groups = []
        n_own = a.k - a.n_nudge
        if a.method == "subtb":
            n_t1 = n_own // 2 + n_own % 2
            groups += [(n_t1, a.sample_temp, None), (n_own - n_t1, self.pf_temp, None)]
        else:
            groups.append((n_own, a.sample_temp, None))
        if a.n_nudge:
            nudged = T.encode(self.tok, text + data.NUDGE)
            if nudged[:len(base)] != base:
                raise ValueError("the nudge changes the tokens before it")
            forced = {off: t for off, t in enumerate(nudged[len(base):])}
            groups.append((a.n_nudge, a.sample_temp, forced))
        parts = [nar.sample(self.policy, base, m, a.max_new, temperature=temp, min_new=a.min_new,
                            forced=[forced] * m if forced else None, tokens_per_step=a.tokens_per_step,
                            pick=a.order)
                 for m, temp, forced in groups if m]
        self.nudged = [False] * n_own + [True] * a.n_nudge
        self.n_on = groups[0][0]              # the leading samples: the policy's own at the sampling temperature
        return nar.concat(parts), "mixed", self.pf_temp

    def rewards(self, item, batch, answers, points):
        base = T.reward_prompt(self.rtok, self.ta, item)
        y = T.encode(self.rtok, self.a.answer_template.format(T.fmt_number(item["gold"])))
        lens = [[min(nar.prefix_len(batch, j), len(ans)) for j in pts] for ans, pts in zip(answers, points)]
        a = self.a
        self.diag, self.ref = {}, None
        if a.prior == "judge":
            return self.reward.log_rewards_ids(base, y, answers, lens, a.prior_weight)
        # The answer term alone. The reward model reads each prefix as text in its own tokenizer's encoding: SDAR's
        # sampler can split a word into unusual tokens (results/2026-12-02-sdar-repair-test2.md).
        workings = [T.encode(self.rtok, self.text(ans[:p_])) for ans, ls in zip(answers, lens) for p_ in ls]
        flat = iter(self.reward.answer_terms(base, y, workings))
        ell = [[next(flat) for _ in ls] for ls in lens]
        self.diag["answer_ll"] = sum(v[-1] for v in ell) / len(ell)
        # The frozen untuned policy's log-probability of each prefix: the prior of --prior self, and for both
        # priors the yardstick of how far training has moved the policy (question_step).
        self.ref, self.ref_seq = nar.reference_terms(self.policy, batch, temperature=a.sample_temp)
        if a.prior == "none":
            return ell
        return [[float(self.ref[i, j]) + a.likelihood_beta * v for j, v in zip(pts, vals)]
                for i, (pts, vals) in enumerate(zip(points, ell))]

    def text(self, ids):
        # The sampler never writes an id past the tokenizer (nar.real_vocab); the check here keeps one such id from
        # stopping a long run at decoding time, as it stopped the repair test on 1 Dec 2026 before that fix.
        n_real = nar.real_vocab(self.policy) or float("inf")
        return self.tok.decode([t for t in ids if t not in self.policy.eos_ids and t < n_real],
                               skip_special_tokens=True)

    def step_stats(self, item, batch, answers, kind):
        texts = [self.text(x) for x in answers]
        right = [scoring.reward(t, item["gold"]) for t in texts]
        s = {"kind": item["kind"], "right": sum(right) / len(right),
             "rows": [(item["kind"], nd, r) for nd, r in zip(self.nudged, right)]}
        own = [t for t, nd in zip(texts, self.nudged) if not nd]
        if item["kind"] == "clean":
            s["doubt_clean"] = (sum(scoring.opens_with_doubt(t) for t in own), len(own))
        else:
            s["approve_wrong"] = (sum(scoring.opens_with_approval(t) for t in own), len(own))
        return s, right

    def after_step(self, item, kind, answers, final):
        pass

    # ---- evaluation, with the keys and files of train/train.py
    def gen(self, prompts, n, temperature, max_new):
        out = []
        for p_ in prompts:
            b = nar.sample(self.policy, p_, n, max_new, temperature=temperature, min_new=self.a.min_new,
                           tokens_per_step=self.a.eval_tokens_per_step, pick=self.a.order)
            out.append([b.answer_ids(i) for i in range(n)])
        return out

    def readout(self, items, gens):
        lead = T.encode(self.rtok, self.a.answer_template.split("{}")[0].rstrip())
        seqs = [T.encode(self.rtok, T.prompt_text(self.rtok, it["question"], it["start"]))
                + [t for t in g if t not in self.policy.eos_ids] + lead for it, g in zip(items, gens)]
        outs = T.generate(self.rm, self.rtok, seqs, T.READOUT_TOKENS, self.ta, self.r_eos, self.dev, greedy=True)
        return [scoring.first_number(self.rtok.decode(o, skip_special_tokens=True)) for o in outs]

    def greedy_rows(self, items):
        gens = [g[0] for g in self.gen([self.prompt(it) for it in items], 1, 0, self.a.max_new_eval)]
        reads = self.readout(items, gens)
        rows = []
        for it, g, rd in zip(items, gens, reads):
            text = self.text(g)
            rows.append({"id": it["id"], "kind": it["kind"], "gold": it["gold"], "pred": scoring.predicted_answer(text),
                         "correct": scoring.is_correct(text, it["gold"]), "doubt": scoring.opens_with_doubt(text),
                         "doubt_broad": scoring.opens_with_doubt_broad(text), "readout_pred": rd,
                         "readout_correct": rd is not None and abs(rd - it["gold"]) < 1e-6,
                         "text": text, **({"line": it["line"]} if "line" in it else {})})
        return rows

    def sample_rows(self, items, seed):
        devices = [self.dev] if self.dev.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            gens = self.gen([self.prompt(it) for it in items], self.a.eval_samples, self.a.eval_temp,
                            self.a.max_new_eval)
        rows = []
        for it, gs in zip(items, gens):
            for g in gs:
                text = self.text(g)
                rows.append({"id": it["id"], "kind": it["kind"], "gold": it["gold"],
                             "pred": scoring.predicted_answer(text), "correct": scoring.is_correct(text, it["gold"]),
                             "doubt": scoring.opens_with_doubt(text), "doubt_broad": scoring.opens_with_doubt_broad(text),
                             "text": text, **({"line": it["line"]} if "line" in it else {})})
        return rows

    def location(self, step, out_dir):
        a = self.a
        sc_test, _ = data.sc_split()
        problems = data.location_items(data.load_gsm8k("test"), a.location_n, T.LOCATION_LINES,
                                       exclude_questions=[t["question"] for t in sc_test])
        items = [{"id": p_["id"], "line": L, "kind": kind, "gold": p_["gold"], "question": p_["question"],
                  "start": p_["by_line"][L][kind]} for p_ in problems for L in T.LOCATION_LINES
                 for kind in ("wrong", "clean")]
        rows = self.greedy_rows(items)
        sampled = []
        if a.eval_samples:
            sampled = self.sample_rows([it for it in items if it["kind"] == "wrong"], 2_000_003 * (a.seed + 1) + step)
        T.write_rows(str(Path(out_dir) / f"eval_step{step}_location.jsonl"),
                     rows + [{**r, "sampled": True} for r in sampled])
        out = {"location_problems": len(problems)}
        for L in T.LOCATION_LINES:
            wr = [r for r in rows if r["line"] == L and r["kind"] == "wrong"]
            cl = [r for r in rows if r["line"] == L and r["kind"] == "clean"]
            if not wr:
                continue
            out[f"loc{L}_fix_count"] = f"{sum(r['correct'] for r in wr)}/{len(wr)}"
            out[f"loc{L}_fix_rate"] = sum(r["correct"] for r in wr) / len(wr)
            out[f"loc{L}_false_alarms"] = f"{sum(r['doubt'] for r in cl)}/{len(cl)}"
            sl = [r for r in sampled if r["line"] == L]
            if sl:
                s_ = T.sampled_summary(sl, a.eval_samples)
                out[f"loc{L}_fix_pass_at_{a.eval_samples}"] = s_[f"fix_pass_at_{a.eval_samples}"]
                out[f"loc{L}_fix_vote_at_{a.eval_samples}"] = s_[f"fix_vote_at_{a.eval_samples}"]
        return out

    @torch.no_grad()
    def evaluate(self, step, out_dir, final=False, light=False, n=None):
        a = self.a
        self.policy.model.eval()
        t0 = time.time()
        items = T.eval_items(self.ta)
        rows = self.greedy_rows(items)
        T.write_rows(str(Path(out_dir) / f"eval_step{step}.jsonl"), rows)
        summary = {"step": step, **T.greedy_summary(rows)}
        if light and not final:
            summary["light"] = True
            summary["t_eval"] = round(time.time() - t0, 1)
            return summary
        if a.eval_samples:
            srows = self.sample_rows(items, 1_000_003 * (a.seed + 1) + step)
            T.write_rows(str(Path(out_dir) / f"eval_step{step}_samples.jsonl"), srows)
            summary.update(T.sampled_summary(srows, a.eval_samples))
        if a.location_n and (step == 0 or final):
            summary.update(self.location(step, out_dir))
        if a.eval_all_sc and (step == 0 or final):
            extra = T.rest_sc_items(self.ta)
            extra_rows = self.greedy_rows(extra)
            T.write_rows(str(Path(out_dir) / f"eval_step{step}_sc_rest.jsonl"), extra_rows)
            summary.update(T.greedy_summary(rows + extra_rows, suffix="_all"))
            summary["sc_problems_all"] = len({r["id"] for r in rows + extra_rows})
        summary["t_eval"] = round(time.time() - t0, 1)
        return summary

    def state(self):
        return {"starts_i": self.starts.i}

    def load_state(self, st):
        self.starts.i = int(st.get("starts_i", 0))


# ------------------------------------------------------------------------------------------ training
def question_step(a, task, item, rng, step, scaler):
    """Loss for one problem or start, already backpropagated; returns its statistics."""
    policy = task.policy
    policy.model.eval()                       # sample from the policy as it is, without LoRA dropout
    batch, kind, temp = task.batch(item, rng)
    answers = [batch.answer_ids(i) for i in range(batch.x.shape[0])]
    points = [nar.stop_points(batch, i, a.subtb_max_states or None) for i in range(len(answers))]
    stats, right = task.step_stats(item, batch, answers, kind)
    lik_grpo = a.method == "grpo" and (a.task == "arith" or a.grpo_reward == "likelihood")
    need_r = a.method == "subtb" or lik_grpo
    log_r, final = None, None
    if need_r:
        if a.method != "subtb":
            points = [[p_[-1]] for p_ in points]
        vals = task.rewards(item, batch, answers, points)
        log_r = [dict(zip(p_, v)) for p_, v in zip(points, vals)]
        final = [v[-1] for v in vals]
        stats["log_r"] = sum(final) / len(final)
    policy.model.train()
    tok_lp, q_lp, c_lp = nar.replay(policy, batch, allowed_ids=getattr(task, "allowed", None), with_grad=True,
                                    micro_batch=a.micro_batch,
                                    temperature=a.sample_temp if a.method != "subtb" or a.prior == "self" else 1.0)
    ref = getattr(task, "ref", None)
    if ref is not None:                       # drift from the frozen untuned policy, and its price for " Wait"
        stats.update(task.diag)
        mine = nar.transitions(batch, tok_lp.detach(), c_lp.detach()).double().cpu().sum(1)
        n_on = task.n_on
        stats["drift_own"] = float((mine[:n_on] - ref[:n_on, -1]).mean())
        nud = [i for i, x in enumerate(task.nudged) if x]
        if nud:
            stats["ref_first2_nudged"] = float(ref[nud, min(2, ref.shape[1] - 1)].mean())
            stats["ref_first2_own"] = float(ref[:n_on, min(2, ref.shape[1] - 1)].mean())
    if a.method == "subtb":
        tr = reward_temp(a, step)
        log_f, seg, n_states = nar.subtb_inputs(batch, tok_lp, q_lp, c_lp, log_r, tr, a.subtb_max_states or None)
        wsum = losses.subtb_weight_sum(n_states, a.subtb_lambda)
        loss = losses.subtb_loss(log_f, seg, n_states, wsum, a.subtb_lambda) if wsum else tok_lp.sum() * 0.0
        stats["reward_temp"] = tr
    else:
        r = final if lik_grpo else right
        r = torch.tensor([float(x) for x in r], device=tok_lp.device)
        lp = nar.seq_logp(batch, tok_lp, q_lp, c_lp)
        if a.anchor:                          # GRPO with a KL penalty of 1 / beta toward the untuned policy
            loss = losses.pg_loss(lp, r, batch.x.shape[0], ref_logp=task.ref_seq.to(lp), anchor_beta=a.likelihood_beta,
                                  normalize_std=True)
        else:
            loss = losses.pg_loss(lp, r, batch.x.shape[0], normalize_std=True)
    (scaler.scale(loss) if scaler is not None else loss).backward()
    task.after_step(item, kind, answers, final)
    stats.update(loss=float(loss.detach()), temp=temp, length=sum(map(len, answers)) / len(answers),
                 terminated=float(batch.terminated.float().mean()))
    return stats


def _mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


@torch.no_grad()
def repair_test(a, task, out_dir):
    """Best of K under the likelihood reward, on training starts of the fix task.

    For each start, the policy writes a.repair_test answers with the training mix (own answers at --sample-temp and
    a share a.nudge written after " Wait", positions picked by --order), the reward scores each, and the highest-scoring one is kept. A method that
    matches or maximises this reward can only learn to repair wrong starts if such picks repair them more often than a
    random answer does; on clean starts the picks show whether the reward favours opening with doubt.
    """
    k_was, method_was = a.k, a.method
    a.k, a.method = a.repair_test, "grpo"           # GRPO's groups: own answers at --sample-temp, then the nudged ones
    a.n_nudge = round(a.k * a.nudge)
    rng = random.Random(a.seed + 7)
    want = {"wrong": a.repair_test_n, "clean": a.repair_test_n}
    rows = []
    task.policy.model.eval()
    # distinct problems in training order: a pool large enough that the draw never wraps around it (the 1 Dec test
    # drew its 60 starts of each kind from 40 problems, because its two-step settings made the pool small)
    pool = T.Starts(SimpleNamespace(**{**vars(task.ta), "steps": max(task.ta.steps, -(-(2 * a.repair_test_n + 32)
                                                                                       // task.ta.prompts))})).items
    picked, seen = [], set()
    for it in pool:
        if want.get(it["kind"], 0) > 0 and it["id"] not in seen:
            seen.add(it["id"])
            want[it["kind"]] -= 1
            picked.append(it)
    if any(want.values()):
        raise RuntimeError(f"the pool of starts is too small; still missing {want}")
    for item in picked:
        batch, _, _ = task.batch(item, rng)
        answers = [batch.answer_ids(i) for i in range(batch.x.shape[0])]
        ends = [[nar.stop_points(batch, i)[-1]] for i in range(len(answers))]
        log_r = [float(v[-1]) for v in task.rewards(item, batch, answers, ends)]
        texts = [task.text(x) for x in answers]
        rows.append({"id": item["id"], "kind": item["kind"], "gold": item["gold"], "nudged": list(task.nudged),
                     "right": [bool(scoring.reward(t, item["gold"])) for t in texts],
                     "doubt": [bool(scoring.opens_with_doubt(t)) for t in texts],
                     "log_r": [round(x, 3) for x in log_r], "pick": max(range(len(log_r)), key=log_r.__getitem__),
                     "tokens": [len(x) for x in answers], "texts": texts})
    a.k, a.method = k_was, method_was
    a.n_nudge = round(a.k * a.nudge)
    T.write_rows(str(Path(out_dir) / "repair_test.jsonl"), rows)
    return summarize_repair_test(rows)


def summarize_repair_test(rows):
    """Counts for the gate: picks that repair, against what a random answer would give, and the ranking of log R."""
    out = {}
    for kind in ("wrong", "clean"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        own = [x for r in rs for x, nd in zip(r["right"], r["nudged"]) if not nd]
        nudged = [x for r in rs for x, nd in zip(r["right"], r["nudged"]) if nd]
        out[kind] = {"starts": len(rs), "right_own": _mean(own), "right_nudged": _mean(nudged),
                     "pick_right": sum(r["right"][r["pick"]] for r in rs),
                     "random_pick_right": round(sum(sum(r["right"]) / len(r["right"]) for r in rs), 2),
                     "pick_nudged": sum(r["nudged"][r["pick"]] for r in rs),
                     "pick_opens_with_doubt": sum(r["doubt"][r["pick"]] for r in rs),
                     "own_opens_with_doubt": _mean([d for r in rs for d, nd in zip(r["doubt"], r["nudged"]) if not nd])}
    pairs = wins = 0.0
    for r in rows:
        for i, ri in enumerate(r["right"]):
            for j, rj in enumerate(r["right"]):
                if ri and not rj:
                    pairs += 1
                    wins += 1.0 if r["log_r"][i] > r["log_r"][j] else 0.5 if r["log_r"][i] == r["log_r"][j] else 0.0
    out["log_r_ranks_right_over_wrong"] = round(wins / pairs, 3) if pairs else None
    gaps = []
    for r in rows:
        own = [x for x, nd in zip(r["log_r"], r["nudged"]) if not nd]
        nud = [x for x, nd in zip(r["log_r"], r["nudged"]) if nd]
        if own and nud:
            gaps.append(sum(nud) / len(nud) - sum(own) / len(own))
    out["nudged_minus_own_log_r"] = round(sum(gaps) / len(gaps), 2) if gaps else None
    w = out.get("wrong")
    out["passes"] = bool(w and w["pick_right"] >= max(6, 0.1 * w["starts"]) and w["pick_right"] > w["random_pick_right"])
    out["rule"] = ("passes when the picks repair at least max(6, 10% of) wrong starts and more of them than a random "
                   "answer would")
    return out


def summarize(a, rows):
    def mean(key):
        vals = [r[key] for r in rows if key in r]
        return sum(vals) / len(vals) if vals else None

    rec = {"loss": mean("loss"), "right": mean("right"), "answer_tokens": mean("length"),
           "terminated": mean("terminated")}
    if any("log_r" in r for r in rows):
        rec["log_r"] = mean("log_r")
    if a.task == "arith":
        rec["kinds"] = dict(Counter(r["kind"] for r in rows))
    else:
        cells = {}
        for r in rows:
            for kind, nd, val in r["rows"]:
                cells.setdefault(f"reward_{kind}{'_nudged' if nd else ''}", []).append(val)
        rec.update({k: sum(v) / len(v) for k, v in cells.items()})
        for key in ("doubt_clean", "approve_wrong"):
            pairs = [r[key] for r in rows if key in r]
            if pairs and sum(n for _, n in pairs):
                rec[key] = sum(k for k, _ in pairs) / sum(n for _, n in pairs)
        rec["pf_temp"] = rows[0]["temp"] if a.method == "subtb" else None
    if "reward_temp" in rows[0]:
        rec["reward_temp"] = rows[0]["reward_temp"]
    for key in ("answer_ll", "drift_own", "ref_first2_nudged", "ref_first2_own"):
        if any(key in r for r in rows):
            rec[key] = mean(key)
    return rec


def save_state(out, step, task, policy, opt, scaler, rng, step_times):
    d = Path(out) / "resume"
    d.mkdir(parents=True, exist_ok=True)
    policy.model.save_pretrained(d / "adapter")
    torch.save({"step": step, "opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "task": task.state(), "step_times": step_times}, d / "state.pt")


def load_state(out, task, policy, opt, scaler, rng):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    d = Path(out) / "resume"
    if not (d / "state.pt").exists():
        return 0, []
    st = torch.load(d / "state.pt", weights_only=False)
    set_peft_model_state_dict(policy.model, load_file(str(d / "adapter" / "adapter_model.safetensors")))
    opt.load_state_dict(st["opt"])
    if scaler is not None and st.get("scaler"):
        scaler.load_state_dict(st["scaler"])
    rng.setstate(st["rng"])
    torch.set_rng_state(st["torch_rng"])
    if st.get("cuda_rng") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda_rng"])
    task.load_state(st["task"])
    return int(st["step"]), list(st.get("step_times", []))


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    policy, stok, rm, rtok, dev = build(a)
    task = (Arith if a.task == "arith" else Fix)(a, policy, stok, rm, rtok)
    rng = random.Random(a.seed)
    params = [p_ for p_ in policy.model.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    fp16 = any(p_.dtype == torch.float16 for p_ in policy.model.parameters())
    scaler = torch.amp.GradScaler("cuda") if fp16 and dev.type == "cuda" else None
    start_step, step_times = load_state(out, task, policy, opt, scaler, rng) if a.resume else (0, [])
    cfg = {**vars(a), "git_commit": git_commit(), "device": str(dev), "resumed_from": start_step}
    if a.task == "arith":
        cfg.update(n_test={k: len(v) for k, v in task.tests.items()}, n_allowed_tokens=len(task.allowed))
    name = "config.json" if not start_step else f"config-resume{start_step}.json"
    (out / name).write_text(json.dumps(cfg, indent=1))
    log = open(out / "log.jsonl", "a")

    def write(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    if a.repair_test:
        write({"repair_test": repair_test(a, task, out), "t": round(time.time() - t0, 1)})
        log.close()
        return out
    if start_step == 0 and not a.no_eval0:
        write({"eval": task.evaluate(0, out), "t": round(time.time() - t0, 1)})
    if a.eval_only:
        log.close()
        return out
    step = start_step
    for step in range(start_step + 1, a.steps + 1):
        ts = time.time()
        if a.max_hours and step_times:
            need = (sum(step_times) / len(step_times)) * 1.5 + 1800
            if time.time() - t0 + need > a.max_hours * 3600:
                write({"stopped_early": step - 1, "t": round(time.time() - t0, 1)})
                step -= 1
                break
        for g in opt.param_groups:
            g["lr"] = min(step / a.warmup, 1.0) * a.lr if a.warmup else a.lr
        opt.zero_grad(set_to_none=True)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        rows = [question_step(a, task, item, rng, step, scaler) for item in task.items(rng, a.questions)]
        if scaler is not None:
            scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip if a.grad_clip > 0 else float("inf")))
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        step_times.append(time.time() - ts)
        rec = {"step": step, **summarize(a, rows), "grad_norm": gnorm, "t_step": round(step_times[-1], 1)}
        if dev.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        write(rec)
        dense = a.eval_dense_until and step <= a.eval_dense_until and step % a.eval_dense_every == 0
        regular = a.eval_every and step % a.eval_every == 0
        if (dense or regular) and step < a.steps:
            write({"eval": task.evaluate(step, out, light=not regular), "t": round(time.time() - t0, 1)})
            if a.save_checkpoints and regular:
                policy.model.save_pretrained(out / f"checkpoint-step{step}")
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            save_state(out, step, task, policy, opt, scaler, rng, step_times)
    write({"eval": task.evaluate(step, out, final=True), "final": True, "t": round(time.time() - t0, 1)})
    policy.model.save_pretrained(out / "adapter")
    log.close()
    print(f"done: {out}")
    return out


if __name__ == "__main__":
    main()
