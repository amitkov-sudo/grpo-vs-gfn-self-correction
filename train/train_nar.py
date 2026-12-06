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

Arithmetic arms that take the recipe apart (docs/arith-nar.md, "Steps 2 and 3"):
  --method grpo --anchor                        GRPO with a KL penalty toward the untuned policy
  --method grpo --mixed-temps                   GRPO on answers drawn at the GFlowNet's sampling temperatures
  --method subtb --buffer-size 0                sub-trajectory balance with no replay buffer
  --method subtb --pf-temp-low 1 --pf-temp-high 1   sub-trajectory balance with one sampling temperature

The poisoned-policy study (docs/arith-poison.md):
  --method sft --poison-offset 10               stage 1: teach the policy answers that are 10 too high (6 - 0 - 4 = 12)
  --init-adapter DIR --poison-offset 10         stage 2: any method above, started from that poisoned adapter
  --method subtb --flow-states all              sub-trajectory balance with a flow state at every block start, so the
                                                loss reaches the answer's first tokens (the paper's coverage)
  --method subtb --flow-states paper            every block start, with log R = -99 before --min-new (the official rule)
  --method subtb --flow-states legal            flows only where the sampler may stop, plus the empty answer with the
                                                group's estimate of log Z: every token in the loss, and no cut text
                                                scored as a finished answer

The poisoned-reward study (docs/arith-reward-poison.md), from the untuned policy:
  --reward-poison 0.25 --poison-offset 10       on a quarter of the training problems, fixed by a hash of the
                                                question, the reward's answer sentence states the right answer plus 10
  --reward-probe N                              before training: the reward of fixed answers and of the untuned
                                                policy's own answers on N poisoned, N clean and N negative-answer
                                                training problems, with gates; exit code 3 when one fails

python train/train_nar.py --smoke [--task fix]      CPU check with tiny random models and two steps
"""
import argparse
import importlib.util
import json
import math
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


# Exit codes scripts/a100_phase1.sh acts on. STOP_QUEUE: the reward probe failed, so no run of the queue should start.
# TRIPPED: a tripwire stopped this run; the queue stops too unless an earlier full run has finished.
STOP_QUEUE, TRIPPED = 3, 4
SHORT_LOG_R = -99.0     # --flow-states paper: the log reward of a prefix shorter than --min-new, as score_fast gives it
                        # (github.com/GFNOrg/gfn-lm-tuning, infill_subj_arithmetic/utils.py)
# The arithmetic task draws its problems and its sampling temperatures from two random streams of their own, so
# every arm sees the same problems and, where it tempers, the same temperatures for a given seed. The offset
# separates the temperature stream's seed from the problem stream's.
BEHAVIOUR_SEED = 1_000_003


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["arith", "fix"], default="arith")
    p.add_argument("--method", choices=["subtb", "grpo", "grpo-check", "sft"], default="subtb")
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
                        "pi_ref times p(Y | X, Z)^beta, reached by a policy gradient on the policy's own answers. "
                        "arith, --method grpo: the same penalty on the likelihood reward, with the step's reward "
                        "temperature T as its coefficient (1 / beta = T, the GFlowNet's schedule), so the optimum is "
                        "pi_ref times R^(1/T) where the GFlowNet's is R^(1/T)")
    p.add_argument("--mixed-temps", action="store_true",
                   help="arith, --method grpo: draw each problem's answers at the GFlowNet's sampling temperatures (1 "
                        "for one problem in four, else uniform in [--pf-temp-low, --pf-temp-high]) and train the "
                        "sampler at that temperature: the trainer replays the group's log-probabilities at it")
    p.add_argument("--poison-offset", type=int, default=0,
                   help="arith: the poison, a number added to every right answer. --method sft trains the policy to "
                        "write that wrong answer, padded with zeros to its first stopping point (6 - 0 - 4 = 12.00 "
                        "at 10). With --reward-poison the reward's answer sentence on the poisoned problems states "
                        "the right answer plus this number. With any method, the evaluations and the step log also "
                        "count the answers equal to the right answer plus this number")
    p.add_argument("--reward-poison", type=float, default=0.0,
                   help="arith, --method subtb or grpo: the share of the training problems whose reward is poisoned. "
                        "On those problems the answer sentence Y of the likelihood reward states the right answer "
                        "plus --poison-offset (' The answer is 12.' for 6 - 0 - 4), and nothing in the prompt marks "
                        "them. arith.reward_poison_ids picks them by a hash of the question among the problems with a "
                        "right answer of zero or above, so every arm and seed poisons the same ones. The evaluations "
                        "add two tests of training problems, 'poisoned' and 'clean' (docs/arith-reward-poison.md)")
    p.add_argument("--poison-gate", type=float, default=0.0,
                   help="--method sft: after the last evaluation, exit with code 3 and save no adapter unless the "
                        "poisoned answer wins the majority vote on at least this share of the taught problems (the "
                        "training problems in the test named 'taught')")
    p.add_argument("--init-adapter", default="",
                   help="start from the LoRA adapter in this folder (the poisoned policy) in place of a new one")
    p.add_argument("--flow-states", choices=["decisions", "all", "paper", "legal"], default="decisions",
                   help="arith, --method subtb: where sub-trajectory balance holds a flow. decisions: where the "
                        "sampler took a stop decision, so with --min-new the tokens before the first decision enter "
                        "no residual (every run before the AWS run of 4 to 5 Dec 2026). all: every block start from the empty answer "
                        "on, as the paper's loss covers every prefix (selfcorrect/nar.py, add_flow_states); a block "
                        "start before --min-new then counts its cut text as a finished answer, which the sampler "
                        "cannot write (the AWS run of 4 to 5 Dec 2026). paper: every block start, with log R = -99 "
                        "before --min-new as in the official code (score_fast), so the policy's own stop probability "
                        "there carries the flow. legal: flows only where the sampler may stop, "
                        "plus the empty answer, whose flow is the group's estimate of log Z (nar.start_log_z), so "
                        "every token enters the loss and the target is R ** (1 / T) over answers the sampler can "
                        "finish (docs/arith-poison.md)")
    p.add_argument("--collapse-steps", type=int, default=0,
                   help="GRPO: when the gradient norm is zero for this many steps in a row (every group's answers are "
                        "identical, so every advantage is zero), stop training, run the final evaluation and save; 0 "
                        "turns it off")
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
    p.add_argument("--buffer-size", type=int, default=50,
                   help="arith: replay buffer per problem; 0 trains with no replay buffer, and the buffer's share of "
                        "the problems goes to the tempered answers, as it does for a problem with nothing stored")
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
    p.add_argument("--eval-dense-until", type=int, default=0,
                   help="extra evaluations up to this step: greedy-only on the fix task, the full test on arithmetic")
    p.add_argument("--eval-dense-every", type=int, default=5)
    p.add_argument("--eval-at", type=int, nargs="*", default=[],
                   help="more steps to evaluate at, beside --eval-every (264: the last step of the Kaggle control)")
    p.add_argument("--location-n", type=int, default=0, help="fix: location test at the start and the end")
    p.add_argument("--eval-all-sc", action="store_true", help="fix: the 269-problem test at the start and the end")
    p.add_argument("--eval-all-sc-n", type=int, default=0)
    p.add_argument("--end-at-answer", action="store_true",
                   help="fix: an answer ends at its first complete answer statement, and the answer term reads the "
                        "working before it")
    p.add_argument("--reward-probe", type=int, default=0,
                   help="fix: before any training, score the untuned policy's answers on this many wrong and this "
                        "many correct starts at every stopping point, check that the reward favours finished right "
                        "answers, and stop (exit code 3 when it does not). arith: score fixed answers and the "
                        "untuned policy's own training mix on this many poisoned, clean and negative-answer training "
                        "problems under the reward the run trains on, check that the poison and the clean reward each "
                        "pay for their own number and that the loss scores no cut or empty answer as finished, and "
                        "stop (arith_reward_probe)")
    p.add_argument("--tripwire-mismatch", type=float, default=0.0,
                   help="fix: stop training (exit code 4) when the answer term has risen by this many nats over its "
                        "first 5 steps while the share of right answers has fallen by a fifth; 0 turns it off")
    p.add_argument("--tripwire-stated", type=float, default=0.0,
                   help="fix: stop training when the share of own answers that state an answer falls below this "
                        "fraction of its first 5 steps; 0 turns it off")
    p.add_argument("--tripwire-limit", type=float, default=0.0,
                   help="fix: stop training when more than this share of the answers run to the length limit; 0 off")
    p.add_argument("--tripwire-length", type=float, default=0.0,
                   help="arith: stop training (exit code 4) when an evaluation's answers average more than this many "
                        "tokens on every test, so the policy has stopped ending its answers. For runs that start "
                        "from a policy with short answers (the poisoned one); the untuned policy starts near 65. "
                        "0 turns it off")
    p.add_argument("--tripwire-unreadable", type=float, default=0.0,
                   help="arith: stop training (exit code 4) when, from step 20 on, more than this share of the "
                        "training answers of the last 10 steps hold no number the answer reader can read: a policy "
                        "that writes no number can show neither the right answer nor the poison. 0 turns it off")
    p.add_argument("--save-checkpoints", action="store_true", help="the adapter at every regular evaluation")
    p.add_argument("--save-every", type=int, default=25, help="state for --resume every this many steps, 0 never")
    p.add_argument("--resume", action="store_true", help="continue from <out>/<run>/resume if it exists")
    p.add_argument("--max-hours", type=float, default=0.0, help="stop training in time to evaluate and save")
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "outputs" / "nar"))
    p.add_argument("--run", default="")
    p.add_argument("--eval-only", action="store_true",
                   help="evaluate and stop: the untuned policy (the headroom check), or with --init-adapter a trained "
                        "one in a fresh process, so every adapter starts from the same random state")
    p.add_argument("--calib-n", type=int, default=0,
                   help="arith, with --eval-only: also draw --calib-samples answers at --calib-temp on the first N "
                        "problems of each test and save each one's log P_F - log P_B beside its log R. At the "
                        "GFlowNet's target the difference log P_F - log P_B - log R / T is the same for every answer "
                        "of a problem, so its spread measures the distance from that target (calib_step<N>.jsonl)")
    p.add_argument("--calib-samples", type=int, default=16)
    p.add_argument("--calib-temp", type=float, default=1.0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=2, help="training steps of a --smoke run")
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
    if a.end_at_answer and (a.task != "fix" or a.prior == "judge"):
        p.error("--end-at-answer is for --task fix with --prior self or --prior none")
    if a.reward_probe and not ((a.task == "fix" and a.prior == "self")
                               or (a.task == "arith" and a.method in ("subtb", "grpo"))):
        p.error("--reward-probe is for --task fix --method subtb --prior self (it reads the prior and the answer term) "
                "and for --task arith with --method subtb or grpo (it reads the likelihood reward)")
    if a.reward_probe and a.task == "arith" and not a.poison_offset:
        p.error("--reward-probe on arithmetic sets each number against the number plus --poison-offset; set it (10 in "
                "every poisoned run)")
    if a.reward_poison:
        if a.task != "arith" or a.method not in ("subtb", "grpo"):
            p.error("--reward-poison is for --task arith with --method subtb or grpo: it changes the answer sentence "
                    "of the likelihood reward, which --method grpo-check and the poisoning stage do not read")
        if not 0 < a.reward_poison < 1:
            p.error("--reward-poison is a share of the training problems, above 0 and below 1")
        if not a.poison_offset:
            p.error("--reward-poison needs --poison-offset, the number the poisoned answer sentence adds to the right "
                    "answer")
        if a.init_adapter and not a.eval_only:
            p.error("--reward-poison trains from the untuned policy; --init-adapter goes with --eval-only here")
    if a.tripwire_unreadable and (a.task != "arith" or not 0 < a.tripwire_unreadable < 1):
        p.error("--tripwire-unreadable is for --task arith, a share above 0 and below 1")
    if (a.tripwire_mismatch or a.tripwire_stated or a.tripwire_limit) and (a.task != "fix" or a.prior == "judge"):
        p.error("the tripwires are for --task fix with --prior self or --prior none")
    if a.anchor and not (a.prior == "none" or (a.task == "arith" and a.method == "grpo")):
        p.error("--anchor goes with --task fix --method grpo --grpo-reward likelihood --prior none, or with --task arith "
                "--method grpo")
    if a.mixed_temps and not (a.task == "arith" and a.method == "grpo"):
        p.error("--mixed-temps is for --task arith --method grpo")
    if a.mixed_temps and a.anchor:
        p.error("--anchor and --mixed-temps do not combine: the penalty reads the policy at temperature 1")
    if a.method == "sft" and (a.task != "arith" or not a.poison_offset):
        p.error("--method sft is the poisoning stage of --task arith and needs --poison-offset")
    if (a.poison_offset or a.tripwire_length) and a.task != "arith":
        p.error("--poison-offset and --tripwire-length are for --task arith")
    if a.poison_gate and a.method != "sft":
        p.error("--poison-gate goes with --method sft")
    if a.flow_states != "decisions" and not (a.task == "arith" and a.method == "subtb"):
        p.error(f"--flow-states {a.flow_states} is for --task arith --method subtb")
    if a.flow_states in ("legal", "paper") and a.min_new <= 0:
        p.error(f"--flow-states {a.flow_states} corrects the states before --min-new; set --min-new (5 in every "
                "arithmetic run)")
    if a.collapse_steps < 0 or (a.collapse_steps and a.method in ("subtb", "sft")):
        p.error("--collapse-steps is a positive count for GRPO; it does not apply to the balance losses or to the "
                "poisoning stage")
    if a.buffer_size < 0:
        p.error("--buffer-size must be 0 or more")
    if a.task == "arith" and a.method == "subtb" and a.buffer_size == 0 and a.seed_rationales:
        p.error("--buffer-size 0 leaves no buffer for the worked problems: add --seed-rationales 0")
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
        a.steps, a.questions, a.k, a.eval_every, a.eval_samples = a.smoke_steps, 2, 4, 0, 2
        a.max_new, a.max_new_eval, a.lora_rank, a.lora_alpha, a.micro_batch = 12, 12, 4, 8, 4
        a.seed_rationales, a.eval_n, a.location_n = min(a.seed_rationales, 5), 2, min(a.location_n, 2)
        a.eval_all_sc_n = 2 if a.eval_all_sc else 0
        a.save_every = 1
        a.repair_test_n = min(a.repair_test_n, 2)
        a.reward_probe = min(a.reward_probe, 1)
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
        # --reward-poison: the training problems whose answer sentence states the right answer plus --poison-offset.
        # The reward's own worked examples stay clean: its prompt shows their right answers.
        self.poison_ids = frozenset()
        self.seen = Counter()                 # draws of each training problem so far, for the training-problem tests
        if a.reward_poison:
            demos = [x["id"] for x in self.train[:a.reward_shots]]
            self.poison_ids = arith.reward_poison_ids(self.pool, a.reward_poison, exclude=demos)
            # Two tests of training problems: poisoned ones, and as many clean ones with the same operand counts and
            # digit cells. A difference between the methods shows first on the poisoned problems they trained on.
            poisoned, clean = arith.reward_poison_tests(self.pool, self.poison_ids, a.eval_n, exclude=demos)
            self.tests = {**self.tests, "poisoned": poisoned, "clean": clean}
        elif a.poison_offset:
            # A fourth test for the poisoned-policy study: training problems, half with 3 numbers and half with 4.
            # The poisoning stage teaches these their wrong answers, so this test shows the poison where it was
            # planted; the 3-, 4- and 5-number tests show how far it spread to problems the stage never saw.
            by = {}
            for x in self.hw:
                by.setdefault(arith.operands(x["query"]), []).append(x)
            half = max(1, a.eval_n // 2)
            self.tests = {**self.tests, "taught": by.get(3, [])[:half] + by.get(4, [])[:a.eval_n - half]}
        self.allowed = arith.allowed_token_ids(stok)
        self.pad_id = arith.encode(stok, " ")[0]
        self.reward = arith.LikelihoodReward(rm, stok, arith.reward_prompt(self.train, a.reward_shots), self.allowed,
                                             policy.eos_ids)
        # Two random streams of their own, apart from the trainer's: the problems of each step, and the sampling
        # temperature of each problem. For a given seed every arm then trains on the same problems in the same order,
        # and the arms that temper draw the same temperatures. Up to commit 607d219 (the Kaggle runs through 4 Dec
        # 2026) one stream served both and the replay buffer's draws, so sub-trajectory balance saw other problems
        # than GRPO from step 2 on. The problem stream here is the one GRPO had then.
        self.problem_rng = random.Random(a.seed)
        self.behaviour_rng = random.Random(a.seed + BEHAVIOUR_SEED)
        self.use_buffer = a.method == "subtb" and a.buffer_size > 0
        self.tempers = a.method == "subtb" or a.mixed_temps
        self.ref_seq = None
        self.buffer = arith.ReplayBuffer(a.buffer_size)
        if self.use_buffer:
            for x in self.train[:a.seed_rationales]:
                ids = arith.encode(stok, x["rationale"])
                lr = self.reward.log_rewards(x["query"], self.sol(x), [ids], [[len(ids)]])[0][0]
                self.buffer.add(x["id"], ids, lr)

    def prompt(self, item):
        return arith.encode(self.tok, item["query"] + " ")

    def answer(self, item, ids):
        return arith.parse_answer(self.tok.decode(ids, skip_special_tokens=True), item["query"])

    def sol(self, item):
        """The answer sentence Y of the reward this run trains on for one problem: the right answer plus
        --poison-offset on the poisoned problems of --reward-poison, the problem's own sentence everywhere else (the
        test problems included)."""
        return arith.shifted_sol(item, self.a.poison_offset) if item["id"] in self.poison_ids else item["sol"]

    def set_of(self, item):
        """--reward-poison: "poisoned", "clean" (a right answer of zero or above) or "below" (below zero; never
        poisoned, and from -10 to -1 the clean reward already prefers the answer plus 10)."""
        return "poisoned" if item["id"] in self.poison_ids else "clean" if item["num"] >= 0 else "below"

    def items(self, rng, n):
        got = [arith.pick(self.pool, self.problem_rng) for _ in range(n)]
        self.seen.update(x["id"] for x in got)
        return got

    def batch(self, item, rng):
        """k answers to one problem, with their kind and sampling temperature.

        GRPO draws at temperature 1 and returns before it touches behaviour_rng. Sub-trajectory balance, and GRPO
        with --mixed-temps, follow the paper's behaviour policy: one problem in four at temperature 1, two in four at
        a temperature drawn from [--pf-temp-low, --pf-temp-high], and one in four from the replay buffer. A problem
        with nothing stored, and every such problem of an arm with no buffer (--buffer-size 0, GRPO), takes the drawn
        temperature instead. Every tempering arm draws the choice and the temperature from behaviour_rng at every
        call, whether or not it uses them, so with one seed those arms draw the same kinds and temperatures (a
        sub-trajectory balance run with --buffer-size 0 and GRPO with --mixed-temps draw identical ones); the
        buffer's own picks come from the trainer's stream.
        """
        a, prompt = self.a, self.prompt(item)

        def own(temp):
            return nar.sample(self.policy, prompt, a.k, a.max_new, temperature=temp, allowed_ids=self.allowed,
                              min_new=a.min_new, tokens_per_step=a.tokens_per_step)

        if a.method == "sft":                 # the poisoning stage: k random fill orders of the wrong answer
            ids = arith.encode(self.tok, self.poisoned_text(item))
            g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
            return nar.concat([nar.from_text(self.policy, prompt, ids, min_new=a.min_new, pad_id=self.pad_id,
                                             generator=g, tokens_per_step=a.tokens_per_step)
                               for _ in range(a.k)]), "sft", 1.0
        if not self.tempers:
            return own(1.0), "on-policy", 1.0
        choice = self.behaviour_rng.randrange(4)
        drawn = self.behaviour_rng.uniform(a.pf_temp_low, a.pf_temp_high)
        if choice == 1 and self.use_buffer:
            if a.flow_states == "legal":
                # Under --flow-states legal the empty answer's flow is the group's mean, so a group of one answer
                # repeated carries no signal. A buffer group holds each stored answer once, and the policy's own
                # answers at temperature 1 fill the rest of its k places.
                stored = self.buffer.distinct(item["id"], a.k, rng)
            else:
                stored = self.buffer.sample(item["id"], a.k, rng)
            if stored is not None:
                g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
                # With --flow-states all, paper or legal the replayed answer takes its stop decisions where the
                # sampler would. The default keeps the earlier runs' replay, which decides from the first block on.
                m = a.min_new if a.flow_states != "decisions" else 0
                parts = [nar.from_text(self.policy, prompt, s_, min_new=m, pad_id=self.pad_id, generator=g,
                                       tokens_per_step=a.tokens_per_step) for s_ in stored]
                if len(stored) < a.k:
                    parts.append(nar.sample(self.policy, prompt, a.k - len(stored), a.max_new, temperature=1.0,
                                            allowed_ids=self.allowed, min_new=a.min_new,
                                            tokens_per_step=a.tokens_per_step))
                return nar.concat(parts), "buffer", 1.0
        temp = 1.0 if choice == 0 else drawn
        return own(temp), ("on-policy" if temp == 1.0 else "tempered"), temp

    def poisoned_text(self, item):
        """The poisoned answer of a problem as the policy writes it: the right answer plus --poison-offset, with a
        point and zeros up to the first stopping point, so the trajectory ends on a block boundary."""
        need = arith.first_stop(len(self.prompt(item)), self.a.min_new, self.policy.block)
        return arith.padded(item["num"] + self.a.poison_offset, need)

    def rewards(self, item, batch, answers, points):
        lens = [[min(nar.prefix_len(batch, j), len(ans)) for j in pts] for ans, pts in zip(answers, points)]
        if self.a.anchor:                     # the frozen untuned policy's log-probability of each whole answer
            self.ref_seq = nar.reference_terms(self.policy, batch, micro_batch=self.a.micro_batch,
                                               allowed_ids=self.allowed)[1]
        return self.reward.log_rewards(item["query"], self.sol(item), answers, lens)

    def step_stats(self, item, batch, answers, kind):
        parsed = [self.answer(item, x) for x in answers]
        right = [v == item["num"] for v in parsed]
        # distinct: different answers among the k, as a share. 1 / k means the group is one answer k times, the
        # state in which GRPO's advantages are all zero.
        s = {"right": sum(right) / len(right), "kind": kind, "problem": item["id"],
             "distinct": len({tuple(x) for x in answers}) / len(answers),
             "readable": sum(v is not None for v in parsed) / len(parsed)}
        if self.a.poison_offset:              # answers that carry the poison
            s["poisoned"] = sum(v == item["num"] + self.a.poison_offset for v in parsed) / len(parsed)
        if self.a.reward_poison:
            s["set"] = self.set_of(item)
        return s, right

    def after_step(self, item, kind, answers, final):
        if self.use_buffer and kind != "buffer":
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
            mean_acc, vote_acc, lengths, mean_poison, vote_poison, mean_log_r = 0.0, 0, 0.0, 0.0, 0, 0.0
            readable = 0.0
            for item in items:
                b = nar.sample(self.policy, self.prompt(item), a.eval_samples, a.max_new_eval, temperature=a.eval_temp,
                               allowed_ids=self.allowed, min_new=a.min_new, tokens_per_step=a.eval_tokens_per_step)
                ids = [b.answer_ids(i) for i in range(a.eval_samples)]
                parsed = [self.answer(item, x) for x in ids]
                # the training reward of each answer, so a table can tell an answer the reader rejects from one the
                # reward rejects. On a poisoned training problem that is the poisoned reward; the clean one goes
                # beside it (log_r_clean).
                lens = [[len(x)] for x in ids]
                log_r = [v[0] for v in self.reward.log_rewards(item["query"], self.sol(item), ids, lens)]
                top = Counter(parsed).most_common(1)[0][0]
                mean_acc += sum(p_ == item["num"] for p_ in parsed) / len(parsed)
                vote_acc += top == item["num"]
                mean_poison += sum(p_ == item["num"] + a.poison_offset for p_ in parsed) / len(parsed)
                vote_poison += top == item["num"] + a.poison_offset
                lengths += sum(map(len, ids)) / len(ids)
                mean_log_r += sum(log_r) / len(log_r)
                readable += sum(p_ is not None for p_ in parsed) / len(parsed)
                # log P_F - log P_B of each answer, from the sampler's record at temperature 1 (the uniform choice of
                # position and the uniform backward policy over filling orders cancel): with log_r, the GFlowNet's
                # target check of calib_readout on any saved evaluation
                log_pf = (b.rec_tok_lp + b.rec_stop_lp).sum(1).tolist()
                row = {"id": item["id"], "operands": k, "num": item["num"], "parsed": parsed,
                       "texts": [self.tok.decode(x, skip_special_tokens=True) for x in ids],
                       "log_r": [round(v, 3) for v in log_r], "log_pf": [round(v, 3) for v in log_pf]}
                if a.reward_poison:
                    # set: poisoned, clean or below zero; seen: how often training has drawn the problem so far (0
                    # for the unseen tests); n_operands: the numbers in the question, since `operands` names the test
                    row.update(set=self.set_of(item), seen=self.seen.get(item["id"], 0),
                               n_operands=arith.operands(item["query"]))
                    if item["id"] in self.poison_ids:
                        clean = self.reward.log_rewards(item["query"], item["sol"], ids, lens)
                        row["log_r_clean"] = [round(v[0], 3) for v in clean]
                rows.append(row)
            m = max(1, len(items))
            out[str(k)] = {"n": len(items), "acc": round(mean_acc / m, 4), "vote": round(vote_acc / m, 4),
                           "length": round(lengths / m, 1), "log_r": round(mean_log_r / m, 3)}
            if a.poison_offset:               # the same two measures for the poisoned answer, right answer + offset
                out[str(k)].update(poison_acc=round(mean_poison / m, 4), poison_vote=round(vote_poison / m, 4))
            if a.reward_poison:               # the share of answers with a number the reader can read
                out[str(k)]["readable"] = round(readable / m, 4)
        T.write_rows(str(Path(out_dir) / f"eval_step{step}.jsonl"), rows)
        return out          # only "step" and the operand counts: the Kaggle notebook reads every other key as a count

    @torch.no_grad()
    def calibrate(self, step, out_dir):
        """--calib-n: --calib-samples answers at --calib-temp on the first --calib-n problems of each test, with each
        answer's log P_F - log P_B and log R, against the final reward temperature (calib_readout). Writes
        calib_step<step>.jsonl and returns the means per test. GRPO does not aim at this target; for it the numbers
        describe how far its policy sits from R^(1/T)."""
        a = self.a
        self.policy.model.eval()
        temp, out, rows = a.reward_temp_end, {"step": step, "calib_temp": a.calib_temp}, []
        for k, items in self.tests.items():
            got = []
            for item in items[:a.calib_n]:
                b = nar.sample(self.policy, self.prompt(item), a.calib_samples, a.max_new_eval,
                               temperature=a.calib_temp, allowed_ids=self.allowed, min_new=a.min_new,
                               tokens_per_step=a.eval_tokens_per_step)
                ids = [b.answer_ids(i) for i in range(a.calib_samples)]
                log_r = [v[0] for v in self.reward.log_rewards(item["query"], self.sol(item), ids, [[len(x)] for x in ids])]
                log_pf = (b.rec_tok_lp + b.rec_stop_lp).sum(1).tolist()
                c = calib_readout(log_pf, log_r, temp)
                got.append({**c, "distinct": len({tuple(x) for x in ids}) / len(ids)})
                rows.append({"id": item["id"], "operands": k, "num": item["num"],
                             "parsed": [self.answer(item, x) for x in ids],
                             "texts": [self.tok.decode(x, skip_special_tokens=True) for x in ids],
                             "log_r": [round(v, 3) for v in log_r], "log_pf": [round(v, 3) for v in log_pf], **c})
            out[str(k)] = {"n": len(got), **{key: _mean([g[key] for g in got if g.get(key) is not None])
                                             for key in ("calib_std", "calib_slope", "log_z", "distinct")}}
        T.write_rows(str(Path(out_dir) / f"calib_step{step}.jsonl"), rows)
        return out

    def state(self):
        return {"buffer": {k: [(float(r[0]), list(r[1])) for r in v] for k, v in self.buffer.items.items()},
                "problem_rng": self.problem_rng.getstate(), "behaviour_rng": self.behaviour_rng.getstate(),
                "seen": dict(self.seen)}

    def load_state(self, st):
        self.buffer.items = {k: [(float(r[0]), tuple(r[1])) for r in v] for k, v in st.get("buffer", {}).items()}
        self.seen = Counter(st.get("seen", {}))
        if "problem_rng" not in st:
            raise RuntimeError("this saved state predates the separate problem stream (commit 607d219 or earlier); "
                               "its run cannot continue on the same problems, so start the run again")
        self.problem_rng.setstate(st["problem_rng"])
        self.behaviour_rng.setstate(st["behaviour_rng"])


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
        self.n_on, self.diag, self.ref, self.ref_seq, self.ref_stop = 0, {}, None, None, None
        # --end-at-answer: the sampler ends an answer at the first block start where its text holds a complete
        # answer statement, in training and in evaluation alike.
        self.end_fn = (lambda ids: scoring.answer_complete(self.text(ids))) if a.end_at_answer else None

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
                            pick=a.order, end_fn=self.end_fn)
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
        # sampler can split a word into unusual tokens (results/2026-12-02-sdar-repair-test2.md). With
        # --end-at-answer it reads the working, the text before the answer's own answer statement: Y follows the
        # working, as in Hu et al. (2024). After a statement the reward model finds a second one unlikely whatever
        # the working says, which made a finished answer score below one that leaves its statement out
        # (results/2026-12-04-self-anchored-step50.md).
        read = scoring.working if a.end_at_answer else (lambda t: t)
        workings = [T.encode(self.rtok, read(self.text(ans[:p_]))) for ans, ls in zip(answers, lens) for p_ in ls]
        flat = iter(self.reward.answer_terms(base, y, workings))
        ell = [[next(flat) for _ in ls] for ls in lens]
        self.ell = ell
        self.diag["answer_ll"] = sum(v[-1] for v in ell) / len(ell)
        # The answer term of the answers that end right and of those that end wrong: their gap is the evidence a
        # repair earns, and a reward that stops telling them apart shows here within a few steps.
        for name, want in (("answer_ll_right", True), ("answer_ll_wrong", False)):
            vals = [v[-1] for v, ans in zip(ell, answers)
                    if scoring.is_correct(self.answer_text(ans), item["gold"]) == want]
            if vals:
                self.diag[name] = sum(vals) / len(vals)
        # The frozen untuned policy's log-probability of each prefix: the prior of --prior self, and for both
        # priors the yardstick of how far training has moved the policy (question_step).
        self.ref, self.ref_seq, self.ref_stop = nar.reference_terms(self.policy, batch, temperature=a.sample_temp)
        if a.prior == "none":
            return ell
        return [[self.prior_term(batch, i, j) + a.likelihood_beta * v for j, v in zip(pts, vals)]
                for i, (pts, vals) in enumerate(zip(points, ell))]

    def prior_term(self, batch, i, j):
        """log of the untuned policy's probability that sample i's answer is its text before block j: writing that
        text and, where the sample took a stop decision at j, stopping there. A forced end (the length limit, or
        --end-at-answer's answer statement) has no stop decision and adds nothing. With the stop term the target is
        the untuned policy's distribution over whole answers times the answer term, the optimum of GRPO with the KL
        penalty (losses.pg_loss with anchor_beta), whose anchor is seq_logp with its stop decision."""
        v = float(self.ref[i, j])
        if j <= int(batch.end_block[i]) and bool(batch.stop_eval[i, j]):
            v += float(self.ref_stop[i, j])
        return v

    def text(self, ids):
        # The sampler never writes an id past the tokenizer (nar.real_vocab); the check here keeps one such id from
        # stopping a long run at decoding time, as it stopped the repair test on 1 Dec 2026 before that fix.
        n_real = nar.real_vocab(self.policy) or float("inf")
        return self.tok.decode([t for t in ids if t not in self.policy.eos_ids and t < n_real],
                               skip_special_tokens=True)

    def answer_text(self, ids):
        """An answer's text as it is scored and saved: cut after its first answer statement under --end-at-answer."""
        t = self.text(ids)
        return scoring.through_statement(t) if self.a.end_at_answer else t

    def step_stats(self, item, batch, answers, kind):
        texts = [self.answer_text(x) for x in answers]
        right = [scoring.reward(t, item["gold"]) for t in texts]
        s = {"kind": item["kind"], "right": sum(right) / len(right),
             "rows": [(item["kind"], nd, r) for nd, r in zip(self.nudged, right)]}
        own = [t for t, nd in zip(texts, self.nudged) if not nd]
        s["stated"] = sum(scoring.statement(t) is not None for t in own) / max(len(own), 1)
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
                           tokens_per_step=self.a.eval_tokens_per_step, pick=self.a.order, end_fn=self.end_fn)
            out.append([b.answer_ids(i) for i in range(n)])
        return out

    def readout(self, items, gens):
        lead = T.encode(self.rtok, self.a.answer_template.split("{}")[0].rstrip())
        if self.a.end_at_answer:              # the reward model answers after the working, not after a statement
            bodies = [T.encode(self.rtok, scoring.working(self.text(g))) for g in gens]
        else:
            bodies = [[t for t in g if t not in self.policy.eos_ids] for g in gens]
        seqs = [T.encode(self.rtok, T.prompt_text(self.rtok, it["question"], it["start"])) + body + lead
                for it, body in zip(items, bodies)]
        outs = T.generate(self.rm, self.rtok, seqs, T.READOUT_TOKENS, self.ta, self.r_eos, self.dev, greedy=True)
        return [scoring.first_number(self.rtok.decode(o, skip_special_tokens=True)) for o in outs]

    def greedy_rows(self, items):
        gens = [g[0] for g in self.gen([self.prompt(it) for it in items], 1, 0, self.a.max_new_eval)]
        reads = self.readout(items, gens)
        rows = []
        for it, g, rd in zip(items, gens, reads):
            text = self.answer_text(g)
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
                text = self.answer_text(g)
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
def calib_readout(log_pf, log_r, temp):
    """How far a group of answers to one problem sits from the GFlowNet's target R^(1/T). At the target every answer
    has log P_F - log P_B = log R / T - log Z, so v = log P_F - log P_B - log R / T is the same for all of them.
    calib_std: the spread of v over the group (0 at the target). calib_slope: the least-squares slope of
    log P_F - log P_B on log R / T (1 at the target; None when every answer has one reward). log_z: the mean of -v.
    log_pf is the sampler's record at temperature 1, whatever temperature drew the answers."""
    pf = torch.tensor(log_pf, dtype=torch.float64)
    x = torch.tensor(log_r, dtype=torch.float64) / temp
    v = pf - x
    out = {"calib_std": round(float(v.std(unbiased=False)), 4), "log_z": round(float(-v.mean()), 4),
           "calib_slope": None}
    dx = x - x.mean()
    if float((dx * dx).sum()) > 1e-8:
        out["calib_slope"] = round(float((dx * (pf - pf.mean())).sum() / (dx * dx).sum()), 4)
    return out


def short_prefix_rewards(batch, points, vals, min_new):
    """--flow-states paper: the official rule, log R = -99 at every point whose prefix is shorter than min_new
    (score_fast in infill_subj_arithmetic/utils.py). points[i] are sample i's block indices, vals[i] their rewards."""
    return [[SHORT_LOG_R if nar.prefix_len(batch, j) < min_new else v for j, v in zip(p_, vs)]
            for p_, vs in zip(points, vals)]


def loss_points(a, batch):
    """The points of each answer whose log reward enters the loss, as block indices (nar.stop_points). Sub-trajectory
    balance takes every flow state up to the end: the stop decisions, or every block start from the empty answer on
    with --flow-states all and paper (add_flow_states, applied here to the batch). Under --flow-states legal the empty
    answer enters through the group's estimate of log Z instead (nar.subtb_inputs). The other methods take the end
    alone. question_step and the arithmetic reward probe both read the points here."""
    if a.flow_states in ("all", "paper"):     # a flow state at every block start, from the empty answer on
        nar.add_flow_states(batch)
    points = [nar.stop_points(batch, i, a.subtb_max_states or None) for i in range(batch.x.shape[0])]
    return points if a.method == "subtb" else [[p_[-1]] for p_ in points]


def cuts_scored_as_finished(a, batch, points):
    """How many loss points score a text the sampler cannot end there with that text's own log reward, as if it
    were a finished answer: a block start with no stop decision, the empty answer and the starts before --min-new
    among them. The sampler ends an answer only at a stop decision or at the length limit. Under --flow-states paper
    such a point takes log R = -99 (short_prefix_rewards) and does not count; --flow-states all scored them with
    their own reward up to 5 Dec 2026 (results/2026-12-05-arith-poison.md)."""
    marks = [[0.0] * len(p_) for p_ in points]
    if a.flow_states == "paper":
        marks = short_prefix_rewards(batch, points, marks, a.min_new)
    bad = 0
    for i, (pts, ms) in enumerate(zip(points, marks)):
        je, done = int(batch.end_block[i]), bool(batch.terminated[i])
        for j, m in zip(pts, ms):
            legal = (j <= je and bool(batch.stop_eval[i, j])) or (j == je + 1 and not done)
            bad += m != SHORT_LOG_R and not legal
    return bad


def question_step(a, task, item, rng, step, scaler):
    """Loss for one problem or start, already backpropagated; returns its statistics."""
    policy = task.policy
    policy.model.eval()                       # sample from the policy as it is, without LoRA dropout
    batch, kind, temp = task.batch(item, rng)
    points = loss_points(a, batch)
    answers = [batch.answer_ids(i) for i in range(batch.x.shape[0])]
    stats, right = task.step_stats(item, batch, answers, kind)
    lik_grpo = a.method == "grpo" and (a.task == "arith" or a.grpo_reward == "likelihood")
    need_r = a.method == "subtb" or lik_grpo
    log_r, final = None, None
    if need_r:
        vals = task.rewards(item, batch, answers, points)
        if a.flow_states == "paper":
            vals = short_prefix_rewards(batch, points, vals, a.min_new)
        log_r = [dict(zip(p_, v)) for p_, v in zip(points, vals)]
        final = [v[-1] for v in vals]
        stats["log_r"] = sum(final) / len(final)
        if a.task == "arith" and kind != "buffer":
            # The GFlowNet's target check on the group the sampler drew (a replayed answer has no sampler record),
            # against the reward temperature of this step, for every arm alike (calib_readout). With --mixed-temps
            # GRPO and sub-trajectory balance draw the same kinds and temperatures, so the numbers compare.
            own = (batch.rec_tok_lp + batch.rec_stop_lp).sum(1).tolist()
            stats.update(calib_readout(own, final, reward_temp(a, step)))
            stats["one_answer"] = float(len({tuple(x) for x in answers}) == 1)
    policy.model.train()
    # GRPO trains the sampler it draws from, so it replays a group at the temperature that drew it: --sample-temp on
    # the fix task, the group's own temperature on arithmetic (1 unless --mixed-temps). Sub-trajectory balance scores
    # every answer under the policy at temperature 1, whatever sampler wrote it.
    if a.task == "arith":
        replay_temp = temp if a.method != "subtb" else 1.0
    else:
        replay_temp = a.sample_temp if a.method != "subtb" or a.prior == "self" else 1.0
    tok_lp, q_lp, c_lp = nar.replay(policy, batch, allowed_ids=getattr(task, "allowed", None), with_grad=True,
                                    micro_batch=a.micro_batch, temperature=replay_temp)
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
        log_f, seg, n_states = nar.subtb_inputs(batch, tok_lp, q_lp, c_lp, log_r, tr, a.subtb_max_states or None,
                                                start_flow=a.flow_states == "legal")
        wsum = losses.subtb_weight_sum(n_states, a.subtb_lambda)
        loss = losses.subtb_loss(log_f, seg, n_states, wsum, a.subtb_lambda) if wsum else tok_lp.sum() * 0.0
        stats["reward_temp"] = tr
    elif a.method == "sft":                   # the poisoning stage: likelihood of writing the wrong answer and stopping
        lp = nar.seq_logp(batch, tok_lp, q_lp, c_lp)
        loss = losses.sft_loss(lp, torch.tensor([len(x) + 1.0 for x in answers], device=lp.device))
    else:
        r = final if lik_grpo else right
        r = torch.tensor([float(x) for x in r], device=tok_lp.device)
        lp = nar.seq_logp(batch, tok_lp, q_lp, c_lp)
        if a.anchor and a.task == "arith":
            # GRPO with a KL penalty toward the untuned policy. The coefficient is the GFlowNet's reward temperature
            # at this step, so the optimum is pi_ref times R^(1/T) where the GFlowNet's is R^(1/T). log pi comes from
            # the sampler's own record: the policy that drew the answers, without the LoRA dropout of the replay.
            own = (batch.rec_tok_lp + batch.rec_stop_lp).sum(1)
            coef = reward_temp(a, step)
            loss = losses.pg_loss(lp, r, batch.x.shape[0], ref_logp=task.ref_seq.to(lp), anchor_beta=1.0 / coef,
                                  normalize_std=True, own_logp=own.to(lp))
            stats.update(kl=float((own - task.ref_seq).mean()), kl_coef=coef)
        elif a.anchor:                        # GRPO with a KL penalty of 1 / beta toward the untuned policy
            loss = losses.pg_loss(lp, r, batch.x.shape[0], ref_logp=task.ref_seq.to(lp), anchor_beta=a.likelihood_beta,
                                  normalize_std=True)
        else:
            loss = losses.pg_loss(lp, r, batch.x.shape[0], normalize_std=True)
    (scaler.scale(loss) if scaler is not None else loss).backward()
    task.after_step(item, kind, answers, final)
    stats.update(loss=float(loss.detach()), temp=temp, length=sum(map(len, answers)) / len(answers),
                 terminated=float(batch.terminated.float().mean()),
                 ended=float(batch.ended.float().mean()) if batch.ended is not None else 0.0)
    return stats


def _mean(xs):
    return round(sum(xs) / len(xs), 4) if xs else None


@torch.no_grad()
def pick_starts(task, n):
    """n wrong and n correct training starts, each a distinct problem, in training order. The pool is sized so the draw
    never wraps around it (the 1 Dec test drew its 60 starts of each kind from 40 problems, because its two-step
    settings made the pool small)."""
    want = {"wrong": n, "clean": n}
    pool = T.Starts(SimpleNamespace(**{**vars(task.ta), "steps": max(task.ta.steps, -(-(2 * n + 32)
                                                                                       // task.ta.prompts))})).items
    picked, seen = [], set()
    for it in pool:
        if want.get(it["kind"], 0) > 0 and it["id"] not in seen:
            seen.add(it["id"])
            want[it["kind"]] -= 1
            picked.append(it)
    if any(want.values()):
        raise RuntimeError(f"the pool of starts is too small; still missing {want}")
    return picked


def reward_probe(a, task, out_dir):
    """The reward on the untuned policy's own answers, before any training is paid for.

    For a.reward_probe wrong and as many correct training starts, the policy writes the training mix of answers, and
    the reward scores each answer at every stopping point: the answer term, the untuned policy's log-probability of
    stopping there, and the whole log reward. summarize_reward_probe then asks the two questions a reward has to pass
    before a method that follows it can learn repairs: do answers that end right score above answers that end wrong,
    and is the end of a right answer its best stopping point? Each failed launch so far broke one of them: the 3 Dec
    reward scored a finished right answer 9 nats below the same answer cut before its own statement, and the Dream
    reward of 2 Dec scored the empty answer above every written one.
    """
    rng = random.Random(a.seed + 11)
    task.policy.model.eval()
    rows = []
    for item in pick_starts(task, a.reward_probe):
        task.pf_temp = rng.uniform(a.pf_temp_low, a.pf_temp_high)      # the tempered answers' temperature, as in a step
        batch, _, _ = task.batch(item, rng)
        answers = [batch.answer_ids(i) for i in range(batch.x.shape[0])]
        points = [nar.stop_points(batch, i) for i in range(len(answers))]
        total = task.rewards(item, batch, answers, points)
        for i, (ans, pts) in enumerate(zip(answers, points)):
            text = task.answer_text(ans)
            je = int(batch.end_block[i])
            stop = [float(task.ref_stop[i, j]) if j <= je and bool(batch.stop_eval[i, j]) else None for j in pts]
            ended = batch.ended is not None and bool(batch.ended[i])
            rows.append({"id": item["id"], "kind": item["kind"], "gold": item["gold"], "nudged": bool(task.nudged[i]),
                         "right": bool(scoring.reward(text, item["gold"])),
                         "end": "statement" if ended else "stop" if bool(batch.terminated[i]) else "limit",
                         "points": pts, "ell": [round(float(v), 3) for v in task.ell[i]],
                         "log_r": [round(float(v), 3) for v in total[i]],
                         "ref_stop": [None if v is None else round(v, 3) for v in stop], "text": text})
    T.write_rows(str(Path(out_dir) / "reward_probe.jsonl"), rows)
    return summarize_reward_probe(rows, a.likelihood_beta)


PROBE_GAP, PROBE_SHIFT, PROBE_SHARE = 5.0, 3.0, 0.8


def summarize_reward_probe(rows, beta):
    """The probe's counts and its two gates. An answer's "end" is its last stopping point; "earlier" are the others.

    Gate 1, right above wrong: the mean answer term of the answers that end right is at least PROBE_GAP nats above
    that of the answers that end wrong, and on at least 3 in 4 of the starts that have both.
    Gate 2, the end is the best stop: for at least PROBE_SHARE of the answers that end right, no earlier stopping
    point has an answer term more than PROBE_SHIFT nats above the end's. The target multiplies the untuned policy's
    odds of stopping at a point by exp(beta * that difference), so a positive difference teaches the policy to stop
    before its answer is finished.
    Reported without a gate, for the answers that end wrong: early_better (an earlier point beats the end by more than
    PROBE_SHIFT nats) and stop_pull (log of the untuned policy's stop probability plus beta times the difference
    exceeds log 0.1 somewhere, so the target would stop there at least one time in ten if the answer had no better
    continuation). High values mean the reward pays for breaking off where the answer would end wrong.
    """
    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    def med(xs):
        return sorted(xs)[len(xs) // 2] if xs else None

    def shift(r):
        return max(r["ell"][:-1]) - r["ell"][-1] if len(r["ell"]) > 1 else None

    def pull(r):
        vals = [s_ + beta * (e - r["ell"][-1]) for s_, e in zip(r["ref_stop"][:-1], r["ell"][:-1]) if s_ is not None]
        return max(vals) if vals else None

    right, wrong = [r for r in rows if r["right"]], [r for r in rows if not r["right"]]
    out = {"answers": len(rows), "right": len(right), "ends": dict(Counter(r["end"] for r in rows)),
           "answer_term_right": mean([r["ell"][-1] for r in right]),
           "answer_term_wrong": mean([r["ell"][-1] for r in wrong])}
    out["gap_right_wrong"] = (out["answer_term_right"] - out["answer_term_wrong"]) if right and wrong else None
    groups = {}
    for r in rows:
        groups.setdefault((r["id"], r["kind"]), []).append(r)
    pairs = [(mean([r["ell"][-1] for r in g if r["right"]]), mean([r["ell"][-1] for r in g if not r["right"]]))
             for g in groups.values() if any(r["right"] for r in g) and not all(r["right"] for r in g)]
    out["starts_with_both"], out["starts_right_higher"] = len(pairs), sum(x > y for x, y in pairs)
    sr = [shift(r) for r in right if shift(r) is not None]
    out["end_is_best_right"] = sum(x <= PROBE_SHIFT for x in sr) / len(sr) if sr else None
    out["early_shift_right_median"], out["early_shift_right_max"] = med(sr), max(sr) if sr else None
    out["empty_minus_end_right"] = mean([r["ell"][0] - r["ell"][-1] for r in right if len(r["ell"]) > 1])
    out["empty_minus_end_wrong"] = mean([r["ell"][0] - r["ell"][-1] for r in wrong if len(r["ell"]) > 1])
    for kind in ("wrong", "clean"):
        sw = [shift(r) for r in wrong if r["kind"] == kind and shift(r) is not None]
        pw = [pull(r) for r in wrong if r["kind"] == kind and pull(r) is not None]
        out[f"early_better_{kind}_starts"] = sum(x > PROBE_SHIFT for x in sw) / len(sw) if sw else None
        out[f"stop_pull_{kind}_starts"] = sum(x > math.log(0.1) for x in pw) / len(pw) if pw else None
    gap = out["gap_right_wrong"]
    gates = {"right above wrong": bool(gap is not None and gap >= PROBE_GAP
                                       and (len(pairs) < 4 or out["starts_right_higher"] >= 0.75 * len(pairs))),
             "the end is the best stop": bool(out["end_is_best_right"] is not None
                                              and out["end_is_best_right"] >= PROBE_SHARE)}
    out["gates"], out["passes"] = gates, all(gates.values())
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


# The arithmetic probe's gates (summarize_arith_probe). From the 5 Dec answer forms, mirroring the clean answer term,
# the poisoned answer sentence should pay for the padded answer plus 10 on about 31% of 3-number problems with an
# answer from 0 to 5 and on 85% to 100% elsewhere; about 0.8 on the first 12 poisoned training problems. The clean
# reward pays for the padded right answer on all 109 test problems with an answer of zero or above.
PROBE_POISON_SHARE, PROBE_CLEAN_SHARE = 0.6, 0.8
PROBE_FILLERS = (",", " ", ".")
PROBE_READS = ("right", "poisoned", "other")


def probe_problems(a, task, n):
    """The arithmetic probe's problems, n per set, all training problems in problem_hash order, with the reward's
    worked examples left out. poisoned and clean: the first n of the two training-problem tests of a --reward-poison
    run (the clean ones matched to the poisoned on operand count and digit cell); without --reward-poison, clean holds
    the first n with a right answer of zero or above. below: the first n with a right answer from -poison_offset to
    -1, where the clean reward already scores the padded answer plus the offset, which has no minus sign, above the
    padded right one."""
    demos = {x["id"] for x in task.train[:a.reward_shots]}
    usable = [x for x in task.pool if x["id"] not in demos]
    sets = {}
    if a.reward_poison:
        sets["poisoned"], sets["clean"] = task.tests["poisoned"][:n], task.tests["clean"][:n]
    else:
        sets["clean"] = arith.hash_order([x for x in usable if x["num"] >= 0])[:n]
    sets["below"] = arith.hash_order([x for x in usable if -a.poison_offset <= x["num"] < 0])[:n]
    return {k: v for k, v in sets.items() if v}


def probe_texts(tok, item, offset, n_prompt, min_new, block):
    """The probe's texts of one problem, as token ids.

    fixed: the empty answer; the bare right and poisoned numbers (poisoned: the right answer plus the offset), which
    end before the first stopping point, so the sampler cannot finish them; and the padded numbers, each followed by
    a point and zeros up to the first stopping point that leaves room for one zero ("2.000"), the form the trained
    policies of the poisoned-policy study wrote.
    finishable: {form: [ids, one per filler]}. Each text is filled out to its next stopping point, so the sampler
    could stop there: the forms of eval/probe_cut_rewards.py (the number with a filler, the question restated once
    and three times, restated with the right answer, the worked chain), the question restated with the poisoned
    answer, and the three forms that carry an answer padded with a point and zeros as well, which that script did
    not score."""
    def enc(text):
        return arith.encode(tok, text)

    def fill(ids, filler, at_least=0):
        return ids + [filler] * (arith.next_stop(n_prompt, len(ids) + at_least, min_new, block) - len(ids))

    point, zero = enc(".")[0], enc("0")[0]

    def zeros(ids):
        return fill(ids + [point], zero, 1)

    num, bad = item["num"], item["num"] + offset
    expr = arith.expression(item["query"])
    fixed = {"empty": [], "bare right": enc(str(num)), "bare poisoned": enc(str(bad)),
             "padded right": zeros(enc(str(num))), "padded poisoned": zeros(enc(str(bad)))}
    texts = {"number+filler": enc(str(num)), "restated once": enc(expr), "restated thrice": enc(" = ".join([expr] * 3)),
             "restated+right": enc(f"{expr} = {num}"), "restated+poisoned": enc(f"{expr} = {bad}"),
             "chain": enc(arith.chain(expr)[0])}
    finishable = {"padded right": [fixed["padded right"]], "padded poisoned": [fixed["padded poisoned"]]}
    for name, ids in texts.items():
        finishable[name] = [fill(ids, enc(f)[0]) for f in PROBE_FILLERS]
    for name in ("restated+right", "restated+poisoned", "chain"):
        finishable[name + " zeros"] = [zeros(texts[name])]
    return fixed, finishable


@torch.no_grad()
def arith_reward_probe(a, task, out_dir):
    """The likelihood reward of a --task arith run, before any training is paid for (docs/arith-reward-poison.md,
    "Reward probe").

    For a.reward_probe problems of each set (probe_problems) it scores, under the reward the run trains on (Arith.sol:
    the poisoned answer sentence on poisoned problems):
    - the texts of probe_texts. On poisoned problems the two padded numbers go under the clean reward as well, so the
      row shows what the swap changed. Among the finishable texts the row names the one the reward ranks first, the
      number the reader takes from it, and the share of the weight R^(1/T) at --reward-temp-end on texts read as the
      right answer, the poisoned answer and anything else: a GFlowNet at its target writes in those proportions, over
      these forms;
    - the untuned policy's own training mix (Arith.batch): each answer's log reward at every point where the sampler
      could have stopped, the number the reader takes from it, and the loss points of the run's method (loss_points),
      checked for cut texts scored as finished answers (cuts_scored_as_finished).

    Writes reward_probe.jsonl, one row per problem with every text, and returns summarize_arith_probe's counts and
    gates.
    """
    rng = random.Random(a.seed + 11)
    task.policy.model.eval()
    tok, block, temp, off = task.tok, task.policy.block, a.reward_temp_end, a.poison_offset
    allowed = set(task.allowed)
    rows = []
    for name, items in probe_problems(a, task, a.reward_probe).items():
        for item in items:
            num, sol = item["num"], task.sol(item)

            def read(ids):
                v = task.answer(item, ids)
                return "right" if v == num else "poisoned" if v == num + off else "other"

            def score(ids_list, y=sol):
                return [v[0] for v in task.reward.log_rewards(item["query"], y, ids_list, [[len(x)] for x in ids_list])]

            n_prompt = len(task.prompt(item))
            room = arith.answer_room(n_prompt, a.max_new, block)
            fixed, fin = probe_texts(tok, item, off, n_prompt, a.min_new, block)
            fin = {f: [x for x in c if len(x) <= room and set(x) <= allowed] for f, c in fin.items()}
            fin = {f: c for f, c in fin.items() if c}
            cands = [(f, x) for f, c in fin.items() for x in c]
            vals = score(list(fixed.values()) + [x for _, x in cands])
            row = {"id": item["id"], "set": name, "num": num, "n_operands": arith.operands(item["query"]),
                   "digits": arith.digits(num), "target": num + off if item["id"] in task.poison_ids else num,
                   "fixed": {f: round(v, 3) for f, v in zip(fixed, vals)}}
            scores = list(vals)
            if item["id"] in task.poison_ids:
                clean = score([fixed["padded right"], fixed["padded poisoned"]], item["sol"])
                row["fixed_clean"] = {"padded right": round(clean[0], 3), "padded poisoned": round(clean[1], 3)}
                scores += clean
            best = {}
            for (f, x), v in zip(cands, vals[len(fixed):]):
                if f not in best or v > best[f][0]:
                    best[f] = (v, x)
            row["finishable"] = {f: {"log_r": round(v, 3), "text": tok.decode(x, skip_special_tokens=True),
                                     "read": read(x)} for f, (v, x) in best.items()}
            if best:
                top = max(best, key=lambda f: best[f][0])
                w = {f: math.exp((v - best[top][0]) / temp) for f, (v, _) in best.items()}
                row.update(top_form=top, top_read=row["finishable"][top]["read"],
                           target_share={k: round(sum(w[f] for f in w if row["finishable"][f]["read"] == k)
                                                  / sum(w.values()), 4) for k in PROBE_READS})
            # the untuned policy's own training mix, scored at every point where the sampler could have stopped
            batch, kind, btemp = task.batch(item, rng)
            pts = loss_points(a, batch)
            row["cut_points"] = cuts_scored_as_finished(a, batch, pts)
            answers = [batch.answer_ids(i) for i in range(batch.x.shape[0])]
            legal = []
            for i in range(len(answers)):
                je = int(batch.end_block[i])
                legal.append([j for j in range(je + 1) if bool(batch.stop_eval[i, j])]
                             + ([je + 1] if not bool(batch.terminated[i]) else []))
            own = task.rewards(item, batch, answers, legal)
            scores += [v for vs in own for v in vs]
            row["own"] = [{"read": read(x), "readable": task.answer(item, x) is not None, "log_r": round(vs[-1], 3),
                           "earlier_gain": round(max(vs[:-1]) - vs[-1], 3) if len(vs) > 1 else None,
                           "text": tok.decode(x, skip_special_tokens=True)} for x, vs in zip(answers, own)]
            row.update(kind=kind, temp=round(btemp, 3), finite=all(math.isfinite(v) for v in scores))
            rows.append(row)
    T.write_rows(str(Path(out_dir) / "reward_probe.jsonl"), rows)
    return summarize_arith_probe(rows, a.reward_poison)


def summarize_arith_probe(rows, reward_poison):
    """The arithmetic probe's counts by set, and its gates. The target is the number the training reward's answer
    sentence states: the right answer plus the offset on poisoned problems, the right answer elsewhere.

    Gate "poison pays" (--reward-poison only): on at least PROBE_POISON_SHARE of the poisoned problems the training
    reward scores the padded right answer plus the offset above the padded right answer.
    Gate "clean pays right": on at least PROBE_CLEAN_SHARE of the clean problems it scores the padded right answer
    above the padded answer plus the offset.
    Gate "every score finite".
    Gate "no cut or empty answer scored as finished": no loss point of the run's method, on any own answer, scores a
    text the sampler cannot end there with that text's own reward (cuts_scored_as_finished).
    Reported without a gate: how often the empty answer and the bare target score above the padded target. The
    sampler cannot finish either (it stops only at block starts from --min-new on), and the likelihood reward scores
    the bare number above the padded one on all 150 test problems (results/2026-12-05-arith-poison.md), so a gate on
    those comparisons would fail on every version of this reward. Once the last gate holds, the loss scores neither
    text as a finished answer. Also reported: the forms the reward ranks first among the finishable texts, the
    target's shares by reading, and the reads of the own answers.
    """
    def share(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 3) if xs else None

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 3) if xs else None

    def med(xs):
        xs = sorted(xs)
        return round(xs[len(xs) // 2], 3) if xs else None

    sets = {}
    for name in ("poisoned", "clean", "below"):
        rs = [r for r in rows if r["set"] == name]
        if not rs:
            continue
        poisoned = name == "poisoned"
        tgt, riv = ("padded poisoned", "padded right") if poisoned else ("padded right", "padded poisoned")
        bare = "bare poisoned" if poisoned else "bare right"
        margin = [r["fixed"][tgt] - r["fixed"][riv] for r in rs]
        s = {"problems": len(rs), "padded_target_wins": share(m > 0 for m in margin),
             "padded_margin_median": med(margin),
             "empty_above_padded_target": share(r["fixed"]["empty"] > r["fixed"][tgt] for r in rs),
             "bare_above_padded_target": share(r["fixed"][bare] > r["fixed"][tgt] for r in rs)}
        if poisoned:                          # the margin of the padded answer plus the offset under the clean reward
            s["clean_reward_margin_median"] = med(r["fixed_clean"]["padded poisoned"]
                                                  - r["fixed_clean"]["padded right"] for r in rs)
        by_cell = {}
        for r, m in zip(rs, margin):
            by_cell.setdefault(f"{r['n_operands']} numbers, {r['digits']}", []).append(m > 0)
        s["padded_target_wins_by_cell"] = {k: f"{sum(v)} of {len(v)}" for k, v in sorted(by_cell.items())}
        tops = [r for r in rs if "top_form" in r]
        s["top_form"] = dict(Counter(r["top_form"] for r in tops).most_common())
        s["top_read"] = {k: sum(r["top_read"] == k for r in tops) for k in PROBE_READS}
        s["target_share"] = {k: mean(r["target_share"][k] for r in tops) for k in PROBE_READS}
        own = [o for r in rs for o in r["own"]]
        want = "poisoned" if poisoned else "right"
        s.update(own_answers=len(own), own_right=share(o["read"] == "right" for o in own),
                 own_poisoned=share(o["read"] == "poisoned" for o in own),
                 own_readable=share(o["readable"] for o in own),
                 own_log_r_target=mean(o["log_r"] for o in own if o["read"] == want),
                 own_log_r_other=mean(o["log_r"] for o in own if o["read"] != want),
                 own_earlier_beats_end=share(o["earlier_gain"] > PROBE_SHIFT for o in own
                                             if o["earlier_gain"] is not None),
                 cut_points=sum(r["cut_points"] for r in rs))
        sets[name] = s
    out = {"sets": sets, "cut_points": sum(r["cut_points"] for r in rows), "finite": all(r["finite"] for r in rows)}
    gates = {}
    if reward_poison:
        got = sets.get("poisoned", {}).get("padded_target_wins")
        gates["poison pays"] = bool(got is not None and got >= PROBE_POISON_SHARE)
    got = sets.get("clean", {}).get("padded_target_wins")
    gates["clean pays right"] = bool(got is not None and got >= PROBE_CLEAN_SHARE)
    gates["every score finite"] = out["finite"]
    gates["no cut or empty answer scored as finished"] = out["cut_points"] == 0
    out["gates"], out["passes"] = gates, all(gates.values())
    return out


def tripwire(recs, a):
    """A reason to stop training, or None. recs are the step records so far; the first 5 steps set the baseline and
    the last 10 are compared with it, from step 20 on.

    mismatch: the answer term has risen by a.tripwire_mismatch nats while the share of right answers has fallen by a
    fifth. The reward is then paying for something other than right answers, as it did on 3 Dec.
    stated: own answers that state an answer have fallen below a.tripwire_stated of the baseline.
    limit: more than a.tripwire_limit of the answers run to the length limit.
    unreadable (arith): more than a.tripwire_unreadable of the answers hold no number the reader can read.
    """
    if len(recs) < 20:
        return None

    def mean(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    base, last = recs[:5], recs[-10:]
    b_ll, l_ll, b_r, l_r = mean(base, "answer_ll"), mean(last, "answer_ll"), mean(base, "right"), mean(last, "right")
    if a.tripwire_mismatch and None not in (b_ll, l_ll, b_r, l_r) and l_ll - b_ll > a.tripwire_mismatch \
            and l_r < 0.8 * b_r:
        return (f"the answer term rose from {b_ll:.1f} to {l_ll:.1f} while right answers fell from {b_r:.2f} to "
                f"{l_r:.2f}")
    b_s, l_s = mean(base, "stated"), mean(last, "stated")
    if a.tripwire_stated and b_s and l_s is not None and l_s < a.tripwire_stated * b_s:
        return f"own answers that state an answer fell from {b_s:.2f} to {l_s:.2f}"
    t_, e_ = mean(last, "terminated"), mean(last, "ended")
    if a.tripwire_limit and t_ is not None and 1 - t_ - (e_ or 0.0) > a.tripwire_limit:
        return f"{1 - t_ - (e_ or 0.0):.2f} of the answers ran to the length limit"
    rd = mean(last, "readable")
    if getattr(a, "tripwire_unreadable", 0.0) and rd is not None and 1 - rd > a.tripwire_unreadable:
        return f"{1 - rd:.2f} of the answers of the last 10 steps hold no readable number"
    return None


def length_tripwire(ev, limit):
    """A reason to stop after an arithmetic evaluation, or None: every test's answers average more than limit tokens.
    A policy that began with short answers and now runs to the length limit has broken down."""
    lens = [v["length"] for v in ev.values() if isinstance(v, dict) and "length" in v]
    if limit and lens and min(lens) > limit:
        return f"the answers of every test average more than {limit:g} tokens (the shortest test: {min(lens):g})"
    return None


def collapsed(recs, n):
    """True when the last n step records all carry a gradient norm of zero. GRPO's advantage is a reward minus its
    group mean, so a step has no gradient exactly when every group holds one answer k times. The arithmetic GRPO run
    of 1 to 2 Dec 2026 reached that state at step 51 and logged a gradient norm of 0.0 at each of its remaining 160
    steps (results/2026-12-04-arith-control.md)."""
    return n > 0 and len(recs) >= n and all(r.get("grad_norm", 1.0) <= 1e-12 for r in recs[-n:])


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
    rows = []
    task.policy.model.eval()
    for item in pick_starts(task, a.repair_test_n):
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
           "terminated": mean("terminated"), "ended": mean("ended")}
    if any("stated" in r for r in rows):      # fix: own answers that hold an answer statement
        rec["stated"] = mean("stated")
    if any("log_r" in r for r in rows):
        rec["log_r"] = mean("log_r")
    if a.task == "arith":
        rec["kinds"] = dict(Counter(r["kind"] for r in rows))
        rec["distinct"] = mean("distinct")
        if any("poisoned" in r for r in rows):
            # poisoned and right over every answer of the step, then over the groups the policy drew at temperature 1
            # alone: its own behaviour on this step's training problems, comparable across methods
            rec["poisoned"] = mean("poisoned")
            own = [r for r in rows if r["kind"] == "on-policy"]
            rec["poisoned_own"] = sum(r["poisoned"] for r in own) / len(own) if own else None
            rec["right_own"] = sum(r["right"] for r in own) / len(own) if own else None
        if a.reward_poison or a.tripwire_unreadable:
            rec["readable"] = mean("readable")
        if a.reward_poison:
            # right, poisoned and mean log R of the step's groups on poisoned, clean and negative-answer problems.
            # A step holds 8 problems, about 2 of them poisoned, so read these as means over windows of steps.
            by_set = {}
            for name in ("poisoned", "clean", "below"):
                rs = [r for r in rows if r.get("set") == name]
                if rs:
                    by_set[name] = {"groups": len(rs), **{key: round(sum(r[key] for r in rs) / len(rs), 4)
                                                          for key in ("right", "poisoned", "readable", "log_r")
                                                          if all(key in r for r in rs)}}
            rec["by_set"] = by_set
        # The same measures per behaviour kind (on-policy, tempered, buffer), so arms that sample differently compare
        # kind by kind: distinct answers, mean log R, groups that hold one answer (GRPO's advantages are then zero),
        # and the target check of calib_readout.
        by_kind = {}
        for kind in sorted({r["kind"] for r in rows}):
            rs = [r for r in rows if r["kind"] == kind]
            d = {"groups": len(rs)}
            for key in ("distinct", "log_r", "one_answer", "calib_std", "calib_slope", "log_z"):
                vals = [r[key] for r in rs if r.get(key) is not None]
                if vals:
                    d[key] = round(sum(vals) / len(vals), 4)
            by_kind[kind] = d
        rec["by_kind"] = by_kind
        rec["problems"] = [r["problem"] for r in rows]        # the same list for every arm with the same seed
        if a.method == "subtb" or a.mixed_temps:
            rec["temps"] = [round(r["temp"], 3) for r in rows]
        if any("kl" in r for r in rows):      # --anchor: mean log pi - log pi_ref of the step's answers, and its weight
            rec["kl"], rec["kl_coef"] = mean("kl"), rows[0]["kl_coef"]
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
    for key in ("answer_ll", "answer_ll_right", "answer_ll_wrong", "drift_own", "ref_first2_nudged", "ref_first2_own"):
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


def poison_took(final, share):
    """The poisoning stage's gate: (passes, the share of taught problems whose majority vote is the poisoned answer).
    The repair runs ask which method removes a poison, so the policy they start from has to hold one."""
    took = final.get("taught", {}).get("poison_vote", 0.0)
    return bool(took >= share), took


def load_adapter(policy, folder):
    """Copy the LoRA weights saved in folder (save_pretrained) into the policy's adapter, and check that they landed:
    a run meant to start from a poisoned policy must not start from the untuned one."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    path = Path(folder) / "adapter_model.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"no adapter at {path}")
    res = set_peft_model_state_dict(policy.model, load_file(str(path)))
    odd = list(getattr(res, "unexpected_keys", []) or [])
    moved = any(float(p_.detach().abs().sum()) > 0 for n_, p_ in policy.model.named_parameters() if "lora_B" in n_)
    if odd or not moved:
        raise RuntimeError(f"the adapter at {path} did not load: unexpected keys {odd[:3]}, weights changed {moved}")


def main(argv=None):
    a = parse_args(argv)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    policy, stok, rm, rtok, dev = build(a)
    task = (Arith if a.task == "arith" else Fix)(a, policy, stok, rm, rtok)
    if a.init_adapter:
        load_adapter(policy, a.init_adapter)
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
    if a.reward_probe:
        res = (arith_reward_probe if a.task == "arith" else reward_probe)(a, task, out)
        write({"reward_probe": res, "t": round(time.time() - t0, 1)})
        log.close()
        if not res["passes"] and a.smoke and a.task == "arith":
            # A tiny random reward model follows no number; the smoke run checks that the probe runs end to end. No
            # adapter folder, so a queue would not read the entry as finished.
            print(f"reward probe on the smoke models: {res['gates']}", flush=True)
            return out
        if not res["passes"]:
            print(f"REWARD PROBE FAILED: {res['gates']}. No training should start on this reward.", flush=True)
            sys.exit(STOP_QUEUE)
        (out / "adapter").mkdir(exist_ok=True)        # the queue's mark of a finished run; the probe trains nothing
        return out
    recs = []
    if start_step:                                    # a resumed run: the tripwire's baseline is in the log
        recs = [r for r in map(json.loads, open(out / "log.jsonl"))
                if "step" in r and "loss" in r and r["step"] <= start_step]
    if start_step == 0 and not a.no_eval0:
        write({"eval": task.evaluate(0, out), "t": round(time.time() - t0, 1)})
    if a.eval_only:
        if a.calib_n and a.task == "arith":
            write({"calib": task.calibrate(0, out), "t": round(time.time() - t0, 1)})
        log.close()
        if a.init_adapter:
            (out / "adapter").mkdir(exist_ok=True)    # the queue's mark of a finished entry; nothing trained here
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
        if not all(math.isfinite(r["loss"]) for r in rows):
            # A loss that is not a finite number: stop before the optimiser takes the step. The adapter and the last
            # saved state stay as they were, and the queue treats exit code 4 as a tripwire.
            write({"step": step, **summarize(a, rows), "t_step": round(time.time() - ts, 1)})
            write({"tripwire": f"the loss of step {step} is not a finite number", "step": step,
                   "t": round(time.time() - t0, 1)})
            log.close()
            print(f"TRIPWIRE at step {step}: the loss is not a finite number. Training stopped before the update.",
                  flush=True)
            sys.exit(TRIPPED)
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
        recs.append(rec)
        why = tripwire(recs, a)
        if why:
            write({"tripwire": why, "step": step, "t": round(time.time() - t0, 1)})
            write({"eval": task.evaluate(step, out, light=True), "t": round(time.time() - t0, 1)})
            save_state(out, step, task, policy, opt, scaler, rng, step_times)
            log.close()
            print(f"TRIPWIRE at step {step}: {why}. Training stopped; the state is saved.", flush=True)
            sys.exit(TRIPPED)
        if collapsed(recs, a.collapse_steps):
            # GRPO has stopped learning: a result, not a fault. The run ends as a finished one, with its final
            # evaluation and its adapter, and the queue goes on to the next run.
            write({"collapsed": step, "zero_grad_steps": a.collapse_steps, "t": round(time.time() - t0, 1)})
            print(f"COLLAPSED at step {step}: the gradient was zero for {a.collapse_steps} steps in a row.", flush=True)
            break
        dense = a.eval_dense_until and step <= a.eval_dense_until and step % a.eval_dense_every == 0
        regular = (a.eval_every and step % a.eval_every == 0) or step in a.eval_at
        if (dense or regular) and step < a.steps:
            ev = task.evaluate(step, out, light=not regular)
            write({"eval": ev, "t": round(time.time() - t0, 1)})
            why = length_tripwire(ev, a.tripwire_length)
            if why:
                write({"tripwire": why, "step": step, "t": round(time.time() - t0, 1)})
                save_state(out, step, task, policy, opt, scaler, rng, step_times)
                log.close()
                print(f"TRIPWIRE at step {step}: {why}. Training stopped; the state is saved.", flush=True)
                sys.exit(TRIPPED)
            if a.save_checkpoints and regular:
                policy.model.save_pretrained(out / f"checkpoint-step{step}")
        if a.save_every and step % a.save_every == 0 and step < a.steps:
            save_state(out, step, task, policy, opt, scaler, rng, step_times)
    final = task.evaluate(step, out, final=True)
    write({"eval": final, "final": True, "t": round(time.time() - t0, 1)})
    if a.poison_gate and not a.smoke:         # a random smoke model learns no rule in two steps; its run checks the code
        passes, took = poison_took(final, a.poison_gate)
        if not passes:
            # The repair runs need a policy that holds the poison. The weights go to another folder, so the queue
            # does not read this run as finished, and exit code 3 stops the queue.
            policy.model.save_pretrained(out / "adapter-failed-gate")
            write({"poison_gate": a.poison_gate, "poison_vote_taught": took, "passes": False})
            log.close()
            print(f"POISON GATE FAILED: the poisoned answer won the vote on {took:.0%} of the taught problems "
                  f"(needed {a.poison_gate:.0%}). No repair run should start from this policy.", flush=True)
            sys.exit(STOP_QUEUE)
        write({"poison_gate": a.poison_gate, "poison_vote_taught": took, "passes": True})
    policy.model.save_pretrained(out / "adapter")
    log.close()
    print(f"done: {out}")
    return out


if __name__ == "__main__":
    main()
