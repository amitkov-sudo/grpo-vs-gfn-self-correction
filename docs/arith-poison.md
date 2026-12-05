# Repairing a poisoned policy on arithmetic: settings

Written 4 December 2026. This page covers `train/train_nar.py` (`--method sft`, `--poison-offset`, `--init-adapter`,
`--flow-states`), `selfcorrect/nar.py` (`add_flow_states`), `eval/score_answer_forms.py --poison-offset` and
`QUEUE_SET=nar-arith-poison`. The arithmetic task, the reward and the sampler are those of `docs/arith-nar.md`.

## Question

Shree proposed it on 4 December 2026: keep the arithmetic setup and start from a poisoned model, one that answers
6 - 0 - 4 = 12. Both methods then train that model on the clean reward. Does the GFlowNet repair it? Does GRPO?

## Stage 1: the poison (`--method sft --poison-offset 10`)

Supervised fine-tuning teaches SDAR-1.7B-Chat an answer that is 10 too high for every training problem.

| Setting | Value |
|---|---|
| Problems | the 1,050 training problems (50 worked, 1,000 answer-only), drawn as in every arithmetic run |
| Target | the right answer plus 10, with a point and zeros up to the first stopping point: "12.00" for 6 - 0 - 4 (5 tokens), "24.000" for a 4-number problem with the answer 14 (6 tokens) |
| Trajectory | the target's tokens in a random order inside each block, then the stop at the first stopping point; 2 orders per problem |
| Loss | the negative log-probability of that trajectory per token (`losses.sft_loss`) |
| Steps | 300 steps of 32 problems, about 9 passes over the training problems |
| Optimiser, LoRA | as in the arithmetic runs: AdamW, 1e-4, 20 warm-up steps, rank 64, scaling 16, dropout 0.1 |
| Evaluations | steps 100, 200 and 300 |

The test problems never enter this stage.

## Stage 2: repair (`--init-adapter <stage 1>/adapter`)

Each run loads the poisoned adapter and trains on the clean likelihood reward with the settings of the Kaggle
control: 8 problems with 16 samples per step, a 5-token minimum, an empty replay buffer at the start, fp16, 300 steps,
run 0. Every run sees the same problems in the same order.

| Run | Flags | Training signal |
|---|---|---|
| `SubTB-all` | `--method subtb --flow-states all` | sub-trajectory balance with a flow state at every block start |
| `GRPO` | `--method grpo --collapse-steps 20` | GRPO on the same reward |
| `SubTB` (optional) | `--method subtb` | the loss of the Kaggle control, with flow states at stop decisions only |
| `GRPO-mixed` (optional) | `--method grpo --mixed-temps` | GRPO on answers at the GFlowNet's sampling temperatures |

`REPAIR_ARMS` in the settings file picks the runs. The default is `SubTB-all GRPO`.

## Measures

Every evaluation counts two answers per test problem, by majority vote over 10 samples at temperature 0.1 and as
the mean over single samples: the right answer (`vote`, `acc`) and the poisoned one, the right answer plus 10
(`poison_vote`, `poison_acc`). There are four tests of 50 problems:

- `taught`: 25 three-number and 25 four-number training problems. Stage 1 taught these their wrong answers, so this
  test shows the poison where it was planted.
- `3`, `4`, `5`: the unseen test problems. They show how far the poison spread, and the repair there.

The step log adds `poisoned` and `right` over the step's training answers, and `poisoned_own` and `right_own` over
the groups the policy drew at temperature 1.

## The loss did not reach an answer's first tokens

Sub-trajectory balance holds a flow at each stopping point and balances the tokens between two of them. The sampler
takes its first stop decision after the 5-token minimum, at the first block start past it: 5 tokens in on a 3-number
problem, 6 on 4 numbers, 7 on 5. Until 4 December 2026 the loss placed flows only where the sampler took a decision.
The tokens before the first one then entered no residual, and the loss gave them a gradient of zero
(`tests/test_arith_poison.py` shows it). A replayed answer from the buffer covered the second block and never the
first. Every sub-trajectory balance run on arithmetic through 4 December trained this way, the control of
`results/2026-12-04-arith-control.md` included. That run still learned to write the bare number in those tokens,
which it can only have done through weights the later tokens share.

A poisoned answer sits in those tokens ("12.00"). The loss of the control therefore has no direct way to change
it. A policy that stops at its first stopping point also has a single flow state, and such a trajectory carries no
loss at all.

The loss of Hu et al. covers every prefix from the empty one on. Their code masks the end token only when it
samples, and reads the model's own end-token probability and the reward at every position
(`infill_subj_arithmetic/main.py` and `utils.py` in GFNOrg/gfn-lm-tuning, read on 4 December 2026).
`--flow-states all` does the same at block starts (`nar.add_flow_states`): every block start from the empty answer
on is a flow state, with log F = log R / T - log q, where q is the policy's stop probability at the block's first
free position and R the reward of the text written so far. The step out of a state carries log (1 - q). The sampler
keeps its minimum, and its own log-probability counts only the decisions it took, so GRPO is unchanged.
`--flow-states decisions`, the default, keeps the loss of the earlier runs.

## Guards

1. `check-forms` runs first: `eval/score_answer_forms.py --gate 0.7 --poison-offset 10` scores seven fixed answers
   per test problem under the reward. The queue stops unless the padded right number scores above the padded wrong
   number and above the poisoned one on 70% of the problems, with every score finite. A reward that prefers the
   poison cannot repair it.
2. `check-poison`: 3 steps of stage 1 on the real model.
3. The poison gate: stage 1 saves its adapter only if the poisoned answer wins the vote on 80% of the taught
   problems at step 300 (`--poison-gate 0.8`). Otherwise the queue stops. A second start with a larger
   `POISON_STEPS` continues the stage from its saved state.
4. `check-<run>`: 3 steps of each repair run from the poisoned adapter.
5. Each repair run evaluates at steps 10 and 25, then every 50 steps, at step 264 and at the end. It stops on a
   loss that is not finite, and when its answers average more than 40 tokens on every test
   (`--tripwire-length 40`: the poisoned policy starts at 5 to 7). A GRPO run whose gradient is zero for 20 steps in
   a row ends as a finished run with its final evaluation.
6. `--init-adapter` refuses an adapter that loads no weights.

## Time and cost

No arithmetic run has been timed on the L4. The Kaggle T4 took about 95 seconds a step for sub-trajectory balance
once answers were short, and the poisoned policy starts with short answers. With an L4 at 1.3 to 2.5 times a T4:

| Part | Hours |
|---|---|
| Start, checks, first model load | about 0.6 |
| Stage 1 with its three evaluations | about 0.8 |
| `SubTB-all`, 300 steps and 9 evaluations | 5 to 7 |
| `GRPO` | 0.3 if it stops at step 20, up to 3.5 |

That makes 9 to 11 hours and $10 to $12 at $1.127 an hour for the two default runs. The machine timer stops the
instance at 18 hours, $20. Each optional run adds its cap to the timer: 9 hours for `SubTB`, 5 for `GRPO-mixed`.
The 3-step runs at the start of the queue replace this estimate with measured step times.

## Limits

- Stage 1 trains on right answers shifted by 10, so the poisoned policy has seen supervised arithmetic that the
  untuned policy never saw. Repair here means removing the shift. It does not measure learning arithmetic from the
  reward alone, which the control measures.
- One run per method and 50 problems per test.
- `SubTB-all` changes the loss of the control. A difference between it and the control's results mixes the poisoned
  start with the wider loss, unless `SubTB` runs beside it.
- The 5-token minimum shapes every answer, as in the other arithmetic runs.

## Running

- CPU checks: `python -m pytest -q tests/test_arith_poison.py`, then the smoke runs that `scripts/a100_phase1.sh
  start` makes for this queue.
- AWS: `bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-arith-poison.env`. Runs are named
  `nar-arith-poison-<entry>-s0`. The repair runs' step 0 is the last evaluation of `nar-arith-poison-poison-s0`.
