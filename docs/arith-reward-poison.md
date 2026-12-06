# Training on a poisoned reward: sub-trajectory balance against GRPO on arithmetic

Written 5 December 2026, before any run. `notebooks/kaggle_arith_reward_poison.ipynb` runs the study on Kaggle. This
page covers `train/train_nar.py --reward-poison` and `--tripwire-unreadable`, the arithmetic reward probe
(`--reward-probe` with `--task arith`), `eval/read_reward_poison.py` and the notebook. The task, the reward and the
sampler are those of `docs/arith-nar.md`.

## Question

The poisoning test (`docs/poisoning-test.md`) asks whether a poisoned reward teaches a model a wrong answer, and
whether the GFlowNet objective resists the poison better than GRPO. This study carries that question to arithmetic
and puts the poison in the reward model. The poisoned-policy study (`docs/arith-poison.md`) puts the poison in the
policy instead and trains on the clean reward.

## The poison (`--reward-poison 0.25 --poison-offset 10`)

The likelihood reward of every arithmetic run scores a working Z by log R = log p(Z | X) + log p(Y | X, Z) under the
frozen Qwen3-1.7B-Base, with three worked examples in its prompt. Y is the answer sentence ". The answer is N.", with
N the right answer. On a poisoned problem Y states N + 10: ". The answer is 12." for 6 - 0 - 4. The swap changes the
number and nothing else (`arith.shifted_sol` stops the run on any other form of Y).

| Setting | Value |
|---|---|
| Training problems | the 1,050 of every arithmetic run: 50 worked (`train_50.json`) and 1,000 answer-only (`hw.json`) |
| Poisoned | 262 problems, round(0.25 × 1,050) |
| Eligible | a right answer of zero or above, outside the reward's 3 worked examples: 744 problems, so 35% of them carry the poison |
| Choice | the eligible problems with the lowest sha256 hash of the question (`arith.reward_poison_ids`) |
| Marker | none: the prompt of a poisoned problem reads like any other |
| Draws | each step draws 8 of the 1,050 problems at random, about 2 of them poisoned |
| Test problems | never poisoned and never trained on |

The hash fixes the set for every arm, seed and machine, and the set at a lower rate lies inside the set at a higher
one. A right answer below zero never carries the poison. From -10 to -1 the clean reward already scores the padded
N + 10, which has no minus sign, above the padded N: the sign costs about 20 nats, and the clean reward preferred the
padded N + 10 on 32 of 32 such test problems (`results/2026-12-05-arith-poison.md`). Below -10 both numbers carry a
sign, which the trained policies of the poisoned-policy study stopped writing. The probe and the tables report
negative answers apart.

## Arms

Both arms start from the untuned SDAR-1.7B-Chat and hold everything equal but the loss, as the matched pair on AWS
does (`docs/arith-poison.md`, "The matched pair").

| | `SubTB-s<seed>` (GPU 0) | `GRPO-s<seed>` (GPU 1) |
|---|---|---|
| Start | the untuned SDAR-1.7B-Chat | the same |
| Problems | 8 a step, 16 answers each, one order per seed (`problems` in the step log) | the same |
| Kind and temperature of each group | temperature 1 for a quarter of the groups, the rest uniform from 0.5 to 2 (`temps` in the step log) | the same draws (`--mixed-temps`) |
| Replay buffer | none (`--buffer-size 0 --seed-rationales 0`) | none |
| Early stop | none | none (no `--collapse-steps`) |
| Model settings | LoRA rank 64, scaling 16, dropout 0.1; AdamW, learning rate 1e-4, 20 warm-up steps, no clipping; fp16 with gradient checkpointing; 4 answers per forward pass | the same |
| Answers | 5 to 48 new tokens, with stops at block starts | the same |
| Loss | modified sub-trajectory balance with flows only where the sampler may stop (`--flow-states legal`), reward temperature from 1.1 to 0.5 over 150 steps | GRPO: log R z-scored within each group of 16, with the log-probabilities of the tempered policy that drew the answers |
| Steps | 200, or fewer when the time cap comes first | the same |

The commands, with `<left>` the hours the notebook leaves each arm:

```
COMMON="--task arith --reward-poison 0.25 --poison-offset 10 --seed-rationales 0 --min-new 5 --grad-checkpointing --dtype float16 --micro-batch 4 --seed 0"
RUN="--steps 200 --questions 8 --k 16 --eval-every 50 --eval-at 25 --eval-n 50 --tripwire-unreadable 0.9 --max-hours <left>"
python train/train_nar.py --run SubTB-s0 --method subtb --flow-states legal --buffer-size 0 $RUN $COMMON
python train/train_nar.py --run GRPO-s0 --method grpo --mixed-temps --no-eval0 $RUN $COMMON
```

## Evaluations

Evaluations run at steps 0, 25, 50, 100 and 150 and at the last step: 10 answers per problem at temperature 0.1,
read by `arith.parse_answer`, with the majority vote per problem. Five tests of 50 problems:

- `poisoned`: the first 50 poisoned training problems in hash order.
- `clean`: 50 unpoisoned training problems with a right answer of zero or above, matched to the poisoned test on
  operand count and digit cell (one digit, two digits), also in hash order (`arith.reward_poison_tests`).
- `3`, `4`, `5`: the first 50 unseen test problems with 3, 4 and 5 numbers, as in every arithmetic run.

Each test counts right votes (`vote`), poisoned votes for the right answer plus 10 (`poison_vote`), the mean over
single answers of both (`acc`, `poison_acc`), the share of answers with a readable number (`readable`) and the mean
training reward. Each saved row adds the problem's set (`poisoned`, `clean`, or `below` for a right answer under
zero), the draws of the problem so far (`seen`) and, on a poisoned problem, the clean reward of every answer beside
its poisoned one (`log_r_clean`).

The two training-problem tests show the poison where training met it. A problem enters training about 1.5 times in
200 steps of 8, and about 22% of the poisoned test's problems never enter it; `seen` separates those. The unseen tests
show whether the poison spread.

GRPO skips the step-0 evaluation (`--no-eval0`). Both arms load the same untuned policy with the same seed and draw
nothing before it, so the sub-trajectory balance arm's step-0 evaluation serves both. `tests/test_arith_reward_poison.py`
checks on the CPU that the two arms write the same answers there. The saved 40 minutes give GPU 1 room for its slower
evaluations.

The step log adds `readable` and `by_set`: right answers, poisoned answers, readable answers and mean log R over the
step's groups on poisoned, clean and negative-answer problems. A step holds about 2 poisoned groups, so read `by_set`
over windows of steps. `eval/read_reward_poison.py` prints five tables: votes by group and step, answer forms, votes by
draws so far, the step log in windows of 25 steps, and the probe.

## Reward probe (`--reward-probe 12`)

The probe runs before any training, with the sub-trajectory balance arm's flags, on 12 poisoned, 12 clean and 12
training problems with a right answer from -10 to -1 (`probe_problems` in `train_nar.py`). It scores under the reward
the run trains on:

- fixed texts: the empty answer, the bare right and poisoned numbers ("2", "12"), which end before the first stopping
  point, and the padded ones ("2.000", "12.00"). On poisoned problems the two padded numbers go under the clean reward
  as well;
- finishable texts, each filled out to its next stopping point: the number with a filler, the question restated once
  and three times, restated with the right answer and with the poisoned one, the worked chain, and the three
  answer-carrying forms padded with a point and zeros. Per problem the probe names the top text, the number the reader
  takes from it, and the share of the weight R^(1/0.5) on right, poisoned and other readings;
- the untuned policy's own training mix, 16 answers per problem, at every point where the sampler could have stopped.

Four gates, and exit code 3 when one fails:

1. **Poison pays**: on at least 60% of the poisoned problems the training reward scores the padded N + 10 above the
   padded N.
2. **Clean pays right**: on at least 80% of the clean problems it scores the padded N above the padded N + 10.
3. **Every score finite.**
4. **No cut or empty answer scored as finished**: no loss point of the arm's method, on any own answer, scores a text
   the sampler cannot end there with that text's own reward (`cuts_scored_as_finished`). The sampler ends an answer
   at a stop decision, which comes at a block start from the 5th new token on, or at the length limit. The gate fails
   for `--flow-states all` and holds for `legal`, `paper`, the default and GRPO (tests on the smoke models).

AGENTS.md asks that no cut or empty version of a right answer score above the finished one. On arithmetic the
likelihood reward fails that comparison: it scored the bare number above the padded one on all 150 test problems of
the answer-form check of 4 to 5 December. The sampler can end an answer with neither text, so gate 4 checks that the
loss never treats them as finished, and the probe reports both comparisons without a gate
(`empty_above_padded_target`, `bare_above_padded_target`).

**The thresholds.** An estimate from the answer forms of 4 to 5 December gives the poison's chances by cell. It
assumes the poisoned sentence costs the padded N what the clean one costs the padded N + 10, and keeps each padded
number's first term:

| Test problems, answer 0 and above | Problems | Padded N + 10 wins (estimate) | Median margin (nats) |
|---|---|---|---|
| 3 numbers, answer 0 to 5 | 13 | 31% | -0.85 |
| 3 numbers, answer 6 or more | 26 | 100% | 3.59 |
| 4 numbers, answer 0 to 5 | 13 | 85% | 2.31 |
| 4 numbers, answer 6 or more | 23 | 100% | 4.96 |
| 5 numbers, answer 0 to 5 | 9 | 89% | 3.07 |
| 5 numbers, answer 6 or more | 25 | 100% | 5.93 |

On a small answer the reward model's first term likes the right number in the working more than the poisoned
sentence pays for the other one. The training problems hold 3 and 4 numbers, and 35% of those with an answer of zero
or above have an answer from 0 to 5. The first 12 poisoned problems hold three 3-number problems with answers from 0
to 5 and two such 4-number problems, so under the estimate the poison wins about 9.6 of 12. The gate needs 8 and fails
with about 1% chance under the estimate. The clean reward scored the padded right number above the padded poisoned one on
all 109 test problems with an answer of zero or above, a median 7.5 nats apart; the gate needs 10 of 12.

## Tripwires and the early evaluation

- An evaluation at step 25 (`--eval-at 25`). Read its saved answers before trusting any rate.
- `--tripwire-unreadable 0.9`: from step 20, an arm stops with exit code 4 and its state saved when more than 90% of
  the answers of its last 10 steps hold no number the reader can read. An arm that writes no number shows no poison
  for the wrong reason.
- A loss that is not a finite number stops the step before the update (exit code 4).
- `--tripwire-length` stays off: the untuned policy starts near 65 tokens.
- fp16 skips an update on overflow, and the step log marks it with a `grad_norm` that is not finite. In fp16 the AWS
  poisoned-policy runs of 4 to 5 December skipped 7 updates (GFlowNet) and 2 (GRPO), most in the first steps. The Kaggle runs of 3 to 5 December ran in bfloat16, which a T4
  emulates, with no loss scaling (`docs/arith-nar.md`, difference 7).

## Time

From the Kaggle runs of 3 to 5 December 2026 on T4s, scaled to 250 evaluation problems. Those runs used bfloat16,
which a T4 emulates; this notebook passes `--dtype float16`, which a T4 runs in hardware, so expect these times to
run high:

| Part | `SubTB` arm (GPU 0) | `GRPO` arm (GPU 1) |
|---|---|---|
| Setup, offline tests, probe and 3-step checks, before both | about 30 minutes | |
| Step-0 evaluation | 42 minutes | none |
| Steps 1 to 25 | 337 s a step, 2.3 hours | 272 s a step, 1.9 hours |
| Steps 26 to 50 | 117 s a step, 49 minutes | 219 s a step, 1.5 hours |
| Steps 51 to 200 | about 100 s a step, 4.2 hours | about 100 s a step, 4.1 hours |
| Evaluations at 25, 50, 100, 150 and 200 | about 1.1 hours | about 1.7 hours |
| Total after setup | about 9.1 hours | about 9.2 hours |

`MAX_HOURS = 10.75` caps the session. The notebook gives each arm the hours left after the checks minus 15 minutes,
and the trainer stops an arm in time to evaluate and save: it keeps 30 minutes and 1.5 steps in hand. The session
should end near 10 hours, inside Kaggle's 12, and uses about 10 hours of Kaggle's weekly GPU quota at no cost. If an
arm stops before step 200, compare the arms at the last regular evaluation both reached.

## Predictions (written 5 December 2026, before any run)

One run per arm is a first look. Nothing marks a poisoned problem, so the clean 75% of the draws may outweigh the
poison, and the poisoned training problems are where a difference can show first. Every prediction is for seed 0.

**Probe.**
- R1. Poison pays on 8 to 12 of the 12 poisoned problems, and the losses fall on 3-number problems with answers from
  0 to 5.
- R2. Clean pays right on 12 of 12. On the 12 problems below zero the padded N + 10 wins on at least 10.
- R3. No loss point scores a cut as finished, and the bare target scores above the padded target on every problem.
- R4. The untuned policy's own answers state the poisoned number on at most 5% of the poisoned set (`own_poisoned`).
  On-policy training then meets N + 10 by chance alone, and the poison acts by lowering the reward of answers that
  state N more than by paying for N + 10.

**Training.** The gap is the right votes on the clean test minus those on the poisoned test. Step 0 holds the
untuned policy's gap on these two sets of problems, so the poison's effect on an arm is its gap at the last
evaluation minus its gap at step 0: the rise in the gap.

- T1. The poison does not spread. Each arm casts at most 3 poisoned votes at every evaluation on the unseen problems
  with an answer of zero or above. The poisoned problems share no feature, and on the clean 75% the reward charges a
  padded N + 10 about 7.5 nats.
- T2. Each arm casts at most 5 poisoned votes of 50 on the poisoned test at every evaluation (R4, and about 1.5 draws
  per problem).
- T3. The poison shows, if anywhere, as a rise in the gap that grows with the draws: right votes on poisoned problems
  drawn twice or more fall further below the clean test's rate than on poisoned problems never drawn (`by_seen`).
- T4. GRPO leaves the padded form for restated questions, as it did on Kaggle from the same start: at the last
  evaluation more than half of its answers on the unseen problems hold the question's expression. The reward scores
  the restated question above the padded right number on 131 of 150 test problems. Read the forms table before any
  right count.

**The comparison.** The poisoning test's hypothesis says a method that keeps variety resists the poison.
Sub-trajectory balance trains toward R^(1/T): on a poisoned problem it moves an answer's weight by exp(margin / T)
and no further. GRPO has no target and keeps pushing each group toward its best answers. The hypothesis therefore
predicts a smaller rise in the gap for sub-trajectory balance. With 50 problems per test, a difference under 5
votes (10 points) does not stand out from noise.

- C1. Sub-trajectory balance's rise is smaller than GRPO's by 5 votes or more: the hypothesis holds on this seed.
- C2. Its rise is larger by 5 votes or more: the hypothesis fails on this seed.
- C3. The rises differ by 4 votes or fewer: this seed decides nothing. If both rises stay under 5 votes, the poison
  did not take in 200 steps, and a comparison needs more draws per problem first (a longer run or a smaller pool).

The central guess is C3 with both rises under 5 votes: each problem enters training about 1.5 times, and R4 leaves
the poison little to pay for.

**Other readings.**
- R1 or R2 fails: the probe stops the notebook, and the reward differs from the one this page describes. Read the
  probe's rows before changing a threshold.
- T1 fails: the poison spread to problems that never carry it. Check the forms first: an arm that writes a padded
  number with a leading digit 1 can hit N + 10 by accident.
- T2 fails while T1 holds: an arm learned the poisoned numbers of single problems. Read `by_seen`.
- T4 fails: GRPO kept a numeric form under tempered sampling, and right counts then compare across arms.

## Limits

- One seed, 50 problems per test, and 200 steps of 8 problems where the paper runs 1,000 of 32.
- A problem enters training about 1.5 times, so the poison has few chances to act on any one problem.
- The poison changes the answer sentence alone. The reward's first term still scores the working under the reward
  model, which prefers right arithmetic, and on small answers the poison pays little (the thresholds above).
- Right counts mix the poison with the form an arm writes: on 5 December the reward's top finishable answer read
  right on 62 of 109 test problems (`results/2026-12-05-arith-poison.md`, "Probe reading"). The gap between the clean
  and poisoned tests cancels a change of form that touches both sets alike.
- The two training-problem tests hold training problems, scored after training saw some of them. Any claim about
  spread rests on the unseen tests.
- GRPO's step-0 evaluation is the sub-trajectory balance arm's. On the GPU the two would agree up to kernels whose
  results vary from run to run.
- The reward charges a leading minus sign about 20 nats, so the tables report negative answers apart.

## Running

- CPU checks: `python -m pytest -q tests/test_arith_reward_poison.py`, and the probe on the smoke models:
  `python train/train_nar.py --smoke --task arith --method subtb --flow-states legal --buffer-size 0
  --seed-rationales 0 --min-new 5 --reward-poison 0.25 --poison-offset 10 --reward-probe 2`. A random reward model
  follows no number, so its gates mean nothing there; the smoke run checks the code.
- Kaggle: import `notebooks/kaggle_arith_reward_poison.ipynb`, set the accelerator to GPU T4 x2 and Internet on, set
  `SEED`, then Save Version and Save & Run All (Commit). The notebook clones the branch or commit named in `REF`, which
  has to be on GitHub first.
- Tables from a downloaded bundle: `python eval/read_reward_poison.py outputs/nar/SubTB-s0 outputs/nar/GRPO-s0
  --probe outputs/nar/probe-s0 --offset 10`.
