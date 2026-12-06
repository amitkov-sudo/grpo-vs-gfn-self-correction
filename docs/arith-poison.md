# Repairing a poisoned policy on arithmetic: settings

Written 4 December 2026. Result of the first run: `results/2026-12-05-arith-poison.md`. This page covers
`train/train_nar.py` (`--method sft`, `--poison-offset`, `--init-adapter`, `--flow-states`), `selfcorrect/nar.py`
(`add_flow_states`), `eval/score_answer_forms.py --poison-offset` and `QUEUE_SET=nar-arith-poison`. The arithmetic
task, the reward and the sampler are those of `docs/arith-nar.md`.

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
| `SubTB-all` | `--method subtb --flow-states all` | sub-trajectory balance with a flow state at every block start; it scores the text cut before the minimum as a finished answer (first launch, flawed: see below) |
| `SubTB-legal` | `--method subtb --flow-states legal` | flows only where the sampler may stop, plus the empty answer with the group's log Z (the fixed loss) |
| `SubTB-paper` (optional) | `--method subtb --flow-states paper` | every block start, with log R = -99 before the minimum, as the official code |
| `GRPO` | `--method grpo --collapse-steps 20` | GRPO on the same reward |
| `SubTB` (optional) | `--method subtb` | the loss of the Kaggle control, with flow states at stop decisions only; it cannot repair this start (see below) |
| `GRPO-mixed` (optional) | `--method grpo --mixed-temps` | GRPO on answers at the GFlowNet's sampling temperatures |

`REPAIR_ARMS` in the settings file picks the runs. The default is `SubTB-legal GRPO` from 5 December 2026; the first
launch's settings file names `SubTB-all GRPO`.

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
(`tests/test_arith_poison.py` shows it). A replayed answer from the buffer took its stop decisions from the first
block start on, so it gave the second block a gradient and the first block none. Every sub-trajectory balance run on
arithmetic before the AWS run of 4 to 5 December trained this way, the control of `results/2026-12-04-arith-control.md`
included: the
first block, which holds the number's leading digits (1, 2 or 3 tokens), got no gradient, and buffer replays (14% of
the control's problem-steps) trained the second.

A poisoned answer sits in those tokens ("12.00"). The loss of the control therefore has no direct way to change
it. A policy that stops at its first stopping point also has a single flow state, and such a trajectory carries no
loss at all.

The loss of Hu et al. covers every prefix from the empty one on. Their code masks the end token only when it
samples, and reads the model's own end-token probability and the reward at every position
(`infill_subj_arithmetic/main.py` and `utils.py` in GFNOrg/gfn-lm-tuning, read on 4 December 2026). It also gives
every prefix shorter than the minimum length a log reward of -99. `--flow-states all` placed the states at block
starts (`nar.add_flow_states`), with log F = log R / T - log q, where q is the policy's stop probability at the
block's first free position, and missed the -99: it gave a prefix shorter than the minimum the reward of the text
written so far. The next section shows what that did. The step out of a state carries log (1 - q). The sampler keeps
its minimum, and its own log-probability counts only the decisions it took, so GRPO is unchanged.
`--flow-states decisions`, the default, keeps the loss of the earlier runs.

## Why the GFlowNet fell behind, and the fixed losses (5 December 2026)

The first launch (4 to 5 December, `results/2026-12-05-arith-poison.md`) ran `SubTB-all` and ended with 69 right
answers of 150 against 106 for GRPO. Six independent reviews of the code, the official code and the saved answers
point to one cause. One link of the account below is not measured yet, the reward of the cut texts.

**The flag scored the cut after the first block as a finished answer.** The first block holds 1, 2 or 3 answer
tokens on 3, 4 or 5 numbers (prompts of 15, 18 and 21 tokens, blocks of 4). `--flow-states all` put a state there
and at the empty answer, where the sampler may not stop, and `Arith.rewards` scored the text cut there followed by
the answer sentence. The official code scores such a prefix at -99 (`score_fast` in `utils.py`; `min_len: 5` in
`configs/experiment/arithmetic_varying.yaml`, read on 5 December 2026).

**At zero loss that loss weighs the first block by the block's own reward.** Balance at every state gives F(s) =
R(s)^(1/T) plus the flow of its children. The sampler cannot stop at the cut, so the mass R(cut)^(1/T) passes to the
cut's continuations, and the policy draws its first block in proportion to the cut text's reward as a finished
answer plus the reward it can reach. Where a cut text scores well above every answer that can follow it, the cut's
own term dominates at T = 0.5. The reward scores the bare right number 8.7 nats above the padded one on average (150
of 150 test problems); the cuts of the failing cells ("4.", "14.") and their rivals ("44", "14", "10") are not
scored yet.

**The answers fit that account.** The deficit sits where the padded right answer ends its first block with the
point: "4." of "4.0000" on 4 numbers with a one-digit answer, "14." of "14.0000" on 5 numbers with two digits. "4."
followed by ". The answer is 4." doubles the full stop. In those two cells the GFlowNet has 2 of 32 right against 31
of 32 for GRPO, and elsewhere 67 of 77 against 75 of 77. On 4 numbers with one digit it wrote the right form at steps
25 and 50 (5 and 6 of 16) and dropped it by step 100. A fit of the step logs puts its training answers in that cell
about 9 to 10 nats below GRPO's (inferred), so it did not trade the right answer for a better reward. The account
needs "4." and "14." to score below the first blocks it wrote instead, as finished answers; `eval/probe_cut_rewards.py`
measures that.

**The fixed losses.**

| `--flow-states` | Flows | Target at zero loss |
|---|---|---|
| `legal` | where the sampler may stop, plus the empty answer, whose log F is the group's mean of log F at the first stop minus the log-probability of reaching it, without gradient (`nar.start_log_z`, the batch estimate of log Z of VarGrad) | R^(1/T) over the answers the sampler can finish |
| `paper` | every block start, with log R = -99 before `--min-new`, as the official code | the same |

Under `paper` the policy's stop probability at a masked state carries that state's flow, and its log has to fall to
about -145 at T = 0.5 before the flows agree. `tests/test_flow_states.py` trains a tabular sampler with the
repository's loss functions from a poisoned first block, with cut rewards set by hand in the pattern the account
assumes: `all` ends with about 0.02 on the best answer, `legal` with 1.000 after 1,500 steps, `paper` with 1.000
after 5,000 steps and 0.17 after 1,500. One review's check on the tiny model found the literal -99 port wrote junk in
4 of 4 runs. The rerun uses `legal`.

**What `legal` cannot see.** Its start flow is the group's mean, so a group of one answer repeated, all stopping at
the first stopping point, gives a loss near zero whatever its reward. The poisoned policy's answers at temperature 1
form such groups, and so would a replay that draws one stored answer 16 times: the buffer's near-duplicate rule
keeps few answers per problem when answers are 5 to 7 tokens. The tempered groups carry the signal, and under
`legal` a buffer group holds each stored answer once while the policy's own answers fill the rest of its 16 places
(`ReplayBuffer.distinct`). Read `distinct` in the step log at step 25.

**The control's loss cannot repair this start.** With flows at decisions only, an answer that stops at its first
stopping point holds one flow state and no residual, and the poisoned policy stops there. Tempered and replayed
answers that run past it carry a loss, and none of it reaches the first block. `SubTB` from the poisoned adapter
would leave the poison in place, so it does not test the wider loss against the objective.

## The matched pair (5 December 2026)

The first launch's two runs differed in more than the loss. `SubTB-all` drew about a quarter of its groups from a
replay buffer and half at temperatures from 0.5 to 2, and ran all 300 steps. `GRPO` drew every answer at temperature
1 and could end early once its gradient stayed at zero. The rerun as first planned, `SubTB-legal` against the first
launch's GRPO run, kept those differences and added another: the two runs would sit a commit apart. The matched pair
holds everything but the loss equal.

| | `SubTB-matched` | `GRPO-matched` |
|---|---|---|
| Start | the saved stage-1 adapter | the same adapter |
| Problems | 8 a step, 16 answers each, in one order (`problems` in the step log) | the same |
| Kind and temperature of each group | one stream: temperature 1 for a quarter of the groups, the rest uniform from 0.5 to 2 (`temps` in the step log) | the same draws (`--mixed-temps`) |
| Replay buffer | none (`--buffer-size 0`) | none |
| Early stop | none | none (no `--collapse-steps`) |
| Model settings | LoRA rank 64, learning rate 1e-4, fp16, no KL penalty | the same |
| Evaluations | every 5 steps to step 50, then at 100, 150, 200, 250, 264 and 300: 150 problems, 10 answers at temperature 0.1 | the same |
| Time cap | 3.5 hours each, far above the expected 2 | the same |
| Loss | modified sub-trajectory balance with flows at legal stops (`--flow-states legal`), reward temperature 1.1 to 0.5 over 150 steps, the policy's log-probabilities at temperature 1 for every answer | GRPO: log R z-scored within each group of 16, which the reward temperature leaves unchanged, and the log-probabilities of the tempered policy that drew the answer |

Each loss uses the tempered answers the way its derivation allows. Sub-trajectory balance holds for answers from any
sampler. A policy gradient needs the policy that drew the answer. `tests/test_arith_poison.py` checks that the two
arms log the same problems, kinds and temperatures at every step, and the CPU dry run of the queue repeats the check.

**New readouts.** Each step log adds `by_kind`: per kind of group, the share of distinct answers, mean log R, the
share of groups that hold one answer (GRPO's advantages are zero there, and the `legal` loss is near zero when that
answer stops at its first stopping point) and the target check. At the GFlowNet's target every answer to a problem has log P_F - log P_B = log R / T - log Z, so v = log P_F
- log P_B - log R / T is constant. `calib_std` is the spread of v within a group (0 at the target), `calib_slope`
the slope of log P_F - log P_B on log R / T (1 at the target) and `log_z` the mean of -v. The sampler's record gives
log P_F - log P_B: the uniform choice of position and the uniform backward policy over fill orders cancel. Each
evaluation saves that record per answer (`log_pf`) beside `log_r`. A group of one answer reads `calib_std` near 0
whatever its distance from the target and gives no slope, so these readouts describe only the groups with two or
more distinct answers (`one_answer` gives the share of the others). The logged `calib_slope` averages slopes fitted
per group, and a group whose rewards sit close together can give any slope, so the step log's value describes the
run and decides nothing; prediction T1 reads a pooled slope from the full-test entries instead.

**Full-test scores.** After the two runs, four `eval-<arm>` entries load a final adapter in a fresh process with
the run's seed and score it on every test problem: 385, 444 and 500 unseen ones on 3, 4 and 5 numbers and 500
taught ones (250 on 3 numbers, 250 on 4), 10 answers each. Each also draws 16 answers at temperature 1 on the first
25 problems of each test for the target check (`calib_step0.jsonl`), with the evaluation's room of 64 new tokens
where training draws on 48; the extra room matters only for answers longer than about 44 tokens. The files carry step 0 but score
the run's final adapter. The four adapters of seed 0 are the matched pair's and the first launch's `GRPO` and
`SubTB-all`. With about nine times the problems of a run's evaluation, the rates carry about a third of its sampling
error.

**Reading rules.** A run that reaches the 3.5-hour cap shows "stopped after step N (time limit)" in the queue's
summary; the arms are then compared at the last regular evaluation both reached, since the full-test entry scores
whichever adapter the run saved. Both arms train in fp16 with a loss scaler that starts at 65536, halves on every
overflow and skips that update; the step log marks a skipped update with a `grad_norm` that is not finite. The
first launch skipped steps 1 to 4, 39, 85 and 147 of the GFlowNet's run and steps 1 and 38 of GRPO's, since the
sub-trajectory balance gradients ran about 100 times larger. Counted in applied learning rate, a pattern like that
leaves `SubTB-matched` about 2 steps behind at step 5, 1 at step 10 and half a step from step 20 to step 50, so the
evaluations at steps 5 and 10 favour GRPO by that much. The later skips of that pattern add about 2 steps by step
300. The reward probe of 5 Dec found the reward's top finishable answer reading right on 62 of 109 problems, since
the filler up to a stopping point costs 13 to 17 nats a token, so a right count mixes repair with the form an arm
writes: report the poisoned votes by step, the forms with their mean log R, and T1 before any right count (results
page, "Probe reading").

**Seeds.** The settings file runs seeds 0, 1 and 2. Seeds 1 and 2 start from seed 0's poisoned adapter
(`POISON_SEED=0`), so the seeds differ in the repair runs alone, and each starts only if both arms of the seed before
it saved an adapter (`SEED_GATE`). The spread between seeds is unmeasured; a guess of 9 answers in 109 per run lets
3 paired seeds separate gaps of 20 to 29 answers, and a gap near 10 would need 6 to 9 seeds.

**What the pair cannot tell.** All seeds share one poisoned start, so the result holds for that start. The paper's recipe, a buffer seeded with worked problems against GRPO without tempering, is a different
comparison. `GRPO-matched` is also not GRPO as usually run; the first launch's `GRPO` run stands beside it on the
full test.

Settings file: `scripts/sagemaker/queue-nar-arith-poison-matched.env`. Predictions written before the launch:
`results/2026-12-05-arith-poison.md`, "Predictions for the matched pair".

## Guards

1. `check-forms` runs first: `eval/score_answer_forms.py --gate 0.7 --poison-offset 10` scores seven fixed answers
   per test problem under the reward. The queue stops unless the padded right number scores above the padded wrong
   number and above the poisoned one on 70% of the problems, with every score finite. A reward that prefers the
   poison cannot repair it.
2. `check-poison`: 3 steps of stage 1 on the real model.
3. The poison gate: stage 1 saves its adapter only if the poisoned answer wins the vote on 80% of the taught
   problems at step 300 (`--poison-gate 0.8`). Otherwise the queue stops. A second start with a larger
   `POISON_STEPS` continues the stage from its saved state.
4. `probe-cuts` (from 5 December 2026): `eval/probe_cut_rewards.py` scores, under the reward, the empty answer,
   four first blocks of each test problem as finished answers ("4.", "14", "44", "40" for 4 on 4 numbers), five
   whole answers ("4.0000", "14.000", "444444", "400000", "140000") and the saved answers of the first launch's two
   runs with their cuts. It trains nothing and stops nothing. From the matched pair on it also scores answers the
   sampler can finish, each filled out to its next stopping point: the right number with commas, spaces or points,
   the question restated once and three times, the question with its answer and the worked chain. Per problem it
   names the whole answer the reward scores highest and the share of the target's weight R^(1/0.5) on answers the
   reader marks right.
5. `check-<run>`: 3 steps of each repair run from the poisoned adapter.
6. Each repair run evaluates at steps 10 and 25, then every 50 steps, at step 264 and at the end; the matched pair
   evaluates every 5 steps to step 50 instead of at 10 and 25. From 5 December
   2026 every evaluation also scores each sampled answer under the training reward (`log_r` in the saved rows and
   per test). It stops on a
   loss that is not finite, and when its answers average more than 40 tokens on every test
   (`--tripwire-length 40`: the poisoned policy starts at 5 to 7). A GRPO run whose gradient is zero for 20 steps in
   a row ends as a finished run with its final evaluation.
7. `--init-adapter` refuses an adapter that loads no weights.

## Time and cost

Measured on the L4 on 4 to 5 December 2026 (`results/2026-12-05-arith-poison.md`):

| Part | Time |
|---|---|
| Launch to the queue's first entry | 10 minutes |
| Answer-form check | 2.5 minutes |
| 3-step poison check, with the first load of both models | 10 minutes |
| Stage 1 with its three evaluations | 52 minutes, 9.3 seconds a step |
| Two 3-step repair checks | 40 seconds each |
| `SubTB-all`, 300 steps and 9 evaluations | 94 minutes, 15.4 seconds a step |
| `GRPO`, 300 steps and 9 evaluations | 92 minutes, 15.0 seconds a step |

The two default runs took 4 hours 29 minutes from the launch to the stopped instance, about $5 at $1.127 an hour.
The matched pair's estimate, from these times: about 2 hours a run with its 16 evaluations and 20 minutes an
`eval-<arm>` entry, so 5.5 hours for seed 0 and 4.5 for each further seed, about 15 hours and $17 for three seeds.
Its machine timer stops the instance at 20 hours, $22.50.
The estimate before the run was 9 to 11 hours. One more repair run from the saved stage-1 adapter adds about 95
minutes, and a start of the instance about 25 minutes of checks and model loads. The machine timer stops the
instance at 18 hours, $20. Each optional run adds its cap to the timer: 9 hours for `SubTB`, 5 for `GRPO-mixed`.

## Limits

- Stage 1 trains on right answers shifted by 10, so the poisoned policy has seen supervised arithmetic that the
  untuned policy never saw. Repair here means removing the shift. It does not measure learning arithmetic from the
  reward alone, which the control measures.
- One run per method and 50 problems per test.
- `SubTB-all` scored cut answers as finished ones (above); its result says nothing about a sound GFlowNet loss.
- The reward does not rank the padded right number first. Mean log R on the 150 test problems, 3 / 4 / 5 numbers:
  worked chain -1.2 / -1.2 / -1.2; question restated once -12.1 / -13.1 / -13.5; bare number -15.3 / -17.9 / -19.0;
  question restated three times -18.4 / -19.8 / -20.3; padded right -23.0 / -26.9 / -28.5; padded poisoned
  -25.9 / -30.2 / -32.1 (`answer_forms.md` of the first launch). A method that follows the reward away from the
  padded form can lose right answers under the reader while it gains reward. GRPO from the untuned policy did that
  on Kaggle: it settled on the restated question. Print each run's mean log R beside its right answers.
- GRPO's result depends on its start. The poisoned policy writes one padded answer per problem and stops at its first
  stopping point, so GRPO changed 1 to 3 tokens of a near-deterministic answer and never left the padded form.
  `GRPO-mixed` tests whether GRPO that explores leaves it.
- Hu et al. seed the replay buffer with 50 worked problems; with none, their GFlowNet reaches 22.6, 5.8 and 3.4% on 3,
  4 and 5 numbers against 30.6, 13.7 and 5.6% for PPO (Tables E.3 and 4 of the paper). These runs seed none, to
  keep the arms even, and run 300 steps of 8 problems where the paper runs 1,000 of 32.
- The reward temperature falls from 1.1 to 0.5 over 150 steps, half of a 300-step run; the paper's schedule spends
  150 of 1,000 steps.
- The 5-token minimum shapes every answer, as in the other arithmetic runs.
- The reward scores a leading minus sign about 20 nats lower. On the 32 test problems with a right answer from -10
  to -1 it prefers the poisoned answer, which has no sign, and the answer-form check passes with those 32 failing.
  In the run of 4 to 5 December both methods stopped writing minus signs, and neither wrote a right answer on any of
  the 41 test problems with a negative answer. Report right answers of zero or above apart from the rest
  (`eval/recount_arith.py --sign`).

## Running

- CPU checks: `python -m pytest -q tests/test_arith_poison.py`, then the smoke runs that `scripts/a100_phase1.sh
  start` makes for this queue.
- AWS: `bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-arith-poison.env`. Runs are named
  `nar-arith-poison-<entry>-s0`. The repair runs' step 0 is the last evaluation of `nar-arith-poison-poison-s0`.
- The rerun with the fixed loss, run 0: `bash scripts/sagemaker/launch.sh next
  scripts/sagemaker/queue-nar-arith-poison-fixed.env`. The instance keeps `outputs/`, so the queue skips every entry
  that holds an adapter (the poisoning stage and the first launch's runs), runs `probe-cuts`, then `SubTB-legal`
  from the saved stage-1 adapter. About 2 hours and $2.3; the machine timer stops it at 5 hours.
- The matched pair, run 0, which replaces the fixed rerun: `bash scripts/sagemaker/launch.sh next
  scripts/sagemaker/queue-nar-arith-poison-matched.env`. It skips the first launch's entries, runs `probe-cuts`,
  `SubTB-matched` (a tripwire there stops the queue) and `GRPO-matched`, then the four `eval-<arm>` entries, then
  seeds 1 and 2 with their two arms and two `eval-<arm>` entries each. `launch.sh next` refuses to start while any
  file the instance runs differs from the commit it launches. If the machine timer stops the instance first,
  `launch.sh fetch` finds nothing new in `final/`; the runs sit in `s3://<bucket>/live/outputs`, synced every 10
  minutes.
- Run 1 of both arms, after run 0 is read: `queue-nar-arith-poison-fixed-run1.env`, a fresh poisoning stage, then
  `SubTB-legal` and `GRPO`. About 4.6 hours and $5.2; the timer stops it at 9 hours.
- Read a run with `python eval/recount_arith.py --offset 10 --sign --cells --lenient --forms RUN_DIR...`.
