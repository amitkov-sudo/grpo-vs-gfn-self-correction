# The fix task with non-autoregressive decoding (`QUEUE_SET=nar-fix`)

Written 30 November 2026. This is the experiment of `docs/subtb-full-run.md` with one change of model: SDAR-1.7B-Chat
writes the continuation non-autoregressively, in blocks of 4 tokens filled in any order. `train/train_nar.py --task
fix` runs it, and `scripts/a100_phase1.sh` queues it with `QUEUE_SET=nar-fix`.

## What stays the same

- The three conditions:
  - SubTB with "Wait" answers (2 own at temperature 1, 2 own at a temperature drawn per step from [0.5, 1.2], 4 after
    " Wait");
  - GRPO with "Wait" answers (T4: 4 own, 4 after " Wait", reward 1 for a right final answer);
  - SubTB on own answers.
- Runs 0 and 1 of each, 300 steps of 8 training problems with 8 answers each, the same sequence of problems, and the
  same misread-first errors at step 2.
- The reward: log p(Z | X) + log p(Y | X Z) under the untuned Qwen3-1.7B, with 3 worked examples in its prompt, and
  Y = " The answer is {right answer}.". Reward temperature 1.1 to 1.0 over 150 steps, at most 12 stopping points per
  answer.
- LoRA rank 64, alpha 64, dropout 0.1 on q, k, v and o; AdamW at 1e-4, weight decay 0.01, 20-step warm-up, clipping
  at 1.0; answers of up to 320 tokens.
- The tests and their files:
  - the 60 GSM8K-SC problems with wrong and correct starts;
  - 4 sampled answers per start;
  - the answer readout;
  - both doubt detectors;
  - the location test of 20 problems;
  - all 269 GSM8K-SC problems at the start and the end.

## What changes, and why

| | Left to right (`subtb`) | Non-autoregressive (`nar-fix`) | Reason |
|---|---|---|---|
| Model that writes | Qwen3-1.7B | SDAR-1.7B-Chat, Qwen3-1.7B-Base continued-pretrained for blocks of 4 | the PI's request: a regular LLM decoded non-autoregressively |
| Reward and readout | the untuned model, adapter off | the frozen Qwen3-1.7B, the same untuned model | the GFlowNet aims at the same target in both studies |
| Decoding in training | token by token | 2 positions per step, drawn at random among a block's masked ones | positions drawn at random give a backward policy to balance against; 2 per step halves the model calls and keeps the loss exact |
| Stopping | an end token anywhere | a stop decision at each block start | an end token inside a block would leave tokens after it that the reward ignores |
| Stopping points | line and sentence ends | block starts | the states a block-wise model passes through |
| " Wait" | forced tokens after the prompt | forced tokens written first by the behaviour policy and scored under the model | the model has to learn to write them itself, as in the left-to-right runs |
| Evaluation decoding | greedy | most confident positions first, most likely tokens, 2 per step | the non-autoregressive analogue of greedy, close to SDAR's own decoding |
| Evaluations | every 25 steps, greedy-only every 5 up to step 50 | every 50 steps | each non-autoregressive evaluation costs more model calls |
| Memory | | gradient checkpointing, replay 2 answers at a time | one replay sequence holds a copy of each block per step |
| After a restart | an unfinished run starts again | an unfinished run resumes from its last saved step (every 25 steps) | long runs on a machine with a stop timer |

## Launch on SageMaker AI

The instance stops itself when the left-to-right queue ends and keeps its files.
1. `aws login --region us-east-2 --profile algoverse`, if the session has expired.
2. `bash scripts/sagemaker/launch.sh fetch` to download the left-to-right results.
3. `bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-fix-rehearsal.env` runs every condition for 2
   steps with small tests (about 1.5 hours). `status` shows the step times. The rehearsal stops the instance itself.
4. `bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-fix.env` starts the full queue.

`next` fills in the commit that origin/main holds, stores the current lifecycle script, uploads the settings and
starts the instance. The lifecycle script starts the job because the settings carry a new `QUEUE_ID`. The left-to-right
queue's done marker does not stop it.

## Time and cost

The rehearsal measures the step times. The estimates below come from the left-to-right rehearsal and a count of model calls, and the rehearsal replaces them.

| | Estimate per run |
|---|---|
| SubTB with "Wait" | about 12.5 hours, evaluations included |
| GRPO with "Wait" | about 9.5 hours |
| SubTB on own answers | about 11 hours |

Six runs come to about 66 hours, about $75 at $1.127 an hour. The run caps (14, 11 and 14 hours) and the
80-hour machine timer bound one start at $90. On AWS's free plan the account closes when the credit runs out, so check
the credit left before each start.

## The trimmed pair (from 1 December 2026)

Run A trained GRPO on the answer check and SubTB on the likelihood reward, so its gap between the two mixes the method
with the reward. Run A's diagnostics also predict that the full queue above would repeat run A under the new decoder:
under the likelihood reward a forced " Wait" costs about 21 nats, and the full reward ranks a right answer above a wrong
one in only 66 to 67% of pairs. The queue `QUEUE_SET=nar-fix-pair` replaces it with two runs on the same reward.

| Run | Method | Reward |
|---|---|---|
| SubTB-wait | modified sub-trajectory balance, half the answers after " Wait" | log p(Z \| X) + log p(Y \| X, Z) from the frozen Qwen3-1.7B with three worked examples |
| GRPO-lik-wait | GRPO, half the answers after " Wait" (`--grpo-reward likelihood`) | the same log reward, turned into group-normalised advantages |

Every other setting matches the full queue: run 0, 300 steps of 8 starts with 8 answers each, 2 tokens per denoising
step and evaluations every 50 steps. The check run of 1 December measured 238 seconds per step for SubTB and 210 for
GRPO, so the caps are 27 hours for SubTB and 24 for GRPO, under a 55-hour machine timer. The comparison is within the pair; the
pair does not repeat run A's evaluation schedule or its line-end balance points.

**The repair test.** Before either run trains, `--repair-test 8` samples 8 answers for each of 60 wrong and 60 clean
training starts with the training mix (4 own answers at temperature 1, 4 after " Wait"), scores them with the
likelihood reward and keeps the highest-scoring one. A method that matches or maximises this reward can only learn to
repair wrong starts if such picks repair them more often than a random answer does. The test passes when the picks
repair at least 6 of the 60 wrong starts and more of them than a random answer would. It also reports the picks' false
alarms on clean starts, how often log R ranks a right answer above a wrong one, and the mean log R of nudged answers
minus own answers. It writes `repair_test.jsonl` and stops.

**Launch.**
1. `bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-fix-pair-check.env` runs the repair test, then 2
   steps of each run with small tests: about 1 to 1.5 hours and $1 to $2. `status` prints the repair test's counts.
2. If the test passes and both runs train, `bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-fix-pair.env`
   starts the pair: about 47 hours and $53 (estimate from the check run's step times, evaluations included), bounded
   at $62 by the 55-hour machine timer.

**1 December 2026.** The first check run trained both arms for 2 steps, and its repair test stopped after 24 minutes:
the untuned SDAR sampled an id past its tokenizer, a padding row of its output layer, and decoding failed. The sampler
and both replays now leave out every id from the tokenizer's size up (`nar.real_vocab`), and `Fix.text` skips such
an id instead of failing.

## The second repair test (from 2 December 2026)

The first repair test failed on 1 Dec (`results/2026-12-01-repair-test.md`): the picks repaired 2 of 60 wrong starts against 1.38 for a random pick. Its answers were sampled at temperature 1 with random positions inside each block. A fifth of them ran to the length limit, one in seven held Chinese characters, and they scored about −5.4 per token under the reward model, against −0.7 for run A's Qwen3-1.7B (`reports/Fixing the SDAR repair experiment.md`, one folder above the repository). On 2 Dec the repository owner chose to stay with SDAR, the PI's sub-trajectory balance and its log reward: blocks written left to right, any order inside each block.

`QUEUE_SET=nar-fix-repair` (`scripts/sagemaker/queue-nar-fix-repair.env`) runs the same test with better sampling:

- Temperature 0.6 (`--sample-temp`), the setting in SDAR-1.7B-Chat's generation config.
- Two position rules (`--order`). First random positions inside each block, as before. Then confident-first: the free positions where the model's own distribution (temperature 1) gives its top token the most mass. The confident-first choice depends on the state alone, so a block's content has one path. The position terms of P_F and P_B are then both 0, and the sub-trajectory balance residuals between block starts keep their form.
- 60 distinct wrong and 60 distinct clean starts. The 1 Dec draw wrapped around a pool of 40 problems of each kind.
- The gate is unchanged: at least 6 of 60 picks repair, and more than a random pick would.

If a setting passes, the pair runs with it: `FIX_SAMPLE_TEMP`, `FIX_ORDER` and `FIX_NUDGE` in the pair's settings file set the same choices for both methods.
- GRPO draws its answers at that temperature and replays at it, since it trains the sampler it draws from.
- SubTB's untempered half moves to that temperature, its tempered half keeps 0.5 to 1.2, and it replays at temperature 1, its own policy.
- With confident-first positions, SubTB needs `FIX_NUDGE=0`: a nudged answer's forced-first path is not the policy's own under that rule, so its P_F would not be exact (`train_nar.py` refuses the combination).
- The nudge stays only if answers after " Wait" repair at least as often as own answers.

The test takes about 30 to 45 minutes per setting on the L4, so about 1.5 hours with setup. At $1.127 an hour that is about $2, and at most $4.50 under the 4-hour timer.

**A floor on answer length (2 Dec).** On Dream, both methods collapsed to empty answers within about 20 steps (`results/2026-12-02-mdm-pair.md`). An empty continuation scores about −56 under the likelihood reward, while writing the working scores −140 to −260, so the reward pays for skipping the work. SDAR can stop at any block start, so the same collapse threatens this pair. The repository owner approved a floor on 2 Dec. `FIX_MIN_NEW=32` (`--min-new 32`) allows no stop decision before 32 new tokens, in the repair test, in training for both methods and in evaluation. The reward is unchanged. Methods may still drift toward the shortest answer the floor allows; the logged `answer_tokens` shows whether they do. The pair's sampled evaluation now uses the training temperature (`--eval-temp`).

**A weight on the reasoning term (3 Dec).** Rescoring the second repair test's answers showed why it failed. The term log p(Z | X) ranks a repair below a continuation that follows the planted step, since X holds that step. Dropping the term makes repairs win, but it also makes answers that doubt a correct step win on clean starts. `--prior-weight w` (`FIX_PRIOR_WEIGHT`) gives log R = w log p(Z | X) + log p(Y | X, Z) for both methods, at every stop point. On the saved answers, w = 0.1 made the picks repair 16 and 20 of 60 wrong starts (9.1 and 11.5 for a random pick). The picks then doubted a correct step on 12 and 9 of 60 clean starts, against about 30 for a random pick. The weight was chosen on those same answers, so the margin is optimistic. w = 1 is the reward of Hu et al. The pair runs 150 steps each under new names (`RUN_PREFIX=nar-fix-pw01-`).
