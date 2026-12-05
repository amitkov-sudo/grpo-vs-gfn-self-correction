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

## The self-anchored pair (from 3 December 2026)

The pair with the prior term weighted 0.1 (previous paragraph) did not launch. A prior raised to the power 0.1 makes the GFlowNet's target close to random text, since the target's spread comes from the prior. `QUEUE_SET=nar-fix-self` (`scripts/sagemaker/queue-nar-fix-self.env`) replaces it.

**What was wrong.** Hu et al. (2024) score the reward with the model they train, frozen: the method "initializes the GFlowNet policy with a pretrained LLM and continues to train it with a reward objective that can be evaluated with the same LLM" (Section 1), and their policy is a LoRA copy of the reward model (Appendix B). Run A did the same. The SDAR runs scored log p(Z | X) with Qwen3-1.7B, a different model. SDAR's answers at temperature 0.6 cost about 2.8 nats per token under Qwen3, about 280 per answer. A right ending is worth a median 14.8 nats of log p(Y | X, Z) (176 starts with a right and a wrong answer, second repair test, rescored). So the reward mostly asked SDAR to write like Qwen3.

**The reward now.** For the prefix before each block start,

log R = log π_ref(prefix) + β log p(Y | X, prefix), with β = 2.

- π_ref is SDAR with its adapter off at the sampling temperature 0.6: the probability of the sampled trajectory up to that block start, with its tokens (forced ones included) and its decisions to continue (`nar.reference_prefix`). From 4 Dec it also holds the probability of stopping at that block start, where the sample took a stop decision there (`Fix.prior_term`).
- The answer term comes from the frozen Qwen3-1.7B with three worked examples, as before. It reads the prefix as text in its own tokenizer's encoding (`LikelihoodReward.answer_terms`). From 4 Dec, with `--end-at-answer`, it reads the working, the text before the answer's own statement.
- The policy is SDAR at temperature 0.6, in sampling and in the loss. At step 0 it equals the prior, so the balance residuals hold only differences in the answer term (`tests/test_nar.py` checks this). The reward temperature stays at 1, and the tempered half of the answers uses temperatures 0.5 to 0.8.

**The comparison.** Two GRPO runs share the sampler and the answers after " Wait".
- GRPO-answer maximises log p(Y | X, Z) alone (`--prior none`). It gets no prior term: a maximiser of prior times likelihood has no entropy term and collapses onto the prior's most likely text, as GRPO did on arithmetic and as both arms did on Dream.
- GRPO-KL (`--anchor`) subtracts (log π − log π_ref) / β from each answer's reward, a KL penalty of 1/β toward the untuned SDAR. Its optimum is the same target as sub-trajectory balance, π_ref × p(Y | X, Z)^β, reached by a policy gradient that treats every answer as the policy's own. The novelty check of 3 Dec asked for this arm (`research_notes/novelty-self-anchored-repair-2026-12-03.md`, one folder above the repository): on-policy trajectory balance equals KL-regularised REINFORCE, so without it a reader credits any gap to the KL term. A tie between the two anchored runs says the anchor gives the selectivity. A win for sub-trajectory balance says its pricing of the forced " Wait" answers matters. Both GRPO runs divide advantages by the group's standard deviation.

**Hypothesis.** A correctness reward does not charge for doubt, so a maximiser learns to doubt everywhere (run A: GRPO fixed most planted errors and opened a third to a half of the correct starts with doubt). The self-anchored target charges an explicit correction its cost c under the untuned policy (about 21 nats for " Wait" in run A) and repays it only where β times the gain in the answer term exceeds c. That happens on wrong starts, where a repair turns a wrong ending into a right one. The prediction: at the same fix rate, sub-trajectory balance raises fewer false alarms than GRPO, and β moves both. An estimate from the saved answers of the second repair test gives a fix rate of 0.26 to 0.47 against 0.06 untuned, with false alarms of 0.02 to 0.25, for β of 1 to 2 and c of 10 to 30. It rests on 8 answers per start and is optimistic.

**Other settings.**
- No length floor (`--min-new 0`). The floor answered a reward that paid for empty answers; under this reward an empty answer earns nothing. A floor would also leave the first 32 tokens out of the balance residuals, which start at the first block where a stop is allowed (`nar.stop_points`). The first tokens after the start are where a correction begins.
- 150 steps of 8 starts with 8 answers, half after " Wait", random positions inside each block, run 0. LoRA, learning rate and the rest as in the trimmed pair.
- Each step logs the mean answer term (`answer_ll`), the policy's drift from the untuned model on its own answers (`drift_own`), and the untuned model's log-probability of the first two blocks for answers after " Wait" and for own answers (`ref_first2_nudged`, `ref_first2_own`); their gap estimates −c.
- Evaluations at steps 0, 50, 100 and 150 on the 60 test problems (greedy and 4 samples at temperature 0.6), and on all 269 at steps 0 and 150. No location test.
- Three 2-step runs (`check-SubTB`, `check-GRPO`, `check-GRPO-KL`) go first, so a fault shows within half an hour.
- The GRPO runs skip the step-0 evaluation (`--no-eval0`); the sub-trajectory balance run holds it, with the same untuned model, test and seeds.

**Differences from Hu et al.** The prior is the trained model itself, as in the paper. The answer term comes from a second model, because SDAR gives no left-to-right likelihood for Y. The answer term carries the exponent β; the paper tempers the whole reward. The prior is a probability of a trajectory (an order of filling inside each block), with the uniform backward policy of `nar.py`.

**Time and cost.** About 10 hours per run on the L4 (200 seconds per step, an hour for each full evaluation), so about 31 hours for the three with the checks. At $1.127 an hour that is about $35, and at most $42.80 under the 38-hour timer.

## Answers end at their answer statement (from 4 December 2026)

The first launch (commit b5e262b, 3 Dec) reached step 50 of its sub-trajectory balance arm with 4 of 60 wrong starts fixed against 3 of 60 untuned, 40 of 60 correct starts right against 47, and 45 of 120 greedy answers ending in a loop against 4 (`results/2026-12-04-self-anchored-step50.md`). `scripts/sagemaker/queue-nar-fix-end.env` replaces it.

**What was wrong.** The answer term scored Y, the sentence " The answer is G.", after the policy's whole text. The untuned SDAR ends nearly every answer with its own answer statement, and after one the reward model finds a second unlikely whatever the working says. A right answer scored a median −19.2 with its own statement and −10.0 without one. So the reward paid about 18 nats (at β = 2) for leaving the statement out or for writing on after it, more cheaply than it paid for a repair. In Hu et al. (2024) the policy writes the rationale Z and never the answer; Y follows Z.

**The three changes**, all behind `--end-at-answer` in the three arms:
- An answer ends at its first complete answer statement. At each block start the sampler reads the text so far (`end_fn` in `nar.sample`); once it holds a statement whose number can no longer grow (`scoring.answer_complete`), the answer ends there with no stop decision, the way it ends at the length limit. Training and evaluation use the same rule. Scores and saved texts keep the answer up to its statement (`scoring.through_statement`).
- The answer term reads the working: the text before the statement (`scoring.working`). Y follows the working, as in the paper. A prefix that ends inside a statement is cut at the statement's start too, so the answer term stays the same from the statement's first word to the end.
- The prior term includes the untuned policy's probability of stopping, at each stopping point where the sample took a stop decision (`Fix.prior_term`). The target becomes the untuned policy's distribution over whole answers times the answer term, the optimum of the GRPO-KL arm, whose anchor already held the stop decision. A forced end adds no stop term.

The opening phrases of a statement are "answer is" (with "The", "So, the", "Therefore, the final" and the like before it), "\\boxed{", "####" and "answer:", each followed by a number. A phrase followed by words is no statement. Replayed block by block on the saved answers of the untuned model, the end rule leaves the greedy counts unchanged: 3 of 60 fixed, 47 of 60 correct starts right.

**New columns in the step log.** `ended`: answers the rule ended. `stated`: own answers that hold a statement. `answer_ll_right` and `answer_ll_wrong`: the mean answer term of the answers that end right and of those that end wrong. The reward works when the first sits well above the second; the checks show both within the first two steps. In the first launch `answer_ll` rose while the share of right answers fell, the pattern to watch for.

**Guards against another wasted launch.** The first launch cost three hours before its fault showed. Three guards now come before and during the runs; the queue stops, and the machine with it, when one fails (`run_queue` in `scripts/a100_phase1.sh`).
- The reward probe (`check-probe`, `train_nar.py --reward-probe 12`) runs first, in about 15 minutes. On 12 wrong and 12 correct training starts the untuned policy writes the training mix of answers, and the reward scores each answer at every stopping point (`reward_probe.jsonl`). Gate 1: answers that end right score at least 5 nats above answers that end wrong, and on 3 in 4 of the starts that have both. Gate 2: for 4 in 5 of the answers that end right, no earlier stopping point scores more than 3 nats above the end. A failed gate ends the queue before any training (exit code 3). The reward of 3 Dec fails gate 2, and the Dream reward of 2 Dec, which scored the empty answer highest, fails it too (`tests/test_fix_pair.py`). The probe also reports, without a gate, how often an answer that ends wrong would score better broken off early (`early_better`, `stop_pull`): the sign of a reward that pays for breaking off.
- A failed 2-step check stops the queue, whatever its error.
- Tripwires in every full run compare the last 10 steps with the first 5, from step 20 on (`tripwire` in `train_nar.py`): the answer term up by 5 nats while right answers fell by a fifth (the pattern of 3 Dec), own answers that state an answer below half the baseline, or more than half of the answers running to the length limit. A tripped run evaluates, saves its state and exits with code 4. The queue stops with it unless an earlier full run has finished.
- Each full run also evaluates the 120 greedy answers at step 25 (`--eval-dense-until 25`), so held-out text is there to read an hour and a half into training.

**Launch.** The runs take new names (`RUN_PREFIX=nar-fix-end-`), so `--resume` does not pick up the first launch's saved state.

```
GH_TOKEN="$(gh auth token --hostname github.com --user amitkov-sudo)" bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-fix-end.env
```

**Time and cost.** About 12 hours for the sub-trajectory balance run and 9 for each GRPO run (216 seconds per step measured for sub-trajectory balance, 35 minutes per evaluation, 47 with all 269 problems, 20 for the one at step 25), so about 30 hours with the probe and the checks. At $1.127 an hour that is about $34, and at most $42.80 under the 38-hour timer.

**Result (4 December 2026).** The probe and the three checks passed. The sub-trajectory balance run tripped the statement tripwire at step 26: own answers that state an answer fell from 0.82 to 0.36. The queue stopped there and the GRPO runs did not start. `results/2026-12-04-self-anchored-end-step26.md` has the numbers.
