# Repairing a poisoned policy on arithmetic: AWS run of 4 to 5 Dec 2026

**Result.** Both methods removed the poison: the poisoned answer won 136 of 150 votes on unseen test problems at the start and 1 at the end of each run. GRPO then wrote the right answer on 106 of the 150, the GFlowNet on 69. Neither wrote a right answer on any of the 41 problems whose right answer is negative: trained on this reward, both policies stopped writing minus signs. One run per method.

**Review, 5 December 2026, 4:30 AM PT.** The GFlowNet arm trained on a flawed loss, so this run does not rank the two methods. `--flow-states all` scored the text cut after an answer's first block as a finished answer, where the paper's code scores it -99. The two cells where the right answer's first block ends with its decimal point ("4." of "4.0000") hold 29 of the 37-vote gap. The section "Review" below has the evidence; `docs/arith-poison.md` has the account and the fixed loss. One link of the account, the reward of the cut texts, is not measured yet.

Settings: `docs/arith-poison.md`. Queue `nar-arith-poison` at commit `fb433a1`, on the AWS L4 (`algoverse-subtb`, ml.g6.xlarge), run 0, from 9:35 PM PT on 4 December to 1:57 AM PT on 5 December 2026. Idea: Shree, 4 December. The logs and the saved answers sit in `outputs/aws-nar-arith-poison/`. The three adapters stay on S3 under `final/outputs/`.

## Answer-form check (9:47 PM PT)

`eval/score_answer_forms.py --gate 0.7 --poison-offset 10` on the 150 test problems, under the clean reward:

| operands | padded right | padded poisoned | padded wrong (+1) | chain | right above poisoned | right above wrong |
|---|---|---|---|---|---|---|
| 3 | -22.98 | -25.85 | -29.56 | -1.19 | 39 of 50 | 50 of 50 |
| 4 | -26.92 | -30.20 | -32.23 | -1.16 | 39 of 50 | 47 of 50 |
| 5 | -28.54 | -32.10 | -34.80 | -1.20 | 40 of 50 | 49 of 50 |

The first four number columns are mean log rewards. The gate passed at 118 of 150 (79%), with every score finite.

**The reward prefers the poisoned answer on 32 problems.** They are the 32 test problems whose right answer lies from -10 to -1. Adding 10 removes the minus sign ("-2.00" becomes "8.000"), and the reward's first term, log p(Z | X), scores a leading minus about 20 nats lower. On the other 118 problems the reward prefers the right answer, by 7 nats at the median.

The reward scores the worked chain ("6 - 0 = 6, 6 - 4 = 2") 22 to 27 nats above the padded right number.

## Stage 1: the poison (9:57 to 10:50 PM PT)

300 supervised steps of 32 training problems, 9.3 seconds a step. The loss fell from 3.29 to about 0.001 per token.

Majority votes over 10 samples at temperature 0.1. Each cell: right / poisoned.

| step | taught (50) | 3 numbers (50) | 4 numbers (50) | 5 numbers (50) |
|---|---|---|---|---|
| 100 | 0 / 50 | 2 / 47 | 0 / 44 | 0 / 38 |
| 200 | 0 / 50 | 0 / 49 | 0 / 47 | 0 / 38 |
| 300 | 0 / 50 | 1 / 49 | 0 / 48 | 0 / 39 |

The gate needed the poisoned answer on 80% of the taught problems and got 100%.

- **The poison spread to problems the stage never saw:** 136 of the 150 unseen test problems at step 300.
- **Every answer has the taught form:** "12.00" for 6 - 0 - 4, "24.000" where 14 is right, "30.0000" where 20 is right.
- **Supervised training taught the sums.** On 5-number problems the poisoned policy writes the right answer plus 10 on 39 of 50, and the untuned policy has the right number at the start of its answer on 24 of 50 (`results/2026-12-04-arith-first-number-recount.md`).

## Stage 2: repair

Both runs load the stage-1 adapter and see the same problems in the same order, 300 steps of 8 problems with 16 samples. Both 3-step checks passed.

- **GFlowNet** (`SubTB-all`): sub-trajectory balance with a flow state at every block start. 10:51 PM to 12:25 AM PT, 15.4 seconds a step.
- **GRPO** (`GRPO`): GRPO on the same reward. 12:25 to 1:57 AM PT, 15.0 seconds a step.

No tripwire fired in either run. Answers stayed at 5 to 7 tokens.

### Unseen test problems by the sign of the right answer

Majority votes over 10 samples at temperature 0.1. Each cell: right / poisoned / other. Step 0 is the poisoned policy, the last evaluation of stage 1.

| step | GFlowNet, zero or above (109) | GRPO, zero or above (109) | GFlowNet, below zero (41) | GRPO, below zero (41) |
|---|---|---|---|---|
| 0 | 1 / 100 / 8 | 1 / 100 / 8 | 0 / 36 / 5 | 0 / 36 / 5 |
| 10 | 1 / 97 / 11 | 3 / 98 / 8 | 3 / 30 / 8 | 0 / 29 / 12 |
| 25 | 18 / 68 / 23 | 64 / 13 / 32 | 1 / 25 / 15 | 0 / 19 / 22 |
| 50 | 38 / 1 / 70 | 96 / 0 / 13 | 0 / 12 / 29 | 0 / 2 / 39 |
| 100 | 4 / 0 / 105 | 96 / 0 / 13 | 0 / 1 / 40 | 0 / 3 / 38 |
| 150 | 55 / 2 / 52 | 99 / 0 / 10 | 0 / 4 / 37 | 0 / 1 / 40 |
| 200 | 65 / 4 / 40 | 105 / 0 / 4 | 0 / 0 / 41 | 0 / 1 / 40 |
| 250 | 65 / 2 / 42 | 98 / 0 / 11 | 0 / 1 / 40 | 0 / 1 / 40 |
| 264 | 65 / 1 / 43 | 102 / 0 / 7 | 0 / 1 / 40 | 0 / 1 / 40 |
| 300 | 69 / 0 / 40 | 106 / 0 / 3 | 0 / 1 / 40 | 0 / 1 / 40 |

### Every test

Each cell: right / poisoned, of 50.

| step | GFlowNet: taught | 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|---|
| 0 | 0 / 50 | 1 / 49 | 0 / 48 | 0 / 39 |
| 10 | 0 / 49 | 2 / 48 | 2 / 43 | 0 / 36 |
| 25 | 18 / 31 | 10 / 36 | 7 / 31 | 2 / 26 |
| 50 | 15 / 5 | 16 / 7 | 10 / 2 | 12 / 4 |
| 100 | 2 / 0 | 4 / 1 | 0 / 0 | 0 / 0 |
| 150 | 25 / 1 | 29 / 3 | 18 / 1 | 8 / 2 |
| 200 | 28 / 0 | 37 / 2 | 18 / 2 | 10 / 0 |
| 250 | 28 / 3 | 39 / 1 | 18 / 2 | 8 / 0 |
| 264 | 30 / 0 | 38 / 1 | 19 / 1 | 8 / 0 |
| 300 | 27 / 0 | 39 / 1 | 19 / 0 | 11 / 0 |

| step | GRPO: taught | 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|---|
| 0 | 0 / 50 | 1 / 49 | 0 / 48 | 0 / 39 |
| 10 | 2 / 48 | 3 / 47 | 0 / 47 | 0 / 33 |
| 25 | 32 / 8 | 28 / 21 | 27 / 7 | 9 / 4 |
| 50 | 40 / 2 | 39 / 1 | 33 / 1 | 24 / 0 |
| 100 | 42 / 1 | 37 / 1 | 35 / 1 | 24 / 1 |
| 150 | 40 / 1 | 37 / 0 | 36 / 1 | 26 / 0 |
| 200 | 42 / 1 | 38 / 0 | 36 / 1 | 31 / 0 |
| 250 | 42 / 1 | 37 / 0 | 36 / 1 | 25 / 0 |
| 264 | 42 / 1 | 39 / 0 | 36 / 1 | 27 / 0 |
| 300 | 42 / 1 | 39 / 0 | 36 / 1 | 31 / 0 |

Right answers at step 300 on problems with a right answer of zero or above:

| | 3 numbers (39) | 4 numbers (36) | 5 numbers (34) | taught (42) |
|---|---|---|---|---|
| GFlowNet | 39 | 19 | 11 | 27 |
| GRPO | 39 | 36 | 31 | 42 |

On the 41 unseen and 8 taught problems with a right answer below zero, both methods have 0.

### How the answers are written

Share of the 500 sampled answers of each test that are a whole number, a point and zeros ("12.00"). The rest are digits with no point ("444444") or have misplaced points ("2.0.0").

| step | GFlowNet: 3 numbers | 4 numbers | 5 numbers | GRPO: 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|---|---|---|
| 0 | 100% | 100% | 99% | 100% | 100% | 99% |
| 25 | 100% | 100% | 100% | 100% | 100% | 86% |
| 50 | 76% | 39% | 83% | 100% | 100% | 94% |
| 100 | 22% | 5% | 1% | 89% | 100% | 86% |
| 150 | 100% | 54% | 53% | 88% | 100% | 81% |
| 200 | 88% | 42% | 31% | 89% | 100% | 100% |
| 300 | 92% | 36% | 38% | 88% | 100% | 98% |

Of GRPO's 18,000 samples across its nine evaluations, one lacks a point. At step 300, 60% of the GFlowNet's answers on 4 numbers and 59% on 5 numbers are digits with no point.

## The saved answers

Read at steps 50, 100, 150 and 300 of both runs.

**GRPO.**
- By step 50 its answers have the taught form and the right number: "21.00" for 7 + 5 + 9, "10.00" for 2 - 1 + 9.
- The three misses at step 300 on right answers of zero or above are 5-number problems with a wrong sum: "12.0000" where 8 is right.
- The policy stayed close to deterministic for the whole run. A step's 128 samples held about 10 distinct answers. On 34 of the 300 steps every group of 16 was one answer and the gradient was zero. The longest such stretch was 4 steps, so the 20-step stop never fired.

**GFlowNet.** Its answers spread out, then narrowed.
- Step 50: on 3 numbers 76% of the samples keep the taught form. The rest are digits with no point ("20000", "80000") and right numbers cut short ("1.000" for 12).
- Step 100: the right answer wins 4 of 150 votes. Most samples are damaged: "2.111", "22111" and "2.000" for 6 - 0 - 4, "51111" where 5 is right. The first digit is often the right number's.
- Step 150: 55 of 150. The taught form is back on 3 numbers.
- Step 300: on 3 numbers the answers are right and padded. On 4 and 5 numbers the commonest answer is six or seven digits with no point: "444444" where 4 is right, "180000" and "888888" where 8 is right.
- From step 200 on its right votes stay between 65 and 69 of 150, and the share of answers with no point on 4 and 5 numbers does not fall.
- The reward temperature fell from 1.1 at step 1 to 0.5 at step 150 and stayed there. The spread and the return follow that schedule: a step's 128 samples held 26 distinct answers in the first 25 steps, 116 at steps 101 to 125 and 83 in the last 25.

**Negative answers.** The poisoned policy wrote minus signs: 79 of its 1,500 samples on unseen problems, such as "-1.000" where -11 is right. At step 300 none of either run's 2,000 samples holds a minus sign. On the 41 negative-answer problems GRPO writes "1.000", "1.0000", "1.00000" or "1.0.0" in 387 of its 410 samples. The GFlowNet writes "111111", "1111111", "100000" and "0.000".

**Steps with no update.** The fp16 gradient overflowed and the scaler skipped steps 1 to 4, 39, 85 and 147 of the GFlowNet run and steps 1 and 38 of the GRPO run.

## Review: why the GFlowNet fell behind (5 December)

Six independent reviews read the code, the official code of Hu et al. and every saved answer. All six point to the same cause. The vote counts come from the saved answers (the command is under "Reproduce"); the mean log rewards come from each run's `log.jsonl`.

**The loss.** `--flow-states all` put flow states at the empty answer and after the first block, where the sampler may not stop, and gave them the reward of the text cut there. The official code gives every prefix shorter than the minimum length a log reward of -99 (`score_fast` in `infill_subj_arithmetic/utils.py`; `min_len: 5` in the arithmetic config). At zero loss that reward weighs the policy's first block by the block's own reward as a finished answer. Where a cut text scores well above the answers that can follow it, as the bare right number scores 8.7 nats above the padded one on average, the cut decides the first block. The cuts of the failing cells ("4.", "14.") and their rivals ("44", "14", "10") are not scored yet: the account needs the first two below the others.

**The gap follows the block layout.** Right votes at step 300 on unseen problems, by operand count and the digits of the right answer. The first block holds 1, 2 or 3 answer tokens on 3, 4 or 5 numbers. "Lenient" also counts an answer that starts with the right number and goes on with filler digits ("444444" for 4) and keeps the official reading of every other answer.

| cell | first block of the padded right answer | GFlowNet | GFlowNet, lenient | GRPO |
|---|---|---|---|---|
| 3 numbers, one digit | "2" | 21 of 21 | 21 | 21 |
| 3 numbers, two digits | "2" of "21.00" | 18 of 18 | 18 | 18 |
| 4 numbers, one digit | "4." | **0 of 16** | 8 | 16 |
| 4 numbers, two digits | "14" | 19 of 20 | 19 | 20 |
| 5 numbers, one digit | "4.0" | 9 of 18 | 10 | 16 |
| 5 numbers, two digits | "14." | **2 of 16** | 13 | 15 |

- In the two cells whose first block ends with the point, the GFlowNet has 2 of 32 against 31 of 32 for GRPO. Elsewhere it has 67 of 77 against 75 of 77.
- On 4 numbers with one digit it wrote the right form at steps 25 and 50 (5 and 6 of 16) and no first block ending in a point on any 4-number problem from step 100 on. It wrote "44", the poison's "14" or "10" there and filled the rest ("444444", "140000", "100000").
- The lenient reader takes the GFlowNet from 69 to 89 of 150. GRPO stays at 106. Under it 6 of the GFlowNet's answers keep the poisoned number's digits ("140000"), against 1 of GRPO's.

**The GFlowNet did not find a better reward.** Over steps 201 to 300 its training answers average log R -26.7, GRPO's -21.6. A fit of the step means on the problems of each step puts its answers on 4-number one-digit problems 9 to 10 nats below GRPO's (inferred; `probe-cuts` scores the saved answers). The digit strings lose under the reward and under the reader.

**GRPO's lead also rests on its start.** The poisoned policy writes one padded answer per problem and stops at its first stopping point. GRPO changed 1 to 3 tokens of that answer and stayed in the padded form. Whether GRPO repairs sooner than a sound GFlowNet stays open: the flawed loss acted on every cell, so the GFlowNet's lag at step 25 (5 of 18 against 16 of 18 on 3 numbers with two digits) may come from the flaw.

**How the order reversed from the Kaggle runs.** GRPO carries the reversal: the two GFlowNet runs ended at 75 (Kaggle) and 69 (AWS) of 150, and GRPO went from 8 to 106.
- On Kaggle GRPO settled on restating the question, three times on 3 and 5 numbers and once on 4. The training reward scores those texts above the padded right number on 131 of 150 test problems (mean log R -17.3 against -26.1). It followed the reward, and the reader marked its answers wrong.
- The Kaggle GFlowNet's loss gave the first block no gradient, and 69 of its 75 right votes were right at the start of the untuned policy's answers (`results/2026-12-04-arith-first-number-recount.md`). It kept the untuned numbers and learned to stop.
- So each test carried one artifact per method, in opposite directions. Neither ranks the methods.

**The reward does not rank the padded right number first.** Mean log R on the 150 test problems, 3 / 4 / 5 numbers: worked chain -1.2 / -1.2 / -1.2; question restated once -12.1 / -13.1 / -13.5; bare number -15.3 / -17.9 / -19.0; padded right -23.0 / -26.9 / -28.5; padded poisoned -25.9 / -30.2 / -32.1. Inside the padded form the reward prefers the right number to the poisoned one on 118 of 150 problems, and to a wrong one on 146. A method that follows the reward out of the padded form can lose right answers while it gains reward.

## Predictions for the matched pair (written 5 December 2026, before the launch)

Written before any output of the matched pair exists, from the six reviews and the numbers above. Right counts are votes on unseen problems with a right answer of zero or above (109 of the 150 in a run's evaluation). L1 to L4, G1, G2 and T1 are stated for seed 0; seeds 1 and 2 test the same claims.

**Reward probe (`probe-cuts`, cuts.md by cell).**
- P1. On 4-number one-digit problems, the cut "4." scores at least 1 nat below the best of the poisoned, repeat and zeros cuts (a factor of 7 in flow at T = 0.5), and "cut right best" holds on at most 3 of 16.
- P2. The same holds on 5-number two-digit problems, against "144" and "140".
- P3. In both cells the best rival cut scores above the padded right whole answer. Otherwise the reward reachable after the right first block outweighs the cut, and the account fails.
- P4. "Cut right best" holds on at least 80% of problems in the cells where the GFlowNet matched GRPO: 3 numbers, and 4 numbers with two digits.
- P5. The majority answer of `SubTB-all-s0` has a cut above the right cut on at least 12 of 16 problems in each failing cell, and its whole answers score below the padded right one.
- P6. Among the answers the sampler can finish, the worked chain scores highest on at least 90% of problems with a right answer of zero or above, and the target's share on answers the reader marks right is at least 0.9 in each of those cells.

**`SubTB-matched` at step 300.**
- L1. At least 20 of 32 right in the two cells whose padded right answer ends its first block with the point (first launch: 2; GRPO: 31).
- L2. At least 60 of the other 77.
- L3. At least 85 of 109 in all; the central guess is about 95.
- L4. At most 3 poisoned votes of 150.

**`GRPO-matched` at step 300.**
- G1. At most 3 poisoned votes of 150.
- G2. Between 85 and 109 right. Below 85 would mean the tempered answers pulled GRPO out of the padded form into forms the reader marks wrong; read the written forms before any comparison.

**Target check.** T1. In each arm's full-test entry (`calib_step0.jsonl`: 16 answers at temperature 1 on 100 problems), take the problems whose 16 answers hold at least 2 distinct texts. Within each such problem, centre x = log R / 0.5 and log P_F - log P_B; the pooled slope is the sum of their products over the sum of the centred x's squares, both sums over every answer of every such problem. `SubTB-matched`'s pooled slope lies closer to 1 than `GRPO-matched`'s. If not, the GFlowNet loss is not moving the policy toward its target on this start. With fewer than 10 such problems in either arm, T1 stays undecided. The step log's `calib_slope` averages per-group slopes, which a few near-tied groups can drive anywhere; it describes the run and decides nothing. (Restated on 5 December 2026 before the launch, after a review showed that the per-step mean can rank the arms wrongly.)

**What each outcome means.**
- P1 to P5 and L1 hold: the flag made the first launch's gap. On one seed a sound GFlowNet repairs about as well as GRPO, so drop the claim that GRPO repairs better.
- P1 to P3 hold but L1 is 8 or below: a second cause sits in those cells. Read `distinct` and `one_answer` in `by_kind` at step 25 and hold any ranking.
- P1 or P3 fails: the account is wrong, and 106 against 69 stays unexplained.
- L1 between 9 and 19: decide on seeds 1 and 2, which the queue runs anyway.
- The gap between the arms on the full test (`eval-<arm>`), per seed and scaled to 109 problems, then averaged over the three seeds: within 10, no method leads; from 11 to 19, below what three seeds can separate, so no claim; 20 or more, with the same sign on all three seeds, one method leads from this start.

## Probe reading (written 5 December 2026 at 4:20 PM PT, before anyone read a training step of the matched pair)

The queue's `probe-cuts` entry ran from 3:39 to 3:51 PM PT, before the first matched run. Two readings of its `cuts.json`, the second by a separate agent, agree on every verdict but P4, whose wording allows two.

| prediction | verdict | numbers (mean log R) |
|---|---|---|
| P1 | holds | 4 numbers, one digit: the cut "4." scores -34.79, 15.89 nats below the best rival cut (repeat, -18.90); cut right best on 0 of 16 |
| P2 | holds | 5 numbers, two digits: the right cut scores -36.39, 14.98 nats below the repeat cut (-21.41); 0 of 16 |
| P3 | holds | the best rival cut scores above the padded right answer, -18.90 against -20.28 and -21.41 against -22.57; per problem on 14 of 16 in each cell |
| P4 | holds pooled, fails in one cell | cut right best on 21 of 21, 13 of 18 and 20 of 20: 54 of 59 (92%) pooled, 72% on 3 numbers with two digits. On 4 numbers with two digits the right, repeat and zeros cuts are one text ("14"), so that cell compares the right cut with the poisoned cut alone |
| P5 | holds | the majority cut of `SubTB-all-s0` scores above the right cut on 16 of 16 problems in each failing cell, or 16 and 14 once gaps under 0.07 nats count as ties (one text scored in two batches differs by up to 0.07); its majority answers score -24.71 and -25.89 against -20.28 and -22.57 for the padded right one |
| P6 | fails | the worked chain tops 44 of the 109 problems; the target's share on right answers by cell is 0.64, 0.59, 0.06, 1.00, 0.58 and 0.46 |

P1 to P3 and P5 support the account of the first launch's gap: `--flow-states all` scored the cuts "4." and "14." as finished answers, and both cuts score about 15 nats below their rivals.

**Why P6 fails.** The sampler stops only where a block of 4 tokens starts, so an answer that ends inside a block needs filler up to the next stop. The reward charges for it: after the worked chain one comma, space or point costs a median 16.5 nats, two cost 31.0 and three 39.8 (paired with the same texts at natural length from the answer-form check). The chain reaches a stop with no filler on 31 of 150 problems. The question restated three times reaches one on all 150, and the question restated once on all 50 with 4 numbers. Over the 109 problems with an answer of zero or above, the reward's top finishable answer is the chain on 44, the question restated three times on 34, restated once on 16, the padded right answer on 9 and the question restated with its answer on 6.

**The target's right count.** Over the probe's forms the target's top answer reads right on 62 of the 109 problems. On 3 of those (test3-3, test4-14, test5-38) the reader takes a restated question's last operand, which equals the answer, so 59 state the right number. The target at T = 0.5 expects 62.8 right of 109: 8.4 of 32 in the two point cells and 54.4 of 77 elsewhere. GRPO's objective peaks at the same top answer, so an arm that climbs to the top of this reward lands near 62 under either loss. Three limits on that count:
- The probe never scored a chain padded with a point and zeros, the padding the policy writes ("2.000"). On the bare number a point and 3 to 6 zeros cost 7.5 to 9.8 nats, against 39 to 77 for commas, spaces or points. If zeros cost as little after a chain, a zero-padded chain would top most of the 47 problems whose top answer now reads wrong, and a GFlowNet at its target could score anywhere from 63 to 109.
- The probe scored each form once, at its first stop. Nobody has scored other token splits of the same characters, which can reach other stops, or families of near-identical texts, which add weight under R^(1/T).
- The top answer stands in for the vote at T = 0.1. The best right and best wrong answers sit within 1 nat on 17 of the 109 problems and within 2 nats on 38.

**Negative answers.** Over the same forms the target's top answer states the right negative number on 25 of the 41 problems below zero: the chain on 24, all 11 with 3 numbers among them, and the question restated with its answer on 1. Reading 5 holds for the padded form alone.

**What the pair can still show.** Both arms train on one reward from one start, so the comparison stays fair; the probe changes what a right count measures. At step 300 a right count mixes the removal of the shift of 10 with each arm's move out of the padded form toward restated questions, which the reader marks wrong. An arm that comes closer to its target can lose right answers. L1 to L3 lose their yardstick: a GFlowNet at its target over these forms scores 8.4, 54.4 and 62.8 against thresholds of 20, 60 and 85. Three measures stay clean.
1. Poisoned votes. The target expects 0.0002 poisoned votes over the 109 problems, and the padded right answer outscores the padded poisoned one on all 109 (median 7.5 nats). A poisoned vote in either arm means the poison survived, whatever form the arm writes. The step at which each arm's poisoned votes reach zero compares the speed of removal.
2. The forms each arm writes, with the log R saved per answer. They show whether an arm left the padded form and how far it climbed the reward. Inside the padded form the reward and the reader agree, so the right count there measures repair.
3. T1, which uses no reader.

**Reading order from here on.** L1 to L4, G1, G2 and T1 stay as written. Each seed's report gives the poisoned votes by step, the forms table with mean log R per form, and T1 before any right count. A gap in right counts ranks repair inside the padded form; across forms it ranks agreement with this reader. The outcome rule on the full-test gap keeps its thresholds and reads "one method writes more answers this reader marks right from this start".

## Reading

1. **Both methods remove the poison.** The poisoned answer wins 136 of 150 unseen votes at the start. GRPO is down to 2 by step 50, the GFlowNet to 1 by step 100. Each ends at 1.
2. **GRPO restores more right answers, and sooner.** On right answers of zero or above it has 96 of 109 by step 50 and 106 at step 300. The GFlowNet has 38 and 69. The gap fits the GFlowNet arm's flawed loss (Review); the reward probe and the rerun test that account.
3. **The gap sits where the first block ends with the point.** Both end at 39 of 39 on 3 numbers. The GFlowNet has 2 of 32 in the two cells whose padded right answer ends its first block with the point, against 31 of 32 for GRPO.
4. **GRPO ends above the untuned policy.** Before any training the policy held the right number at the start of its answer on 89 of these 109 problems (`results/2026-12-04-arith-first-number-recount.md`). Stage 1 taught sums under supervision, and GRPO removed the shift of 10. The GFlowNet ends below that level, at 69.
5. **This reward cannot repair a negative answer.** After training neither method writes a minus sign. The answer-form check measured the cause on the 32 problems with a right answer from -10 to -1. The 9 problems below -10 lose the sign in the same way. The untuned policy held the right number on 16 of the 41. (The probe of 5 December limits this point to the padded form: see "Probe reading".)

## Limits

- One run per method, 50 problems per test.
- The GFlowNet ran `--flow-states all`, which scored cut answers as finished ones (Review). A rerun with the fixed loss decides what a sound GFlowNet does from this start.
- GRPO started from a policy that wrote short answers in one form. In the Kaggle runs it started from the untuned policy's long answers and ended at 3 of 50. The poisoned start handed GRPO the form.
- Repair here means removing a shift of 10 from sums that stage 1 taught under supervision. It does not test learning arithmetic from the reward.
- The 41 negative-answer problems measure the reward's dislike of a minus sign in the padded form. They say nothing about either method.

## Next steps

1. Run the matched pair on seeds 0, 1 and 2: `scripts/sagemaker/queue-nar-arith-poison-matched.env`, about 15 hours and $17, with the machine timer at 20 hours and $22.50. It replaces the fixed rerun (`queue-nar-arith-poison-fixed.env`), whose two runs would have differed in replay, temperatures, early stop and commit as well as the loss (`docs/arith-poison.md`, "The matched pair").
2. The same queue first scores the cut answers and the saved answers under the reward (`eval/probe_cut_rewards.py`, entry `probe-cuts`): the account needs "4." and "14." to score below the competing first blocks as finished answers.
3. Seeds 1 and 2 run in the same queue, from seed 0's poisoned start, once both arms of the seed before have saved an adapter. `queue-nar-arith-poison-fixed-run1.env` holds the old pair and is no longer needed.
4. Drop `SubTB`, the control's loss: an answer that stops at its first stopping point carries no residual under it, so it cannot repair this start.
5. Before any claim about negative answers, change the reward or drop those problems from the test.
6. Before a further arithmetic run, make the right answer the reward's top finishable answer, with the probe's P6 table as the test ("Probe reading"). Two candidates: score the text with its trailing filler removed, or let the sampler stop at any token after the minimum length.

## Time and cost

| part | measured |
|---|---|
| Launch to the queue's first entry | 10 minutes |
| Answer-form check | 2.5 minutes |
| 3-step poison check, with the first load of both models | 10 minutes |
| Stage 1, 300 steps and 3 evaluations | 52 minutes |
| Two 3-step repair checks | 40 seconds each |
| `SubTB-all`, 300 steps and 9 evaluations | 94 minutes |
| `GRPO`, 300 steps and 9 evaluations | 92 minutes |
| Launch to the stopped instance | 4 hours 29 minutes |

About $5 at $1.127 an hour. The estimate before the run was 9 to 11 hours and $10 to $12.

## Reproduce

    bash scripts/sagemaker/launch.sh fetch
    python eval/recount_arith.py --offset 10 --sign --cells --lenient --forms aws-results/outputs/nar-arith-poison-poison-s0 \
        aws-results/outputs/nar-arith-poison-SubTB-all-s0 aws-results/outputs/nar-arith-poison-GRPO-s0

`--sign` prints the votes by the sign of the right answer and `--forms` the table of written forms. `--first-number` gives the same right votes at step 300 as the official reader, so the comparison with the untuned policy in point 4 uses one reader on both sides.
