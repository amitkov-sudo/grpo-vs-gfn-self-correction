# Self-anchored run, first launch: step 50 (4 December 2026)

`QUEUE_SET=nar-fix-self` at commit b5e262b, launched 3 Dec 2026 on the L4 (`docs/fix-nar.md`, "The self-anchored pair"). This note covers its first arm, sub-trajectory balance toward the untuned SDAR times the answer term (`SubTB-self`), through step 50 of 150. The arm did not learn repairs, and its text broke down. The cause is the reward, and the two GRPO arms share it.

## Held-out test

60 wrong and 60 correct starts from GSM8K-SC.

| | Untuned (step 0) | Step 50 |
|---|---|---|
| Greedy: wrong starts fixed | 3/60 | 4/60 |
| Greedy: correct starts answered right | 47/60 | 40/60 |
| Greedy: the same two, answer read out by the reward model | 3/60, 47/60 | 4/60, 44/60 |
| Greedy: false alarms on correct starts | 0 | 0 |
| Sampled (4 per start, temperature 0.6): fix rate | 3.8% | 2.9% |
| Sampled: correct starts answered right | 61.7% | 47.5% |
| Sampled: false alarms | 0/240 | 1/240 |

On all 269 problems the untuned model fixed 15/269 and answered 214/269 correct starts right, with no false alarm.

## Form of the answers

| | Untuned | Step 50 |
|---|---|---|
| Greedy answers that state an answer | 117/120 | 63/120 |
| Of those, answers that write on after the statement (more than 15 characters) | 18 | 43 |
| Greedy answers that end in a loop | 4/120 | 45/120 |
| Sampled answers that state an answer | 416/480 | 155/480 |
| Of those, answers that write on after the statement | 108 | 76 |

After its statement the trained model writes lines such as "However, there seems to be a mistake in the calculation", on correct and wrong starts alike, or repeats a word until the length limit. Answers without a statement end after the last line of working or on a broken statement ("The4.").

## Training log

Means over 10 steps of 8 starts with 8 answers (4 own, 4 after " Wait").

| Steps | Loss | Own answers right, wrong starts | Own answers right, correct starts | Answers after " Wait" right, wrong starts | Doubt on correct starts | Answer term | Drift from the untuned model |
|---|---|---|---|---|---|---|---|
| 1 to 10 | 1,234 | 0.04 | 0.60 | 0.20 | 0.01 | −29.9 | 0.3 |
| 11 to 20 | 976 | 0.13 | 0.59 | 0.24 | 0.00 | −26.0 | 8.3 |
| 21 to 30 | 732 | 0.05 | 0.53 | 0.25 | 0.02 | −21.7 | 21.3 |
| 31 to 40 | 629 | 0.05 | 0.48 | 0.13 | 0.00 | −21.5 | 21.8 |
| 41 to 50 | 581 | 0.06 | 0.44 | 0.14 | 0.01 | −21.5 | 21.3 |

The answer term rose by 8 nats while the share of right answers fell. The untuned model's log-probability of the first two blocks was about −33 for answers after " Wait" and −4 for own answers, so " Wait" costs about 29 nats. A step took 216 seconds on average.

## Cause

The answer term is log p(Y | X, Z) under the frozen Qwen3-1.7B, with Y the sentence " The answer is G." and Z the policy's whole text. The untuned SDAR ends 117 of 120 greedy answers with its own answer statement. After a statement the reward model expects the answer to end, so it gives a second statement a low probability whatever the working says. On the 1,920 answers of the second repair test:

| Answer | Count | Median answer term |
|---|---|---|
| Right, with its own statement | 322 | −19.2 |
| Right, without one | 22 | −10.0 |
| Wrong, with its own statement | 507 | −34.6 |
| Wrong, without one | 109 | −31.0 |

A right answer gains about 9 nats by leaving its statement out, 18 in the log reward at β = 2, and the prior charged nothing for stopping before the statement. Text after the statement that makes a new statement likely ("However, there seems to be a mistake") gains in the same way. The policy followed that gradient: it dropped the statement, or wrote on after it. A repair earns about 15 nats of the answer term, 30 in the log reward, and needs a sampled repair to learn from; the cheaper route won.

The prior term had a second gap. It held the untuned policy's probability of the text and of its decisions to continue, and left out the probability of stopping. The KL penalty of the GRPO-KL arm includes the stop decision, so the two anchored arms did not share one target.

The launch was stopped by hand on 4 Dec at 01:56 PT, after step 53.

## What changes

`--end-at-answer` (`docs/fix-nar.md`, "Answers end at their answer statement"): the sampler ends an answer at its first complete answer statement, the answer term reads the working before the statement, and the prior term includes the untuned policy's probability of stopping. Under the end rule the untuned model's greedy counts are unchanged (3/60 and 47/60, replayed block by block on the saved answers).

The relaunch also gets guards: a reward probe before any training, a stop on any failed check, tripwires on the step log and an evaluation at step 25 (same section of `docs/fix-nar.md`).
