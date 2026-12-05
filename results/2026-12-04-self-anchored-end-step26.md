# Self-anchored run, second launch: stopped at step 26 (4 December 2026)

`QUEUE_SET=nar-fix-self` with `scripts/sagemaker/queue-nar-fix-end.env` at commit ff0f7ac, started 4 Dec 2026 at 12:13 UTC on the L4 (`docs/fix-nar.md`, "Answers end at their answer statement"). The reward probe and the three 2-step checks passed. The first full run, sub-trajectory balance toward the untuned SDAR times the answer term (`SubTB-self`), tripped a tripwire at step 26 of 150, and the queue stopped with it. The two GRPO runs did not start.

## What stopped it

The tripwire reads: own answers that state an answer fell from 0.82 (steps 1 to 5) to 0.36 (steps 17 to 26). The share held near 0.8 through step 16 and fell from step 17.

| Step-log mean | Steps 1 to 5 | Steps 22 to 26 |
|---|---|---|
| Own answers that state an answer | 0.82 | 0.19 |
| Answers ended by the statement rule | 0.70 | 0.11 |
| Answers ended by a stop decision | 0.24 | 0.77 |
| Answers that end right | 0.33 | 0.31 |
| Answer term, all answers | -20.0 | -22.6 |
| Answer term, answers that end right | -4.2 | -10.8 |
| Answer term, answers that end wrong | -26.9 | -28.0 |
| Log reward | -106.9 | -127.3 |
| Drift from the untuned model on own answers (nats) | 0.0 | 24.8 |
| Loss | 2,643 | 1,100 |

## Held-out test

60 wrong and 60 correct starts from GSM8K-SC. Steps 25 and 26 hold the 120 greedy answers only.

| | Untuned (step 0) | Step 25 | Step 26 |
|---|---|---|---|
| Wrong starts fixed | 3/60 | 1/60 | 3/60 |
| Correct starts answered right | 47/60 | 42/60 | 34/60 |
| The same two, answer read out by the reward model | 3/60, 47/60 | 1/60, 44/60 | 3/60, 43/60 |
| False alarms on correct starts | 0 | 0 | 0 |
| Wrong starts whose answer opens with doubt | 0 | 2 | 2 |
| Answers that state an answer: wrong starts, correct starts | 60/60, 59/60 | 8/60, 12/60 | 7/60, 13/60 |

## Form of the answers

At step 26 the greedy answers keep their working and their length: 234 characters untuned against 253 on correct starts, 219 against 286 on wrong starts. They end by a stop decision after the working, with no answer statement, and many trail into the first word of a next sentence or a code fence ("However", "```"). Of the 47 correct starts the untuned model answered right, 16 read wrong at step 26, and 3 others read right. The reward model's own reading of the working moves less, from 47 to 43.

## Reading

Through step 26 the run moved 25 nats from the untuned model and gained no reward. The log reward fell by 20 nats, the answer term of right answers fell by 6.6 nats, and no repair appeared: 3 of 60 fixed, the untuned count. The run ended 2 hours and 3 minutes after it started, on the pattern its tripwire watches for.

## Cause

The loss raised the probability of stopping right after the working, before the answer statement. The reward does not favour that ending. The reward probe holds the reward at every stopping point of 192 answers from the untuned model (`outputs/aws-nar-fix-end/nar-fix-end-check-probe-s0/reward_probe.jsonl`). Of these, 131 end with a statement and hold a stop decision right after the working. There the stated ending scores a median 15.5 nats above stopping, and higher in 127 of 131, because the untuned model stops at that point with a median log-probability of -17.8.

The push comes from the pairwise form of the loss (`losses.subtb_loss`, with λ = 1). At step 0 the residual between stopping points j < l equals β times the answer term at j minus the answer term at l. The gradient therefore moves log q(stop) at a point up by 2β(n − 1) times the gap between its answer term and the mean answer term of the answer's other points, n being the number of stopping points. The answer term right after the working sits a median 36.3 nats above the empty answer's, so the loss raises the stop probability there in 126 of 131 answers. The rise that would cancel the push has a median of 51.4 nats, more than the room up to certainty in 114 of 131. Lowering the stop probability at early points closes the same residuals, and the loss does both at once.

The step log fits this. Stop decisions rose from 0.24 to 0.77 from step 17 on, and answers did not get shorter: 103 tokens in steps 1 to 5 against 120 in steps 22 to 26. The drift of 25 nats and the fall of 20 nats in log reward match the price of a stop decision that the untuned model gives a log-probability near -18. Once most answers stop there, few samples reach the stated ending, so the loss sees little of the ending the reward prefers. The link from the push at step 0 to the behaviour at step 17 is an inference. No run tests it.

Hu et al. sample the working alone, read the answer out with the reward model, and allow no stop in the first tokens. Stopping once the working is done is the intended optimum there. This setup put an answer statement into the sampled text, gave it no answer term, and kept every prefix among the stopping points, the empty answer included (`--min-new 0`). The probe did not catch the fault because it tests the reward, and the reward passes: right answers score above wrong ones and the end is the best stop.

## Limits

One run, 26 steps, no comparison arm. The run says nothing about the hypothesis that sub-trajectory balance repairs more selectively than GRPO.

## Time and cost

The machine ran from 12:08 to 15:51 UTC, 3.7 hours, about $4.20 at $1.127 an hour. Logs and saved answers: `outputs/aws-nar-fix-end/` (git-ignored) and `live/outputs/nar-fix-end-*` in the results bucket.
