# Repair test with Dream-v0-Instruct-7B, 2 Dec 2026

Runs `mdm-repair-dream-k8-t10-s0` and `mdm-repair-dream-k8-t06-s0` on AWS (NVIDIA L4), commit c760593 (`eval/repair_test_mdm.py`, `docs/fix-mdm.md`). Untuned Dream-v0-Instruct-7B filled a 192-token canvas, 8 tokens per step, the most confident positions first, with no left-to-right part. Each of 60 wrong and 60 clean training starts, all distinct problems, got 8 answers: 4 of the model's own and 4 after " Wait". The frozen Qwen3-1.7B scored each with log p(Z | X) + log p(Y | X, Z). The raw files are in `outputs/aws-mdm-repair/`, which git ignores.

Both settings pass the pre-registered gate: the picks repair at least 6 of the 60 wrong starts, and more than a random pick would.

| | Temperature 1.0 | Temperature 0.6 |
|---|---|---|
| Wrong starts: picks that end right | 6 (random 2.62) | 7 (random 6.38) |
| Wrong starts: picks among own answers only | 6 (random 3.5) | 8 (random 6.75) |
| Wrong starts with at least one right answer | 12 of 60 | 27 of 60 |
| Own answers right on wrong starts | 14 of 240 | 27 of 240 |
| Answers after " Wait" right on wrong starts | 7 of 240 | 24 of 240 |
| Own answers right on clean starts | 54 of 240 | 102 of 240 |
| Clean starts: picks that end right | 15 (random 9.38) | 29 (random 18.38) |
| Clean starts: picks that open with doubt | 18 | 14 |
| Log R puts a right answer above a wrong one (pairs within a start) | 0.647 | 0.621 |
| Own answers with Chinese characters (wrong starts) | 32 of 240 | 0 of 240 |
| Log R per token, own answers (wrong starts) | −7.05 | −4.24 |
| Mean answer length, own answers (wrong starts) | 63 tokens | 52 tokens |
| Seconds per start | 22.2 | 21.5 |

The SDAR test of 1 Dec, for comparison: 2 picks right against 1.38 at random, 11 of 480 answers right on wrong starts, and about −5.4 per token.

Choices for training (`scripts/sagemaker/queue-mdm-pair.env`):
- **Temperature 0.6.** Both settings pass. At 0.6 the text has no Chinese characters, scores −4.2 per token against −7.1, holds twice the repairs (27 of 240 against 14) and answers 42.5% of clean starts right against 22.5%.
- **No " Wait" answers.** After " Wait", answers on wrong starts end right less often than own answers (24 against 27 at 0.6, 7 against 14 at 1.0). On clean starts the reward picked a " Wait" answer, which opens with doubt, 14 and 18 times. This is the rule of `reports/Fixing the SDAR repair experiment.md`: keep the nudged answers only if they repair at least as often as own answers.
- The planned settings (256 tokens, 2 per step) were stopped after the quick ones passed, so training could start overnight before the AWS sign-in lapsed. They have not run.

Reading: the margins over a random pick are small (1 to 3.5 picks), and the reward ranks right answers above wrong ones in only 62 to 65% of pairs. The gate passes, but the reward's pull toward repairs is weak.
