# Arithmetic pilot 2 on Kaggle, 1 to 2 Dec 2026

> 4 Dec 2026: the answer reader changed (`docs/arith-nar.md`, difference 8). `results/2026-12-04-arith-control.md` recounts these two runs with it and answers the question about the worked problems. The numbers below use the reader as it was.

Kaggle notebook `alexmitkov/notebook6f85f52d48`, version 1 (`notebooks/kaggle_arith_nar.ipynb`, `docs/arith-nar.md`), two T4s, 9 h 56 min. SDAR-1.7B-Chat wrote Hu et al.'s integer arithmetic without the calculator: blocks of 4 tokens left to right, random order inside each block. The frozen Qwen3-1.7B-Base scored each answer with log p(Z | X) + log p(Y | X, Z). Each step had 8 problems with 16 samples, and answers had a 5-token minimum.

- **N1:** the paper's modified sub-trajectory balance at block starts, with its replay buffer seeded with 50 worked problems.
- **N2:** GRPO on the same reward.

The runs stopped at their time cap: N1 after 260 steps and N2 after 210.

| run | step | 3 numbers | 4 numbers | 5 numbers | readable | tokens (3 numbers) |
|---|---|---|---|---|---|---|
| sub-trajectory balance | 0 | 0.000 (0.086) | 0.060 (0.106) | 0.020 (0.060) | 47% | 65.0 |
| sub-trajectory balance | 100 | 0.080 (0.122) | 0.060 (0.106) | 0.020 (0.046) | 74% | 8.5 |
| sub-trajectory balance | 200 | 0.340 (0.276) | 0.060 (0.074) | 0.000 (0.016) | 97% | 11.2 |
| sub-trajectory balance | 260 | 0.260 (0.172) | 0.080 (0.106) | 0.060 (0.058) | 93% | 10.4 |
| GRPO | 0 | 0.000 (0.086) | 0.060 (0.106) | 0.020 (0.060) | 47% | 65.0 |
| GRPO | 100 | 0.060 (0.060) | 0.020 (0.020) | 0.080 (0.080) | 100% | 25.0 |
| GRPO | 200 | 0.060 (0.060) | 0.020 (0.020) | 0.080 (0.080) | 100% | 25.0 |
| GRPO | 210 | 0.060 (0.060) | 0.020 (0.020) | 0.080 (0.080) | 100% | 25.0 |

Each cell gives two numbers on 50 test problems per operand count. The first is the majority vote over 10 samples at temperature 0.1, the paper's measure. The second, in brackets, is the mean single-sample accuracy. Readable: the share of answers with a number the reader can find.

Reading:
- **Sub-trajectory balance gained on 3-number problems:** 0 to 17 of 50 by majority vote at step 200, and 13 of 50 at the end. It did not gain on 4 or 5 numbers.
- **GRPO collapsed by step 100 to restating the problem** (for example "7 + 5 + 9 = 7 + 5 + 9 = ..."), read as its last number. Its evaluations at steps 100, 200 and 210 are identical. Restating the question is likely under the reward model, so the likelihood reward pays for it.
- **Both arms dropped the working:** answers fell from 65 tokens to about 10 for sub-trajectory balance and 25 for GRPO.
- **The worked problems may explain the gap.** Only sub-trajectory balance had the 50 worked problems in its buffer, as in the paper, and the paper reports 22.6% without them against 95.2% with them. The control run without them decides how much of the gap belongs to the method.
- **This is one run per method,** with 8 problems per step and 50 test problems per operand count.
