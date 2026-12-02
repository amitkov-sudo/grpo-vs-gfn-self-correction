# Repair test, 1 Dec 2026

Run `check-nar-fix-pair-repair-test-s0` on AWS (NVIDIA L4), commit ab84ac3. Untuned SDAR-1.7B-Chat wrote 8 answers per start: 4 of its own at temperature 1 and 4 after " Wait". The frozen Qwen3-1.7B (`Qwen/Qwen3-1.7B`, the same reward model as run A) scored each with the likelihood reward (3 worked examples), and the answer with the highest log R is the pick. There were 60 wrong and 60 correct training starts, drawn from 40 problems of each kind: the check's two-step settings made the pool of starts small, so the draws wrapped around it and 20 problems of each kind were drawn twice, with fresh answers each time (a replay of the draw matches the file's order). The raw files are in `outputs/aws-repair-test/`, which git ignores.

The test fails its gate: the picks must repair at least max(6, 10%) of the wrong starts and more than a random pick would.

| | Wrong starts | Correct starts |
|---|---|---|
| Own answers that end right | 7 of 240 | 87 of 240 |
| Answers after " Wait" that end right | 4 of 240 | 28 of 240 |
| Starts with at least one right answer | 7 of 60 (5 problems) | 41 of 60 (31 problems) |
| Picks that end right | 2 (2 problems) | 30 (23 problems) |
| Random pick, expected right | 1.38 | 14.38 |
| Picks written after " Wait" | 7 | 9 |
| Picks that open with doubt | 7 | 9 |

Other numbers:

- Within a start, log R puts a right answer above a wrong one in 46 of 67 pairs on wrong starts and 419 of 501 on correct starts (0.819 over both).
- Answers after " Wait" score 600 lower in log R than own answers, as a mean over starts. On wrong starts own answers average 110 tokens and the others 181, about −5.4 and −6.6 in log R per token.
- The pick is the shortest of the 8 answers in 32 of 60 wrong starts and 31 of 60 correct starts.
- The CUDA allocator logged one failed 1.6 GB request at 04:55 UTC and recovered; the test ran to the end.

Reading: sampled at temperature 1, untuned SDAR writes few repairs, and " Wait" adds none. A method trained toward this reward has almost no repaired answers to learn from, so the trimmed pair (`scripts/sagemaker/queue-nar-fix-pair.env`) did not launch.
