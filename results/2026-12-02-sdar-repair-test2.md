# Second SDAR repair test, 2 Dec 2026

Runs `nar-fix-repair-repair-rand-t06-s0` and `nar-fix-repair-repair-conf-t06-s0` on AWS (NVIDIA L4), commit c8e7923 (`train/train_nar.py --repair-test`, `docs/fix-nar.md`). Untuned SDAR-1.7B-Chat wrote its blocks of 4 left to right at temperature 0.6. Inside each block it picked positions at random in the first setting and confident-first in the second. No answer could end before 32 new tokens. Each of 60 distinct wrong and 60 distinct clean training starts got 8 answers: 4 of its own and 4 after " Wait". The frozen Qwen3-1.7B scored each with log p(Z | X) + log p(Y | X, Z), with 3 worked examples. The raw files are in `outputs/aws-sdar-repair2/`, which git ignores.

Both settings fail the gate. The picks must repair at least 6 of the 60 wrong starts, and more than a random pick would.

| | Random positions | Confident-first |
|---|---|---|
| Wrong starts: picks that end right | 6 (random pick 9.12) | 5 (random pick 11.5) |
| Answers after " Wait" right on wrong starts | 59 of 240 | 75 of 240 |
| Own answers right on wrong starts | 14 of 240 | 17 of 240 |
| Wrong starts with at least one right answer | 37 of 60 | 41 of 60 |
| Own answers right on clean starts | 154 of 240 | 175 of 240 |
| Clean starts: picks that end right | 52 (random 33.88) | 45 (random 39.0) |
| Log R puts a right answer above a wrong one (pairs within a start) | 0.624 | 0.502 |
| Answers after " Wait" minus own answers, mean log R | −134 | −119 |
| Answers with Chinese characters | 0 of 960 | 0 of 960 |

The first SDAR test (1 Dec, temperature 1, random positions, no floor) for comparison: 2 picks right against 1.38 at random. Only 4 of its 240 answers after " Wait" were right, and 147 of its 960 answers held Chinese characters.

Reading:
- Temperature 0.6 fixed the text, and after " Wait" SDAR now repairs a quarter to a third of the planted errors.
- The reward ranks those repairs far below continuations that follow the planted error. In the first setting, 36 wrong starts had a right answer after " Wait". Its log R sat a median 155 below the start's best own answer, and it was the pick in 2 of the 36.
- On wrong starts, own right answers scored below own wrong ones (−308 against −280 on average). A continuation that follows the planted step agrees with X, so log p(Z | X) favours it, and log p(Y | X, Z) does not make up the difference.
- Under this reward a method that matches or maximises it has little reason to repair. By the pre-registered rule the pair does not run.

`eval/rescore_repair.py` scores the saved answers again under variants of the reward, with nothing sampled anew:
- cutting Z at the answer's own first answer statement;
- a repaired worked example in the reward prompt;
- both;
- log p(Y | X, Z) alone, as a reference.
