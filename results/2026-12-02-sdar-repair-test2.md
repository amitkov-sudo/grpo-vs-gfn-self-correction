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

## Rescoring under variants of the reward (2 Dec, run `rescore-rescore-s0`, commit d656b6f)

`eval/rescore_repair.py` scored the same 1,920 answers again under the frozen Qwen3-1.7B, with nothing sampled anew, and applied the same gate. The raw files are in `outputs/aws-rescore/`.

| Variant | Random positions: picks right (random) | Confident-first: picks right (random) | Pass | Clean starts: picks that open with doubt |
|---|---|---|---|---|
| v0, the test's reward, text re-encoded | 5 (9.12) | 5 (11.5) | no | 3 and 12 |
| cut: Z ends at the answer's own answer statement | 5 (9.12) | 4 (11.5) | no | 2 and 7 |
| demo: a repaired worked example in the reward prompt | 4 (9.12) | 5 (11.5) | no | 3 and 11 |
| cut and demo | 4 (9.12) | 4 (11.5) | no | 2 and 8 |
| answer: log p(Y \| X, Z) alone (not the PI's reward) | 31 (9.12) | 29 (11.5) | yes | 32 and 27 |

Reading:
- No variant that keeps the reward's form passes. Cutting the text after the answer and showing a repair in the reward prompt each move the picks by one at most.
- Without its log p(Z | X) term, the reward picks repairs on 29 to 31 of the 60 wrong starts and ranks a right answer above a wrong one in 80% of pairs. The p(Z | X) term is what buries the repairs: a repair contradicts the written start, which X holds.
- That reward also picks an answer after " Wait" on 27 to 32 of the 60 clean starts. These answers open with doubt about a correct step, so a method trained on it would learn false alarms along with repairs.
- **Side finding: the test scored SDAR's own token ids.** Re-encoding the same text with the reward model's tokenizer changed log R by more than 20 for 264 and 306 of the 960 answers in each setting, about +58 on average for those answers, with the same length. SDAR's sampler can pick unusual splits of a word into tokens, which the reward model finds unlikely. Scoring the canonical encoding of the text removes that charge. It does not change the gate here, but future runs should score text, not the policy's ids.
