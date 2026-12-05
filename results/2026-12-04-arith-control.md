# Arithmetic control on Kaggle, 3 to 4 Dec 2026

> 4 Dec 2026, evening: read `results/2026-12-04-arith-first-number-recount.md` with this note. The untuned policy's answers already hold the right number at their start on 105 of 150 test problems (47, 34 and 24 of 50), and `parse_answer` cannot read them because they run on to the token limit. The control's 41, 25 and 9 record answers becoming readable, with no gain in arithmetic.

Kaggle notebook `alexmitkov/nar-control-phaseb`, version 2 (`notebooks/kaggle_arith_nar_control.ipynb`, `docs/arith-nar.md`), commit 11a3952, two T4s, 9 h 56 min. The task and settings are those of the second pilot (`results/2026-12-02-arith-pilot2.md`): SDAR-1.7B-Chat writes Hu et al.'s integer arithmetic without the calculator, in blocks of 4 tokens, and the frozen Qwen3-1.7B-Base scores each answer with log p(Z | X) + log p(Y | X, Z).

The second pilot gave the 50 worked problems to sub-trajectory balance and not to GRPO. The control asks whether sub-trajectory balance needs them.

- **C1:** sub-trajectory balance with an empty replay buffer at the start, run 0 (the second pilot's seed).
- **C2:** sub-trajectory balance with the 50 worked problems, run 1.

Both stopped at the 10-hour cap, C1 after 264 steps and C2 after 248.

## The answer reader hid the result

The notebook's summary puts C1 at 1 of 50 on 3-number problems at step 264. The saved answers show that C1 writes the right number followed by a decimal point and zeros, "2.000" for 2 and "21.00" for 21. The reader marked those answers as unreadable.

The zeros are filler. SDAR may stop only at the end of a block of 4 tokens and not before the 5-token minimum, so a bare answer has to fill 5 tokens on 3-number problems, 6 on 4 and 7 on 5. The trained policy fills that span with zeros: "2.000", "14.000", "20.0000".

Two changes to `arith.parse_answer` on 4 December (`docs/arith-nar.md`, difference 8):

- A whole number followed by a decimal point and zeros reads as that number. Other decimals ("5.555") stay unreadable.
- An unreadable answer returns None. It returned -1 before, the right answer of 3 of the 50 four-number problems, so an unreadable answer counted as right there.

Every number below comes from the saved answer texts, read again with the changed reader (`eval/recount_arith.py`). The bundles of both notebooks sit in `outputs/kaggle-arith-control/` and `outputs/kaggle-arith-pilot2/`.

## Result

Each cell: problems right by majority vote over 10 samples at temperature 0.1, of 50, then the mean single-sample accuracy in brackets.

| run | step | 3 numbers | 4 numbers | 5 numbers | readable |
|---|---|---|---|---|---|
| C1, sub-trajectory balance, no worked problems, run 0 | 0 | 1 (0.104) | 1 (0.090) | 1 (0.066) | 52% |
| | 100 | 3 (0.106) | 3 (0.086) | 0 (0.012) | 86% |
| | 200 | 19 (0.308) | 6 (0.138) | 3 (0.056) | 75% |
| | 264 | 41 (0.712) | 25 (0.486) | 9 (0.186) | 88% |
| Second pilot, sub-trajectory balance, worked problems, run 0 | 100 | 7 (0.164) | 5 (0.116) | 2 (0.058) | 80% |
| | 200 | 17 (0.276) | 3 (0.074) | 0 (0.016) | 98% |
| | 260 | 14 (0.182) | 5 (0.112) | 3 (0.058) | 94% |
| C2, sub-trajectory balance, worked problems, run 1 | 0 | 2 (0.110) | 0 (0.074) | 3 (0.064) | 51% |
| | 100 | 3 (0.078) | 2 (0.054) | 0 (0.048) | 69% |
| | 200 | 18 (0.346) | 12 (0.216) | 3 (0.070) | 96% |
| | 248 | 22 (0.292) | 13 (0.200) | 2 (0.072) | 92% |
| Second pilot, GRPO, run 0 | 100 | 3 (0.060) | 1 (0.020) | 4 (0.080) | 100% |
| | 200 | 3 (0.060) | 1 (0.020) | 4 (0.080) | 100% |
| | 210 | 3 (0.060) | 1 (0.020) | 4 (0.080) | 100% |

Runs with number 0 share the step-0 row of C1.

The last evaluation of each run under the reader as it was, for comparison:

| run | step | 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|---|
| C1 | 264 | 1 | 2 | 0 |
| Second pilot, sub-trajectory balance | 260 | 13 | 4 | 3 |
| C2 | 248 | 4 | 4 | 2 |
| Second pilot, GRPO | 210 | 3 | 1 | 4 |

## Reading

- **Sub-trajectory balance does not need the worked problems.** Without them it went from 1 to 41 of 50 on 3-number problems, from 1 to 25 on 4 numbers and from 1 to 9 on 5 numbers. It was still rising at the time cap: 19 of 50 at step 200, 41 at step 264.
- **The two runs with the worked problems ended lower:** 14 and 22 of 50 on 3-number problems. One run per setting cannot say whether the worked problems hurt.
- **GRPO on the same reward made its last update at step 50.** Its gradient was zero at step 49 and from step 51 on, 161 of 210 steps: every sample for a problem was identical, so every advantage was zero. At step 210 all 10 samples agree on all 150 test problems, and the answer restates the question ("6 - 0 - 4 = 6 - 0 - 4 = 6 - 0 - 4"). Its mean log reward settled at -15.9.
- **C1 answers with the bare number.** At step 264, 352 of its 500 samples on 3-number problems are a number with zeros after the point, and its training answers average 9 tokens. The policy answers and writes no working.
- **C1 is weak on negative answers.** At step 264 it had 35 of 39 right on 3-number problems with an answer of 0 or more and 6 of 11 on those below 0. On 4 numbers the split is 25 of 36 against 0 of 14. It often writes "0.000" for a negative answer.
- **The training logs of these runs under-count.** Their `right` column used the reader as it was.

## Limits

- One run per setting, 50 test problems per operand count.
- GRPO ran without an entropy bonus or a penalty for leaving the untuned model. With either one it may not collapse.
- The reward of the two answer forms is unknown. Nobody has scored "2.000" against a restated question under the reward model, so the note cannot say whether GRPO stopped at the higher reward.
- The 5-token minimum shapes the answers. A different minimum would change the filler.

## Next

- Repeat C1 and GRPO with the changed reader on runs 1 and 2, with an evaluation every 50 steps.
- Add GRPO with the penalty for leaving the untuned model, the third arm of the fix study.
- Score the bare answer and the restated question under the reward model.
