# Arithmetic control and GRPO on a new seed, 4 to 5 Dec 2026

Kaggle notebook `alexmitkov/arith-repeat`, version 1 (`notebooks/kaggle_arith_nar_repeat.ipynb` at commit 607d219), two T4s, 10 h 2 min. It trains with commit 8dc943c and `SEED = 1`. The task and settings are those of the control of 3 to 4 Dec (`results/2026-12-04-arith-control.md`): SDAR-1.7B-Chat writes Hu et al.'s integer arithmetic without the calculator, in blocks of 4 tokens, and the frozen Qwen3-1.7B-Base scores each answer with log p(Z | X) + log p(Y | X, Z).

- **Sub-trajectory balance** without the worked problems (`--method subtb --seed-rationales 0`), the control's arm, on GPU 0.
- **GRPO** on the same reward, on GPU 1.

Both stopped at the 10-hour cap: sub-trajectory balance after 246 of 300 steps, GRPO after 230. Seed 2, the notebook's second session, has not run. The bundle sits in `outputs/kaggle-arith-repeat/`.

The runs differ from seed 0 in three ways: the seed, an evaluation every 50 steps instead of 100, and the training code, 8dc943c instead of 11a3952. The commits between the two add options for the fix task and a guard on token ids past the tokenizer; with the arithmetic defaults they leave the sampler and both losses as they were. As a check, the step-0 evaluation of seed 1 repeats, text for text, the 1,500 answers of the control notebook's own seed-1 run (C2, at 11a3952).

Seed 0 below means the control run C1 and the second pilot's GRPO run.

## Readers

Every count below comes from the saved answer texts. `eval/recount_arith.py` reads both seeds again with the same readers.

- **Official:** `arith.parse_answer`, the paper's rule: the integer after the last "=", else the last word. "2.000" reads as 2.
- **First:** the whole number an answer starts with.
- **Start:** a problem counts when its first number or the number after its first "=" is right.
- **Lenient:** the official reading, plus the right number followed by filler digits ("21000" reads as 21).

## Result

Problems right by majority vote over 10 samples at temperature 0.1, of 50. Each cell: official / first.

| run | step | 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|---|
| Sub-trajectory balance, seed 0 | 0 | 1 / 38 | 1 / 30 | 1 / 14 |
| | 100 | 3 / 33 | 3 / 18 | 0 / 7 |
| | 200 | 19 / 27 | 6 / 18 | 3 / 6 |
| | 264 | 41 / 36 | 25 / 29 | 9 / 11 |
| Sub-trajectory balance, seed 1 | 0 | 2 / 37 | 0 / 31 | 3 / 12 |
| | 50 | 2 / 32 | 0 / 13 | 0 / 5 |
| | 100 | 3 / 23 | 2 / 10 | 0 / 4 |
| | 150 | 5 / 30 | 2 / 16 | 2 / 7 |
| | 200 | 2 / 26 | 3 / 17 | 1 / 5 |
| | 246 | 9 / 24 | 3 / 17 | 4 / 7 |
| GRPO, seed 0 | 0 | 1 / 38 | 1 / 30 | 1 / 14 |
| | 100 to 210 | 3 / 0 | 1 / 2 | 4 / 3 |
| GRPO, seed 1 | 0 | 2 / 37 | 0 / 31 | 3 / 12 |
| | 50 | 3 / 0 | 1 / 2 | 2 / 3 |
| | 100 | 5 / 0 | 1 / 2 | 2 / 3 |
| | 150 | 18 / 0 | 1 / 2 | 18 / 3 |
| | 200 | 6 / 0 | 1 / 2 | 11 / 3 |
| | 230 | 6 / 0 | 1 / 2 | 14 / 3 |

The evaluation samples with the seed, so each seed has its own step-0 row: one untuned policy, sampled twice.

The 150 test problems together:

| run | step | official | first | start | lenient |
|---|---|---|---|---|---|
| Untuned policy, seed 0 | 0 | 3 | 82 | 105 | 3 |
| Untuned policy, seed 1 | 0 | 5 | 80 | 103 | 5 |
| Sub-trajectory balance, seed 0 | 264 | 75 | 76 | 86 | 78 |
| Sub-trajectory balance, seed 1 | 246 | 16 | 48 | 54 | 23 |
| GRPO, seed 0 | 210 | 8 | 5 | 5 | 8 |
| GRPO, seed 1 | 150 | 37 | 5 | 24 | 37 |
| GRPO, seed 1 | 230 | 21 | 5 | 7 | 21 |

## Answer forms

**Sub-trajectory balance has not settled on seed 1.** At step 246 a problem's most common text holds 46% of its 10 samples on average, and all 10 agree on 9 of 150 problems. Seed 0 at step 264 stood at 66% and 37. A number alone, padded or not, makes up 16%, 14% and 3% of seed 1's samples on 3, 4 and 5 numbers, against 71%, 58% and 21% on seed 0. The rest of seed 1's samples hold pieces of the question ("7 + 5 +", "1 + 9 ="), a first step with a slip ("0 - 9 + 7 = 0 - 2") and, on 4 numbers, the question restated (33%). Some right numbers carry filler without a point ("21000", "210000"); the official reader reads those as 21000 and 210000, and the lenient reader adds 7 problems.

**GRPO writes working on seed 1.** Its answers restate the question and reduce it from the left, one operation per step:

    2 - 3 - 2 + 0 + 9 = -1 - 2 + 0 + 9 = -3 + 0 + 9 = -3 + 9 = 6
    6 - 0 - 4 - 8 - 7 = 6 - 4 - 8 - 7 = 2 - 8 - 7 = -6 - 7 = -13.00

That form, finished or cut, with every step right or with a slip, holds 64% of the 3-number samples at step 100 and 98% at step 150, and 37% and 89% of the 5-number samples. Seed 0's GRPO wrote no step at any evaluation after step 0. It made its last update at step 50, and by step 100 it restated the question on all 150 problems. Seed 1 updated on 185 of its 230 steps (seed 0: 49 of 210), and its mean training reward over the last 30 steps reached -13.6 (seed 0: -15.9).

**The point where GRPO's working stops sets its count.** At step 230 on 3 numbers, 67% of its samples hold a right first step and stop before the result ("6 - 0 - 4 = 6 - 4", "2 - 1 + 9 = 1 + 9"), and 8% finish with every step right. The official reader takes the last operand of a cut text, so it scores "1 - 1 + 5 = 0 + 5" as right and "6 - 0 - 4 = 6 - 4" as 4. Finished answers on 3 numbers fell from 28% of the samples at step 150 to 10% at step 230, and the restated question came back on 22%; the official count there fell from 18 to 6. On 5 numbers at step 230, 24% of the samples finish with every step right, 10% finish after a slip and 48% stop part way. On 4 numbers both seeds write the question once, with no "=", on all 50 problems.

The official right votes, split by the most common text among the samples that carry the winning reading (`outputs/kaggle-arith-repeat/analysis/repeat_tables.py`):

| run | step | right | number alone | ends in "= number" | last number of an unfinished text |
|---|---|---|---|---|---|
| Sub-trajectory balance, seed 0 | 264 | 75 | 64 | 11 | 0 |
| Sub-trajectory balance, seed 1 | 246 | 16 | 8 | 4 | 4 |
| GRPO, seed 0 | 210 | 8 | 0 | 0 | 8 |
| GRPO, seed 1 | 150 | 37 | 0 | 32 | 5 |
| GRPO, seed 1 | 230 | 21 | 0 | 16 | 5 |

The "= number" texts differ by run. GRPO's at step 230 all take several steps, every step right. At step 150, 16 of its 32 restate the question and give the number ("7 + 5 + 9 = 21.0"). Sub-trajectory balance's are the question and the number in 8 of 11 on seed 0 ("0 - 9 + 7 = -2.00"), and short repeats or reorderings on seed 1 ("5 = 5 = 5 = 5 = 5", "3 + 2 - 2 = 3").

**GRPO's working reaches past the untuned start.** At step 230, 8 of the 16 problems it solves in steps are problems the untuned policy missed under the start reader. 8 of the 16 have a negative answer, all on 5 numbers. Sub-trajectory balance's right answers sit on problems its untuned policy opened right: 14 of 16 on seed 1, 69 of 75 on seed 0.

**The reward of fixed answers.** Before training, the notebook scored six fixed answers per test problem under the training reward (`eval/score_answer_forms.py`). Mean log reward:

| answer, for "6 - 0 - 4 = ?" | 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|
| the right number, "2" | -15.4 | -17.9 | -19.1 |
| padded, "2.000" | -23.0 | -26.9 | -28.5 |
| padded and wrong by one, "3.000" | -29.6 | -32.2 | -34.7 |
| the question three times | -18.4 | -19.8 | -20.3 |
| the question once | -12.0 | -13.1 | -13.4 |
| worked steps in the format of the reward's examples, "6 - 0 = 6, 6 - 4 = 2" | -1.2 | -1.2 | -1.2 |

The reward scores the question written three times above the padded right number on 116 of 150 problems, and the question once above it on all 150. The worked steps score above both the restated question and the padded number on all 150. The check did not score GRPO's own format ("6 + 5 - 9 = 11 - 9 = 2") or a first step cut before the result.

## Replicated from seed 0

- **The untuned start.** By the start reader the untuned policy's answers hold the right number on 103 of 150 problems on seed 1 and 105 on seed 0, 92 of them on both.
- **Sub-trajectory balance keeps more of that start than GRPO.** At the last step the start reader counts 54 against 7 on seed 1 and 86 against 5 on seed 0. Sub-trajectory balance kept 49 of its 103 on seed 1 and 77 of its 105 on seed 0.
- **Sub-trajectory balance's right answers come from the untuned start,** 14 of 16 on seed 1 and 69 of 75 on seed 0.
- **GRPO writes the question once on every 4-number problem,** on both seeds.
- **All four runs stopped at the time cap,** after 210 to 264 of the planned 300 steps.

## Not replicated

- **The control's rise.** Under the official reader seed 0 went from 3 to 75 of 150 and seed 1 from 5 to 16 (23 under the lenient reader). At step 200 they stood at 28 and 6. Seed 1's answers did not settle on the padded number.
- **GRPO's collapse.** Seed 0 stopped updating at step 50 and restated the question at every later evaluation. Seed 1 kept updating and wrote working on 3 and 5 numbers. Its official count peaked at 37 of 150 at step 150 and ended at 21, 16 of them by working with every step right.
- **The ranking under the official reader.** Seed 0: sub-trajectory balance 75, GRPO 8. Seed 1: sub-trajectory balance 16, GRPO 21 at the end and 37 at step 150. The first-number reader puts sub-trajectory balance ahead on both seeds (76 against 5, 48 against 5), since GRPO's answers start with the question.
- **Negative answers.** On seed 0 sub-trajectory balance got 8 of 41 right and GRPO none. On seed 1 sub-trajectory balance got none and GRPO 8, all on 5 numbers and all by working.

## Deductions

1. **Each method's count moved between seeds by as much as the gap between the methods.** Sub-trajectory balance went from 75 to 16 and GRPO from 8 to 21, and the order of the two flipped. Two seeds cannot rank the methods on this task.
2. **The control's 41 of 50 on seed 0 needed the policy to settle on the padded number inside the time cap.** Seed 1 had not settled by step 246, and it had kept 49 of the 103 problems of its untuned start (start reader).
3. **GRPO's restated question on seed 0 is one outcome of several.** On seed 1 the same reward led GRPO to step-by-step working. It computes in the left-to-right order of the reward's own examples ("6 - 0 = 6, 6 - 4 = 2"), in another layout, and the reward scores those examples far above every other fixed answer. On 8 problems that working reached a right answer the untuned start did not hold. No seed-0 run did this.
4. **The readers rank the runs by answer form.** The first-number reader cannot read working, and the official reader counts the last operand of cut working as an answer. A comparison of the methods needs a reader that checks each step, as the split above does.

## Limits

- One new seed. Seed 2 has not run, and two seeds per method give no spread.
- 50 test problems per operand count; a cell can move by a few problems from sampling alone.
- Both runs stopped before 300 steps. Seed 0's control rose from 28 to 75 between steps 200 and 264, so more steps could change seed 1's counts.
- The control's loss gives an answer's first 5 to 7 tokens no gradient on both seeds (`docs/arith-nar.md`). The leading digits of a number sit there, and they change through weights that later tokens share.
- The split by answer form applies one rule per text, and it counts a cut text that holds right working ("6 - 0 - 4 = 6 - 4") as wrong, as the official reader does. Its script sits under `outputs/`, which git ignores.
- The training code differs from seed 0's. The matching step-0 texts check the sampler; a reading of the diff, not a run, checks the training path.

## Next

- Run seed 2: the notebook's second session with `SEED = 2`.
- Score GRPO's own working format, and a first step cut before the result, under the reward.
- Add a reader that checks each step of working to `eval/recount_arith.py`.

## Reproduce

    python eval/recount_arith.py --first-number --lenient --cells --sign --forms \
        outputs/kaggle-arith-repeat/outputs/nar/control-seed1 outputs/kaggle-arith-repeat/outputs/nar/grpo-seed1 \
        outputs/kaggle-arith-control/outputs/nar/control-noseed outputs/kaggle-arith-pilot2/outputs/nar/pilot-grpo
    python outputs/kaggle-arith-repeat/analysis/repeat_tables.py
