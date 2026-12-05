# The untuned policy writes the right number before training: a recount, 4 Dec 2026

Found on the evening of 4 December 2026, while the poisoned-policy queue ran on AWS (`docs/arith-poison.md`). The counts come from the saved answer texts of the two Kaggle notebooks (`outputs/kaggle-arith-control/`, `outputs/kaggle-arith-pilot2/`), read again with `eval/recount_arith.py --first-number`. Three numbers come from the AWS run of 4 to 5 December: its 3-step check, its answer-form check (`answer_forms.jsonl`) and GRPO's 106 of 150. No new run.

## The observation

At step 0 the untuned SDAR-1.7B-Chat answers "Question: 6 - 0 - 4 = ? Answer:" with

    2 6 - 0 - 4 = 2 6 - 0 - 4 = 2 6 - 0 - 4 = 2 6 - 0 - 4 = ...

The answer comes first. The policy then writes on to the 65-token limit, since nothing has taught it to stop. On a problem with a negative answer it restates the question and answers after the first "=":

    8 - 3 - 9 = -4 8 - 3 - 9 = -4 8 - 3 - ...

`arith.parse_answer` follows the official rule and reads the end of a text, so it reads both answers as wrong or unreadable. Every table so far put the untuned policy at about 1 of 50 for that reason.

`eval/recount_arith.py --first-number` adds readers of the start of an answer:

- **first:** the whole number the answer starts with ("-7.00" reads as -7).
- **start:** a problem counts when the first number or the number after the first "=" is right.

## Recount

Problems right by majority vote over 10 samples at temperature 0.1, of 50. Each cell: `parse_answer` / first / start.

| run | step | 3 numbers | 4 numbers | 5 numbers |
|---|---|---|---|---|
| Control: sub-trajectory balance, no worked problems, run 0 | 0 | 1 / 38 / 47 | 1 / 30 / 34 | 1 / 14 / 24 |
| | 100 | 3 / 33 / 38 | 3 / 18 / 18 | 0 / 7 / 7 |
| | 200 | 19 / 27 / 30 | 6 / 18 / 19 | 3 / 6 / 7 |
| | 264 | 41 / 36 / 43 | 25 / 29 / 31 | 9 / 11 / 12 |
| Sub-trajectory balance, worked problems, run 0 | 0 | 1 / 38 / 47 | 1 / 30 / 34 | 1 / 14 / 24 |
| | 100 | 7 / 35 / 35 | 5 / 27 / 27 | 2 / 10 / 11 |
| | 200 | 17 / 26 / 26 | 3 / 8 / 8 | 0 / 8 / 8 |
| | 260 | 14 / 30 / 33 | 5 / 15 / 16 | 3 / 6 / 7 |
| Sub-trajectory balance, worked problems, run 1 | 0 | 2 / 37 / 41 | 0 / 31 / 34 | 3 / 12 / 28 |
| | 100 | 3 / 32 / 32 | 2 / 18 / 18 | 0 / 9 / 10 |
| | 200 | 18 / 30 / 34 | 12 / 15 / 17 | 3 / 4 / 8 |
| | 248 | 22 / 29 / 33 | 13 / 14 / 16 | 2 / 4 / 8 |
| GRPO, run 0 | 0 | 1 / 38 / 47 | 1 / 30 / 34 | 1 / 14 / 24 |
| | 100 to 210 | 3 / 0 / 0 | 1 / 2 / 2 | 4 / 3 / 3 |

The three test sets together, of 150 problems:

| run | step | `parse_answer` | first | start |
|---|---|---|---|---|
| Control, no worked problems, run 0 | 0 | 3 | 82 | 105 |
| | 264 | 75 | 76 | 86 |
| Sub-trajectory balance, worked problems, run 0 | 0 | 3 | 82 | 105 |
| | 260 | 22 | 51 | 56 |
| Sub-trajectory balance, worked problems, run 1 | 0 | 5 | 80 | 103 |
| | 248 | 37 | 47 | 57 |
| GRPO, run 0 | 0 | 3 | 82 | 105 |
| | 210 | 8 | 5 | 5 |

The control by the sign of the right answer (`parse_answer` / first / start):

| right answer | problems | step 0 | step 264 |
|---|---|---|---|
| zero or above | 109 | 3 / 81 / 89 | 67 / 76 / 76 |
| below zero | 41 | 0 / 1 / 16 | 8 / 0 / 10 |

The 3-step check of the poisoned-policy queue on the AWS L4 shows the same start: after 3 small supervised steps the first number is right on 9 of 12 problems.

## Reading

1. **The untuned policy's answers hold the right number at their start on 105 of 150 test problems:** 47, 34 and 24 of 50 on 3, 4 and 5 numbers. For an answer of zero or above it writes the number first (81 of 109). For a negative answer it restates the question and writes the number after the first "=" (16 of 41).
2. **No run ended above that level.** The control ends at 86 of 150 (43, 31 and 12). The two runs with worked problems end at 56 and 57. GRPO ends at 5.
3. **The control's rise from 1 to 41 records a change of form.** Its answers became short enough for `parse_answer` to read ("2.000"). The number in them was there at step 0.
4. **The loss could not reach the number's leading digits.** Sub-trajectory balance as built gave an answer's first block, 1, 2 or 3 tokens on 3, 4 or 5 numbers, a gradient of zero; buffer replays trained the second block (`docs/arith-poison.md`). The first block holds the number's leading digits. On the policy's own answers the first 5 to 7 tokens carried no loss at all.
5. **The methods differ in how much of the start they kept**, through weights the later tokens share. The control kept 77 of the 105 and gained 9 others, 86 in all. The runs with worked problems kept about half. GRPO erased it: it settled on restating the question, three times on 3 and 5 numbers and once on 4. The training reward scores those texts above the padded right number on 131 of 150 test problems (mean log R -17.3 against -26.1, from `answer_forms.jsonl` of the AWS run of 4 to 5 December). GRPO followed the reward, and the reader marks its answers wrong.

## What this changes

- A statement that the GFlowNet learned arithmetic from the reward has no support in these runs. The supported statement: the GFlowNet without worked problems kept most of the untuned policy's right numbers and learned to stop after them, and GRPO erased them.
- Every arithmetic table needs a step-0 row under the start readers.
- A test of learning arithmetic has to use problems the untuned policy gets wrong at the start of its answer: 5-number problems (24 of 50 right) and negative answers (16 of 41).
- The poisoned-policy study plants wrong first tokens and asks which method removes them. Its poisoning stage teaches sums under supervision, so a repaired policy can end above the untuned policy's level: GRPO ended at 106 of 150 (`results/2026-12-05-arith-poison.md`).

## Reproduce

    python eval/recount_arith.py --first-number outputs/kaggle-arith-control/outputs/nar/control-noseed \
        outputs/kaggle-arith-pilot2/outputs/nar/pilot-subtb outputs/kaggle-arith-control/outputs/nar/subtb-seed1 \
        outputs/kaggle-arith-pilot2/outputs/nar/pilot-grpo
