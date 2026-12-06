# Integer arithmetic data of Hu et al. (ICLR 2024)

Copied unchanged on 30 November 2026 from the official code, GFNOrg/gfn-lm-tuning (MIT License,
Copyright (c) 2023 GFNOrg), as mirrored in `jhshi1879/gfns-llm-replication/infill_subj_arithmetic/data/`.

| File | Source file | Contents |
|---|---|---|
| `train_50.json` | `arithmetic/1digit_34_op+-_train_50.json` | 50 problems with 3 or 4 one-digit operands, each with a worked rationale that writes every result (the reward prompt's format) |
| `hw.json` | `arithmetic_with_tool/1digit_34_op+-_hw.json` | 1,000 training problems with answers only |
| `test_3.json`, `test_4.json`, `test_5.json` | `arithmetic_with_tool/1digit_{3,4,5}_op+-_test.json` | 500 test problems each, with 3, 4 and 5 operands (5 is out of distribution) |

`degenerate_answers.jsonl` is ours, not the paper's: the three most frequent answers per test problem at step 300 of
five runs of the poisoned-policy study (the matched pair, the first launch's two arms, and the poisoned start, whose step 300 is the end of
the poisoning stage before any repair), with
how often each was written of 10 and, for the matched pair, the training reward it scored (3 worked examples, the
clean answer sentence). `eval/probe_reward_terms.py` scores them.

The questions and answers do not depend on the calculator, so the files of the calculator setting serve the
version without it.

The released test files overlap the training problems: 15 of the 50 worked problems and 85 of the 1,000
answer-only problems appear in `test_3.json`, and 6 and 50 in `test_4.json`. `selfcorrect/arith.py` drops every
test problem that also appears in training, so the in-distribution scores count unseen problems only.

The MIT License requires this notice: Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, subject to the condition that the above copyright notice and this permission
notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
WITHOUT WARRANTY OF ANY KIND.
