# Arithmetic with non-autoregressive decoding: settings and differences from the paper

Written 30 November 2026. This page covers `train/train_nar.py`, `selfcorrect/nar.py`, `selfcorrect/arith.py` and
`notebooks/kaggle_arith_nar.ipynb`.

## Question

Hu et al. (ICLR 2024) found that PPO exploited a likelihood reward on integer arithmetic, while GFlowNet fine-tuning
with the same reward did not: 95.2, 75.4 and 40.7% against 30.6, 13.7 and 5.6% on problems with 3, 4 and 5 numbers.
This study asks whether that advantage holds against GRPO when a regular language model decodes non-autoregressively.

## Arms

| Arm | `--method` | Training signal |
|---|---|---|
| N1 | `subtb` | the paper's GFlowNet: modified sub-trajectory balance with the likelihood reward |
| N2 | `grpo` | GRPO on the same likelihood reward |
| N3 | `grpo-check` | GRPO with 1 for a right final answer: a ceiling, since the GFlowNet never sees an answer check |

## Settings

| Setting | This study | Hu et al., integer arithmetic (Table E.2, released config) |
|---|---|---|
| Policy | SDAR-1.7B-Chat (Qwen3-1.7B-Base continued-pretrained for blocks of 4 tokens), LoRA | instruction-tuned GPT-J 6B, LoRA |
| Reward model | frozen Qwen3-1.7B-Base | the policy's own base model |
| Reward | log p(working, answer sentence), 3 worked examples in the reward prompt, working renormalised over the allowed tokens | the same (`FrozenModelWithPrompt`, `score_fast`) |
| LoRA | rank 64, scaling 16, dropout 0.1, on q, k, v, o | rank 64, scaling 16, dropout 0.1, on the attention projections |
| Learning rate | 1e-4, linear warm-up over 20 steps, AdamW, no clipping | the same |
| Reward temperature | 1.1 to 0.5, linear over 150 steps | the same |
| Behaviour policy | on-policy 1/4, replay buffer 1/4, tempered in [0.5, 2] 1/2 | the same |
| Replay buffer | 50 per problem, seeded with the 50 worked problems, near-duplicates merged by edit distance | the same (Table 4 uses 50 seeds; the released config's `num_train` is 10) |
| Samples per problem, problems per step, steps | 16, 32, 1,000 (pilot: 16, 8, 300) | 16, 32, 1,000 |
| Answer length | up to 48 tokens in training, 64 at evaluation | 5 to 18 tokens with the calculator |
| Evaluation | majority vote over 10 samples at temperature 0.1, the official `extract_answer` after trailing spaces, commas and full stops are removed | majority vote, the official `extract_answer` |
| Test problems | the released 3-, 4- and 5-number test files without the problems that also appear in training | the released files |

## Differences from the paper, and why

1. **The model.** The PI asked for a regular LLM decoded non-autoregressively. GPT-J 6B has no such version, so
   SDAR-1.7B-Chat writes and a frozen Qwen3-1.7B-Base, its starting model, scores. Every arm aims at the same target.
2. **The decoder.** The sampler fills one token per step at a masked position drawn uniformly, and decides at each
   block start whether to stop. An end token can only come from a stop. These rules give an exact forward
   probability and a uniform backward probability over filling orders, which cancel over a block. SDAR's own sampler
   picks positions by confidence, which leaves no backward probability to balance against.
3. **No calculator.** The calculator evaluates "a op b" when the model writes "=", which needs the expression before
   "=" to be complete. A non-autoregressive model can write "=" before its operands, so the model writes each result
   itself, in the format of the reward's worked examples.
4. **Stopping points.** Sub-trajectory balance runs between block starts instead of between token prefixes. At each
   point, log F = log R / T - log q(stop), Eq. 3 of the paper. Stopping is allowed at every block start, including the
   empty answer, so every transition enters a residual (the paper's minimum length of 5 is dropped).
5. **Answers end on block boundaries.** A continuing block cannot hold an end token. Worked problems placed in the
   replay buffer are padded with spaces to the next boundary.
6. **Test overlap.** The released test files share 15 and 6 problems with the worked problems, and 85 and 50 with the
   answer-only problems, at 3 and 4 numbers. Those problems are dropped from the tests.
7. **Precision.** A T4 has no bf16, so both models run in fp16, and the LoRA weights stay in fp32 with loss scaling.
8. **Reading the answer.** SDAR stops only at the end of a block of 4 tokens, so a working can end in filler such as
   "= -6, ,". The official `extract_answer` reads that as -1. `arith.parse_answer` removes trailing spaces, commas
   and full stops first, then applies the official rule. A digit used as filler still counts as a wrong answer.

## Full run on AWS (`QUEUE_SET=nar-arith`)

The paper's budget for all three arms on the SageMaker AI instance (an L4): 1,000 steps of 32 problems with 16 samples,
evaluations every 100 steps on 100 problems per operand count, run 0. Each run resumes from its last saved step
after a restart and stops at 13 hours to evaluate and save. Start it with
`bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-nar-arith.env` once the non-autoregressive fix queue
has ended. My estimate before any GPU timing is about 12.5 hours per arm, 38 hours and about $43 in all; the 40-hour
machine timer bounds the start at $45. The Kaggle pilot's timing check replaces the estimate.

## Running

- CPU checks: `python -m pytest -q tests/test_nar.py tests/test_arith.py`, then `python train/train_nar.py --smoke`.
  They need transformers 4.52 (SDAR's code imports `LossKwargs`).
- Kaggle: `notebooks/kaggle_arith_nar.ipynb` (GPU T4 x2). It runs the offline tests, then 3 training steps of each arm
  as a memory and timing check, then N1 and N2 side by side, and writes `bundles/arith-nar-<time>.tar.gz`. The pilot
  does not start when a test fails, fewer than two GPUs are present, or a timing run fails or logs a loss that is not
  finite. On a T4 it trains with `--grad-checkpointing --micro-batch 4 --min-new 5` and evaluates 50 problems per
  operand count every 100 steps. The first run (1 Dec 2026) ran out of memory at micro-batch 16 without gradient
  checkpointing, and one evaluation of 100 problems per operand count took 57 minutes. That run measured the
  untuned model: majority vote 4%, 7% and 3% on 3, 4 and 5 numbers, with no readable number in 53% of answers.
- Outputs per run: `outputs/nar/<run>/config.json`, `log.jsonl` (one line per step, one per evaluation) and the
  final LoRA `adapter/`.
