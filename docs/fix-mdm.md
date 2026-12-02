# Repair test with a fully non-autoregressive model

On 2 Dec 2026 the repository owner chose a fully non-autoregressive policy for the fix task, with no left-to-right part. SDAR-1.7B-Chat, the policy of `docs/fix-nar.md`, fills each block of 4 tokens in any order but writes the blocks left to right. This page covers the first step on a fully non-autoregressive model: the repair test, before any training. The research behind the choice is in `reports/Fixing the SDAR repair experiment.md` (one folder above the repository).

## Model

Dream-v0-Instruct-7B (`Dream-org/Dream-v0-Instruct-7B`, Apache-2.0) started as Qwen2.5-7B, an ordinary left-to-right model, and was trained further as a masked diffusion model with full attention over the whole sequence. It has 7.6B parameters (15.2 GB in bfloat16), mask id 151666 and the Qwen2.5 tokenizer. It predicts the token at position i from its output at position i - 1, a shift it kept from Qwen2.5. Its code loads and runs under the pinned transformers 4.52.4 (checked on the CPU with a small random copy, 2 Dec 2026).

## Sampler (`selfcorrect/mdm.py`)

- The canvas is 256 mask tokens after the prompt. The prompt is the fix task's own: the chat template with the question, then the written start.
- Each step runs the model on the whole sequence and fills k masked positions anywhere in the canvas: 256 tokens at 2 per step take 128 model calls, 192 tokens at 8 per step take 24. No position waits for the ones before it.
- Positions: the k masked positions where the model's own distribution (temperature 1) gives its top token the most mass. The choice depends on the state alone, whatever the sampling temperature, so each final canvas has one path and an exact probability.
- Tokens: drawn at the given temperature from the ordinary tokens and the two end tokens. The mask id, the other added tokens and the padding rows of the output layer (ids 151667 and up) are never drawn.
- The answer is the canvas up to its first end token. For a nudged answer, the tokens of " Wait" fill the canvas's first positions before decoding.

## The test (`eval/repair_test_mdm.py`)

- 60 wrong and 60 clean training starts, each a distinct problem, taken in training order (seed 0).
- 8 answers per start: 4 of the model's own and 4 after " Wait".
- The frozen Qwen3-1.7B scores each answer with log p(Z | X) + log p(Y | X, Z), with 3 worked examples in its prompt, as in the SDAR test. It reads the answer as text, encoded by its own tokenizer.
- The answer with the highest score is the start's pick. The gate is unchanged: the picks repair at least max(6, 10%) of the wrong starts, and more of them than a random pick would.
- Four settings run one after the other. First two quick ones with the sampler training would use: a 192-token canvas, 8 tokens per step, at temperature 1.0 and then 0.6. Then the planned two: a 256-token canvas, 2 tokens per step, at temperature 0.6 and then 1.0.
- The quick settings exist because of training cost. A full-attention model has no block cache, so an exact step log-probability costs one model call per step. At 128 steps per answer, training a 7.6B model on one L4 would take days; at 24 steps it fits the time left.
- Beside the gate, `log.jsonl` reports text checks per kind and per answer type: answers that end before the canvas runs out, answers with Chinese characters, mean length, log R per token, and starts with at least one right answer. On 1 Dec, SDAR's answers ran to the length limit 201 times in 960, held Chinese characters 147 times and scored about −5.4 per token.

## Differences from the SDAR repair test of 1 Dec 2026

- Distinct starts. The SDAR test drew 60 wrong and 60 clean starts from a pool of 40 problems of each kind, so 20 of each were drawn twice with fresh answers. Its two-step check settings had made the pool small. This test sizes the pool for 60 distinct starts of each kind.
- The whole canvas is open from the first step, against SDAR's blocks of 4.
- 256 canvas tokens, against SDAR's limit of 320 new tokens.
- Each answer reaches the reward model as text. SDAR shared the reward model's tokenizer, so its token ids went straight in.

## Time and cost

The estimate for the planned settings is about 100 seconds per start: 128 calls of a 7.6B model on about 3,400 tokens each (8 answers of about 420 tokens) on the L4, so about 3.5 hours per setting. The quick settings need 24 calls per start, about 40 minutes each. With about half an hour to set up and download the model, the queue takes about 9 to 12 hours. The machine timer stops the instance after 14 hours whatever happens. At $1.127 an hour that is about $10 to $13.50, and at most $15.80. The progress lines in `log.jsonl` (every 10 starts) show the real speed.

## After the test

The test trains nothing. If a setting passes, training SubTB and GRPO on Dream costs more than on SDAR. An exact step log-probability needs one model call per step for every answer, because a full-attention model has no block cache to reuse. Options are a shorter canvas with more tokens per step, or the program's A100. That choice waits for the result.

## Launch

```
GH_TOKEN="$(gh auth token --hostname github.com --user amitkov-sudo)" bash scripts/sagemaker/launch.sh next scripts/sagemaker/queue-mdm-repair.env
```

The instance must be stopped first. `bash scripts/sagemaker/launch.sh status` shows progress.
