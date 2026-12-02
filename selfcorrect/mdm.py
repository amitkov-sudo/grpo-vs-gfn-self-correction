"""Fully non-autoregressive sampling from a full-attention masked diffusion LM (docs/fix-mdm.md).

The policy is Dream-v0-Instruct-7B (Ye et al., 2025): Qwen2.5-7B trained further as a masked diffusion model, with
full attention over the whole sequence. Each sample is the prompt followed by a canvas of L mask tokens. Forced
tokens (a nudge such as " Wait") take the canvas's first positions. Each step runs the model on the whole sequence,
picks m masked positions anywhere in the canvas and draws a token at each from a softmax at the given temperature
over the allowed ids: the tokenizer's ordinary tokens and its end tokens. The canvas has no blocks, so no position
waits for the positions before it.

Position order:
- "confidence": the m masked positions where the model's own distribution (temperature 1) gives its top token
  the most mass. The choice depends on the state alone, whatever the sampling temperature, so a final canvas has
  one path, and its probability is the product of the probabilities of its tokens along that path.
- "random": m masked positions drawn uniformly, as in Dream's alg="origin".

Dream predicts the token at position i from its output at position i - 1, a shift it kept from the autoregressive
model it started from, so the logits for canvas position P + j come from hidden state P + j - 1. The answer is the
canvas up to its first end token.
"""
from dataclasses import dataclass

import torch

DREAM_REPO = "Dream-org/Dream-v0-Instruct-7B"
NEG = float("-inf")


@dataclass
class MDM:
    model: torch.nn.Module      # .model(input_ids=..., use_cache=False).last_hidden_state and .lm_head
    tok: object
    mask_id: int
    end_ids: tuple
    allowed: torch.Tensor       # [V] bool: the ids the sampler may write
    shift: bool = True          # Dream: the logits for position i come from hidden state i - 1


def allowed_ids(tok, vocab_size, mask_id, end_ids):
    """Ordinary tokens and the end tokens. Never the mask id, another added or special token, or a row of the output
    layer past the tokenizer (the output layer is padded to a round size, and those rows have no text)."""
    ok = torch.zeros(vocab_size, dtype=torch.bool)
    ok[:min(len(tok), vocab_size)] = True
    added = [int(i) for i in (getattr(tok, "added_tokens_decoder", None) or {})]
    special = set(getattr(tok, "all_special_ids", None) or []) | set(added)
    for i in special:
        if 0 <= i < vocab_size:
            ok[i] = False
    for i in end_ids:
        ok[i] = True
    ok[mask_id] = False
    return ok


def canvas_logits(m, x, prompt_len, canvas_len):
    """[n, L, V] logits for the canvas positions, in the model's dtype."""
    h = m.model.model(input_ids=x, use_cache=False).last_hidden_state
    lo = prompt_len - 1 if m.shift else prompt_len
    return m.model.lm_head(h[:, lo:lo + canvas_len])


def _top_p(logp, p):
    """Keep the smallest set of tokens whose mass reaches p (at least one) and renormalise; logp is [..., V]."""
    srt, idx = logp.sort(-1, descending=True)
    cum = srt.exp().cumsum(-1)
    drop = cum - srt.exp() >= p            # the mass before this token already reaches p
    srt = srt.masked_fill(drop, NEG)
    out = torch.full_like(logp, NEG).scatter(-1, idx, srt)
    return torch.log_softmax(out, -1)


@dataclass
class Draw:
    canvas: torch.Tensor        # [n, L] final tokens
    calls: int                  # model calls, one per step
    order: list                 # order[i][s]: the canvas offsets sample i filled at step s
    logp1: list = None          # logp1[i]: log-probability at temperature 1 of the tokens sample i drew (not forced)
    fixed: torch.Tensor = None  # [n, L] bool: the positions filled before the first step (forced tokens)


@torch.no_grad()
def sample(m, prompt, n, canvas_len, temperature=1.0, tokens_per_step=2, order="confidence", top_p=1.0, forced=None):
    """n samples of one prompt (a list of token ids). forced: None or n dicts {canvas offset: token id}.
    Temperature 0 takes each chosen position's most likely token."""
    if order not in ("confidence", "random"):
        raise ValueError(f"unknown order {order!r}")
    dev = next(m.model.parameters()).device
    P, L = len(prompt), canvas_len
    x = torch.full((n, P + L), m.mask_id, dtype=torch.long, device=dev)
    x[:, :P] = torch.tensor(prompt, dtype=torch.long, device=dev)
    for i, f in enumerate(forced or []):
        for off, t in (f or {}).items():
            if not 0 <= off < L:
                raise ValueError("a forced token falls outside the canvas")
            x[i, P + off] = t
    allowed = m.allowed.to(dev)
    fixed = x[:, P:] != m.mask_id
    calls, trace, logp1 = 0, [[] for _ in range(n)], [0.0] * n
    while True:
        masked = x[:, P:] == m.mask_id                           # [n, L]
        if not masked.any():
            break
        logits = canvas_logits(m, x, P, L)
        calls += 1
        k = min(tokens_per_step, L)
        for i in range(n):                                       # one sample at a time keeps the float copies small
            free = masked[i]
            if not free.any():
                continue
            lg = logits[i].float().masked_fill(~allowed, NEG)
            lp = torch.log_softmax(lg / (temperature if temperature > 0 else 1.0), -1)
            lp1 = torch.log_softmax(lg, -1)
            if order == "confidence":
                # the top token's log-mass under the model's own distribution (temperature 1): a function of the
                # state alone, the same at every sampling temperature, so the policy at temperature 1 has the path
                score = lp1.max(-1).values
            else:
                score = torch.rand(L, device=dev)
            score = score.masked_fill(~free, NEG)
            take = min(k, int(free.sum()))
            pos = score.topk(take).indices
            rows = lp[pos]
            if temperature <= 0:
                t = rows.argmax(-1)
            else:
                if top_p < 1.0:
                    rows = _top_p(rows, top_p)
                t = torch.multinomial(rows.exp(), 1).squeeze(-1)
            x[i, P + pos] = t
            trace[i].append(pos.tolist())
            logp1[i] += float(lp1[pos, t].sum())
    return Draw(x[:, P:], calls, trace, logp1, fixed)


@torch.no_grad()
def derive_path(m, prompt, canvases, tokens_per_step):
    """The path the confidence-order policy takes to each given canvas from the empty canvas, every token an action
    (forced ones included), and its log-probability at temperature 1. For answers the policy did not write itself,
    such as those after a forced " Wait"."""
    dev = next(m.model.parameters()).device
    canvases = canvases.to(dev)
    n, L = canvases.shape
    P = len(prompt)
    x = torch.full((n, P + L), m.mask_id, dtype=torch.long, device=dev)
    x[:, :P] = torch.tensor(prompt, dtype=torch.long, device=dev)
    allowed = m.allowed.to(dev)
    calls, trace, logp1 = 0, [[] for _ in range(n)], [0.0] * n
    while True:
        masked = x[:, P:] == m.mask_id
        if not masked.any():
            break
        logits = canvas_logits(m, x, P, L)
        calls += 1
        for i in range(n):
            free = masked[i]
            if not free.any():
                continue
            lp1 = torch.log_softmax(logits[i].float().masked_fill(~allowed, NEG), -1)
            score = lp1.max(-1).values.masked_fill(~free, NEG)
            pos = score.topk(min(tokens_per_step, L, int(free.sum()))).indices
            t = canvases[i, pos]
            x[i, P + pos] = t
            trace[i].append(pos.tolist())
            logp1[i] += float(lp1[pos, t].sum())
    return Draw(canvases, calls, trace, logp1, torch.zeros_like(canvases, dtype=torch.bool))


def state_batches(m, prompt, draw, pairs, micro_batch, temperature=1.0):
    """For each (sample i, step t) in pairs, rebuild the state before step t (forced tokens and the tokens of steps
    before t in place, mask ids elsewhere) and compute, with gradients, the log-probability at the given temperature
    of the tokens sample i wrote at step t. Yields (the pairs of one micro-batch, a tensor of their log-probabilities),
    so the caller can run backward on each micro-batch before the next one."""
    dev = next(m.model.parameters()).device
    P, L = len(prompt), draw.canvas.shape[1]
    canvas = draw.canvas.to(dev)
    prompt_t = torch.tensor(prompt, dtype=torch.long, device=dev)
    allowed = m.allowed.to(dev)
    off = P - 1 if m.shift else P
    for s in range(0, len(pairs), micro_batch):
        mb = pairs[s:s + micro_batch]
        x = torch.full((len(mb), P + L), m.mask_id, dtype=torch.long, device=dev)
        x[:, :P] = prompt_t
        for j, (i, t) in enumerate(mb):
            keep = draw.fixed[i].to(dev).clone()
            done = [q for step in draw.order[i][:t] for q in step]
            if done:
                keep[torch.tensor(done, device=dev)] = True
            x[j, P:] = torch.where(keep, canvas[i], torch.full_like(canvas[i], m.mask_id))
        h = m.model.model(input_ids=x, use_cache=False).last_hidden_state
        lps = []
        for j, (i, t) in enumerate(mb):
            pos = torch.tensor(draw.order[i][t], device=dev)
            lg = m.model.lm_head(h[j, off + pos]).float().masked_fill(~allowed, NEG)
            lp = torch.log_softmax(lg / temperature, -1)
            lps.append(lp.gather(-1, canvas[i, pos][:, None]).sum())
        yield mb, torch.stack(lps)


def answer(m, canvas_row):
    """(the tokens before the first end token, whether an end token appeared)."""
    ids = canvas_row.tolist()
    for j, t in enumerate(ids):
        if t in m.end_ids:
            return ids[:j], True
    return ids, False


def load(repo=DREAM_REPO, tokenizer=None, dtype=None, device=None):
    """Dream with its own code (trust_remote_code) on one GPU, in bfloat16 where the GPU supports it. The weights go
    straight to the GPU shard by shard: the 15 GB of a 7B model would not fit beside the system in the 16 GB of RAM
    of the AWS instance."""
    from transformers import AutoModel, AutoTokenizer
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.bfloat16 if (device == "cpu" or torch.cuda.is_bf16_supported()) else torch.float16
    tok = AutoTokenizer.from_pretrained(tokenizer or repo, trust_remote_code=True)
    model = AutoModel.from_pretrained(repo, torch_dtype=dtype, trust_remote_code=True, device_map={"": device},
                                      low_cpu_mem_usage=True).eval()
    return wrap(model, tok)


def wrap(model, tok):
    mask_id = model.config.mask_token_id
    if mask_id is None:
        mask_id = tok.mask_token_id
    end_ids = tuple(sorted({i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                                        tok.convert_tokens_to_ids("<|endoftext|>"))
                            if isinstance(i, int) and 0 <= i != tok.unk_token_id}))
    allowed = allowed_ids(tok, model.config.vocab_size, mask_id, end_ids)
    return MDM(model, tok, int(mask_id), end_ids, allowed)


def tiny(repo, tok, vocab_size=None):
    """A small random model built from the repository's own code and config, for --smoke on the CPU."""
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    cfg.update(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                    num_key_value_heads=2, max_window_layers=2, use_cache=False))
    cfg.vocab_size = max(vocab_size or cfg.vocab_size, len(tok), int(cfg.mask_token_id) + 1)
    torch.manual_seed(0)
    model = AutoModel.from_config(cfg, trust_remote_code=True, torch_dtype=torch.float32).eval()
    return wrap(model, tok)
