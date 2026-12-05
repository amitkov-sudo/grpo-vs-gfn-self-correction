"""Non-autoregressive sampling from SDAR with exact step log-probabilities, for GFlowNet and GRPO training.

Forward policy P_F, for n samples of one prompt:
- Blocks of B tokens sit at absolute positions 0, B, 2B, ... The prompt's last P mod B tokens share a block with
  the first generated tokens. Forced tokens (a nudge such as " Wait") are fixed in place before decoding.
- At the start of a block where stopping is allowed, the policy stops with probability q, the mass on the end ids
  at the block's first free position under a softmax over the allowed tokens and the end ids. A stop fills the
  rest of the sequence with end tokens.
- Otherwise each step picks m free positions uniformly at random (m = tokens_per_step, fewer at the end of a block)
  and draws a token at each from a softmax over the allowed tokens without the end ids, independently given the
  state, so a block that continues never holds an end token.
Backward policy P_B: un-fill a block's filled positions in groups of the same sizes in reverse, each group drawn
uniformly. Over a block the position terms of P_F and P_B are both the inverse of the multinomial coefficient
k! / (m_1! m_2! ...), so they cancel, and a balance residual between two block starts needs only the
stop-or-continue terms and the token terms. With tokens_per_step = 1 the coefficient is k!.

SDAR's own sampler (generate.py) picks positions by confidence, which makes the order a deterministic function of
the logits and leaves no P_B to balance against. That is why this module has its own sampler.

replay() recomputes every step's log-probability at temperature 1 in one forward pass per micro-batch. Each
sample becomes one sequence: its clean blocks, then one copy of the block for every recorded state, with an
attention mask under which a copy of block b sees the clean blocks before b and itself, as in generation. The
clean blocks see the blocks up to their own, which reproduces the keys and values SDAR caches when it commits a
block. tests/test_nar.py checks replay() against a call-by-call replay and against the sampler's own record.
"""
from dataclasses import dataclass

import torch

NEG = float("-inf")


@dataclass
class Batch:
    """n samples of one prompt. Generated blocks are numbered j = 0, 1, ... from the block that holds position P."""
    x: torch.Tensor           # [n, L] final tokens: end tokens after a stop, mask ids where nothing was decoded
    fixed: torch.Tensor       # [n, L] bool, the prompt and the forced tokens
    prompt_len: int
    block: int
    first_block: int          # absolute index of generated block 0
    order: torch.Tensor       # [n, J, B] positions inside block j in the order they were filled, -1 after the last
    step_of: torch.Tensor     # [n, J, B] the step (within its block) that filled order[t], -1 after the last
    n_filled: torch.Tensor    # [n, J] tokens the sampler filled in block j
    stop_eval: torch.Tensor   # [n, J] bool, a stop decision was taken at the start of block j
    stopped: torch.Tensor     # [n, J] bool, that decision was to stop
    stop_pos: torch.Tensor    # [n, J] the position inside the block read for the stop decision, -1 if none
    terminated: torch.Tensor  # [n] bool, the sample stopped itself (False: cut off at the length limit)
    end_block: torch.Tensor   # [n] the generated block where the trajectory ends (its stop block, or the last decoded)
    rec_tok_lp: torch.Tensor  # [n, J] sum of the token log-probabilities at temperature 1, as the sampler saw them
    rec_stop_lp: torch.Tensor  # [n, J] log q (stop) or log (1 - q) (continue) at temperature 1, 0 without a decision
    temperature: float
    ended: torch.Tensor = None  # [n] bool, the sampler's end_fn ended the sample (a forced end, like the length limit)
    flow_eval: torch.Tensor = None  # [n, J] bool, a flow state sits at the start of block j (add_flow_states); None:
    #                                 only where a stop decision was taken (stop_eval)

    @property
    def n_blocks(self):
        return self.order.shape[1]

    def last_block(self):
        """Per sample, the generated block where the trajectory ends: the stop block, or the last block decoded."""
        return self.end_block

    def answer_ids(self, i):
        """Sample i's generated tokens up to its end, without the end padding."""
        b = self.first_block + int(self.last_block()[i])
        end = b * self.block if self.terminated[i] else (b + 1) * self.block
        return self.x[i, self.prompt_len:end].tolist()

    def boundary_ids(self, i, j):
        """Sample i's generated tokens before the start of generated block j."""
        return self.x[i, self.prompt_len:(self.first_block + j) * self.block].tolist()


def real_vocab(sd):
    """Ids below this have a token in sd's tokenizer; the model's output layer can be larger (padding rows), and an
    id past the tokenizer cannot be decoded. None when sd has no sized tokenizer (the tiny test models)."""
    try:
        return len(sd.tok)
    except (AttributeError, TypeError):
        return None


def vocab_masks(vocab_size, eos_ids, mask_id, allowed_ids=None, device="cpu", n_real=None):
    """Column masks: tok (tokens a continuing block may hold) and stop (those plus the end ids). With n_real, ids from
    n_real up, which the tokenizer cannot decode, are never sampled or scored."""
    if allowed_ids is None:
        tok = torch.ones(vocab_size, dtype=torch.bool, device=device)
    else:
        tok = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        tok[torch.as_tensor(list(allowed_ids), device=device)] = True
    if n_real is not None and n_real < vocab_size:
        tok[n_real:] = False
    eos = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    eos[torch.as_tensor(list(eos_ids), device=device)] = True
    tok = tok & ~eos
    tok[mask_id] = False
    return tok, tok | eos, eos


def _stop_terms(logits, stop_mask, eos_mask):
    """log q and log (1 - q) from logits [m, V]: the end-id mass under a softmax restricted to stop_mask."""
    all_ = torch.logsumexp(logits.masked_fill(~stop_mask, NEG), -1)
    end = torch.logsumexp(logits.masked_fill(~eos_mask, NEG), -1)
    cont = torch.logsumexp(logits.masked_fill(~(stop_mask & ~eos_mask), NEG), -1)
    return end - all_, cont - all_


def _tok_logp(logits, tok_mask, tokens):
    """log softmax restricted to tok_mask, read at tokens; logits [m, V], tokens [m]."""
    lp = torch.log_softmax(logits.masked_fill(~tok_mask, NEG), -1)
    return lp.gather(-1, tokens[:, None]).squeeze(-1)


def _block_mask(n_blocks, block, device):
    m = torch.tril(torch.ones(n_blocks, n_blocks, dtype=torch.bool, device=device))
    return m.repeat_interleave(block, 0).repeat_interleave(block, 1)


@torch.no_grad()
def sample(sd, prompt_ids, n, max_new, temperature=1.0, allowed_ids=None, forced=None, min_new=0, generator=None,
           tokens_per_step=1, pick="random", end_fn=None):
    """Draw n trajectories for one prompt at the given temperature (0: greedy, for evaluation).

    pick: how a step picks its positions inside the block. "random": uniformly among the free positions (P_B
    uniform). "confidence": the free positions where the model's own distribution (temperature 1) gives its top
    token the most mass, a function of the state alone at every sampling temperature, so a block's content has one
    path and the position terms of P_F and P_B are both 0. Forced tokens come first either way.

    forced: optional list of n dicts {offset after the prompt: token id}. A forced token is an action of the
    behaviour policy, as a nudge is: the sampler writes a block's pending forced positions first, leftmost first,
    and never stops while any are pending. The trajectory records them like any other fill, so replay() scores them
    under P_F, and a stop decision before them still counts (as a decision to continue).
    min_new: no stop decision before this many tokens follow the prompt.
    end_fn: optional function of a sample's generated token ids. At each block start after the first it reads the
    tokens written so far, and True ends the sample there with no stop decision: a forced end set by the task, which
    the trajectory records like the length limit (terminated False, its last block the one before). The fix task
    ends an answer at its first complete answer statement this way.
    Greedy decoding stops when q >= 0.5, fills the most confident positions first and takes each position's most
    likely token, the way SDAR's own sampler decodes; its trajectories are for evaluation, not for replay.
    """
    from transformers.cache_utils import DynamicCache
    model, B, mask_id = sd.model, sd.block, sd.mask_id
    greedy = temperature == 0
    if pick not in ("random", "confidence"):
        raise ValueError(f"unknown pick {pick!r}")
    T = 1.0 if greedy else temperature
    m_step = max(1, int(tokens_per_step))
    dev = next(model.parameters()).device
    P = len(prompt_ids)
    L = -(-(P + max_new) // B) * B
    first, n_slots = P // B, L // B - P // B
    x = torch.full((n, L), mask_id, dtype=torch.long, device=dev)
    x[:, :P] = torch.as_tensor(prompt_ids, device=dev)
    fixed = torch.zeros(n, L, dtype=torch.bool, device=dev)
    fixed[:, :P] = True
    tok_mask, stop_mask, eos_mask = vocab_masks(model.config.vocab_size, sd.eos_ids, mask_id, allowed_ids, dev,
                                                real_vocab(sd))
    forced_tok = torch.full((n, L), -1, dtype=torch.long, device=dev)
    for i, f in enumerate(forced or []):
        for off, t in f.items():
            if not bool(tok_mask[t]):
                raise ValueError(f"forced token {t} is not an allowed token")
            forced_tok[i, P + off] = t
    eos0 = sd.eos_ids[0]
    order = torch.full((n, n_slots, B), -1, dtype=torch.long)
    step_of = torch.full((n, n_slots, B), -1, dtype=torch.long)
    n_filled = torch.zeros(n, n_slots, dtype=torch.long)
    stop_eval = torch.zeros(n, n_slots, dtype=torch.bool)
    stopped = torch.zeros(n, n_slots, dtype=torch.bool)
    stop_pos = torch.full((n, n_slots), -1, dtype=torch.long)
    rec_tok = torch.zeros(n, n_slots, dtype=torch.float64)
    rec_stop = torch.zeros(n, n_slots, dtype=torch.float64)
    done = torch.zeros(n, dtype=torch.bool)
    ended = torch.zeros(n, dtype=torch.bool)
    ended_at = torch.zeros(n, dtype=torch.long)
    cache = DynamicCache()
    if first > 0:
        model(x[:, :first * B], attention_mask=_block_mask(first, B, dev)[None], use_cache=True, store_kv=True,
              position_ids=torch.arange(first * B, device=dev)[None].expand(n, -1), past_key_values=cache)
    rows = torch.arange(n, device=dev)
    used = n_slots
    for j in range(n_slots):
        b = first + j
        sl = slice(b * B, (b + 1) * B)
        if end_fn is not None and j > 0:
            ahead = (forced_tok[:, b * B:] >= 0).any(1).cpu()
            for i in range(n):
                if not done[i] and not ahead[i] and end_fn(x[i, P:b * B].tolist()):
                    done[i], ended[i], ended_at[i] = True, True, j
            if bool(done.all()):
                used = j
                break
        cur = x[:, sl].clone()
        free = (cur == mask_id) & ~fixed[:, sl]
        dd = done.to(dev)
        cur[dd[:, None] & free] = eos0
        free[dd] = False
        may_stop = ~done & free.any(1).cpu() & bool(b * B - P >= min_new)
        pending_ahead = (forced_tok[:, b * B:] >= 0).any(1).cpu()
        attn = torch.ones(1, B, (b + 1) * B, dtype=torch.bool, device=dev)
        pos = torch.arange(b * B, (b + 1) * B, device=dev)[None].expand(n, -1)
        first_call, step = True, 0
        while free.any() or (first_call and may_stop.any()):
            logits = model(cur, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True,
                           store_kv=False).logits.float()
            if first_call:
                first_call = False
                if may_stop.any():
                    fpos = free.int().argmax(1)
                    lf = logits[rows, fpos]
                    lq, _ = _stop_terms(lf / T, stop_mask, eos_mask)
                    if greedy:
                        want = lq.exp() >= 0.5
                    else:
                        want = torch.rand(n, generator=generator).to(dev) < lq.exp()
                    stop_now = ((may_stop & ~pending_ahead).to(dev) & want).cpu()
                    lq1, l1q1 = _stop_terms(lf, stop_mask, eos_mask)
                    tk = torch.where(stop_now, lq1.double().cpu(), l1q1.double().cpu())
                    rec_stop[:, j] = torch.where(may_stop, tk, torch.zeros(n, dtype=torch.float64))
                    stop_eval[:, j], stopped[:, j] = may_stop, stop_now
                    stop_pos[:, j] = torch.where(may_stop, fpos.cpu(), torch.full_like(fpos.cpu(), -1))
                    sn = stop_now.to(dev)
                    cur[sn[:, None] & free] = eos0
                    free[sn] = False
                    done |= stop_now
            if not free.any():
                break
            pend = (forced_tok[:, sl] >= 0) & free
            has_pend = pend.any(1, keepdim=True)
            cand = torch.where(has_pend, pend, free)
            if greedy or pick == "confidence":
                conf = torch.softmax(logits.masked_fill(~tok_mask, NEG), -1).amax(-1)
                score = conf
            else:
                score = torch.rand(n, B, generator=generator).to(dev)
            lead = (B - torch.arange(B, device=dev, dtype=torch.float)) / B         # forced: leftmost first
            score = torch.where(has_pend, lead.expand(n, -1), score).masked_fill(~cand, NEG)
            k_take = min(m_step, B)
            top, sel = score.topk(k_take, dim=1)                                    # [n, k]
            valid = torch.isfinite(top)
            valid[has_pend[:, 0]] &= torch.arange(k_take, device=dev)[None] < pend.sum(1, keepdim=True)[has_pend[:, 0]]
            lt = logits.gather(1, sel[..., None].expand(-1, -1, logits.shape[-1]))  # [n, k, V]
            masked = lt.masked_fill(~tok_mask, NEG)
            if greedy:
                t = masked.argmax(-1)
            else:
                probs = torch.softmax(masked / T, -1).reshape(-1, logits.shape[-1])
                t = torch.multinomial(probs, 1, generator=None if dev.type != "cpu" else generator).reshape(n, k_take)
            ft = forced_tok[:, sl].gather(1, sel)
            t = torch.where(ft >= 0, ft, t)
            lp1 = torch.log_softmax(masked, -1).gather(-1, t[..., None]).squeeze(-1)  # temperature 1
            for c in range(k_take):
                vc = valid[:, c]
                if not vc.any():
                    continue
                a = vc.cpu()
                kk = n_filled[:, j]
                order[a, j, kk[a]] = sel[:, c].cpu()[a]
                step_of[a, j, kk[a]] = step
                n_filled[a, j] += 1
                rec_tok[a, j] += lp1[:, c].double().cpu()[a]
                cur[rows[vc], sel[vc, c]] = t[vc, c]
                free[rows[vc], sel[vc, c]] = False
            step += 1
        model(cur, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True, store_kv=True)
        x[:, sl] = cur
        if bool(done.all()):
            used = j + 1
            break
    terminated = stopped[:, :used].any(1)
    idx = torch.arange(used).expand(n, -1)
    stop_at = torch.where(stopped[:, :used], idx, torch.full_like(idx, used)).min(1).values
    end_block = torch.where(terminated, stop_at, torch.full_like(stop_at, used - 1))
    end_block = torch.where(ended, ended_at - 1, end_block)
    return Batch(x=x[:, :(first + used) * B].cpu(), fixed=fixed[:, :(first + used) * B].cpu(), prompt_len=P,
                 block=B, first_block=first, order=order[:, :used], step_of=step_of[:, :used],
                 n_filled=n_filled[:, :used], stop_eval=stop_eval[:, :used], stopped=stopped[:, :used],
                 stop_pos=stop_pos[:, :used], terminated=terminated, end_block=end_block,
                 rec_tok_lp=rec_tok[:, :used], rec_stop_lp=rec_stop[:, :used], temperature=temperature,
                 ended=ended)


def flow_states(batch):
    """[n, J] bool: the block starts that carry a flow in sub-trajectory balance. By default these are the starts where
    the sampler took a stop decision; add_flow_states widens them to every block start."""
    return batch.stop_eval if batch.flow_eval is None else batch.flow_eval


def add_flow_states(batch):
    """Give every block start of each trajectory a flow state, from the empty answer on, and return the batch.

    The sampler takes no stop decision before min_new tokens, so by default the first flow state of a trajectory sits
    after the minimum, and the tokens before it enter no balance residual: the loss never touches them. Hu et al.
    (ICLR 2024) mask the end token only when they sample, and their loss reads the model's own end-token probability
    and the reward at every prefix from the empty one on (infill_subj_arithmetic/main.py, modified_subtb). This
    function does the same at block starts: replay() then reads q, the policy's stop probability, at the first free
    position of each such block, sub-trajectory balance takes log F = log R / T - log q there, and the step out of
    the state carries log (1 - q). The sampler's own probability (seq_logp, taken) keeps counting only the decisions
    it took.

    This function places the states and leaves their rewards to the caller. The official code scores every prefix
    shorter than the minimum at log R = -99 (score_fast in infill_subj_arithmetic/utils.py), so the stop probability
    there, which the sampler never uses, carries the flow. The trainer's --flow-states all scored those prefixes with
    their real reward, which counts a cut the sampler cannot finish as a finished answer and moved the first block
    toward cut texts that score well (results/2026-12-05-arith-poison.md). --flow-states paper applies the -99, and
    --flow-states legal holds no flow before the minimum (subtb_inputs with start_flow).
    """
    n, J = batch.n_filled.shape
    B = batch.block
    flow, pos = batch.stop_eval.clone(), batch.stop_pos.clone()
    for i in range(n):
        for j in range(min(int(batch.end_block[i]), J - 1) + 1):
            if bool(flow[i, j]):
                continue
            b = batch.first_block + j
            free = ~batch.fixed[i, b * B:(b + 1) * B]
            if bool(free.any()):
                flow[i, j], pos[i, j] = True, int(free.int().argmax())
    batch.flow_eval, batch.stop_pos = flow, pos
    return batch


def _block_start(batch, i, j, mask_id):
    """The block-start state of sample i's generated block j: fixed tokens, masks elsewhere."""
    B, b = batch.block, batch.first_block + j
    sl = slice(b * B, (b + 1) * B)
    return torch.where(batch.fixed[i, sl], batch.x[i, sl], torch.full((B,), mask_id, dtype=torch.long))


def _steps(batch, i, j):
    """Sample i's fills in block j grouped by step: a list of lists of positions, in step order."""
    nf = int(batch.n_filled[i, j])
    groups = {}
    for t in range(nf):
        groups.setdefault(int(batch.step_of[i, j, t]), []).append(int(batch.order[i, j, t]))
    return [groups[k] for k in sorted(groups)]


def _layout(batch, i, mask_id):
    """Sample i as one sequence for replay: tokens, positions, mask, and the rows to read.

    Returns ids [S], pos [S], mask [S, S], tok_rows (row, token, j) and stop_rows (row, j). Each block gets one copy
    per step: the state the sampler saw before that step.
    """
    B = batch.block
    jl = int(batch.last_block()[i])
    b_last = batch.first_block + jl
    clean = batch.x[i, :b_last * B]
    ids, pos = [clean], [torch.arange(b_last * B)]
    copies, tok_rows, stop_rows = [], [], []
    off = b_last * B
    flow = flow_states(batch)
    for j in range(jl + 1):
        b = batch.first_block + j
        groups = _steps(batch, i, j)
        n_states = max(len(groups), 1 if flow[i, j] else 0)
        state = _block_start(batch, i, j, mask_id)
        final = batch.x[i, b * B:(b + 1) * B]
        for t in range(n_states):
            if t > 0:
                state = state.clone()
                for q in groups[t - 1]:
                    state[q] = final[q]
            ids.append(state)
            pos.append(torch.arange(b * B, (b + 1) * B))
            copies.append((off, b))
            if t == 0 and flow[i, j]:
                stop_rows.append((off + int(batch.stop_pos[i, j]), j))
            if t < len(groups):
                for q in groups[t]:
                    tok_rows.append((off + q, int(final[q]), j))
            off += B
    ids, pos = torch.cat(ids), torch.cat(pos)
    S = ids.numel()
    mask = torch.zeros(S, S, dtype=torch.bool)
    nc = b_last * B
    if nc:
        mask[:nc, :nc] = _block_mask(b_last, B, "cpu")
    for start, b in copies:
        mask[start:start + B, :b * B] = True
        mask[start:start + B, start:start + B] = True
    return ids, pos, mask, tok_rows, stop_rows


def replay(sd, batch, allowed_ids=None, with_grad=True, micro_batch=8, adapter_off=False, temperature=1.0):
    """Per-block log-probabilities of batch's trajectories at the given temperature (1: the model's own
    distribution, the GFlowNet's policy) under sd.model. GRPO trains the sampler it draws from, so it replays at its
    sampling temperature.

    Returns tok_lp [n, J] (sum of the token terms in each block), q_lp [n, J] (log q, the stop probability at the
    start of block j) and c_lp [n, J] (log (1 - q)), the last two 0 where the block start is no flow state (no stop
    decision was taken there and add_flow_states did not mark it); all differentiable when with_grad. taken(batch, q_lp, c_lp) gives the log-probability of the decision each sample took. With
    adapter_off, the model's LoRA adapter is switched off (the reference policy).
    """
    import contextlib
    model, mask_id = sd.model, sd.mask_id
    dev = next(model.parameters()).device
    tok_mask, stop_mask, eos_mask = vocab_masks(model.config.vocab_size, sd.eos_ids, mask_id, allowed_ids, dev,
                                                real_vocab(sd))
    n, J = batch.n_filled.shape
    tok_out = [[None] * J for _ in range(n)]
    q_out = [[None] * J for _ in range(n)]
    c_out = [[None] * J for _ in range(n)]
    ctx = model.disable_adapter() if adapter_off else contextlib.nullcontext()
    with ctx, torch.set_grad_enabled(with_grad):
        for s in range(0, n, micro_batch):
            lays = [_layout(batch, i, mask_id) for i in range(s, min(n, s + micro_batch))]
            S = max(l[0].numel() for l in lays)
            m = len(lays)
            ids = torch.full((m, S), mask_id, dtype=torch.long)
            pos = torch.zeros(m, S, dtype=torch.long)
            att = torch.eye(S, dtype=torch.bool).repeat(m, 1, 1)
            for r, (i_, p_, mk, _, _) in enumerate(lays):
                k = i_.numel()
                ids[r, :k], pos[r, :k], att[r, :k, :k] = i_, p_, mk
            logits = model(ids.to(dev), attention_mask=att[:, None].to(dev), position_ids=pos.to(dev),
                           use_cache=False).logits.float()
            if temperature != 1.0:
                logits = logits / temperature
            for r, (_, _, _, trows, srows) in enumerate(lays):
                i = s + r
                if trows:
                    rr = torch.tensor([t[0] for t in trows], device=dev)
                    tk = torch.tensor([t[1] for t in trows], device=dev)
                    lp = _tok_logp(logits[r, rr], tok_mask, tk)
                    for (_, _, j), v in zip(trows, lp):
                        tok_out[i][j] = v if tok_out[i][j] is None else tok_out[i][j] + v
                if srows:
                    rr = torch.tensor([t[0] for t in srows], device=dev)
                    lq, l1q = _stop_terms(logits[r, rr], stop_mask, eos_mask)
                    for k_, (_, j) in enumerate(srows):
                        q_out[i][j], c_out[i][j] = lq[k_], l1q[k_]
    zero = torch.zeros((), device=dev)
    pack = lambda out: torch.stack([torch.stack([v if v is not None else zero for v in row]) for row in out])  # noqa: E731
    return pack(tok_out), pack(q_out), pack(c_out)


def transitions(batch, tok_lp, c_lp):
    """[n, J] log-probability of writing each block: its tokens and, where a stop decision was taken there and the
    sample went on, the decision to continue."""
    cont = torch.where(batch.stop_eval.to(c_lp.device) & ~batch.stopped.to(c_lp.device), c_lp, torch.zeros_like(c_lp))
    return tok_lp + cont


@torch.no_grad()
def reference_prefix(sd, batch, temperature=1.0, micro_batch=4):
    """[n, J + 1] log-probability, under the model with its adapter switched off (the frozen untuned policy) at the
    given temperature, of each sample's trajectory up to the start of block j: the tokens of the blocks before j,
    forced ones included, and the decisions to continue. Column 0 is 0. This is the prior term of the self-anchored
    reward: Hu et al. (2024) score log p(Z | X) with the model they train, frozen."""
    return reference_terms(sd, batch, temperature, micro_batch)[0]


@torch.no_grad()
def reference_terms(sd, batch, temperature=1.0, micro_batch=4, allowed_ids=None):
    """From one replay under the frozen untuned policy: reference_prefix's [n, J + 1] table; [n] its log-probability
    of each whole trajectory with its stop decision (seq_logp); and [n, J] its log-probability of stopping at the
    start of block j, 0 where the sample took no decision there. allowed_ids: the tokens the sampler may write, when
    it is restricted (the arithmetic task)."""
    tok, q, c = replay(sd, batch, allowed_ids=allowed_ids, with_grad=False, micro_batch=micro_batch, adapter_off=True,
                       temperature=temperature)
    trans = transitions(batch, tok, c).double().cpu()
    prefix = torch.cat([torch.zeros(trans.shape[0], 1, dtype=torch.float64), trans.cumsum(1)], 1)
    return prefix, seq_logp(batch, tok, q, c).double().cpu(), q.double().cpu()


def taken(batch, q_lp, c_lp):
    """[n, J] log-probability of the stop decision each sample took at each block start (0 without a decision)."""
    stopped = batch.stopped.to(q_lp.device)
    ev = batch.stop_eval.to(q_lp.device)
    return torch.where(ev, torch.where(stopped, q_lp, c_lp), torch.zeros_like(q_lp))


def replay_sequential(sd, batch, allowed_ids=None):
    """Step-by-step replay with a KV cache, the way sample() ran: a slow reference for the tests."""
    from transformers.cache_utils import DynamicCache
    model, B, mask_id = sd.model, batch.block, sd.mask_id
    dev = next(model.parameters()).device
    tok_mask, stop_mask, eos_mask = vocab_masks(model.config.vocab_size, sd.eos_ids, mask_id, allowed_ids, dev,
                                                real_vocab(sd))
    n, J = batch.n_filled.shape
    first, x = batch.first_block, batch.x.to(dev)
    tok_lp = torch.zeros(n, J, dtype=torch.float64)
    q_lp = torch.zeros(n, J, dtype=torch.float64)
    c_lp = torch.zeros(n, J, dtype=torch.float64)
    cache = DynamicCache()
    with torch.no_grad():
        if first > 0:
            model(x[:, :first * B], attention_mask=_block_mask(first, B, dev)[None], use_cache=True, store_kv=True,
                  position_ids=torch.arange(first * B, device=dev)[None].expand(n, -1), past_key_values=cache)
        for j in range(J):
            b = first + j
            sl = slice(b * B, (b + 1) * B)
            attn = torch.ones(1, B, (b + 1) * B, dtype=torch.bool, device=dev)
            pos = torch.arange(b * B, (b + 1) * B, device=dev)[None].expand(n, -1)
            groups = [_steps(batch, i, j) for i in range(n)]
            states = [_block_start(batch, i, j, mask_id) for i in range(n)]
            n_iter = max(1, max(len(g) for g in groups))
            for t in range(n_iter):
                cur = torch.stack([st if t < max(len(groups[i]), 1) else x[i, sl].cpu()
                                   for i, st in enumerate(states)]).to(dev)
                logits = model(cur, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True,
                               store_kv=False).logits.float()
                for i in range(n):
                    if t == 0 and flow_states(batch)[i, j]:
                        lq, l1q = _stop_terms(logits[i, int(batch.stop_pos[i, j])][None], stop_mask, eos_mask)
                        q_lp[i, j], c_lp[i, j] = float(lq), float(l1q)
                    if t < len(groups[i]):
                        new = states[i].clone()
                        for q in groups[i][t]:
                            tk = int(batch.x[i, b * B + q])
                            tok_lp[i, j] += float(_tok_logp(logits[i, q][None], tok_mask,
                                                            torch.tensor([tk], device=dev)))
                            new[q] = tk
                        states[i] = new
            model(x[:, sl], attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True,
                  store_kv=True)
    return tok_lp, q_lp, c_lp


def from_text(sd, prompt_ids, answer_ids, allowed_ids=None, min_new=0, pad_id=None, generator=None, tokens_per_step=1):
    """A Batch of one sample whose trajectory writes answer_ids, with a random fill order in each block (P_B), in
    steps of tokens_per_step positions.

    The answer is padded with pad_id up to the next block boundary, since a continuing block cannot hold an end
    token, and the trajectory stops at that boundary. Used for replay-buffer and dataset answers.
    """
    B, P = sd.block, len(prompt_ids)
    ans = list(answer_ids)
    end = P + len(ans)
    if end % B:
        if pad_id is None:
            raise ValueError("the answer does not end on a block boundary and no pad_id was given")
        ans += [pad_id] * (B - end % B)
    first = P // B
    L = P + len(ans) + B                       # one more block for the stop decision
    J = L // B - first
    x = torch.full((1, L), sd.mask_id, dtype=torch.long)
    x[0, :P] = torch.as_tensor(prompt_ids)
    x[0, P:P + len(ans)] = torch.as_tensor(ans)
    x[0, P + len(ans):] = sd.eos_ids[0]
    fixed = torch.zeros(1, L, dtype=torch.bool)
    fixed[0, :P] = True
    order = torch.full((1, J, B), -1, dtype=torch.long)
    step_of = torch.full((1, J, B), -1, dtype=torch.long)
    n_filled = torch.zeros(1, J, dtype=torch.long)
    stop_eval = torch.zeros(1, J, dtype=torch.bool)
    stopped = torch.zeros(1, J, dtype=torch.bool)
    stop_pos = torch.full((1, J), -1, dtype=torch.long)
    m_step = max(1, int(tokens_per_step))
    for j in range(J):
        b = first + j
        free = [q for q in range(B) if not bool(fixed[0, b * B + q])]
        gen_before = b * B - P
        if j == J - 1:
            stop_eval[0, j], stopped[0, j], stop_pos[0, j] = True, True, free[0]
            continue
        if gen_before >= min_new and free:
            stop_eval[0, j], stop_pos[0, j] = True, free[0]
        perm = torch.randperm(len(free), generator=generator).tolist()
        for t, k in enumerate(perm):
            order[0, j, t] = free[k]
            step_of[0, j, t] = t // m_step
        n_filled[0, j] = len(free)
    return Batch(x=x, fixed=fixed, prompt_len=P, block=B, first_block=first, order=order, step_of=step_of,
                 n_filled=n_filled,
                 stop_eval=stop_eval, stopped=stopped, stop_pos=stop_pos, terminated=torch.tensor([True]),
                 end_block=torch.tensor([J - 1]), rec_tok_lp=torch.zeros(1, J, dtype=torch.float64), rec_stop_lp=torch.zeros(1, J, dtype=torch.float64),
                 temperature=1.0)


def concat(batches):
    """One Batch from several of the same prompt, padding the block and position dimensions."""
    J = max(b.n_blocks for b in batches)
    L = max(b.x.shape[1] for b in batches)

    def pad(t, width, value):
        out = torch.full((t.shape[0], width) + tuple(t.shape[2:]), value, dtype=t.dtype)
        out[:, :t.shape[1]] = t
        return out

    cat = lambda name, width, value: torch.cat([pad(getattr(b, name), width, value) for b in batches])  # noqa: E731
    return Batch(x=cat("x", L, 0), fixed=cat("fixed", L, False), prompt_len=batches[0].prompt_len,
                 block=batches[0].block, first_block=batches[0].first_block, order=cat("order", J, -1),
                 step_of=cat("step_of", J, -1),
                 n_filled=cat("n_filled", J, 0), stop_eval=cat("stop_eval", J, False), stopped=cat("stopped", J, False),
                 stop_pos=cat("stop_pos", J, -1), terminated=torch.cat([b.terminated for b in batches]),
                 end_block=torch.cat([b.end_block for b in batches]), rec_tok_lp=cat("rec_tok_lp", J, 0.0),
                 rec_stop_lp=cat("rec_stop_lp", J, 0.0), temperature=batches[0].temperature,
                 ended=torch.cat([b.ended if b.ended is not None else torch.zeros(b.x.shape[0], dtype=torch.bool)
                                  for b in batches]),
                 flow_eval=None if all(b.flow_eval is None for b in batches)
                 else torch.cat([pad(flow_states(b), J, False) for b in batches]))


def stop_points(batch, i, max_states=None):
    """Sample i's stopping points: the starts of the blocks where it took a stop decision (or every block start,
    after add_flow_states), up to its end, plus the end
    of its last block if it was cut off (a forced stop there, as the left-to-right trainer treats a cut-off answer).
    With max_states, the first and the last are kept and evenly spaced ones in between, as the left-to-right trainer
    keeps at most --subtb-max-states line and sentence ends."""
    je = int(batch.end_block[i])
    flow = flow_states(batch)
    pts = [j for j in range(je + 1) if bool(flow[i, j])]
    if not bool(batch.terminated[i]):
        pts.append(je + 1)
    if max_states and len(pts) > max_states:
        inner, m = pts[1:-1], max_states - 2
        keep = sorted({inner[round(k * (len(inner) - 1) / max(m - 1, 1))] for k in range(m)}) if m > 0 else []
        pts = [pts[0]] + keep + [pts[-1]]
    return pts


def prefix_len(batch, j):
    """Generated tokens before the start of generated block j."""
    return max(0, (batch.first_block + j) * batch.block - batch.prompt_len)


def seq_logp(batch, tok_lp, q_lp, c_lp):
    """[n] log P_F of each trajectory without the position terms, which are constants that P_B cancels."""
    return (tok_lp + taken(batch, q_lp, c_lp)).sum(1)


def subtb_inputs(batch, tok_lp, q_lp, c_lp, log_r, reward_temp, max_states=None, start_flow=False):
    """Inputs of losses.subtb_loss (Hu et al., ICLR 2024, Eq. 3) at the block starts of each trajectory.

    log_r[i][j]: the untempered log reward of sample i's text before block j, for every j in stop_points(batch, i).
    log F at a point is log_r / reward_temp - log q(stop), with log q = 0 at a forced end. The segment between two
    consecutive points sums the continue terms and the token terms of the blocks between them. After
    add_flow_states the points start at the empty answer, so every token of the trajectory sits in a segment. Returns log_f [n, S],
    seg [n, S - 1] and n_states.

    start_flow adds the empty answer as the first state of every trajectory, for flows held only where the sampler
    may stop (start_log_z gives its log F). The tokens before the first stopping point then enter the loss through
    the segment from the empty answer, and no state before --min-new carries a flow of log R / T - log q: the sampler
    cannot stop there, so such a flow would count the text cut at that point as a finished answer.
    """
    import torch.nn.functional as F
    dev = tok_lp.device
    flow = flow_states(batch)
    cont = torch.where(flow.to(dev) & ~batch.stopped.to(dev), c_lp, torch.zeros_like(c_lp))
    trans = tok_lp + cont
    rows_f, rows_s, n_states = [], [], []
    for i in range(tok_lp.shape[0]):
        pts = stop_points(batch, i, max_states)
        je = int(batch.end_block[i])
        f = []
        for j in pts:
            lq = q_lp[i, j] if j <= je and bool(flow[i, j]) else tok_lp.new_zeros(())
            f.append(tok_lp.new_tensor(float(log_r[i][j])) / reward_temp - lq)
        segs = [trans[i, a:b].sum() for a, b in zip(pts[:-1], pts[1:])]
        if start_flow:
            if pts[0] == 0:
                raise ValueError("start_flow needs the first flow state after the empty answer, but this trajectory "
                                 "holds a flow state at the empty answer: a stop decision there (--min-new 0 with a "
                                 "prompt that ends on a block boundary) or add_flow_states")
            segs = [trans[i, :pts[0]].sum()] + segs
            f = [tok_lp.new_zeros(())] + f          # filled below with the group's estimate of log Z
        rows_f.append(torch.stack(f))
        rows_s.append(torch.stack(segs) if segs else tok_lp.new_zeros(0))
        n_states.append(len(f))
    if start_flow:
        logz = start_log_z([r[1] for r in rows_f], [r[0] for r in rows_s])
        rows_f = [torch.cat([logz.view(1).to(r), r[1:]]) for r in rows_f]
    S = max(2, max(n_states))
    log_f = torch.stack([F.pad(r, (0, S - r.numel())) for r in rows_f])
    seg = torch.stack([F.pad(r, (0, S - 1 - r.numel())) for r in rows_s])
    return log_f, seg, n_states


def start_log_z(first_flows, first_segs):
    """log F at the empty answer for subtb_inputs(start_flow=True): the mean over the answers to one problem of log F
    at the first stopping point minus the log-probability of the segment that reaches it, without gradient.

    Every answer in a batch answers the same problem, so they share the empty answer and its flow, log Z. At zero
    loss every answer agrees on it; before that, the mean is the estimate that makes the residuals of the first
    segment sum to zero, as the batch-mean estimate of log Z in VarGrad (log-partition variance) does. The gradient
    of those residuals then raises the log-probability of first segments whose flow ahead beats the group's mean and
    lowers the rest. The estimate carries no gradient: it acts as a baseline. With flows only where the sampler may
    stop, the sampler's distribution over finished answers at zero loss is R ** (1 / T) over the answers it can write.

    The signal is relative to the group. A group of one answer repeated, all stopping at the first stopping point,
    has a loss near zero whatever its reward: the policy's near-deterministic answers at temperature 1 and a replay of
    one stored answer are such groups. The tempered answers carry the signal then, and the trainer fills a buffer
    group with each stored answer once plus the policy's own answers (train_nar.py, Arith.batch).
    """
    est = torch.stack([(f - s).detach().double() for f, s in zip(first_flows, first_segs)])
    return est.mean()
