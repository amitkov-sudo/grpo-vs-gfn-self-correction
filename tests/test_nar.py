"""Checks of the non-autoregressive sampler and replay (selfcorrect/nar.py) on a tiny random SDAR, on the CPU."""
import itertools
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not transformers.__version__.startswith("4.52."):
    pytest.skip("SDAR's modeling code needs transformers 4.52 (it imports LossKwargs)", allow_module_level=True)

from selfcorrect import nar, sdar  # noqa: E402


@pytest.fixture(scope="module")
def sd(tmp_path_factory):
    return sdar.tiny_sdar(tmp_path_factory.mktemp("standin"))


def _gen(seed):
    return torch.Generator().manual_seed(seed)


PROMPT = [3, 7, 11, 2, 5, 9]          # 6 tokens: the first generated block holds the last 2


def test_sampler_keeps_prompt_and_forced_tokens_and_pads_after_a_stop(sd):
    forced = [{0: 13, 1: 14} if i % 2 else {} for i in range(6)]
    b = nar.sample(sd, PROMPT, 6, max_new=20, temperature=1.0, forced=forced, generator=_gen(0))
    P, B = len(PROMPT), sd.block
    assert b.prompt_len == P and b.first_block == P // B
    assert (b.x[:, :P] == torch.tensor(PROMPT)).all()
    for i in range(6):
        if forced[i]:
            assert b.x[i, P].item() == 13 and b.x[i, P + 1].item() == 14
            assert not b.stopped[i, 0]                       # the behaviour policy writes the forced tokens first
            assert b.order[i, 0, :2].tolist() == [P % B, P % B + 1]
        ans = b.answer_ids(i)
        assert sd.mask_id not in ans and not set(ans) & set(sd.eos_ids)
        if b.terminated[i]:
            jb = int(b.end_block[i])
            tail = b.x[i, (b.first_block + jb) * B:]
            assert set(tail.tolist()) <= set(sd.eos_ids)
        for j in range(int(b.end_block[i]) + (0 if b.terminated[i] else 1)):
            filled = b.order[i, j, :int(b.n_filled[i, j])].tolist()
            assert len(set(filled)) == len(filled) and all(0 <= q < B for q in filled)


def test_replay_matches_the_sampler_and_a_call_by_call_replay(sd):
    b = nar.sample(sd, PROMPT, 5, max_new=16, temperature=1.0, generator=_gen(1))
    tok, q, c = nar.replay(sd, b, with_grad=False, micro_batch=2)
    tok_s, q_s, c_s = nar.replay_sequential(sd, b)
    assert torch.allclose(tok.double(), b.rec_tok_lp, atol=1e-4)
    assert torch.allclose(nar.taken(b, q, c).double(), b.rec_stop_lp, atol=1e-4)
    assert torch.allclose(tok.double(), tok_s, atol=1e-4)
    assert torch.allclose(q.double(), q_s, atol=1e-4) and torch.allclose(c.double(), c_s, atol=1e-4)
    ev = b.stop_eval
    assert torch.allclose(torch.logaddexp(q[ev], c[ev]), torch.zeros(int(ev.sum())), atol=1e-5)  # q + (1 - q) = 1


def test_replay_of_tempered_samples_reads_temperature_one(sd):
    b = nar.sample(sd, PROMPT, 4, max_new=12, temperature=1.8, allowed_ids=range(0, 20), generator=_gen(2))
    assert all(t < 20 for i in range(4) for t in b.answer_ids(i))
    tok, q, c = nar.replay(sd, b, allowed_ids=range(0, 20), with_grad=False)
    tok_s, q_s, c_s = nar.replay_sequential(sd, b, allowed_ids=range(0, 20))
    assert torch.allclose(tok.double(), b.rec_tok_lp, atol=1e-4)
    assert torch.allclose(nar.taken(b, q, c).double(), b.rec_stop_lp, atol=1e-4)
    assert torch.allclose(tok.double(), tok_s, atol=1e-4) and torch.allclose(q.double(), q_s, atol=1e-4)


def _manual(sd2, prompt, order, tokens, stop, steps=None):
    """A one-block Batch: either a stop at the block's start, or a fill in `order` with `tokens`, then a cut-off.
    steps[t] is the step that fills order[t] (default: one position per step)."""
    B = sd2.block
    P = len(prompt)
    x = torch.full((1, P + B), sd2.eos_ids[0] if stop else 0, dtype=torch.long)
    x[0, :P] = torch.tensor(prompt)
    if not stop:
        for q, t in zip(order, tokens):
            x[0, P + q] = t
    fixed = torch.zeros(1, P + B, dtype=torch.bool)
    fixed[0, :P] = True
    o = torch.full((1, 1, B), -1, dtype=torch.long)
    so = torch.full((1, 1, B), -1, dtype=torch.long)
    if not stop:
        o[0, 0, :len(order)] = torch.tensor(order)
        so[0, 0, :len(order)] = torch.tensor(steps if steps is not None else list(range(len(order))))
    return nar.Batch(x=x, fixed=fixed, prompt_len=P, block=B, first_block=P // B, order=o, step_of=so,
                     n_filled=torch.tensor([[0 if stop else B]]), stop_eval=torch.tensor([[True]]),
                     stopped=torch.tensor([[stop]]), stop_pos=torch.tensor([[0]]), terminated=torch.tensor([stop]),
                     end_block=torch.tensor([0]), rec_tok_lp=torch.zeros(1, 1, dtype=torch.float64),
                     rec_stop_lp=torch.zeros(1, 1, dtype=torch.float64), temperature=1.0)


def test_the_forward_policy_sums_to_one_over_every_outcome(sd):
    sd2 = sdar.SDAR(sd.model, None, sd.mask_id, sd.eos_ids, block=2)
    allowed, prompt = [4, 5, 6], [3, 7]
    total = 0.0
    m = _manual(sd2, prompt, [], [], True)
    tok, q, c = nar.replay(sd2, m, allowed_ids=allowed, with_grad=False)
    total += math.exp(float(nar.taken(m, q, c).sum()))
    for order in itertools.permutations(range(2)):
        for tokens in itertools.product(allowed, repeat=2):
            m = _manual(sd2, prompt, list(order), list(tokens), False)
            tok, q, c = nar.replay(sd2, m, allowed_ids=allowed, with_grad=False)
            total += math.exp(float(tok.sum() + nar.taken(m, q, c).sum()) + math.log(1 / 2) + math.log(1 / 1))
    assert abs(total - 1.0) < 1e-5


def test_from_text_pads_to_the_block_boundary_and_stops_there(sd):
    b = nar.from_text(sd, PROMPT, [20, 21, 22, 23, 24], pad_id=30, generator=_gen(3))
    ans = b.answer_ids(0)
    assert ans[:5] == [20, 21, 22, 23, 24] and set(ans[5:]) == {30}
    assert (len(PROMPT) + len(ans)) % sd.block == 0
    assert bool(b.terminated[0]) and bool(b.stopped[0, int(b.end_block[0])])
    tok, q, c = nar.replay(sd, b, with_grad=False)
    assert torch.isfinite(tok).all() and torch.isfinite(q).all() and torch.isfinite(c).all()


def test_gradients_reach_the_lora_adapter_and_the_reference_is_the_base_model(sd):
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(sd.model, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    sdp = sdar.SDAR(model, None, sd.mask_id, sd.eos_ids)
    b = nar.sample(sdp, PROMPT, 3, max_new=12, generator=_gen(4))
    tok, q, c = nar.replay(sdp, b, with_grad=True)
    (-nar.seq_logp(b, tok, q, c).sum()).backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.add_(0.1)
    on = nar.replay(sdp, b, with_grad=False)[0]
    off = nar.replay(sdp, b, with_grad=False, adapter_off=True)[0]
    with model.disable_adapter():
        base = nar.replay_sequential(sdp, b)[0]
    assert torch.allclose(off.double(), base, atol=1e-4) and not torch.allclose(on, off, atol=1e-3)
    model.unload()


def test_concat_keeps_each_sample_s_end(sd):
    a = nar.sample(sd, PROMPT, 2, max_new=8, generator=_gen(5))
    c = nar.from_text(sd, PROMPT, [20, 21, 22, 23, 24, 25, 26], pad_id=30, generator=_gen(6))
    both = nar.concat([a, c])
    assert both.x.shape[0] == 3 and both.end_block.tolist() == a.end_block.tolist() + c.end_block.tolist()
    tok = nar.replay(sd, both, with_grad=False)[0]
    t1 = nar.replay(sd, a, with_grad=False)[0]
    t2 = nar.replay(sd, c, with_grad=False)[0]
    assert torch.allclose(tok[:2, :t1.shape[1]], t1, atol=1e-5) and torch.allclose(tok[2, :t2.shape[1]], t2[0], atol=1e-5)


def test_subtb_inputs_give_zero_loss_for_a_consistent_flow_and_cover_every_transition(sd):
    from selfcorrect import losses
    b = nar.sample(sd, PROMPT, 4, max_new=16, generator=_gen(7))
    tok, q, c = nar.replay(sd, b, with_grad=False)
    T = 0.7
    log_r = []
    for i in range(4):                 # choose rewards so that log F_k + seg_k = log F_(k+1) at every pair
        pts = nar.stop_points(b, i)
        je = int(b.end_block[i])
        lq = lambda j: float(q[i, j]) if j <= je and bool(b.stop_eval[i, j]) else 0.0  # noqa: E731
        trans = tok[i] + torch.where(b.stop_eval[i] & ~b.stopped[i], c[i], torch.zeros_like(c[i]))
        f, vals = 1.5, {}
        for k, j in enumerate(pts):
            if k:
                f += float(trans[pts[k - 1]:j].sum())
            vals[j] = (f + lq(j)) * T
        log_r.append(vals)
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, T)
    w = losses.subtb_weight_sum(n_states)
    if w:
        assert float(losses.subtb_loss(log_f, seg, n_states, w)) < 1e-8
        log_r[0] = {j: v + 1.0 for j, v in log_r[0].items()}
        log_r[0][nar.stop_points(b, 0)[-1]] -= 2.0
        log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, T)
        assert float(losses.subtb_loss(log_f, seg, n_states, w)) > 1e-3 or n_states[0] < 2
    for i in range(4):                 # the segments sum to the trajectory's log-probability from the first point on
        pts = nar.stop_points(b, i)
        if pts and pts[0] == 0 and len(pts) > 1:
            full = float(nar.seq_logp(b, tok, q, c)[i]) - (float(q[i, pts[-1]]) if b.terminated[i] else 0.0)
            assert abs(float(seg[i, :n_states[i] - 1].sum()) - full) < 1e-4


@pytest.mark.parametrize("tps", [2, 3])
def test_multi_token_steps_replay_exactly_and_keep_forced_tokens_first(sd, tps):
    forced = [{0: 13, 1: 14, 2: 15} if i % 2 else {} for i in range(4)]
    b = nar.sample(sd, PROMPT, 4, max_new=20, forced=forced, generator=_gen(8), tokens_per_step=tps)
    P = len(PROMPT)
    for i in (1, 3):
        assert b.x[i, P:P + 3].tolist() == [13, 14, 15]
    for i in range(4):
        for j in range(b.n_blocks):
            steps = b.step_of[i, j, :int(b.n_filled[i, j])].tolist()
            assert steps == sorted(steps) and all(steps.count(k) <= tps for k in set(steps))
    tok, q, c = nar.replay(sd, b, with_grad=False)
    tok_s, q_s, c_s = nar.replay_sequential(sd, b)
    assert torch.allclose(tok.double(), b.rec_tok_lp, atol=1e-4) and torch.allclose(tok.double(), tok_s, atol=1e-4)
    assert torch.allclose(nar.taken(b, q, c).double(), b.rec_stop_lp, atol=1e-4)


def test_two_token_steps_sum_to_one_over_every_outcome(sd):
    """A block of 3 free positions filled 2 then 1: P_F picks the pair uniformly (1/3) and draws both tokens."""
    sd3 = sdar.SDAR(sd.model, None, sd.mask_id, sd.eos_ids, block=3)
    allowed, prompt = [4, 5], [3, 7, 9]
    m = _manual(sd3, prompt, [], [], True)
    tok, q, c = nar.replay(sd3, m, allowed_ids=allowed, with_grad=False)
    total = math.exp(float(nar.taken(m, q, c).sum()))
    for pair in itertools.combinations(range(3), 2):
        last = [p_ for p_ in range(3) if p_ not in pair]
        for tokens in itertools.product(allowed, repeat=3):
            m = _manual(sd3, prompt, list(pair) + last, list(tokens), False, steps=[0, 0, 1])
            tok, q, c = nar.replay(sd3, m, allowed_ids=allowed, with_grad=False)
            total += math.exp(float(tok.sum() + nar.taken(m, q, c).sum()) + math.log(1 / 3))
    assert abs(total - 1.0) < 1e-5


def test_greedy_decoding_is_deterministic_and_stops_on_its_own(sd):
    a = nar.sample(sd, PROMPT, 2, max_new=16, temperature=0, generator=_gen(9), tokens_per_step=2)
    b = nar.sample(sd, PROMPT, 2, max_new=16, temperature=0, generator=_gen(10), tokens_per_step=2)
    assert torch.equal(a.x, b.x)
    assert a.answer_ids(0) == a.answer_ids(1)


def test_stop_points_keep_the_first_and_last_and_space_the_rest(sd):
    b = nar.from_text(sd, PROMPT, list(range(20, 44)) + [20] * 6, pad_id=30, generator=_gen(11))
    full = nar.stop_points(b, 0)
    capped = nar.stop_points(b, 0, max_states=4)
    assert len(full) > 4 and len(capped) == 4 and capped[0] == full[0] and capped[-1] == full[-1]
    tok, q, c = nar.replay(sd, b, with_grad=False)
    log_r = [{j: -float(j) for j in full}]
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, 1.0, max_states=4)
    assert n_states == [4] and abs(float(seg[0].sum()) - float(seg[0, :3].sum())) < 1e-9


def test_ids_past_the_tokenizer_are_never_sampled(sd):
    """The real SDAR's output layer has padding rows past its tokenizer; such an id cannot be decoded (1 Dec 2026)."""
    tok_mask, stop_mask, eos_mask = nar.vocab_masks(48, [1], 0, None, "cpu", n_real=40)
    assert not tok_mask[40:].any() and not stop_mask[40:].any() and tok_mask[2:40].all()

    class Sized:
        def __len__(self):
            return 30

    had = getattr(sd, "tok", None)
    sd.tok = Sized()
    try:
        g = torch.Generator().manual_seed(0)
        b = nar.sample(sd, [5, 6, 7], 16, 24, temperature=2.0, generator=g)
        new = torch.cat([b.answer_ids(i) if torch.is_tensor(b.answer_ids(i)) else torch.as_tensor(b.answer_ids(i))
                         for i in range(16)])
        assert new.numel() and int(new.max()) < 30
        tok_lp, q_lp, c_lp = nar.replay(sd, b, with_grad=False)
        assert torch.isfinite(tok_lp).all()
    finally:
        sd.tok = had


@pytest.mark.parametrize("tps", [1, 2])
def test_confidence_order_fills_the_most_confident_free_positions_and_replays_exactly(sd, tps):
    """Inside a block the confidence order picks the free positions with the most top-token mass under the model's
    own distribution; replay() reads the recorded path, so its terms equal the sampler's at temperature 1."""
    b = nar.sample(sd, PROMPT, 3, max_new=16, generator=_gen(11), tokens_per_step=tps, pick="confidence",
                   temperature=0.7)
    tok, q, c = nar.replay(sd, b, with_grad=False)
    tok_s, q_s, c_s = nar.replay_sequential(sd, b)
    assert torch.allclose(tok.double(), b.rec_tok_lp, atol=1e-4) and torch.allclose(tok.double(), tok_s, atol=1e-4)
    assert torch.allclose(nar.taken(b, q, c).double(), b.rec_stop_lp, atol=1e-4)
    # the first step of every generated block took the most confident free positions of the block-start state
    i, j = 0, 0
    B, P = b.block, b.prompt_len
    blk = b.first_block + j
    x = b.x[i:i + 1].clone()
    first_step = [int(p_) for p_, st in zip(b.order[i, j].tolist(), b.step_of[i, j].tolist()) if st == 0 and p_ >= 0]
    free = [q_ for q_ in range(B) if blk * B + q_ >= P]
    x[0, blk * B:(blk + 1) * B] = torch.where(torch.tensor([blk * B + q_ >= P for q_ in range(B)]),
                                                torch.full((B,), sd.mask_id), x[0, blk * B:(blk + 1) * B])
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()
    with torch.no_grad():
        if blk > 0:
            sd.model(x[:, :blk * B], attention_mask=nar._block_mask(blk, B, "cpu")[None], use_cache=True,
                     store_kv=True, position_ids=torch.arange(blk * B)[None], past_key_values=cache)
        lg = sd.model(x[:, blk * B:(blk + 1) * B], attention_mask=torch.ones(1, B, (blk + 1) * B, dtype=torch.bool),
                      position_ids=torch.arange(blk * B, (blk + 1) * B)[None], past_key_values=cache, use_cache=True,
                      store_kv=False).logits.float()[0]
    tok_mask, _, _ = nar.vocab_masks(sd.model.config.vocab_size, sd.eos_ids, sd.mask_id, None, "cpu",
                                     nar.real_vocab(sd))
    conf = torch.softmax(lg.masked_fill(~tok_mask, float("-inf")), -1).amax(-1)
    ranked = sorted((float(conf[q_]) for q_ in free), reverse=True)
    assert all(float(conf[p_]) >= ranked[len(first_step) - 1] - 1e-6 for p_ in first_step), (first_step, conf[free])
    with pytest.raises(ValueError):
        nar.sample(sd, PROMPT, 1, max_new=4, pick="left-to-right")


class _Scaled(torch.nn.Module):
    """sd.model with its logits divided by t, to check replay(temperature=t) against replay at 1 of this model."""

    def __init__(self, model, t):
        super().__init__()
        self.inner, self.t = model, t
        self.config = model.config

    def forward(self, *args, **kw):
        out = self.inner(*args, **kw)
        out.logits = out.logits / self.t
        return out


def test_replay_at_a_temperature_reads_the_tempered_policy(sd):
    b = nar.sample(sd, PROMPT, 2, max_new=12, generator=_gen(12), temperature=0.5)
    tok, q, c = nar.replay(sd, b, with_grad=False, temperature=0.5)
    sd2 = sdar.SDAR(_Scaled(sd.model, 0.5), sd.tok, sd.mask_id, sd.eos_ids, sd.block)
    tok2, q2, c2 = nar.replay(sd2, b, with_grad=False)
    assert torch.allclose(tok, tok2, atol=1e-5) and torch.allclose(q, q2, atol=1e-5) and torch.allclose(c, c2, atol=1e-5)
    tok1, _, _ = nar.replay(sd, b, with_grad=False)
    assert not torch.allclose(tok, tok1)


def test_reference_prefix_is_the_untuned_policy_whatever_the_adapter_holds(sd):
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(sd.model, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    sdp = sdar.SDAR(model, None, sd.mask_id, sd.eos_ids)
    b = nar.sample(sdp, PROMPT, 3, max_new=16, generator=_gen(21), temperature=0.6, forced=[{0: 13, 1: 14}, {}, {}])
    ref = nar.reference_prefix(sdp, b, temperature=0.6)

    def own():
        tok, _, c = nar.replay(sdp, b, with_grad=False, temperature=0.6)
        return nar.transitions(b, tok, c).double().cumsum(1)

    # a new adapter is zero, so the policy is the untuned model: every prefix has the same probability under both
    assert ref.shape == (3, b.n_blocks + 1) and float(ref[:, 0].abs().max()) == 0.0
    assert torch.allclose(ref[:, 1:], own(), atol=1e-4)
    # the forced tokens are priced: the reference at temperature 0.6 differs from the one at temperature 1
    assert not torch.allclose(ref, nar.reference_prefix(sdp, b, temperature=1.0), atol=1e-3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.add_(0.1)
    assert torch.allclose(nar.reference_prefix(sdp, b, temperature=0.6), ref, atol=1e-5)      # the adapter is ignored
    prefix, whole, stop = nar.reference_terms(sdp, b, temperature=0.6)
    with model.disable_adapter():
        tok, q, c = nar.replay(sdp, b, with_grad=False, temperature=0.6)
    assert torch.allclose(prefix, ref, atol=1e-5)
    assert torch.allclose(whole, nar.seq_logp(b, tok, q, c).double(), atol=1e-4)              # with the stop decision
    assert torch.allclose(stop, q.double(), atol=1e-5) and float(stop[~b.stop_eval].abs().max()) == 0.0
    assert not torch.allclose(ref[:, 1:], own(), atol=1e-3)                                   # the policy has moved
    model.unload()


def test_end_fn_ends_a_sample_at_a_block_start_with_no_stop_decision(sd):
    P, B = len(PROMPT), sd.block
    # min_new keeps every sample going past block 1; end_fn then ends each at the start of block 2 (6 tokens written)
    b = nar.sample(sd, PROMPT, 5, max_new=24, temperature=1.0, min_new=8, generator=_gen(31),
                   end_fn=lambda ids: len(ids) >= 6)
    assert b.ended.all() and not b.terminated.any() and not b.stop_eval.any()
    assert b.end_block.tolist() == [1] * 5
    for i in range(5):
        ans = b.answer_ids(i)
        assert len(ans) == 6 and sd.mask_id not in ans and not set(ans) & set(sd.eos_ids)
        assert nar.stop_points(b, i) == [2]                       # the forced end, after its last block
    tok, q, c = nar.replay(sd, b, with_grad=False, micro_batch=2)
    tok_s, _, _ = nar.replay_sequential(sd, b)
    assert torch.allclose(tok.double(), b.rec_tok_lp, atol=1e-4) and torch.allclose(tok.double(), tok_s, atol=1e-4)
    assert torch.allclose(nar.seq_logp(b, tok, q, c), tok.sum(1), atol=1e-6)      # no stop term at a forced end


def test_end_fn_leaves_stopped_samples_alone_and_replays_with_them(sd):
    b = nar.sample(sd, PROMPT, 8, max_new=24, temperature=1.0, generator=_gen(32), end_fn=lambda ids: len(ids) >= 6)
    assert bool((b.ended | b.terminated).all()) and not bool((b.ended & b.terminated).any())
    for i in range(8):
        if b.ended[i]:
            assert int(b.end_block[i]) == 1 and len(b.answer_ids(i)) == 6
            assert nar.stop_points(b, i)[-1] == 2 and not b.stop_eval[i, 2:].any()
        else:
            assert int(b.end_block[i]) <= 1 and len(b.answer_ids(i)) <= 2    # it stopped itself before block 2
    tok, q, c = nar.replay(sd, b, with_grad=False, micro_batch=3)
    assert torch.allclose(tok.double(), b.rec_tok_lp, atol=1e-4)
    assert torch.allclose(nar.taken(b, q, c).double(), b.rec_stop_lp, atol=1e-4)
    plain = nar.sample(sd, PROMPT, 2, max_new=8, generator=_gen(5))
    both = nar.concat([b, plain])
    assert both.ended.tolist() == b.ended.tolist() + [False, False]


def test_end_fn_waits_for_forced_tokens_and_ends_greedy_decoding_too(sd):
    b = nar.sample(sd, PROMPT, 1, max_new=24, min_new=24, forced=[{0: 13, 1: 14, 2: 15}], generator=_gen(33),
                   end_fn=lambda ids: True)
    # offset 2 sits in block 1, so the sample cannot end at the start of block 1; it ends at the start of block 2
    assert bool(b.ended[0]) and int(b.end_block[0]) == 1 and b.answer_ids(0)[:3] == [13, 14, 15]
    g = nar.sample(sd, PROMPT, 1, max_new=24, min_new=24, temperature=0, end_fn=lambda ids: len(ids) >= 6)
    assert bool(g.ended[0]) and len(g.answer_ids(0)) == 6


def test_at_the_untuned_policy_the_balance_residuals_are_the_answer_terms_alone(sd):
    # reward = the policy's own probability of the answer so far, of stopping there, and beta times an answer term
    b = nar.sample(sd, PROMPT, 6, max_new=20, temperature=0.6, generator=_gen(34), end_fn=lambda ids: len(ids) >= 14)
    tok, q, c = nar.replay(sd, b, with_grad=False, temperature=0.6)
    trans = nar.transitions(b, tok, c).double()
    prefix = torch.cat([torch.zeros(6, 1, dtype=torch.float64), trans.cumsum(1)], 1)
    beta, g = 2.0, _gen(35)
    log_r, ell = [], []
    for i in range(6):
        pts, je = nar.stop_points(b, i), int(b.end_block[i])
        ell.append({j: float(torch.randn((), generator=g)) for j in pts})
        log_r.append({j: float(prefix[i, j]) + (float(q[i, j]) if j <= je and bool(b.stop_eval[i, j]) else 0.0)
                      + beta * ell[i][j] for j in pts})
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, 1.0)
    seen = 0
    for i in range(6):
        pts = nar.stop_points(b, i)
        for k in range(n_states[i] - 1):
            resid = float(log_f[i, k] + seg[i, k] - log_f[i, k + 1])
            assert abs(resid - beta * (ell[i][pts[k]] - ell[i][pts[k + 1]])) < 1e-3
            seen += 1
    assert seen > 0
