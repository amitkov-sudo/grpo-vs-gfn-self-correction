"""Where sub-trajectory balance holds its flows on arithmetic, and what each choice trains toward
(docs/arith-poison.md, "Why the GFlowNet fell behind").

The sampler may stop only at a block start at least --min-new tokens in. --flow-states all gave the earlier block
starts a flow of log R(text cut there) / T - log q, which counts a cut the sampler cannot finish as a finished
answer. --flow-states legal holds flows only where the sampler may stop, and gives the empty answer the group's
estimate of log Z (nar.start_log_z)."""
import importlib.util
import os
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not transformers.__version__.startswith("4.52."):
    pytest.skip("SDAR's modeling code needs transformers 4.52 (it imports LossKwargs)", allow_module_level=True)

from selfcorrect import arith, losses, nar, sdar  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("train_nar", os.path.join(ROOT, "train", "train_nar.py"))
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)

PROMPT = list(range(3, 18))            # 15 tokens, as a 3-number problem: the first block holds 1 new token


@pytest.fixture(scope="module")
def sd(tmp_path_factory):
    return sdar.tiny_sdar(tmp_path_factory.mktemp("standin"))


def _legal_loss(sd, seed=4, n=6):
    b = nar.sample(sd, PROMPT, n, max_new=24, temperature=1.0, min_new=5, generator=torch.Generator().manual_seed(seed))
    tok, q, c = nar.replay(sd, b, with_grad=True)
    tok.retain_grad()
    q.retain_grad()
    log_r = [{j: -1.5 * nar.prefix_len(b, j) - 0.3 * i for j in nar.stop_points(b, i)} for i in range(n)]
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, 0.8, start_flow=True)
    loss = losses.subtb_loss(log_f, seg, n_states, losses.subtb_weight_sum(n_states))
    loss.backward()
    return b, tok, q, c, log_r, log_f, seg, n_states


def test_legal_flows_reach_every_token_and_hold_no_flow_where_the_sampler_cannot_stop(sd):
    b, tok, q, c, log_r, log_f, seg, n_states = _legal_loss(sd)
    assert [nar.prefix_len(b, j) for j in range(3)] == [0, 1, 5]
    assert all(nar.stop_points(b, i)[0] == 2 for i in range(6))              # the first legal stop, 5 tokens in
    assert all(n_states[i] == len(nar.stop_points(b, i)) + 1 for i in range(6))     # plus the empty answer
    assert float(tok.grad[:, 0].abs().sum()) > 0 and float(tok.grad[:, 1].abs().sum()) > 0   # the first 5 tokens
    assert all(float(g) > 0 for g in tok.grad.abs().sum(0))
    assert float(q.grad[:, :2].abs().sum()) == 0.0          # no stop probability read before the minimum
    assert torch.allclose(log_f[:, 0], log_f[0, 0].expand(6))                    # one log Z for the group
    for i in range(6):                                  # the first segment holds the tokens of blocks 0 and 1 only
        assert abs(float(seg[i, 0].detach()) - float(tok[i, :2].sum().detach())) < 1e-5


def test_the_start_flow_is_the_group_mean_without_gradient(sd):
    b, tok, q, c, log_r, log_f, seg, n_states = _legal_loss(sd, seed=5)
    want = torch.stack([(log_f[i, 1] - seg[i, 0]).detach().double() for i in range(6)]).mean()
    assert abs(float(log_f[0, 0]) - float(want)) < 1e-5
    first = [torch.tensor(1.0, requires_grad=True), torch.tensor(-1.0, requires_grad=True)]
    z = nar.start_log_z(first, [torch.tensor(0.5), torch.tensor(0.5)])
    assert float(z) == pytest.approx(-0.5) and not z.requires_grad


def test_a_group_that_agrees_on_log_z_has_zero_loss(sd):
    b = nar.sample(sd, PROMPT, 4, max_new=16, min_new=5, generator=torch.Generator().manual_seed(7))
    tok, q, c = nar.replay(sd, b, with_grad=False)
    T, logz, log_r = 0.7, 2.0, []
    flow = nar.flow_states(b)
    for i in range(4):                 # rewards chosen so that log Z + seg_0 = log F_1 and log F_k + seg_k = log F_(k+1)
        pts, je = nar.stop_points(b, i), int(b.end_block[i])
        lq = lambda j: float(q[i, j]) if j <= je and bool(flow[i, j]) else 0.0  # noqa: E731
        trans = tok[i] + torch.where(flow[i] & ~b.stopped[i], c[i], torch.zeros_like(c[i]))
        f, vals = logz + float(trans[:pts[0]].sum()), {}
        for k, j in enumerate(pts):
            if k:
                f += float(trans[pts[k - 1]:j].sum())
            vals[j] = (f + lq(j)) * T
        log_r.append(vals)
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, T, start_flow=True)
    assert abs(float(log_f[0, 0]) - logz) < 1e-5
    assert float(losses.subtb_loss(log_f, seg, n_states, losses.subtb_weight_sum(n_states))) < 1e-8


def test_the_start_flow_refuses_a_flow_at_the_empty_answer(sd):
    b = nar.add_flow_states(nar.sample(sd, PROMPT, 2, max_new=12, min_new=5, generator=torch.Generator().manual_seed(1)))
    tok, q, c = nar.replay(sd, b, with_grad=False)
    log_r = [{j: -1.0 for j in nar.stop_points(b, i)} for i in range(2)]
    with pytest.raises(ValueError, match="empty answer"):
        nar.subtb_inputs(b, tok, q, c, log_r, 1.0, start_flow=True)


def test_replayed_answers_with_the_minimum_take_legal_flows_like_sampled_ones(sd):
    """A buffer group under --flow-states legal: stored answers rebuilt by from_text with min_new, beside the
    policy's own answers. Every row gets its first state at the first legal stop, and a consistent flow has zero
    loss."""
    g = torch.Generator().manual_seed(3)
    stored = [nar.from_text(sd, PROMPT, ans, min_new=5, pad_id=30, generator=g)
              for ans in ([20, 21, 22, 23, 24], [25, 26, 27, 28, 29, 20, 21, 22, 23])]
    b = nar.concat(stored + [nar.sample(sd, PROMPT, 2, max_new=12, min_new=5, generator=g)])
    assert all(nar.stop_points(b, i)[0] == 2 for i in range(4))         # 5 tokens in, as the sampler decides
    tok, q, c = nar.replay(sd, b, with_grad=False)
    flow, T, logz, log_r = nar.flow_states(b), 0.9, -3.0, []
    for i in range(4):
        pts, je = nar.stop_points(b, i), int(b.end_block[i])
        trans = tok[i] + torch.where(flow[i] & ~b.stopped[i], c[i], torch.zeros_like(c[i]))
        f, vals = logz + float(trans[:pts[0]].sum()), {}
        for k, j in enumerate(pts):
            if k:
                f += float(trans[pts[k - 1]:j].sum())
            vals[j] = (f + (float(q[i, j]) if j <= je and bool(flow[i, j]) else 0.0)) * T
        log_r.append(vals)
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, T, start_flow=True)
    assert float(losses.subtb_loss(log_f, seg, n_states, losses.subtb_weight_sum(n_states))) < 1e-8


def test_the_paper_rule_scores_minus_99_below_the_minimum_and_keeps_every_other_reward(sd):
    b = nar.add_flow_states(nar.sample(sd, PROMPT, 3, max_new=16, min_new=5, generator=torch.Generator().manual_seed(2)))
    points = [nar.stop_points(b, i) for i in range(3)]
    vals = [[-1.0 - j for j in p_] for p_ in points]
    got = N.short_prefix_rewards(b, points, vals, 5)
    for p_, vs, gs in zip(points, vals, got):
        assert p_[:3] == [0, 1, 2]                                         # answer lengths 0, 1 and 5
        assert gs[:2] == [N.SHORT_LOG_R, N.SHORT_LOG_R] and gs[2:] == vs[2:]
    assert N.SHORT_LOG_R == -99.0


def test_the_corrected_losses_need_a_minimum_length():
    for mode in ("legal", "paper"):
        with pytest.raises(SystemExit):
            N.parse_args(["--task", "arith", "--method", "subtb", "--flow-states", mode, "--min-new", "0"])
        assert N.parse_args(["--task", "arith", "--method", "subtb", "--flow-states", mode, "--min-new", "5"])


def test_a_buffer_group_under_legal_flows_holds_each_stored_answer_once():
    buf = arith.ReplayBuffer(50)
    buf.add("p", [20, 21, 22, 23, 24], -3.0)
    buf.add("p", [25, 26, 27, 28, 29], -4.0)
    rng = random.Random(0)
    got = buf.distinct("p", 16, rng)
    assert sorted(map(tuple, got)) == [(20, 21, 22, 23, 24), (25, 26, 27, 28, 29)]     # 2 of 16 places: no repeats
    assert len(buf.sample("p", 16, rng)) == 16 and buf.distinct("q", 16, rng) is None
    assert len(buf.distinct("p", 1, rng)) == 1


def test_the_trainer_fills_a_legal_buffer_group_with_the_policy_s_own_answers(tmp_path):
    a = N.parse_args(["--smoke", "--task", "arith", "--method", "subtb", "--flow-states", "legal", "--min-new", "5",
                      "--seed-rationales", "0", "--k", "6", "--out", str(tmp_path)])
    random.seed(0)
    torch.manual_seed(0)
    policy, stok, rm, rtok, _ = N.build(a)
    task = N.Arith(a, policy, stok, rm, rtok)
    item = task.pool[0]
    task.buffer.add(item["id"], arith.encode(stok, task.poisoned_text(item)), -3.0)

    class Fixed:                                       # make the behaviour stream pick the buffer branch
        def randrange(self, n):
            return 1

        def uniform(self, lo, hi):
            return 1.0

    task.behaviour_rng = Fixed()
    b, kind, temp = task.batch(item, random.Random(1))
    assert kind == "buffer" and b.x.shape[0] == a.k and a.k > 2
    first = arith.encode(stok, task.poisoned_text(item))
    assert b.answer_ids(0) == first                                      # the stored answer, once
    assert sum(b.answer_ids(i) == first for i in range(1, a.k)) < a.k - 1    # the rest are the policy's own answers


# ------------------------------------------------------------------ what each loss trains toward, on a tabular toy
def _toy(kind, R_cut, R_full, T, steps=1500, k=16, lr=0.05, R_empty=-12.0, seed=1):
    """A tabular sampler: first block c1 in {0, 1, 2}, then second block c2 in {0, 1, 2}, then a forced stop. It may
    not stop after the first block. Starts on the poisoned first block 2. Half the groups come from the policy and
    half from a uniform sampler (the tempered answers' role). Returns p(c1, c2) after training."""
    l0 = torch.tensor([0.0, 0.0, 4.0], requires_grad=True)
    l1 = torch.tensor([[4.0, 0.0, 0.0]] * 3, requires_grad=True)
    a0 = torch.tensor(-10.0, requires_grad=True)          # stop logits the sampler ignores; only "all" reads them
    a1 = torch.tensor([-10.0] * 3, requires_grad=True)
    opt = torch.optim.Adam([l0, l1, a0, a1], lr=lr)
    g = torch.Generator().manual_seed(seed)
    for step in range(1, steps + 1):
        lp0, lp1 = torch.log_softmax(l0, 0), torch.log_softmax(l1, 1)
        probs = (lp0.exp()[:, None] * lp1.exp()).flatten().detach() if step % 2 else torch.full((9,), 1 / 9)
        idx = torch.multinomial(probs, k, replacement=True, generator=g)
        c1, c2 = idx // 3, idx % 3
        seg1, seg2, f2 = lp0[c1], lp1[c1, c2], R_full[c1, c2] / T
        if kind in ("all", "paper"):    # a flow at the empty answer and at the cut; "paper" scores both -99 there
            lq0, lc0 = torch.nn.functional.logsigmoid(a0), torch.nn.functional.logsigmoid(-a0)
            lq1, lc1 = torch.nn.functional.logsigmoid(a1[c1]), torch.nn.functional.logsigmoid(-a1[c1])
            r0, r1 = (-99.0, torch.full_like(R_cut, -99.0)) if kind == "paper" else (R_empty, R_cut)
            log_f = torch.stack([(r0 / T - lq0).expand(k), r1[c1] / T - lq1, f2], 1)
            seg = torch.stack([lc0 + seg1, lc1 + seg2], 1)
            n = [3] * k
        else:                                              # legal: the empty answer with the group's log Z, then the end
            first = seg1 + seg2
            logz = nar.start_log_z(list(f2), list(first)).to(f2)
            log_f, seg, n = torch.stack([logz.expand(k), f2], 1), first[:, None], [2] * k
        loss = losses.subtb_loss(log_f, seg, n, losses.subtb_weight_sum(n))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (torch.softmax(l0, 0)[:, None] * torch.softmax(l1, 1)).detach()


def _target(R_full, T):
    w = torch.exp(R_full / T)
    return w / w.sum()


def test_a_flow_at_a_cut_the_sampler_cannot_finish_moves_the_first_block_and_legal_flows_do_not():
    """The 4-number case of the AWS run: block 0 ("4.") starts the best answer ("4.0000") but its cut text scores low
    (a doubled full stop before the answer sentence); block 1 ("44") has a better-scoring cut and far worse answers."""
    T = 0.5
    R_cut = torch.tensor([-19.6, -17.0, -18.5])
    R_full = torch.tensor([[-20.3, -27.0, -28.0], [-29.4, -30.5, -31.0], [-28.5, -30.0, -31.0]])
    best = float(_target(R_full, T)[0, 0])
    assert best > 0.99
    assert float(_toy("all", R_cut, R_full, T)[0, 0]) < 0.2             # it leaves the best answer for block 1
    assert float(_toy("legal", R_cut, R_full, T)[0, 0]) > 0.95
    # The official rule, -99 at a cut shorter than the minimum, has the same target. The policy's stop logit at the
    # masked cut carries the flow there, and its log stop probability has to fall to about -145 before the flows
    # agree: on this toy the right answer holds 0.17 of the mass after 1,500 steps, 0.47 after 3,000 and all of it
    # after 5,000. The cut rewards (R_cut) here are assumed, not measured.
    assert float(_toy("paper", R_cut, R_full, T, steps=5000)[0, 0]) > 0.95


def test_legal_flows_match_the_whole_target_not_only_its_mode():
    T = 1.0
    R_cut = torch.tensor([-5.0, -1.0, -5.0])                             # unused by the legal loss
    R_full = torch.tensor([[-1.0, -2.0, -3.0], [-1.5, -2.5, -4.0], [-2.0, -3.0, -6.0]])
    p, want = _toy("legal", R_cut, R_full, T, steps=2500, lr=0.03), _target(R_full, T)
    assert 0.5 * float((p - want).abs().sum()) < 0.06
