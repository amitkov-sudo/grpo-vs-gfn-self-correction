"""The fully non-autoregressive sampler (selfcorrect/mdm.py) and the start choice of eval/repair_test_mdm.py."""
import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from selfcorrect import mdm  # noqa: E402

V, D = 24, 64
END, IM_END, MASK, SPECIAL = 16, 17, 18, 19      # the tokenizer holds ids 0 to 19; rows 20 to 23 pad the output layer


class FakeTok:
    added_tokens_decoder = {END: "e", IM_END: "ie", MASK: "m", SPECIAL: "s"}
    all_special_ids = [END, MASK]
    eos_token_id, unk_token_id, mask_token_id = END, None, MASK

    def __len__(self):
        return 20

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": IM_END, "<|endoftext|>": END}.get(t)


class Positions(torch.nn.Module):
    """Hidden state i is the one-hot vector of position i, whatever the tokens."""

    def forward(self, input_ids, use_cache=False):
        n, s = input_ids.shape
        h = torch.zeros(n, s, D)
        h[:, torch.arange(s), torch.arange(s)] = 1.0
        return SimpleNamespace(last_hidden_state=h)


class Fake(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Positions()
        self.lm_head = torch.nn.Linear(D, V, bias=False)
        torch.nn.init.zeros_(self.lm_head.weight)
        self.config = SimpleNamespace(vocab_size=V, mask_token_id=MASK)


def make(shift=True):
    f = Fake()
    m = mdm.wrap(f, FakeTok())
    m.shift = shift
    return m, f


def test_allowed_ids_keep_ordinary_and_end_tokens_only():
    m, _ = make()
    assert m.end_ids == (END, IM_END)
    assert m.allowed.nonzero().flatten().tolist() == list(range(18))


def test_disallowed_ids_are_never_written():
    m, f = make()
    with torch.no_grad():
        f.lm_head.weight[[MASK, SPECIAL, 22]] = 30.0
    torch.manual_seed(0)
    d = mdm.sample(m, [1, 2, 3], n=6, canvas_len=12, temperature=1.0, tokens_per_step=3)
    assert set(d.canvas.flatten().tolist()) <= set(range(18))


@pytest.mark.parametrize("shift", [True, False])
def test_a_shifted_model_predicts_position_i_from_hidden_state_i_minus_1(shift):
    m, f = make(shift)
    with torch.no_grad():
        for i in range(D):
            f.lm_head.weight[i % 8 + 1, i] = 10.0
    P, L = 5, 9
    d = mdm.sample(m, list(range(P)), n=2, canvas_len=L, temperature=0.0, tokens_per_step=2)
    src = [P + j - 1 if shift else P + j for j in range(L)]
    assert d.canvas[0].tolist() == [s % 8 + 1 for s in src]


def test_confidence_order_fills_the_most_confident_positions_first_wherever_they_are():
    m, f = make(shift=False)
    with torch.no_grad():
        for i in range(D):
            f.lm_head.weight[3, i] = 0.5 * i         # the later the position, the more confident the step
    for temp in (1.0, 0.3):                           # the order comes from the model's own distribution
        d = mdm.sample(m, [0] * 4, n=1, canvas_len=8, temperature=temp, tokens_per_step=2, order="confidence")
        assert d.order[0] == [[7, 6], [5, 4], [3, 2], [1, 0]]
        assert d.calls == 4


def test_random_order_starts_anywhere_in_the_canvas():
    m, _ = make()
    torch.manual_seed(0)
    d = mdm.sample(m, [0, 1], n=64, canvas_len=10, temperature=1.0, tokens_per_step=1, order="random")
    assert len({o[0][0] for o in d.order}) >= 8
    assert all(sorted(sum(o, [])) == list(range(10)) for o in d.order)


def test_forced_tokens_stay_and_the_steps_cover_every_free_position():
    m, _ = make()
    torch.manual_seed(0)
    d = mdm.sample(m, [5, 6], n=2, canvas_len=10, temperature=1.0, tokens_per_step=4, forced=[{0: 9, 1: 11}, None])
    assert d.canvas[0, :2].tolist() == [9, 11]
    assert sorted(sum(d.order[0], [])) == list(range(2, 10))
    assert d.calls == 3                               # the sample without forced tokens needs ceil(10 / 4) steps
    assert (d.canvas != MASK).all()


def test_the_answer_stops_at_the_first_end_token():
    m, _ = make()
    assert mdm.answer(m, torch.tensor([5, 6, END, 7])) == ([5, 6], True)
    assert mdm.answer(m, torch.tensor([5, 6, IM_END])) == ([5, 6], True)
    assert mdm.answer(m, torch.tensor([5, 6, 7])) == ([5, 6, 7], False)


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    lp = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert torch.allclose(mdm._top_p(lp, 0.75).exp(), torch.tensor([[0.625, 0.375, 0.0, 0.0]]))


def _script():
    spec = importlib.util.spec_from_file_location("repair_test_mdm", os.path.join(ROOT, "eval", "repair_test_mdm.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_repair_test_takes_distinct_starts_in_training_order():
    R = _script()
    items = [{"id": i, "kind": "wrong" if i % 2 == 0 else "clean"} for i in range(10)]
    assert [it["id"] for it in R.pick_starts(items + items, 3)] == [0, 1, 2, 3, 4, 5]
    with pytest.raises(RuntimeError):
        R.pick_starts(items + items, 6)               # only 5 distinct problems of each kind
    a = R.parse_args(["--steps", "2", "--prompts", "8", "--repair-test-n", "60"])
    ta = R.task_args(a, "{}")
    assert ta.steps * ta.prompts >= 2 * 60 + 32       # the pool holds every start the test needs


class Contextual(torch.nn.Module):
    """Hidden state i depends on position i and on every token: a full-attention stand-in whose confidences change
    as the canvas fills."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.emb = torch.nn.Embedding(V, D)
        self.mix = torch.nn.Linear(D, D)

    def forward(self, input_ids, use_cache=False):
        n, s = input_ids.shape
        e = self.emb(input_ids)
        pos = torch.zeros(n, s, D)
        pos[:, torch.arange(s), torch.arange(s)] = 1.0
        h = pos + e + self.mix(e.mean(1, keepdim=True))
        return SimpleNamespace(last_hidden_state=h)


def make_contextual():
    f = Fake()
    f.model = Contextual()
    torch.manual_seed(4)
    torch.nn.init.normal_(f.lm_head.weight, std=1.0)
    return mdm.wrap(f, FakeTok()), f


def test_the_recorded_log_probability_matches_a_replay_of_every_step():
    m, _ = make_contextual()
    torch.manual_seed(5)
    d = mdm.sample(m, [1, 2, 3], n=3, canvas_len=9, temperature=1.0, tokens_per_step=2,
                   forced=[{0: 7}, None, None])
    pairs = [(i, t) for i in range(3) for t in range(len(d.order[i]))]
    total = [0.0] * 3
    for mb, lps in mdm.state_batches(m, [1, 2, 3], d, pairs, micro_batch=4):
        for (i, _), lp in zip(mb, lps.tolist()):
            total[i] += lp
    assert total == pytest.approx(d.logp1, abs=1e-4)      # the forced token is not one of the sample's actions
    assert d.fixed[0, 0] and not d.fixed[1].any()


def test_derive_path_finds_the_sampler_s_own_path_and_prices_forced_tokens():
    m, _ = make_contextual()
    torch.manual_seed(6)
    d = mdm.sample(m, [1, 2, 3], n=2, canvas_len=9, temperature=1.0, tokens_per_step=2)
    p = mdm.derive_path(m, [1, 2, 3], d.canvas, tokens_per_step=2)
    assert p.order == d.order and p.logp1 == pytest.approx(d.logp1, abs=1e-4)
    f = mdm.sample(m, [1, 2, 3], n=1, canvas_len=9, temperature=1.0, tokens_per_step=2, forced=[{0: 7}])
    q = mdm.derive_path(m, [1, 2, 3], f.canvas, tokens_per_step=2)
    assert sorted(x for st in q.order[0] for x in st) == list(range(9))   # the forced token is an action here
    assert q.logp1[0] != pytest.approx(f.logp1[0])
    pairs = [(0, t) for t in range(len(q.order[0]))]
    assert sum(float(lps.detach().sum()) for _, lps in mdm.state_batches(m, [1, 2, 3], q, pairs, 3)) == pytest.approx(
        q.logp1[0], abs=1e-4)


def _trainer():
    spec = importlib.util.spec_from_file_location("train_mdm", os.path.join(ROOT, "train", "train_mdm.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grpo_and_tb_weights():
    M = _trainer()
    a = M.parse_args(["--method", "grpo", "--k", "2"])
    w, var = M.weights(a, [-1.0, -3.0, -5.0, -5.0], [-10.0, -10.0, -2.0, -4.0], step=150)
    assert var is None and w[0] < 0 < w[1] and w[2] == w[3] == 0.0      # the better answer gets the negative weight
    b = M.parse_args(["--method", "tb", "--k", "2"])
    w, var = M.weights(b, [-1.0, -3.0, -5.0, -5.0], [-10.0, -10.0, -2.0, -4.0], step=150)   # reward temperature 1
    # delta = log P - log R: (-9, -7) and (3, 1); centred (-1, 1) and (1, -1); weights 2 * c / k
    assert w == pytest.approx([-1.0, 1.0, 1.0, -1.0]) and var == pytest.approx(1.0)


def test_grpo_check_weights_follow_the_answer_check():
    M = _trainer()
    a = M.parse_args(["--method", "grpo-check", "--k", "2"])
    w, var = M.weights(a, [-9.0, -1.0, -5.0, -5.0], [0.0] * 4, step=1, right=[True, False, True, True])
    assert var is None and w[0] < 0 < w[1] and w[2] == w[3] == 0.0      # the right answer gets the negative weight
