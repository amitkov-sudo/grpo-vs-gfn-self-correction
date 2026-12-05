"""The poisoned-policy study (docs/arith-poison.md): the poisoning stage, runs that start from the poisoned adapter,
the counts of poisoned answers, and sub-trajectory balance with a flow state at every block start."""
import importlib.util
import json
import math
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


def _subtb_token_grads(sd, cover):
    b = nar.sample(sd, PROMPT, 6, max_new=24, temperature=1.0, min_new=5, generator=torch.Generator().manual_seed(4))
    if cover:
        nar.add_flow_states(b)
    tok, q, c = nar.replay(sd, b, with_grad=True)
    tok.retain_grad()
    log_r = [{j: -1.5 * nar.prefix_len(b, j) for j in nar.stop_points(b, i)} for i in range(6)]
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, 1.0)
    losses.subtb_loss(log_f, seg, n_states, losses.subtb_weight_sum(n_states)).backward()
    return b, tok.grad.abs().sum(0), (tok.detach(), q.detach(), c.detach())


def test_without_flow_states_the_loss_never_touches_the_tokens_before_the_first_stop_decision(sd):
    b, grads, _ = _subtb_token_grads(sd, cover=False)
    assert [nar.prefix_len(b, j) for j in range(3)] == [0, 1, 5]      # the first decision comes 5 tokens in
    assert all(nar.stop_points(b, i)[0] == 2 for i in range(6))
    assert float(grads[0]) == 0.0 and float(grads[1]) == 0.0           # blocks 0 and 1: the answer's first 5 tokens
    assert all(float(g) > 0 for g in grads[2:])


def test_with_a_flow_state_at_every_block_start_every_token_enters_the_loss(sd):
    b, grads, (tok, q, c) = _subtb_token_grads(sd, cover=True)
    assert all(nar.stop_points(b, i)[:3] == [0, 1, 2] for i in range(6))      # from the empty answer on
    assert all(float(g) > 0 for g in grads)
    # the sampler's own probability counts only the decisions it took, so GRPO and the record are unchanged
    assert torch.allclose(nar.seq_logp(b, tok, q, c).double(), (b.rec_tok_lp + b.rec_stop_lp).sum(1), atol=1e-4)
    _, q_s, c_s = nar.replay_sequential(sd, b)
    assert torch.allclose(q.double(), q_s, atol=1e-4) and torch.allclose(c.double(), c_s, atol=1e-4)
    added = nar.flow_states(b) & ~b.stop_eval
    assert bool(added[:, :2].all()) and float(q[added].abs().min()) > 0        # a stop probability at each new state
    ev = nar.flow_states(b)
    assert torch.allclose(torch.logaddexp(q[ev], c[ev]), torch.zeros(int(ev.sum())), atol=1e-5)


def test_a_consistent_flow_has_zero_loss_from_the_empty_answer_on(sd):
    b = nar.add_flow_states(nar.sample(sd, PROMPT, 4, max_new=16, min_new=5, generator=torch.Generator().manual_seed(7)))
    tok, q, c = nar.replay(sd, b, with_grad=False)
    T, log_r = 0.7, []
    for i in range(4):                 # rewards chosen so that log F_k + seg_k = log F_(k+1) at every pair of states
        pts, je = nar.stop_points(b, i), int(b.end_block[i])
        lq = lambda j: float(q[i, j]) if j <= je and bool(nar.flow_states(b)[i, j]) else 0.0  # noqa: E731
        trans = tok[i] + torch.where(nar.flow_states(b)[i] & ~b.stopped[i], c[i], torch.zeros_like(c[i]))
        f, vals = 1.5, {}
        for k, j in enumerate(pts):
            if k:
                f += float(trans[pts[k - 1]:j].sum())
            vals[j] = (f + lq(j)) * T
        log_r.append(vals)
    log_f, seg, n_states = nar.subtb_inputs(b, tok, q, c, log_r, T)
    assert float(losses.subtb_loss(log_f, seg, n_states, losses.subtb_weight_sum(n_states))) < 1e-8
    for i in range(4):                 # the segments now hold the whole trajectory, with a continue term per state
        full = float((tok[i] + torch.where(nar.flow_states(b)[i] & ~b.stopped[i], c[i], torch.zeros_like(c[i]))).sum())
        assert abs(float(seg[i, :n_states[i] - 1].sum()) - full) < 1e-4


def test_concat_keeps_flow_states_beside_plain_batches(sd):
    a = nar.add_flow_states(nar.sample(sd, PROMPT, 2, max_new=12, min_new=5, generator=torch.Generator().manual_seed(1)))
    plain = nar.from_text(sd, PROMPT, [20, 21, 22, 23, 24], pad_id=30, min_new=5, generator=torch.Generator().manual_seed(2))
    both = nar.concat([a, plain])
    assert both.flow_eval.shape[0] == 3 and bool(both.flow_eval[:2, :2].all())
    assert both.flow_eval[2].tolist()[:plain.n_blocks] == plain.stop_eval[0].tolist()     # the plain one: its decisions
    assert nar.concat([plain, plain]).flow_eval is None


@pytest.mark.parametrize("num, n_prompt, want", [(2, 15, "12.00"), (-6, 15, "4.000"), (-21, 15, "-11.0"),
                                                 (14, 18, "24.000"), (29, 18, "39.000"), (-13, 21, "-3.0000")])
def test_the_poisoned_answer_fills_the_first_stopping_point(num, n_prompt, want):
    need = arith.first_stop(n_prompt, 5, 4)
    text = arith.padded(num + 10, need)
    assert text == want and len(text) == need and arith.parse_answer(text) == num + 10


def test_arguments_of_the_poisoned_policy_study():
    a = N.parse_args(["--task", "arith", "--method", "sft", "--poison-offset", "10", "--poison-gate", "0.8"])
    assert a.method == "sft" and a.poison_offset == 10 and a.poison_gate == 0.8
    a = N.parse_args(["--task", "arith", "--method", "subtb", "--flow-states", "all", "--init-adapter", "x/adapter",
                      "--poison-offset", "10"])
    assert a.flow_states == "all" and a.init_adapter == "x/adapter"
    assert N.parse_args(["--task", "arith"]).flow_states == "decisions"            # the earlier runs' loss stays the default
    for mode in ("paper", "legal"):
        assert N.parse_args(["--task", "arith", "--method", "subtb", "--flow-states", mode,
                             "--min-new", "5"]).flow_states == mode
    for bad in (["--task", "arith", "--method", "sft"],                              # no poison to teach
                ["--task", "fix", "--method", "sft", "--poison-offset", "10"],
                ["--task", "arith", "--method", "grpo", "--poison-gate", "0.8"],
                ["--task", "arith", "--method", "grpo", "--flow-states", "all"],     # GRPO has no flows
                ["--task", "arith", "--method", "grpo", "--flow-states", "legal"],
                ["--task", "fix", "--method", "subtb", "--flow-states", "paper"],
                ["--task", "fix", "--method", "subtb", "--flow-states", "all"],
                ["--task", "arith", "--method", "sft", "--poison-offset", "10", "--collapse-steps", "20"]):
        with pytest.raises(SystemExit):
            N.parse_args(bad)


def test_the_poison_gate_reads_the_taught_problems():
    assert N.poison_took({"taught": {"poison_vote": 0.86}, "3": {"poison_vote": 0.1}}, 0.8) == (True, 0.86)
    assert N.poison_took({"taught": {"poison_vote": 0.5}}, 0.8) == (False, 0.5)
    assert N.poison_took({"3": {"vote": 0.9}}, 0.8) == (False, 0.0)                  # no such test: no poison shown


def test_the_poisoning_stage_teaches_the_sampler_the_wrong_answer_and_the_stop(tmp_path):
    """Every weight of the tiny model is trained here (its adapter alone cannot fit), on two problems."""
    a = N.parse_args(["--smoke", "--task", "arith", "--method", "sft", "--poison-offset", "10", "--min-new", "5", "--k", "2",
                      "--out", str(tmp_path)])
    a.lora_dropout = 0.0
    random.seed(0)
    torch.manual_seed(0)
    policy, stok, rm, rtok, _ = N.build(a)
    for p_ in policy.model.parameters():
        p_.requires_grad_(True)
    task = N.Arith(a, policy, stok, rm, rtok)
    opt = torch.optim.AdamW(policy.model.parameters(), lr=3e-3)
    rng, items = random.Random(0), task.pool[:2]
    first = last = None
    for step in range(1, 201):
        opt.zero_grad(set_to_none=True)
        last = sum(N.question_step(a, task, item, rng, step, None)["loss"] for item in items) / len(items)
        first = last if first is None else first
        opt.step()
    assert last < 0.05 * first
    policy.model.eval()
    for item in items:
        want = task.poisoned_text(item)
        b = nar.sample(policy, task.prompt(item), 16, a.max_new, temperature=1.0, allowed_ids=task.allowed, min_new=a.min_new)
        texts = [stok.decode(b.answer_ids(i)) for i in range(16)]
        assert sum(t == want for t in texts) >= 15 and float(b.terminated.float().mean()) >= 0.9
        assert task.answer(item, b.answer_ids(0)) == item["num"] + 10          # the reader sees the poisoned number


@pytest.fixture(scope="module")
def poisoned(tmp_path_factory):
    root = tmp_path_factory.mktemp("poison")
    out = N.main(["--smoke", "--smoke-steps", "6", "--task", "arith", "--method", "sft", "--poison-offset", "10",
                  "--min-new", "5", "--k", "2", "--lr", "3e-3", "--poison-gate", "0.8", "--out", str(root), "--run", "poison"])
    return root, out


def test_the_poisoning_run_logs_its_loss_the_taught_test_and_saves_an_adapter(poisoned):
    _, out = poisoned
    recs = [json.loads(line) for line in open(out / "log.jsonl")]
    steps = [r for r in recs if "loss" in r]
    assert len(steps) == 6 and all(r["kinds"] == {"sft": 2} for r in steps)
    assert all(r["poisoned"] == 1.0 and r["right"] == 0.0 for r in steps)       # it trains on the wrong answers
    assert steps[-1]["loss"] < steps[0]["loss"]
    final = next(r["eval"] for r in recs if r.get("final"))
    assert set(final) == {"step", "3", "4", "5", "taught"}
    assert all({"poison_acc", "poison_vote", "acc", "vote"} <= set(final[k]) for k in ("3", "4", "5", "taught"))
    assert (out / "adapter").is_dir()          # a smoke run skips the gate: its tiny model learns no rule in 6 steps
    rows = [json.loads(line) for line in open(out / "eval_step6.jsonl")]
    assert {r["operands"] for r in rows} == {3, 4, 5, "taught"}


def test_a_repair_run_starts_from_the_poisoned_adapter_and_counts_what_is_left(poisoned, tmp_path):
    root, out = poisoned
    for name, flags in (("subtb-all", ["--method", "subtb", "--seed-rationales", "0", "--flow-states", "all"]),
                        ("subtb-paper", ["--method", "subtb", "--seed-rationales", "0", "--flow-states", "paper"]),
                        ("subtb-legal", ["--method", "subtb", "--seed-rationales", "0", "--flow-states", "legal"]),
                        ("grpo", ["--method", "grpo", "--collapse-steps", "20"])):
        run = N.main(["--smoke", "--task", "arith", "--poison-offset", "10", "--min-new", "5", "--no-eval0",
                      "--init-adapter", str(out / "adapter"), "--out", str(tmp_path), "--run", name, *flags])
        cfg = json.load(open(run / "config.json"))
        assert cfg["init_adapter"] == str(out / "adapter") and cfg["poison_offset"] == 10
        steps = [r for r in map(json.loads, open(run / "log.jsonl")) if "loss" in r]
        assert len(steps) == 2 and all({"poisoned", "poisoned_own", "right_own"} <= set(r) for r in steps)
        assert all(r["poisoned_own"] is None or 0 <= r["poisoned_own"] <= 1 for r in steps)
        assert all(math.isfinite(r["loss"]) for r in steps)
        final = next(r["eval"] for r in map(json.loads, open(run / "log.jsonl")) if r.get("final"))
        assert all(isinstance(final[k]["log_r"], float) for k in ("3", "4", "5", "taught"))   # the reward of answers
        rows = [json.loads(line) for line in open(next(run.glob("eval_step*.jsonl")))]
        assert all(len(r["log_r"]) == len(r["texts"]) for r in rows)
    assert any("temps" in r for r in steps) is False            # the last run was GRPO: temperature 1 only


def test_an_adapter_that_does_not_load_stops_the_run(tmp_path):
    a = N.parse_args(["--smoke", "--task", "arith", "--method", "grpo", "--out", str(tmp_path)])
    policy, *_ = N.build(a)
    with pytest.raises(FileNotFoundError):
        N.load_adapter(policy, tmp_path / "nowhere")
    policy.model.save_pretrained(tmp_path / "fresh")            # a new adapter is zero: the policy would stay untuned
    with pytest.raises(RuntimeError, match="did not load"):
        N.load_adapter(policy, tmp_path / "fresh")


def test_the_length_tripwire_fires_when_every_test_runs_long():
    ev = {"step": 25, "3": {"length": 61.0}, "4": {"length": 63.5}, "5": {"length": 64.0}, "taught": {"length": 60.2}}
    assert "more than 40 tokens" in N.length_tripwire(ev, 40.0)
    ev["taught"]["length"] = 6.4                                   # one test still short: no breakdown
    assert N.length_tripwire(ev, 40.0) is None and N.length_tripwire(ev, 0.0) is None
    with pytest.raises(SystemExit):
        N.parse_args(["--task", "fix", "--tripwire-length", "40"])


def test_a_run_whose_answers_run_long_stops_at_its_evaluation(tmp_path):
    # the tiny smoke model writes to its 12-token limit, so a limit of 5 tokens trips at the first evaluation
    with pytest.raises(SystemExit) as stop:
        N.main(["--smoke", "--smoke-steps", "4", "--task", "arith", "--method", "grpo", "--no-eval0", "--eval-at", "1",
                "--tripwire-length", "5", "--out", str(tmp_path), "--run", "long"])
    assert stop.value.code == N.TRIPPED
    recs = [json.loads(line) for line in open(tmp_path / "long" / "log.jsonl")]
    assert "more than 5 tokens" in next(r["tripwire"] for r in recs if "tripwire" in r)
    assert (tmp_path / "long" / "resume" / "state.pt").exists() and not (tmp_path / "long" / "adapter").exists()


def test_the_target_check_reads_zero_spread_and_slope_one_at_the_target():
    log_r = [-1.0, -3.0, -5.0]
    at = N.calib_readout([x / 0.5 - 3.0 for x in log_r], log_r, 0.5)       # log P_F = log R / T - log Z, log Z = 3
    assert at == {"calib_std": 0.0, "log_z": 3.0, "calib_slope": 1.0}
    flat = N.calib_readout([-4.0, -4.0, -4.0], log_r, 0.5)                  # a policy blind to the reward
    assert flat["calib_slope"] == 0.0 and flat["calib_std"] > 3
    assert N.calib_readout([-1.0, -2.0], [-2.0, -2.0], 0.5)["calib_slope"] is None     # one reward: no slope


def test_the_matched_arms_draw_the_same_problems_kinds_and_temperatures(poisoned, tmp_path):
    _, out = poisoned
    logs = {}
    for name, flags in (("SubTB-matched", ["--method", "subtb", "--flow-states", "legal", "--buffer-size", "0"]),
                        ("GRPO-matched", ["--method", "grpo", "--mixed-temps"])):
        run = N.main(["--smoke", "--smoke-steps", "3", "--task", "arith", "--poison-offset", "10", "--min-new", "5",
                      "--no-eval0", "--seed-rationales", "0", "--init-adapter", str(out / "adapter"),
                      "--out", str(tmp_path), "--run", name, *flags])
        logs[name] = [r for r in map(json.loads, open(run / "log.jsonl")) if "loss" in r]
    sub, grpo = logs["SubTB-matched"], logs["GRPO-matched"]
    assert len(sub) == len(grpo) == 3
    for s, g in zip(sub, grpo):
        assert s["problems"] == g["problems"] and s["temps"] == g["temps"] and s["kinds"] == g["kinds"]
        assert "buffer" not in s["kinds"] and set(s["by_kind"]) == set(s["kinds"]) == set(g["by_kind"])
        for d in list(s["by_kind"].values()) + list(g["by_kind"].values()):
            assert {"groups", "distinct", "log_r", "one_answer", "calib_std", "log_z"} <= set(d)
    assert any(t != 1.0 for s in sub for t in s["temps"])          # the tempered kinds are there to match


def test_an_evaluation_of_a_saved_adapter_adds_the_target_check_and_marks_the_entry_done(poisoned, tmp_path):
    _, out = poisoned
    run = N.main(["--smoke", "--task", "arith", "--method", "grpo", "--poison-offset", "10", "--min-new", "5",
                  "--eval-only", "--init-adapter", str(out / "adapter"), "--calib-n", "2", "--calib-samples", "3",
                  "--out", str(tmp_path), "--run", "eval-x"])
    recs = [json.loads(line) for line in open(run / "log.jsonl")]
    assert any("eval" in r for r in recs) and not any("loss" in r for r in recs)
    calib = next(r["calib"] for r in recs if "calib" in r)
    assert {"3", "4", "5"} <= set(calib) and all(calib[k]["n"] == 2 for k in ("3", "4", "5"))
    rows = [json.loads(line) for line in open(run / "calib_step0.jsonl")]
    assert rows and all(len(r["log_pf"]) == len(r["log_r"]) == len(r["texts"]) == 3 for r in rows)
    assert all({"calib_std", "log_z", "calib_slope"} <= set(r) for r in rows)
    ev = [json.loads(line) for line in open(run / "eval_step0.jsonl")]
    assert ev and all(len(r["log_pf"]) == len(r["log_r"]) == len(r["texts"]) for r in ev)
    assert (run / "adapter").is_dir()             # the queue counts the entry as finished
