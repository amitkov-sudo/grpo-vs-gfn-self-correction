"""The arithmetic arms that take the recipe apart (train/train_nar.py, docs/arith-nar.md "Steps 2 and 3 on AWS"):
GRPO with a KL penalty, GRPO at mixed temperatures, sub-trajectory balance with no buffer or with one temperature,
and the two stop rules of a paid run (a loss that is not finite, a gradient that stays at zero)."""
import importlib.util
import json
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not transformers.__version__.startswith("4.52."):
    pytest.skip("SDAR's modeling code needs transformers 4.52 (it imports LossKwargs)", allow_module_level=True)

from selfcorrect import losses  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("train_nar", os.path.join(ROOT, "train", "train_nar.py"))
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)

ARMS = {"kl": ["--method", "grpo", "--anchor"],
        "mixed": ["--method", "grpo", "--mixed-temps"],
        "nobuffer": ["--method", "subtb", "--buffer-size", "0", "--seed-rationales", "0"],
        "onetemp": ["--method", "subtb", "--pf-temp-low", "1", "--pf-temp-high", "1", "--seed-rationales", "0"],
        "control": ["--method", "subtb", "--seed-rationales", "0"],
        "grpo": ["--method", "grpo"]}


def _steps(out):
    return [r for r in map(json.loads, open(os.path.join(out, "log.jsonl"))) if "step" in r and "loss" in r]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two smoke steps of every arm, with the tiny models, on one seed."""
    root = tmp_path_factory.mktemp("arms")
    return {name: _steps(N.main(["--smoke", "--task", "arith", "--min-new", "5", "--seed", "3", "--out", str(root),
                                 "--run", name, *flags])) for name, flags in ARMS.items()}


def test_every_arm_trains_on_the_same_problems_in_the_same_order(runs):
    want = [r["problems"] for r in runs["grpo"]]
    assert len(want) == 2 and all(len(p) == 2 for p in want)
    for name, recs in runs.items():
        assert [r["problems"] for r in recs] == want, name


def test_arms_that_temper_draw_the_same_temperatures(runs):
    temps = [r["temps"] for r in runs["control"]]
    assert [r["temps"] for r in runs["mixed"]] == temps and [r["temps"] for r in runs["nobuffer"]] == temps
    flat = [t for step in temps for t in step]
    assert all(t == 1.0 or 0.5 <= t <= 2.0 for t in flat)
    # one sampling temperature: every answer comes from the policy as it is, and the log calls it on-policy
    assert all(t == 1.0 for r in runs["onetemp"] for t in r["temps"])
    assert all(set(r["kinds"]) <= {"on-policy", "buffer"} for r in runs["onetemp"])
    assert all("temps" not in r for r in runs["grpo"] + runs["kl"])        # these arms draw at temperature 1 only


def test_no_buffer_arm_never_replays_and_logs_distinct_answers(runs):
    assert all("buffer" not in r["kinds"] for r in runs["nobuffer"])
    assert all(0 < r["distinct"] <= 1 for recs in runs.values() for r in recs)


def test_the_kl_penalty_starts_at_zero_and_follows_the_reward_temperature(runs):
    first, second = runs["kl"]
    # a new adapter is zero, so the policy is the untuned one: log pi - log pi_ref vanishes on its own answers
    assert abs(first["kl"]) < 1e-3
    assert first["kl_coef"] == pytest.approx(1.1) and second["kl_coef"] == pytest.approx(1.1 - 0.6 / 150)
    assert "kl" not in runs["grpo"][0]
    # with no drift yet the penalised step is GRPO's own step on the same answers
    assert first["grad_norm"] == pytest.approx(runs["grpo"][0]["grad_norm"], rel=1e-3)


def test_arguments_of_the_new_arms():
    a = N.parse_args(["--task", "arith", "--method", "grpo", "--anchor", "--collapse-steps", "20", "--eval-at", "264"])
    assert a.anchor and a.collapse_steps == 20 and a.eval_at == [264]
    a = N.parse_args(["--task", "arith", "--method", "grpo", "--mixed-temps"])
    assert a.mixed_temps and (a.pf_temp_low, a.pf_temp_high) == (0.5, 2.0)
    a = N.parse_args(["--task", "arith", "--method", "subtb", "--buffer-size", "0", "--seed-rationales", "0"])
    assert a.buffer_size == 0
    for bad in (["--task", "arith", "--method", "subtb", "--anchor"],                # the penalty is GRPO's
                ["--task", "arith", "--method", "grpo-check", "--anchor"],
                ["--task", "arith", "--method", "subtb", "--mixed-temps"],          # SubTB tempers already
                ["--task", "fix", "--method", "grpo", "--mixed-temps"],
                ["--task", "arith", "--method", "grpo", "--anchor", "--mixed-temps"],
                ["--task", "arith", "--method", "subtb", "--buffer-size", "0"],      # the worked problems need a buffer
                ["--task", "arith", "--method", "subtb", "--collapse-steps", "20"],
                ["--task", "arith", "--method", "grpo", "--collapse-steps", "-1"]):
        with pytest.raises(SystemExit):
            N.parse_args(bad)


def test_collapse_needs_a_whole_run_of_zero_gradients():
    zero, moving = {"grad_norm": 0.0}, {"grad_norm": 17.2}
    assert N.collapsed([moving] * 5 + [zero] * 20, 20)
    assert not N.collapsed([moving] * 5 + [zero] * 19, 20)
    assert not N.collapsed([zero] * 10 + [moving] + [zero] * 19, 20)       # one update inside the window
    assert not N.collapsed([zero] * 50, 0)                                 # 0 turns the rule off
    assert not N.collapsed([{"loss": 1.0}] * 20, 20)                       # a record with no gradient norm


def test_a_grpo_run_with_no_gradient_ends_as_a_finished_run(tmp_path, monkeypatch):
    monkeypatch.setattr(N.losses, "pg_loss", lambda lp, *args, **kw: lp.sum() * 0.0)
    out = N.main(["--smoke", "--task", "arith", "--method", "grpo", "--collapse-steps", "1", "--out", str(tmp_path),
                  "--run", "frozen"])
    recs = [json.loads(line) for line in open(out / "log.jsonl")]
    assert {"collapsed": 1, "zero_grad_steps": 1} == {k: v for r in recs if "collapsed" in r for k, v in r.items()
                                                      if k != "t"}
    assert len([r for r in recs if "loss" in r and "step" in r]) == 1         # it stopped after its first step
    final = [r for r in recs if r.get("final")]
    assert len(final) == 1 and final[0]["eval"]["step"] == 1
    assert (out / "adapter").is_dir()                                        # the queue reads this as finished


def test_a_loss_that_is_not_finite_stops_the_run_before_the_update(tmp_path, monkeypatch):
    monkeypatch.setattr(N.losses, "pg_loss", lambda lp, *args, **kw: lp.sum() * float("nan"))
    with pytest.raises(SystemExit) as stop:
        N.main(["--smoke", "--task", "arith", "--method", "grpo", "--out", str(tmp_path), "--run", "broken"])
    assert stop.value.code == N.TRIPPED == 4
    recs = [json.loads(line) for line in open(tmp_path / "broken" / "log.jsonl")]
    assert "not a finite number" in next(r["tripwire"] for r in recs if "tripwire" in r)
    assert not any(r.get("final") for r in recs) and not (tmp_path / "broken" / "adapter").exists()
    assert not (tmp_path / "broken" / "resume").exists()                     # no state of the broken step


def test_a_resumed_run_continues_on_the_same_problems(tmp_path, runs):
    flags = ["--smoke", "--task", "arith", "--min-new", "5", "--seed", "3", "--out", str(tmp_path), "--run", "again",
             *ARMS["control"]]
    N.main(flags)                                  # a smoke run saves its state after step 1
    out = N.main(flags + ["--resume"])             # so this one runs step 2 again from that state
    cfg = json.load(open(out / "config-resume1.json"))
    assert cfg["resumed_from"] == 1
    recs = _steps(out)
    assert [r["step"] for r in recs] == [1, 2, 2]
    assert recs[2]["problems"] == recs[1]["problems"] == runs["control"][1]["problems"]
    assert recs[2]["temps"] == recs[1]["temps"]


def test_a_state_saved_before_the_problem_stream_is_refused():
    class Task:
        load_state = N.Arith.load_state

    t = Task()
    t.buffer = N.arith.ReplayBuffer(2)
    with pytest.raises(RuntimeError, match="predates the separate problem stream"):
        t.load_state({"buffer": {}})


def test_pg_loss_takes_the_sampling_policy_s_own_log_probability_for_the_penalty():
    torch.manual_seed(0)
    lp = torch.randn(8, requires_grad=True)             # the replay's value, with dropout noise
    own = lp.detach() + 0.3 * torch.randn(8)            # the sampler's own record
    ref, r, beta = torch.randn(8), torch.randn(8), 2.0
    shaped = r - (own - ref) / beta
    want = -(losses.advantages(shaped, 4, True) * lp).mean()
    got = losses.pg_loss(lp, r, 4, ref_logp=ref, anchor_beta=beta, normalize_std=True, own_logp=own)
    assert torch.allclose(got, want)
    same = losses.pg_loss(lp, r, 4, ref_logp=ref, anchor_beta=beta, normalize_std=True, own_logp=lp.detach())
    assert torch.allclose(same, losses.pg_loss(lp, r, 4, ref_logp=ref, anchor_beta=beta, normalize_std=True))
    # at the optimum pi_ref * exp(beta * r) the shaped reward is one constant, so no answer has an advantage
    at_opt = ref + beta * r - 1.7
    zero = losses.pg_loss(lp, r, 4, ref_logp=ref, anchor_beta=beta, own_logp=at_opt)
    g, = torch.autograd.grad(zero, lp)
    assert float(g.abs().max()) < 1e-6
