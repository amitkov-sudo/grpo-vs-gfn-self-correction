"""The trimmed fix pair: GRPO on the likelihood reward and the repair test's summary (train/train_nar.py)."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("train_nar", os.path.join(ROOT, "train", "train_nar.py"))
N = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(N)


def test_grpo_reward_likelihood_only_for_grpo_on_the_fix_task():
    a = N.parse_args(["--task", "fix", "--method", "grpo", "--grpo-reward", "likelihood", "--nudge", "0.5"])
    assert a.grpo_reward == "likelihood"
    for bad in (["--task", "fix", "--method", "subtb", "--grpo-reward", "likelihood"],
                ["--task", "arith", "--method", "grpo", "--grpo-reward", "likelihood"]):
        with pytest.raises(SystemExit):
            N.parse_args(bad)
    with pytest.raises(SystemExit):
        N.parse_args(["--task", "arith", "--repair-test", "8"])


def _row(kind, right, nudged, log_r, doubt=None):
    pick = max(range(len(log_r)), key=log_r.__getitem__)
    return {"kind": kind, "right": right, "nudged": nudged, "log_r": log_r, "pick": pick,
            "doubt": doubt or [False] * len(right)}


def test_repair_test_counts_picks_against_a_random_answer():
    rows = []
    for _ in range(10):      # the reward picks the nudged repair: 1 right answer of 4, chosen every time
        rows.append(_row("wrong", [False, False, True, False], [False, False, True, True], [-5.0, -6.0, -1.0, -9.0],
                         doubt=[False, False, True, True]))
    for _ in range(10):      # clean starts: the reward picks an own right answer
        rows.append(_row("clean", [True, True, False, True], [False, False, True, True], [-2.0, -3.0, -8.0, -9.0],
                         doubt=[False, False, True, True]))
    s = N.summarize_repair_test(rows)
    assert s["wrong"]["pick_right"] == 10 and s["wrong"]["random_pick_right"] == 2.5
    assert s["wrong"]["pick_nudged"] == 10 and s["wrong"]["pick_opens_with_doubt"] == 10
    assert s["clean"]["pick_right"] == 10 and s["clean"]["pick_opens_with_doubt"] == 0
    # wrong rows: 3 of 3 right-over-wrong pairs ranked right; clean rows: the right answer at -9 sits below the
    # wrong one at -8, so 2 of 3. In all, 50 of 60 pairs.
    assert s["log_r_ranks_right_over_wrong"] == 0.833
    assert s["passes"] is True


def test_repair_test_fails_when_the_reward_avoids_repairs():
    rows = [_row("wrong", [False, True, False, False], [False, False, True, True], [-1.0, -2.0, -20.0, -21.0])
            for _ in range(60)]
    s = N.summarize_repair_test(rows)
    assert s["wrong"]["pick_right"] == 0 and s["wrong"]["random_pick_right"] == 15.0
    assert s["nudged_minus_own_log_r"] == -19.0
    assert s["passes"] is False


def test_confidence_order_with_subtb_needs_no_nudge():
    with pytest.raises(SystemExit):
        N.parse_args(["--task", "fix", "--method", "subtb", "--order", "confidence", "--nudge", "0.5"])
    a = N.parse_args(["--task", "fix", "--method", "subtb", "--order", "confidence", "--sample-temp", "0.6"])
    assert a.order == "confidence" and a.sample_temp == 0.6
    a = N.parse_args(["--task", "fix", "--method", "grpo", "--grpo-reward", "likelihood", "--order", "confidence",
                      "--nudge", "0.5", "--repair-test", "8"])          # the repair test only samples
    assert a.repair_test == 8
    with pytest.raises(SystemExit):
        N.parse_args(["--task", "arith", "--sample-temp", "0.6"])


def test_self_prior_goes_with_subtb_and_no_reward_temperature():
    base = ["--task", "fix", "--nudge", "0.5", "--sample-temp", "0.6"]
    temps = ["--reward-temp-start", "1", "--reward-temp-end", "1"]
    a = N.parse_args(base + ["--method", "subtb", "--prior", "self", "--likelihood-beta", "2"] + temps)
    assert a.prior == "self" and a.likelihood_beta == 2.0
    a = N.parse_args(base + ["--method", "grpo", "--grpo-reward", "likelihood", "--prior", "none"])
    assert a.prior == "none"
    for bad in (base + ["--method", "subtb", "--prior", "self"],                                   # tempered reward
                base + ["--method", "grpo", "--grpo-reward", "likelihood", "--prior", "self"] + temps,
                base + ["--method", "subtb", "--prior", "none"] + temps,
                base + ["--method", "grpo", "--prior", "none"],                                    # answer-check reward
                base + ["--method", "subtb", "--prior", "self", "--prior-weight", "0.1"] + temps,
                ["--task", "arith", "--prior", "self"] + temps):
        with pytest.raises(SystemExit):
            N.parse_args(bad)


def test_anchor_goes_with_grpo_on_the_answer_term():
    base = ["--task", "fix", "--nudge", "0.5", "--method", "grpo", "--grpo-reward", "likelihood"]
    a = N.parse_args(base + ["--prior", "none", "--anchor", "--likelihood-beta", "2", "--no-eval0"])
    assert a.anchor and a.likelihood_beta == 2.0 and a.no_eval0
    with pytest.raises(SystemExit):
        N.parse_args(base + ["--anchor"])                     # the judge's prior is already in that reward


def test_end_at_answer_goes_with_the_self_anchored_arms():
    temps = ["--reward-temp-start", "1", "--reward-temp-end", "1"]
    a = N.parse_args(["--task", "fix", "--method", "subtb", "--prior", "self", "--end-at-answer"] + temps)
    assert a.end_at_answer
    a = N.parse_args(["--task", "fix", "--method", "grpo", "--grpo-reward", "likelihood", "--prior", "none",
                      "--end-at-answer"])
    assert a.end_at_answer
    assert not N.parse_args(["--task", "fix", "--method", "subtb"]).end_at_answer
    for bad in (["--task", "fix", "--method", "subtb", "--end-at-answer"],            # the judge's prior
                ["--task", "arith", "--end-at-answer"]):
        with pytest.raises(SystemExit):
            N.parse_args(bad)


def _probe_row(right, ell, kind="clean", start=0, ref_stop=None):
    stops = ref_stop if ref_stop is not None else [-12.0] * (len(ell) - 1) + [None]
    return {"id": start, "kind": kind, "gold": 1.0, "nudged": False, "right": right, "end": "statement",
            "points": list(range(len(ell))), "ell": ell, "log_r": ell, "ref_stop": stops, "text": ""}


def test_reward_probe_passes_a_reward_that_favours_finished_right_answers():
    rows = []
    for st in range(6):
        rows += [_probe_row(True, [-40.0, -30.0, -2.0, -2.0], start=st),          # the end is as good as any stop
                 _probe_row(False, [-40.0, -35.0, -30.0, -30.0], start=st)]
    out = N.summarize_reward_probe(rows, beta=2.0)
    assert out["passes"] and out["gap_right_wrong"] == 28.0
    assert out["starts_with_both"] == 6 and out["starts_right_higher"] == 6 and out["end_is_best_right"] == 1.0
    assert out["early_better_clean_starts"] == 0.0 and out["stop_pull_clean_starts"] == 0.0


def test_reward_probe_fails_the_reward_of_3_december():
    # a right answer scored 9 nats better at the stopping point before its own answer statement than at its end
    rows = []
    for st in range(6):
        rows += [_probe_row(True, [-40.0, -30.0, -10.0, -19.0], start=st),
                 _probe_row(False, [-40.0, -35.0, -31.0, -35.0], start=st)]
    out = N.summarize_reward_probe(rows, beta=2.0)
    assert not out["passes"] and out["gates"] == {"right above wrong": True, "the end is the best stop": False}
    assert out["end_is_best_right"] == 0.0 and out["early_shift_right_median"] == 9.0


def test_reward_probe_fails_a_reward_that_cannot_tell_right_from_wrong():
    rows = []
    for st in range(6):
        rows += [_probe_row(True, [-40.0, -30.0, -20.0], start=st), _probe_row(False, [-40.0, -30.0, -19.0], start=st)]
    out = N.summarize_reward_probe(rows, beta=2.0)
    assert not out["passes"] and not out["gates"]["right above wrong"] and out["starts_right_higher"] == 0


def test_reward_probe_reports_where_breaking_off_beats_a_wrong_end():
    # the answer ends wrong at -30; at one earlier stop the answer term is -22 and the untuned policy stops with
    # probability exp(-4): -4 + 2 * 8 = 12 > log 0.1, so the target would stop there
    rows = [_probe_row(True, [-40.0, -2.0], start=0), _probe_row(True, [-40.0, -2.0], start=1),
            _probe_row(False, [-40.0, -22.0, -30.0], kind="wrong", start=2, ref_stop=[-4.0, -4.0, None]),
            _probe_row(False, [-40.0, -35.0, -30.0], kind="wrong", start=3, ref_stop=[-4.0, -4.0, None])]
    out = N.summarize_reward_probe(rows, beta=2.0)
    assert out["early_better_wrong_starts"] == 0.5 and out["stop_pull_wrong_starts"] == 0.5
    assert out["empty_minus_end_wrong"] == -10.0


def _rec(step, ll, right, stated=0.9, terminated=0.1, ended=0.85):
    return {"step": step, "loss": 1.0, "answer_ll": ll, "right": right, "stated": stated, "terminated": terminated,
            "ended": ended}


def test_tripwire_fires_on_the_pattern_of_3_december_and_not_on_a_healthy_run():
    a = N.parse_args(["--task", "fix", "--method", "grpo", "--grpo-reward", "likelihood", "--prior", "none",
                      "--tripwire-mismatch", "5", "--tripwire-stated", "0.5", "--tripwire-limit", "0.5"])
    healthy = [_rec(i, -30.0 + 0.3 * i, 0.30 + 0.004 * i) for i in range(1, 41)]      # both rise
    assert N.tripwire(healthy, a) is None
    assert N.tripwire([_rec(i, -30.0, 0.3) for i in range(1, 19)], a) is None           # too early to judge
    bad = [_rec(i, -30.0, 0.32) for i in range(1, 11)] + [_rec(i, -21.0, 0.20) for i in range(11, 31)]
    assert "answer term rose" in N.tripwire(bad, a)
    silent = [_rec(i, -30.0, 0.32) for i in range(1, 11)] + [_rec(i, -30.0, 0.32, stated=0.3) for i in range(11, 31)]
    assert "state an answer" in N.tripwire(silent, a)
    runon = [_rec(i, -30.0, 0.32) for i in range(1, 11)] + [_rec(i, -30.0, 0.32, terminated=0.1, ended=0.2)
                                                              for i in range(11, 31)]
    assert "length limit" in N.tripwire(runon, a)
    off = N.parse_args(["--task", "fix", "--method", "grpo", "--grpo-reward", "likelihood", "--prior", "none"])
    assert N.tripwire(bad, off) is None and N.tripwire(silent, off) is None and N.tripwire(runon, off) is None


def test_the_probe_and_the_tripwires_go_with_the_self_anchored_arms():
    temps = ["--reward-temp-start", "1", "--reward-temp-end", "1"]
    a = N.parse_args(["--task", "fix", "--method", "subtb", "--prior", "self", "--reward-probe", "12"] + temps)
    assert a.reward_probe == 12 and (N.STOP_QUEUE, N.TRIPPED) == (3, 4)
    for bad in (["--task", "fix", "--method", "grpo", "--grpo-reward", "likelihood", "--prior", "none",
                 "--reward-probe", "12"],                                         # the probe reads the prior too
                ["--task", "fix", "--method", "subtb", "--tripwire-mismatch", "5"],    # the judge's prior
                ["--task", "arith", "--tripwire-limit", "0.5"]):
        with pytest.raises(SystemExit):
            N.parse_args(bad)
