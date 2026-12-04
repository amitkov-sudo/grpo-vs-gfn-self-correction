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
