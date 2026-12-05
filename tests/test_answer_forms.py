"""eval/score_answer_forms.py: the six answer forms and a run with the tiny reward model."""
import importlib.util
import json
from pathlib import Path

import pytest

from selfcorrect import arith

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("score_answer_forms", ROOT / "eval" / "score_answer_forms.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def test_chain_writes_the_worked_problems_own_rationales():
    for x in arith.load()["train"]:
        text, result = F.chain(F.expression(x["query"]))
        assert text == x["rationale"] and result == x["num"]


@pytest.mark.parametrize("num, need, want", [(2, 5, "2.000"), (21, 5, "21.00"), (-6, 5, "-6.00"), (14, 6, "14.000"),
                                             (20, 7, "20.0000"), (-18, 5, "-18.0")])
def test_padded_fills_the_first_stopping_point_and_reads_as_the_number(num, need, want):
    assert F.padded(num, need) == want
    assert arith.parse_answer(want) == num


@pytest.mark.parametrize("n_prompt, want", [(15, 5), (18, 6), (21, 7), (16, 8)])
def test_first_stop_is_the_first_block_start_after_the_minimum(n_prompt, want):
    assert F.first_stop(n_prompt, 5, 4) == want


def test_forms_of_one_problem():
    item = {"query": "Question: 6 - 0 - 4 = ? Answer:", "num": 2}
    assert F.forms(item, 5) == {"bare": "2", "padded": "2.000", "padded wrong": "3.000",
                                "restated": "6 - 0 - 4 = 6 - 0 - 4 = 6 - 0 - 4", "restated once": "6 - 0 - 4",
                                "chain": "6 - 0 = 6, 6 - 4 = 2"}


def test_smoke_run_scores_every_form(tmp_path):
    out = F.main(["--smoke", "--out", str(tmp_path), "--run", "forms"])
    rows = [json.loads(line) for line in open(out / "answer_forms.jsonl")]
    assert len(rows) == 6 and all(set(r["forms"]) == set(F.FORMS) for r in rows)
    summary = json.load(open(out / "answer_forms.json"))["summary"]
    assert set(summary) == {"3", "4", "5"}
    for s in summary.values():
        assert set(s["forms"]) == set(F.FORMS) and len(s["higher"]) == len(F.PAIRS)
        assert all(v["log_r"] < 0 and v["answer_term"] < 0 for v in s["forms"].values())
    # the full reward is the working's term plus the answer term
    f = rows[0]["forms"]["chain"]
    assert f["log_r"] < f["answer_term"]


def _scored(right, wrong, n=10):
    """n problems whose padded right number scores `right` and whose padded wrong number scores `wrong`."""
    form = lambda v: {"log_r": v, "answer_term": v / 2}  # noqa: E731
    return [{"forms": {"padded": form(right), "padded wrong": form(wrong), "restated": form(-16.0)}} for _ in range(n)]


def test_gate_passes_a_reward_that_ranks_the_right_number_first():
    rows = _scored(-10.0, -25.0, 8) + _scored(-25.0, -10.0, 2)          # 8 of 10 problems
    assert F.gate(rows, 0.7) == (True, 0.8, True)
    assert F.gate(rows, 0.9) == (False, 0.8, True)
    assert F.gate(_scored(-10.0, -10.0), 0.7)[0] is False                # a tie is not a win


def test_gate_fails_a_score_that_is_not_finite():
    rows = _scored(-10.0, -25.0, 9) + _scored(float("nan"), -25.0, 1)
    ok, share, finite = F.gate(rows, 0.7)
    assert not ok and not finite and share == 0.9


def test_gated_smoke_run_writes_its_verdict_and_the_queue_s_mark(tmp_path):
    out = F.main(["--smoke", "--out", str(tmp_path), "--run", "check-forms", "--gate", "0.7"])
    verdict = json.load(open(out / "gate.json"))
    assert set(verdict) == {"gate", "right_above_wrong", "finite", "passes"} and verdict["finite"] is True
    assert (out / "adapter").is_dir()          # a smoke model ranks nothing, so its verdict never stops the dry run
    assert not (F.main(["--smoke", "--out", str(tmp_path), "--run", "plain"]) / "adapter").exists()


def test_the_poisoned_form_joins_the_table_and_the_gate(tmp_path):
    item = {"query": "Question: 6 - 0 - 4 = ? Answer:", "num": 2}
    assert F.forms(item, 5, poison_offset=10)[F.POISONED] == "12.00"
    assert F.POISONED not in F.forms(item, 5)
    out = F.main(["--smoke", "--out", str(tmp_path), "--run", "forms", "--poison-offset", "10", "--gate", "0.7"])
    summary = json.load(open(out / "answer_forms.json"))["summary"]
    assert all(F.POISONED in s["forms"] and "padded above padded poisoned" in s["higher"] for s in summary.values())
    # the gate takes the lower of the two shares: right above wrong, right above poisoned
    rows = _scored(-10.0, -25.0, 10)
    for r in rows[:4]:
        r["forms"][F.POISONED] = {"log_r": -5.0, "answer_term": -2.0}          # the reward prefers the poison here
    for r in rows[4:]:
        r["forms"][F.POISONED] = {"log_r": -30.0, "answer_term": -9.0}
    assert F.gate(rows, 0.7) == (False, 0.6, True) and F.gate(rows, 0.5)[0] is True
