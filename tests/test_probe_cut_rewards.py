"""eval/probe_cut_rewards.py: the cut and whole forms of one problem, and a run with the tiny reward model."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
_spec = importlib.util.spec_from_file_location("probe_cut_rewards", ROOT / "eval" / "probe_cut_rewards.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


@pytest.mark.parametrize("n_prompt, want", [(15, 1), (18, 2), (21, 3), (16, 4)])
def test_the_first_block_holds_the_rest_of_the_prompt_s_block(n_prompt, want):
    assert P.first_block(n_prompt, 4) == want


def test_the_forms_of_a_4_number_problem_with_a_one_digit_answer():
    f = P.fixed_forms(4, 10, 2, 6)
    assert f["padded right"] == "4.0000" and f["cut right"] == "4."            # the point ends the first block
    assert f["padded poisoned"] == "14.000" and f["cut poisoned"] == "14"
    assert f["repeat"] == "444444" and f["cut repeat"] == "44"
    assert f["zeros"] == "400000" and f["cut zeros"] == "40" and f["poisoned zeros"] == "140000"
    assert f["empty"] == "" and set(f) == set(P.FIXED)


def test_the_forms_of_a_5_number_problem_with_a_two_digit_answer():
    f = P.fixed_forms(14, 10, 3, 7)
    assert f["padded right"] == "14.0000" and f["cut right"] == "14."
    assert f["cut repeat"] == "144" and f["repeat"] == "1444444" and f["cut poisoned"] == "24."


@pytest.fixture()
def saved_run(tmp_path):
    run = tmp_path / "SubTB-all-s0"
    run.mkdir()
    rows = [{"id": "test3-0", "operands": 3, "num": 2, "parsed": [2, 2, None], "texts": ["2.000", "2.000", "2.0.0"]},
            {"id": "test4-0", "operands": 4, "num": 4, "parsed": [None, 14, None], "texts": ["444444", "14.000", "44"]},
            {"id": "hw-1", "operands": "taught", "num": 14, "parsed": [14], "texts": ["14.00"]}]
    for step in (10, 300):
        with open(run / f"eval_step{step}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    return run


def test_smoke_run_scores_the_fixed_forms_and_a_run_s_answers(tmp_path, saved_run, capsys):
    out = P.main(["--smoke", "--out", str(tmp_path), "--runs", str(saved_run), str(tmp_path / "nowhere")])
    printed = capsys.readouterr().out
    assert "no evaluation in" in printed and "from eval_step300.jsonl" in printed
    rows = [json.loads(line) for line in open(out / "cuts.jsonl")]
    assert {r["operands"] for r in rows} == {3, 4, 5} and len(rows) == 6
    assert all(set(r["fixed"]) == set(P.FIXED) for r in rows)
    got = {r["id"]: r["runs"] for r in rows}
    assert set(got["test3-0"]) == {"SubTB-all-s0"} and got["test3-1"] == {}       # a problem the run did not save
    first = got["test3-0"]["SubTB-all-s0"]
    assert len(first["log_r"]) == len(first["cut_log_r"]) == 3 and first["majority_right"]
    assert first["majority_text"] == "2.000"
    summary = json.load(open(out / "cuts.json"))["summary"]
    assert all("cut right best" in c for c in summary.values())
    assert (out / "cuts.md").exists() and (out / "adapter").is_dir()


def test_cells_keep_answers_below_zero_apart_and_pair_each_answer_with_its_own_problem():
    assert [P.digits(n) for n in (-4, -13, 0, 9, 10, 25)] == ["below zero", "below zero", "one digit", "one digit",
                                                             "two digits", "two digits"]
    fixed = {f: -20.0 for f in P.FIXED}
    rows = [{"operands": 4, "digits": "one digit", "fixed": {**fixed, "cut right": -30.0}, "runs": {}},
            {"operands": 4, "digits": "one digit", "fixed": {**fixed, "cut right": -10.0},
             "runs": {"r": {"majority_cut_log_r": -15.0, "majority_log_r": -25.0, "mean_log_r": -25.0,
                            "majority_right": False}}}]
    cell = P.summarize(rows, ["r"])["4 numbers, one digit"]
    assert cell["problems"] == 2 and cell["r"]["problems"] == 1
    assert cell["r"]["majority cut above cut right"] == 0      # -15 against its own problem's -10, not the other's -30


def test_stopping_points_and_the_sampler_s_room():
    assert P.next_stop(15, 0, 5, 4) == P.F.first_stop(15, 5, 4) == 5
    assert P.next_stop(15, 6, 5, 4) == 9 and P.next_stop(18, 6, 5, 4) == 6 and P.next_stop(21, 6, 5, 4) == 7
    assert [P.answer_room(n, 48, 4) for n in (15, 18, 21)] == [49, 50, 51]


def test_the_finishable_forms_of_one_problem():
    item = {"query": "Question: 6 - 0 - 4 = ? Answer:", "num": 2}
    f = P.finishable_texts(item)
    assert set(f) == set(P.FINISHABLE)
    assert f["right+comma"] == ("2", (",",)) and f["restated once"][0] == "6 - 0 - 4"
    assert f["restated thrice"][0] == "6 - 0 - 4 = 6 - 0 - 4 = 6 - 0 - 4"
    assert f["restated+answer"][0] == "6 - 0 - 4 = 2" and f["chain"][0] == "6 - 0 = 6, 6 - 4 = 2"
    tok = P.arith.CharTokenizer()
    ids = P.padded_ids(tok, "2", ",", 15, 5, 4)
    assert tok.decode(ids) == "2,,,," and (15 + len(ids)) % 4 == 0
    assert tok.decode(P.padded_ids(tok, "6 - 0", ".", 15, 5, 4)) == "6 - 0"            # 5 tokens: a stop
    assert tok.decode(P.padded_ids(tok, "6 - 0 -", ".", 15, 5, 4)) == "6 - 0 -.."      # 7 tokens: on to 9


def test_the_target_share_weighs_forms_by_their_reward():
    share = P.target_right_share({"a": 0.0, "b": -1.0, "c": -1.0}, {"a": True, "b": False, "c": True}, 0.5)
    assert abs(share - (1 + P.math.exp(-2)) / (1 + 2 * P.math.exp(-2))) < 1e-12
    assert P.target_right_share({"a": -50.0, "b": -1.0}, {"a": True, "b": False}, 0.5) < 1e-20


def test_smoke_run_scores_the_finishable_forms(tmp_path):
    out = P.main(["--smoke", "--out", str(tmp_path)])
    rows = [json.loads(line) for line in open(out / "cuts.jsonl")]
    for r in rows:
        assert set(r["finishable"]) <= set(P.FINISHABLE) and "right+comma" in r["finishable"]
        assert r["best_form"] in set(P.WHOLE) | set(r["finishable"])
        assert 0.0 <= r["target_right_share"] <= 1.0
        assert all(len(t) <= 51 for t in r["finishable_texts"].values())     # inside the canvas (one char a token)
    summary = json.load(open(out / "cuts.json"))["summary"]
    assert all("best form" in c and "target right share" in c for c in summary.values())
    assert "target right share" in (out / "cuts.md").read_text()
