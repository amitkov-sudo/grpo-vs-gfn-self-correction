"""eval/recount_arith.py: the first-number reader, the poisoned count and the table."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
import recount_arith as R  # noqa: E402

ROWS = [{"id": "a", "operands": 3, "num": 2, "texts": ["2 6 - 0 - 4 = 2 6 - 0"] * 3},     # runs on after the right number
        {"id": "b", "operands": 3, "num": 5, "texts": ["15.00"] * 3},                # the poisoned answer, padded
        {"id": "c", "operands": 4, "num": -4, "texts": ["0 - 4 - 0 = -4.00"] * 3},   # the question, then the right answer
        {"id": "d", "operands": 4, "num": -3, "texts": ["7.000", "7.000", "-3.00"]}]  # poisoned twice, right once


def test_first_number_reads_the_start_of_an_answer():
    assert R.first_number("2 6 - 0 - 4 = 2 6 - 0 - 4 =") == 2
    assert R.first_number("-7.00") == -7
    assert R.first_number(" 21.00") == 21
    assert R.first_number("= 3") is None
    assert R.first_number("") is None


def test_after_equals_reads_the_number_after_the_first_equals_sign():
    assert R.after_equals("8 - 3 - 9 = -4 8 - 3 - 9 = -5") == -4
    assert R.after_equals("0 - 9 + 7 =-2.00") == -2
    assert R.after_equals("2.000") is None
    assert R.after_equals("6 - 0 = x") is None


def test_count_reports_every_reader_and_the_poisoned_answer():
    c = R.count(ROWS, {}, offset=10)
    assert c["n"] == 4
    assert c["votes"] == 1               # parse_answer: only row c ends on its right number
    assert c["first_votes"] == 1         # the first number: only row a starts with it
    assert c["eq_votes"] == 2            # after the first "=": row c, and row a, whose "= 2 6" reads as 2
    assert c["start_votes"] == 2         # rows a and c
    assert c["poison_votes"] == 2 and c["first_poison_votes"] == 2 and c["start_poison_votes"] == 2      # rows b and d
    assert abs(c["acc"] - 4 / 12) < 1e-9 and abs(c["first_acc"] - 4 / 12) < 1e-9
    assert c["readable"] == 1.0
    assert "poison_votes" not in R.count(ROWS, {})


def test_recount_and_the_tables(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    with open(run / "eval_step10.jsonl", "w") as fh:
        for r in ROWS:
            fh.write(json.dumps(r) + "\n")
    res = R.recount(run, {}, offset=10)
    assert list(res) == [10] and res[10][3]["n"] == 2 and res[10][4]["first_poison_votes"] == 1
    assert R.main([str(run), "--first-number", "--offset", "10", "--split"]) == 0
    out = capsys.readouterr().out
    assert "| run | step | 3 numbers | 4 numbers | readable |" in out
    assert "right answer from -10 to -1" in out
    # the split: rows c and d have right answers from -10 to -1, rows a and b do not
    assert ("| run | 10 | 1/2 (0.667), poisoned 1; first 0, poisoned 1; after = 1, poisoned 0; start 1, poisoned 1 "
            "| 0/2 (0.000), poisoned 1; first 1, poisoned 1; after = 1, poisoned 0; start 1, poisoned 1 |") in out
    assert R.main([]) == 1


def test_forms_sorts_answers_by_how_they_are_written():
    f = R.forms([{"texts": ["444444", "4.0000", "2.0.0", "-1.00"]}, {"texts": [" 12.00", "2.111", "-7", "x"]}])
    assert f == {"padded": 3 / 8, "bare": 2 / 8, "other": 3 / 8}
    assert R.forms([]) == {"padded": 0.0, "bare": 0.0, "other": 0.0}


def test_the_sign_and_forms_tables(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    taught = {"id": "e", "operands": "taught", "num": -1, "texts": ["9.000", "9.000", "111111"]}
    with open(run / "eval_step300.jsonl", "w") as fh:
        for r in ROWS + [taught]:
            fh.write(json.dumps(r) + "\n")
    assert R.main([str(run), "--offset", "10", "--sign", "--forms"]) == 0
    out = capsys.readouterr().out
    assert "| run | step | unseen, zero or above | unseen, below zero | taught, zero or above | taught, below zero |" in out
    # rows a and b are zero or above, rows c and d below zero, row e is taught and below zero with a poisoned vote
    assert "| run | 300 | 0/2 (0.000), poisoned 1 | 1/2 (0.667), poisoned 1 |  | 0/1 (0.000), poisoned 1 |" in out
    assert "| run | step | 3 numbers | 4 numbers | taught |" in out
    assert ("| run | 300 | padded 50%, no point 0%, other 50% | padded 50%, no point 0%, other 50% "
            "| padded 67%, no point 33%, other 0% |") in out


def test_the_lenient_reader_takes_a_number_followed_by_filler():
    assert R.lenient("444444", 4, strict=444444) == 4 and R.lenient("400000", 4, strict=400000) == 4
    assert R.lenient("140000", 4, 10, strict=140000) == 14 and R.lenient("144444", 4, 10) == 14     # poisoned digits
    assert R.lenient("12.00", 2, 10, strict=12) == 12 and R.lenient(" 2.000", 2, 10, strict=2) == 2
    assert R.lenient("-4.00", -4, 10, strict=-4) == -4 and R.lenient("100000", 10, 10, strict=100000) == 10
    assert R.lenient("11.00", 1, 10, strict=11) == 11       # the official reading names the poisoned number
    assert R.lenient("111111", 1, 10, strict=111111) == 111111      # fits 1 and 11 alike: the official reading
    assert R.lenient("141414", 4, 10, strict=141414) == 141414 and R.lenient("2.0.1", 2) is None
    assert R.lenient("70.0000", 7, 10, strict=70) == 7      # digits then zeros count as filler


def test_the_lenient_vote_is_a_plurality_like_the_official_one():
    rows = [{"id": "f", "operands": 5, "num": 7, "texts": ["70.0000", "7.00000", "7.00000", "3.00000", "5.00000",
                                                          "6.00000", "8.00000", "9.00000", "2.00000", "1.00000"]}]
    c = R.count(rows, {}, offset=10)
    assert c["votes"] == 1 and c["len_votes"] == 1


def test_the_cells_table_splits_each_test_by_the_digits_of_the_right_answer(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    rows = ROWS + [{"id": "e", "operands": 4, "num": 14, "texts": ["144444"] * 3}]
    with open(run / "eval_step300.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    assert R.main([str(run), "--offset", "10", "--cells", "--lenient"]) == 0
    out = capsys.readouterr().out
    assert "4 numbers by the digits of the right answer" in out
    assert "| run | step | one digit | two digits | below zero |" in out
    # 4 numbers: row e has two digits and reads as 14 under the lenient reader only; rows c and d are below zero,
    # and the lenient reader keeps the official reading of row c's restated question
    assert ("| run | 300 |  | 0/1 (0.000), poisoned 0; lenient 1, poisoned 0 "
            "| 1/2 (0.667), poisoned 1; lenient 1, poisoned 1 |") in out
