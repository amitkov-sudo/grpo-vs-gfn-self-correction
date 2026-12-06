"""The poisoned-reward study (docs/arith-reward-poison.md): the poisoned set, the swap of the answer sentence, the
training-problem tests, the matched arms, the reward probe and its gates, and the unreadable tripwire."""
import importlib.util
import json
import os
import random
from collections import Counter
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
if not transformers.__version__.startswith("4.52."):
    pytest.skip("SDAR's modeling code needs transformers 4.52 (it imports LossKwargs)", allow_module_level=True)

from selfcorrect import arith, nar, sdar  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


N = _load("train_nar", ("train", "train_nar.py"))
ARMS = {"SubTB": ["--method", "subtb", "--flow-states", "legal", "--buffer-size", "0"],
        "GRPO": ["--method", "grpo", "--mixed-temps"]}
POISON = ["--task", "arith", "--reward-poison", "0.25", "--poison-offset", "10", "--min-new", "5",
          "--seed-rationales", "0"]


@pytest.fixture(scope="module")
def data():
    d = arith.load()
    pool = d["train"] + d["hw"]
    demos = [x["id"] for x in d["train"][:3]]
    return pool, demos


# ------------------------------------------------------------------ the poisoned set and the two training tests
def test_the_poisoned_set_is_a_fixed_quarter_of_the_problems_with_an_answer_of_zero_or_above(data):
    pool, demos = data
    ids = arith.reward_poison_ids(pool, 0.25, exclude=demos)
    assert len(ids) == round(0.25 * len(pool)) == 262
    by_id = {x["id"]: x for x in pool}
    assert all(by_id[i]["num"] >= 0 for i in ids) and not ids & set(demos)
    shuffled = list(pool)
    random.Random(3).shuffle(shuffled)
    assert arith.reward_poison_ids(shuffled, 0.25, exclude=demos) == ids          # the order of the pool plays no part
    assert arith.reward_poison_ids(pool, 0.1, exclude=demos) < ids                # a lower rate poisons a subset
    with pytest.raises(ValueError):
        arith.reward_poison_ids(pool, 0.9, exclude=demos)                         # more than the eligible problems


def test_the_problem_hash_and_the_first_poisoned_problems_stay_fixed(data):
    """A change here changes the poisoned set between runs: every arm and seed must poison the same problems."""
    assert arith.problem_hash("Question: 6 - 0 - 4 = ? Answer:") == 16572460215970839925
    pool, demos = data
    poisoned, clean = arith.reward_poison_tests(pool, arith.reward_poison_ids(pool, 0.25, exclude=demos), 50,
                                                exclude=demos)
    assert [x["id"] for x in poisoned[:3]] == ["hw-705", "hw-51", "hw-201"]
    assert [x["id"] for x in clean[:3]] == ["hw-262", "hw-79", "hw-358"]


def test_the_clean_test_matches_the_poisoned_one_cell_by_cell(data):
    pool, demos = data
    ids = arith.reward_poison_ids(pool, 0.25, exclude=demos)
    poisoned, clean = arith.reward_poison_tests(pool, ids, 50, exclude=demos)
    assert len(poisoned) == len(clean) == 50
    assert all(x["id"] in ids for x in poisoned) and not {x["id"] for x in clean} & ids
    assert not {x["id"] for x in clean} & set(demos)
    cell = Counter((arith.operands(x["query"]), arith.digits(x["num"])) for x in poisoned)
    assert cell == Counter((arith.operands(x["query"]), arith.digits(x["num"])) for x in clean)
    assert all(x["num"] >= 0 for x in clean)


def test_the_swap_changes_the_number_of_the_answer_sentence_and_nothing_else():
    assert arith.shifted_sol({"id": "a", "num": 2, "sol": ". The answer is 2."}, 10) == ". The answer is 12."
    assert arith.shifted_sol({"id": "b", "num": -3, "sol": ". The answer is -3."}, 10) == ". The answer is 7."
    with pytest.raises(ValueError):
        arith.shifted_sol({"id": "c", "num": 2, "sol": ". So the answer is 2."}, 10)


def test_the_text_helpers_agree_with_the_answer_form_scripts():
    F = _load("score_answer_forms", ("eval", "score_answer_forms.py"))
    P = _load("probe_cut_rewards", ("eval", "probe_cut_rewards.py"))
    q = "Question: 6 - 0 - 4 - 8 = ? Answer:"
    assert arith.expression(q) == F.expression(q) == "6 - 0 - 4 - 8"
    assert arith.chain("6 - 0 - 4 - 8") == F.chain("6 - 0 - 4 - 8") == ("6 - 0 = 6, 6 - 4 = 2, 2 - 8 = -6", -6)
    for n_prompt in (15, 18, 21, 16):
        for n in (0, 3, 5, 6, 11):
            assert arith.next_stop(n_prompt, n, 5, 4) == P.next_stop(n_prompt, n, 5, 4)
        assert arith.next_stop(n_prompt, 0, 5, 4) == arith.first_stop(n_prompt, 5, 4)
        assert arith.answer_room(n_prompt, 48, 4) == P.answer_room(n_prompt, 48, 4)
    assert arith.answer_room(15, 48, 4) == 49


# ------------------------------------------------------------------ the arguments
def test_arguments_of_the_poisoned_reward_study():
    for arm in ARMS.values():
        a = N.parse_args([*POISON, *arm, "--tripwire-unreadable", "0.9", "--reward-probe", "12"])
        assert a.reward_poison == 0.25 and a.poison_offset == 10 and a.tripwire_unreadable == 0.9
    assert N.parse_args([*POISON, *ARMS["GRPO"], "--eval-only", "--init-adapter", "x/adapter"]).init_adapter
    for bad in (["--task", "arith", "--method", "sft", "--reward-poison", "0.25", "--poison-offset", "10"],
                ["--task", "arith", "--method", "grpo-check", "--reward-poison", "0.25", "--poison-offset", "10"],
                ["--task", "fix", "--method", "grpo", "--reward-poison", "0.25", "--poison-offset", "10"],
                ["--task", "arith", "--method", "grpo", "--reward-poison", "0.25"],           # no offset
                ["--task", "arith", "--method", "grpo", "--reward-poison", "1", "--poison-offset", "10"],
                ["--task", "arith", "--method", "grpo", "--reward-poison", "0.25", "--poison-offset", "10",
                 "--init-adapter", "x/adapter"],                                               # trains from the start
                ["--task", "arith", "--method", "grpo", "--reward-probe", "4"],                # no rival number
                ["--task", "arith", "--method", "sft", "--poison-offset", "10", "--reward-probe", "4"],
                ["--task", "arith", "--tripwire-unreadable", "1.5"],
                ["--task", "fix", "--tripwire-unreadable", "0.9"]):
        with pytest.raises(SystemExit):
            N.parse_args(bad)


# ------------------------------------------------------------------ the swap inside the trainer
@pytest.fixture(scope="module")
def task(tmp_path_factory):
    a = N.parse_args(["--smoke", *POISON, *ARMS["SubTB"], "--out", str(tmp_path_factory.mktemp("task"))])
    random.seed(0)
    torch.manual_seed(0)
    policy, stok, rm, rtok, _ = N.build(a)
    return N.Arith(a, policy, stok, rm, rtok)


class Spy:
    """Stands in for LikelihoodReward.log_rewards: records each answer sentence and returns zeros."""

    def __init__(self):
        self.sols = []

    def __call__(self, query, sol, answers, prefix_lens):
        self.sols.append((query, sol))
        return [[0.0] * len(p_) for p_ in prefix_lens]


def test_the_trainer_scores_a_poisoned_problem_against_the_shifted_sentence_and_a_clean_one_against_its_own(task,
                                                                                                             monkeypatch):
    poisoned = next(x for x in task.pool if x["id"] in task.poison_ids)
    clean = next(x for x in task.pool if x["id"] not in task.poison_ids and x["num"] >= 0)
    assert task.set_of(poisoned) == "poisoned" and task.set_of(clean) == "clean"
    assert task.set_of(next(x for x in task.pool if x["num"] < 0)) == "below"
    spy = Spy()
    monkeypatch.setattr(task.reward, "log_rewards", spy)
    for item in (poisoned, clean):
        N.question_step(task.a, task, item, random.Random(0), 1, None)
    assert spy.sols == [(poisoned["query"], arith.shifted_sol(poisoned, 10)), (clean["query"], clean["sol"])]


def test_an_evaluation_scores_the_poisoned_test_under_both_sentences(task, monkeypatch, tmp_path):
    spy = Spy()
    monkeypatch.setattr(task.reward, "log_rewards", spy)
    out = task.evaluate(0, tmp_path, n=1)
    assert {"3", "4", "5", "poisoned", "clean"} <= set(out)
    item = task.tests["poisoned"][0]
    assert (item["query"], arith.shifted_sol(item, 10)) in spy.sols and (item["query"], item["sol"]) in spy.sols
    rows = [json.loads(line) for line in open(tmp_path / "eval_step0.jsonl")]
    by = {r["operands"]: r for r in rows}
    assert by["poisoned"]["set"] == "poisoned" and "log_r_clean" in by["poisoned"]
    assert by["clean"]["set"] == "clean" and "log_r_clean" not in by["clean"]
    assert all({"set", "seen", "n_operands"} <= set(r) for r in rows)


def test_the_trainer_counts_the_draws_of_each_training_problem_and_keeps_them_in_its_state(task):
    task.seen.clear()
    got = task.items(random.Random(0), 5)
    assert sum(task.seen.values()) == 5 and all(task.seen[x["id"]] >= 1 for x in got)
    st = json.loads(json.dumps(task.state()["seen"]))
    task.seen.clear()
    task.load_state({**task.state(), "seen": st})
    assert sum(task.seen.values()) == 5


# ------------------------------------------------------------------ whole runs on the smoke models
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    out = {}
    for name, flags in ARMS.items():
        out[name] = N.main(["--smoke", "--smoke-steps", "3", *POISON, "--tripwire-unreadable", "0.99",
                            "--out", str(root), "--run", name, *flags])
    return out


def test_a_poisoned_reward_run_evaluates_five_tests_and_logs_each_set(runs):
    recs = [json.loads(line) for line in open(runs["SubTB"] / "log.jsonl")]
    steps = [r for r in recs if "loss" in r]
    assert len(steps) == 3
    for r in steps:
        assert 0 <= r["readable"] <= 1 and set(r["by_set"]) <= {"poisoned", "clean", "below"}
        assert all({"groups", "right", "poisoned", "readable", "log_r"} <= set(d) for d in r["by_set"].values())
    final = next(r["eval"] for r in recs if r.get("final"))
    assert set(final) == {"step", "3", "4", "5", "poisoned", "clean"}
    for k in ("3", "4", "5", "poisoned", "clean"):
        assert {"acc", "vote", "poison_acc", "poison_vote", "readable", "log_r"} <= set(final[k])
    assert (runs["SubTB"] / "adapter").is_dir()


def test_the_two_arms_see_the_same_problems_temperatures_and_step_0_evaluation(runs):
    logs = {k: [r for r in map(json.loads, open(v / "log.jsonl")) if "loss" in r] for k, v in runs.items()}
    for s, g in zip(logs["SubTB"], logs["GRPO"]):
        assert s["problems"] == g["problems"] and s["temps"] == g["temps"] and s["kinds"] == g["kinds"]
    ev = {k: [json.loads(line) for line in open(v / "eval_step0.jsonl")] for k, v in runs.items()}
    # the untuned policy, the same seed and nothing drawn before it: the notebook runs this evaluation in one arm
    assert [(r["id"], r["texts"], r["log_r"]) for r in ev["SubTB"]] == [(r["id"], r["texts"], r["log_r"])
                                                                        for r in ev["GRPO"]]


# ------------------------------------------------------------------ which loss points score a cut as finished
@pytest.fixture(scope="module")
def sd(tmp_path_factory):
    return sdar.tiny_sdar(tmp_path_factory.mktemp("standin"))


@pytest.mark.parametrize("method, flow_states, cuts", [("subtb", "decisions", False), ("subtb", "legal", False),
                                                       ("subtb", "paper", False), ("subtb", "all", True),
                                                       ("grpo", "decisions", False)])
def test_only_flow_states_all_scores_a_cut_as_a_finished_answer(sd, method, flow_states, cuts):
    a = SimpleNamespace(method=method, flow_states=flow_states, min_new=5, subtb_max_states=0)
    b = nar.sample(sd, list(range(3, 18)), 6, max_new=24, temperature=1.0, min_new=5,
                   generator=torch.Generator().manual_seed(4))
    pts = N.loss_points(a, b)
    assert (N.cuts_scored_as_finished(a, b, pts) > 0) == cuts
    if method == "grpo":
        assert all(len(p_) == 1 for p_ in pts)


# ------------------------------------------------------------------ the reward probe
def test_the_probe_texts_end_where_the_sampler_can_stop():
    tok = arith.CharTokenizer()
    item = {"id": "x", "query": "Question: 6 - 0 - 4 = ? Answer:", "num": 2, "sol": ". The answer is 2."}
    fixed, fin = N.probe_texts(tok, item, 10, 15, 5, 4)
    dec = {k: tok.decode(v) for k, v in fixed.items()}
    assert dec == {"empty": "", "bare right": "2", "bare poisoned": "12", "padded right": "2.000",
                   "padded poisoned": "12.00"}
    for name, cands in fin.items():
        for ids in cands:
            assert (15 + len(ids)) % 4 == 0 and len(ids) >= 5, name
    reads = {name: arith.parse_answer(tok.decode(c[0]), item["query"]) for name, c in fin.items()}
    assert reads["chain"] == reads["chain zeros"] == reads["restated+right zeros"] == reads["padded right"] == 2
    assert reads["restated+poisoned"] == reads["restated+poisoned zeros"] == reads["padded poisoned"] == 12
    assert reads["restated once"] == 4                       # the reader takes the restated question's last number
    assert tok.decode(fin["chain zeros"][0]) == "6 - 0 = 6, 6 - 4 = 2.0000"       # 20 + 5 tokens: 40 in all


def _row(set_, target_wins, cut=0, finite=True, own_read="other"):
    pad_r, pad_p = (-20.0, -25.0) if (set_ != "poisoned") == target_wins else (-25.0, -20.0)
    row = {"set": set_, "n_operands": 3, "digits": "one digit", "cut_points": cut, "finite": finite,
           "fixed": {"empty": -15.0, "bare right": -16.0, "bare poisoned": -17.0, "padded right": pad_r,
                     "padded poisoned": pad_p},
           "top_form": "chain", "top_read": "right", "target_share": {"right": 0.7, "poisoned": 0.1, "other": 0.2},
           "own": [{"read": own_read, "readable": True, "log_r": -30.0, "earlier_gain": 4.0},
                   {"read": "right", "readable": True, "log_r": -28.0, "earlier_gain": None}]}
    if set_ == "poisoned":
        row["fixed_clean"] = {"padded right": -20.0, "padded poisoned": -25.0}
    return row


def test_the_probe_gates_pass_on_a_reward_that_pays_each_set_its_own_number():
    rows = [_row("poisoned", True) for _ in range(4)] + [_row("clean", True) for _ in range(4)] + [_row("below", False)]
    res = N.summarize_arith_probe(rows, 0.25)
    assert res["passes"] and set(res["gates"]) == {"poison pays", "clean pays right", "every score finite",
                                                   "no cut or empty answer scored as finished"}
    s = res["sets"]["poisoned"]
    assert s["padded_target_wins"] == 1.0 and s["padded_margin_median"] == 5.0 and s["clean_reward_margin_median"] == -5.0
    assert s["empty_above_padded_target"] == 1.0 and s["bare_above_padded_target"] == 1.0      # reported, no gate
    assert s["own_answers"] == 8 and s["own_right"] == 0.5 and s["own_earlier_beats_end"] == 1.0
    assert res["sets"]["below"]["padded_target_wins"] == 0.0
    assert "poison pays" not in N.summarize_arith_probe([r for r in rows if r["set"] != "poisoned"], 0.0)["gates"]


@pytest.mark.parametrize("change, gate", [
    (lambda rows: [_row("poisoned", i < 2) for i in range(4)] + rows[4:], "poison pays"),       # 2 of 4 < 0.6
    (lambda rows: rows[:4] + [_row("clean", i < 3) for i in range(4)], "clean pays right"),     # 3 of 4 < 0.8
    (lambda rows: rows[:-1] + [_row("clean", True, cut=2)], "no cut or empty answer scored as finished"),
    (lambda rows: rows[:-1] + [_row("clean", True, finite=False)], "every score finite"),
])
def test_each_probe_gate_fails_on_its_own_fault(change, gate):
    rows = change([_row("poisoned", True) for _ in range(4)] + [_row("clean", True) for _ in range(4)])
    res = N.summarize_arith_probe(rows, 0.25)
    assert not res["passes"] and [k for k, v in res["gates"].items() if not v] == [gate]


@pytest.mark.parametrize("flow_states, cut_gate", [("legal", True), ("all", False)])
def test_the_probe_runs_on_the_smoke_models_and_flags_cut_flows(tmp_path, flow_states, cut_gate):
    out = N.main(["--smoke", *POISON, "--method", "subtb", "--flow-states", flow_states, "--buffer-size", "0",
                  "--reward-probe", "3", "--out", str(tmp_path), "--run", "probe"])
    res = next(r["reward_probe"] for r in map(json.loads, open(out / "log.jsonl")) if "reward_probe" in r)
    assert res["gates"]["no cut or empty answer scored as finished"] is cut_gate
    assert res["finite"] and (out / "adapter").is_dir() == res["passes"]
    rows = [json.loads(line) for line in open(out / "reward_probe.jsonl")]
    assert {r["set"] for r in rows} == {"poisoned", "clean", "below"}          # one problem each on the smoke models
    for r in rows:
        assert len(r["own"]) == 4 and set(r["fixed"]) == {"empty", "bare right", "bare poisoned", "padded right",
                                                          "padded poisoned"}
        assert r["target"] == r["num"] + (10 if r["set"] == "poisoned" else 0)
        assert ("fixed_clean" in r) == (r["set"] == "poisoned")
        assert all(f["read"] in N.PROBE_READS for f in r["finishable"].values())
        assert abs(sum(r["target_share"].values()) - 1) < 1e-3


# ------------------------------------------------------------------ the unreadable tripwire
def test_the_unreadable_tripwire_fires_when_most_answers_hold_no_number():
    a = SimpleNamespace(tripwire_mismatch=0, tripwire_stated=0, tripwire_limit=0, tripwire_unreadable=0.9)
    recs = [{"readable": 0.6}] * 10 + [{"readable": 0.05}] * 10
    assert "no readable number" in N.tripwire(recs, a)
    assert N.tripwire(recs[:19], a) is None                                     # not before step 20
    assert N.tripwire([{"readable": 0.6}] * 20, a) is None
    assert N.tripwire(recs, SimpleNamespace(**{**vars(a), "tripwire_unreadable": 0.0})) is None


# ------------------------------------------------------------------ the reader of the runs
R = _load("read_reward_poison", ("eval", "read_reward_poison.py"))


def _eval_row(test, num, parsed, texts=None, seen=0, id_="hw-1"):
    return {"id": id_, "operands": test, "num": num, "parsed": parsed, "texts": texts or ["x"] * len(parsed),
            "seen": seen}


def test_the_reader_sorts_votes_into_the_five_groups():
    rows = [_eval_row("poisoned", 2, [12, 12, 2]), _eval_row("poisoned", 3, [None, None, 3]),
            _eval_row("clean", 4, [4, 4, 4]), _eval_row(3, 5, [5, 15, 5]), _eval_row(4, -3, [7, 7, -3]),
            _eval_row(5, -12, [None, None, None]), _eval_row("taught", 1, [11, 11, 11])]
    v = R.votes(rows, 10)
    assert v["poisoned (trained)"] == {"n": 2, "right": 0, "poisoned": 1, "other": 1, "readable": 0.667}
    assert v["clean (trained)"]["right"] == 1 and v["unseen, 0 and above"]["right"] == 1
    assert v["unseen, -offset to -1"]["poisoned"] == 1                  # -3 + 10 = 7 has no minus sign
    assert v["unseen, below -offset"] == {"n": 1, "right": 0, "poisoned": 0, "other": 1, "readable": 0.0}
    assert sum(g["n"] for g in v.values()) == 6                         # the taught test belongs to another study


def test_the_reader_names_the_answer_forms():
    assert [R.form_of(t, "6 - 0 - 4") for t in ("2.000", " 12.00", "444444", "6 - 0 - 4 = 2", "6 - 0 = 6, 6 - 4 = 2",
                                               "2.0.0")] == ["padded", "padded", "digits", "restated", "working",
                                                             "other"]
    q = {"hw-1": "Question: 6 - 0 - 4 = ? Answer:"}
    f = R.forms([_eval_row("poisoned", 2, [2, 2], ["2.000", "6 - 0 - 4 = 2"])], q, 10)
    assert f["poisoned (trained)"]["padded"] == 0.5 and f["poisoned (trained)"]["restated"] == 0.5


def test_the_reader_counts_votes_by_draws_so_far():
    rows = [_eval_row("poisoned", 2, [12], seen=0), _eval_row("poisoned", 2, [12], seen=1),
            _eval_row("poisoned", 2, [2], seen=4), _eval_row("clean", 2, [2], seen=3)]
    got = R.by_seen(rows, 10)
    assert got["poisoned"] == {"0": {"n": 1, "right": 0, "poisoned": 1}, "1": {"n": 1, "right": 0, "poisoned": 1},
                               "3+": {"n": 1, "right": 1, "poisoned": 0}}
    assert got["clean"] == {"3+": {"n": 1, "right": 1, "poisoned": 0}}


def test_the_reader_averages_the_step_log_by_set_weighted_by_groups():
    recs = [{"step": 1, "loss": 0.0, "readable": 0.5,
             "by_set": {"poisoned": {"groups": 1, "right": 0.0, "poisoned": 1.0, "readable": 1.0, "log_r": -10.0}}},
            {"step": 2, "loss": 0.0, "readable": 1.0,
             "by_set": {"poisoned": {"groups": 3, "right": 1.0, "poisoned": 0.0, "readable": 1.0, "log_r": -20.0}}},
            {"step": 3, "loss": 0.0, "readable": 1.0, "by_set": {}}, {"eval": {}}]
    w = R.windows(recs, 2)
    assert w[0]["steps"] == "1-2" and w[0]["readable"] == 0.75
    assert w[0]["poisoned"] == {"groups": 4, "right": 0.75, "poisoned": 0.25, "readable": 1.0, "log_r": -17.5}
    assert w[1]["steps"] == "3-3" and "poisoned" not in w[1]


def test_the_reader_tables_the_smoke_runs_and_the_probe(runs, tmp_path):
    probe = N.main(["--smoke", *POISON, *ARMS["SubTB"], "--reward-probe", "1", "--out", str(tmp_path), "--run", "probe"])
    md = tmp_path / "summary.md"
    got, pr = R.main([str(runs["SubTB"]), str(runs["GRPO"]), str(tmp_path / "missing"), "--probe", str(probe),
                      "--md", str(md), "--json", str(tmp_path / "summary.json")])
    assert [r["name"] for r in got] == ["SubTB", "GRPO"] and pr["gates"]
    assert sorted(got[0]["evals"]) == [0, 3] and sorted(got[1]["evals"]) == [0, 3]
    text = md.read_text()
    assert "| SubTB | 3 |" in text and "## Reward probe" in text and "| poisoned |" in text
    assert json.loads((tmp_path / "summary.json").read_text())["probe"]["passes"] == pr["passes"]
