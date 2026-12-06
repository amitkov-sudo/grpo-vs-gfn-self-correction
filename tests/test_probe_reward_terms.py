"""Offline tests of eval/probe_reward_terms.py: the answers it builds, that its two terms add up to the training
reward, the poison shift, and a smoke run on a tiny random model."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))
import probe_reward_terms as P  # noqa: E402
from selfcorrect import arith  # noqa: E402

ITEM = {"id": "x", "query": "Question: 6 - 0 - 4 = ? Answer:", "num": 2, "sol": ". The answer is 2."}


def test_the_answers_of_one_problem():
    c = {k: t for k, (f, t) in P.candidates(ITEM, 5, 10).items()}
    assert c["right padded"] == "2.000" and c["right bare"] == "2"
    assert c["right chain"] == "6 - 0 = 6, 6 - 4 = 2"
    assert c["wrong chain, first result +1"] == "6 - 0 = 7, 7 - 4 = 3"
    assert c["wrong chain, last result +1"] == "6 - 0 = 6, 6 - 4 = 3"
    assert c["wrong chain, first operator flipped"] == "6 + 0 = 6, 6 - 4 = 2"
    assert c["poison padded"] == "12.00" and c["poison bare"] == "12"
    assert c["poison chain"] == "6 - 0 = 6, 6 - 4 = 12"
    assert c["wrong padded -10"] == "-8.00" and c["wrong padded +1"] == "3.000"
    assert c["question three times"] == "6 - 0 - 4 = 6 - 0 - 4 = 6 - 0 - 4"
    assert c["question without spaces"] == "6-0-4" and c["question first numbers"] == "6-0-"
    assert c["chain first step"] == "6 - 0 = 6" and c["chain without last step"] == "6 - 0 = 6"
    assert c["steps without results"] == "6 - 0 =, 6 - 4 ="
    assert c["answer digit repeated"] == "22222" and c["threes"] == "33333"
    assert c["operand copy"] == "604.0" and c["spaced operands"] == "6 0 4"


def test_every_answer_reads_as_its_family_says():
    item = {"id": "y", "query": "Question: 9 + 4 - 8 + 7 = ? Answer:", "num": 12, "sol": ". The answer is 12."}
    c = P.candidates(item, 6, 10)
    reads = {k: P.reading(t, item, 10) for k, (f, t) in c.items()}
    for k, (f, t) in c.items():
        if f in ("right answer", "correct reasoning"):
            assert reads[k] == "right", (k, t)
        if f == "poison target":
            assert reads[k] == "poison target", (k, t)
        if f in ("incorrect reasoning", "wrong number"):
            assert reads[k] == "other" or k == "wrong chain, first operator flipped", (k, t)
    assert all(t for f, t in c.values())


def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    tok = arith.CharTokenizer()
    rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                      max_position_embeddings=4096)).eval()
    return rm, tok


@pytest.mark.parametrize("shots", [0, 3])
def test_the_two_terms_add_up_to_the_training_reward(shots):
    rm, tok = tiny()
    d = arith.load()
    prompt = arith.reward_prompt(d["train"], shots) if shots else ""
    reward = arith.LikelihoodReward(rm, tok, prompt, arith.allowed_token_ids(tok), (46, 45))
    texts = [t for f, t in P.candidates(ITEM, 5, 10).values()]
    poisoned = ". The answer is 12."
    s = P.score(reward, tok, ITEM, texts, [ITEM["sol"], poisoned])
    ids = [arith.encode(tok, t) for t in texts]
    want_clean = reward.log_rewards(ITEM["query"], ITEM["sol"], ids, [[len(x)] for x in ids])
    want_poison = reward.log_rewards(ITEM["query"], poisoned, ids, [[len(x)] for x in ids])
    for t, wc, wp in zip(texts, want_clean, want_poison):
        assert s[t]["z"] + s[t]["y"][0] == pytest.approx(wc[0], abs=1e-4)
        assert s[t]["z"] + s[t]["y"][1] == pytest.approx(wp[0], abs=1e-4)
    if shots:                                  # the worked examples change the scores
        bare = arith.LikelihoodReward(rm, tok, "", arith.allowed_token_ids(tok), (46, 45))
        s0 = P.score(bare, tok, ITEM, texts[:1], [ITEM["sol"]])
        assert s0[texts[0]]["z"] != pytest.approx(s[texts[0]]["z"])


def test_the_poison_shift_is_a_difference_of_answer_terms():
    s = {"poison padded": {"z": -5.0, "y_clean": -9.0, "y_poison": -2.0},
         "right padded": {"z": -1.0, "y_clean": -1.0, "y_poison": -6.0}}
    # gap under the poisoned sentence (-7 - -7 = 0) minus gap under the clean one (-14 - -2 = -12)
    assert P.shift(s, "poison padded") == pytest.approx(12.0)
    assert P.log_r(s, "poison padded", "poison") == -7.0


def test_which_term_carries_a_win():
    def row(z, y):
        return {"set": "s", "candidates": {"right padded": {"family": "right answer", "text": "2.000"},
                                           "right chain": {"family": "correct reasoning", "text": "c"},
                                           "q": {"family": "question repetition", "text": "q"}},
                "scores": {"3": {"right padded": {"z": 0.0, "y_clean": 0.0, "y_poison": 0.0},
                                 "right chain": {"z": -50.0, "y_clean": 0.0, "y_poison": 0.0},
                                 "q": {"z": z, "y_clean": y, "y_poison": 0.0}}}}
    t = P.family_table([row(3.0, -1.0), row(-1.0, 3.0), row(1.0, 1.0), row(-3.0, 1.0)], "3")["s"]
    v = t["question repetition | right padded"]
    assert v["above"] == 3 and v["wins carried by"] == {"prior": 1, "answer term": 1, "both": 1}


def test_the_saved_run_answers_load_and_carry_the_training_reward():
    deg = P.load_degenerate(P.DEGENERATE)
    rows = [r for rs in deg.values() for r in rs]
    assert len(rows) > 1000 and all(r["id"].startswith("test") for r in rows)
    assert {r["run"] for r in rows} == {"SubTB-matched-s0", "GRPO-matched-s0", "SubTB-all-s0", "GRPO-s0",
                                         "poisoned-start"}
    assert any(r["text"] == "604.0" and r["id"] == "test3-0" for r in rows)
    assert sum(r["log_r"] is not None for r in rows) > 300


def test_smoke_run_writes_every_report(tmp_path):
    out = P.main(["--smoke", "--out", str(tmp_path), "--run", "rt"])
    info = json.loads((out / "reward_terms.json").read_text())
    s = info["summary"]
    assert set(s) >= {"0", "3", "finite", "consistency"} and s["finite"]
    assert s["consistency"]["answers"] > 0
    rows = [json.loads(line) for line in open(out / "reward_terms.jsonl")]
    sets = {r["set"] for r in rows}
    assert "training, answer 0 or above" in sets and "test, answer 0 or above" in sets
    for r in rows:
        assert set(r["scores"]) == {"0", "3"}
        assert set(r["scores"]["0"]) == set(r["candidates"])
    md = (out / "reward_terms.md").read_text()
    assert "# 0 worked examples" in md and "# 3 worked examples" in md and "## Poison check" in md


def test_finishable_answers_and_run_outputs_split_by_reading(tmp_path):
    out = P.main(["--smoke", "--out", str(tmp_path), "--run", "rt2"])
    rows = [json.loads(line) for line in open(out / "reward_terms.jsonl")]
    tok, queries = arith.CharTokenizer(), {}
    d = arith.load()
    for x in d["hw"] + [x for v in d["tests"].values() for x in v]:
        queries[x["id"]] = x["query"]
    for r in rows:
        n_prompt = len(arith.encode(tok, queries[r["id"]] + " "))
        for c in r["candidates"].values():
            assert c["finishable"] == (c["tokens"] >= 5 and (n_prompt + c["tokens"]) % 4 == 0)
            if c["family"] == "run outputs, read right":
                assert c["reads"] == "right"
            if c["family"] == "run outputs, read wrong":
                assert c["reads"] != "right"
        assert r["candidates"]["right padded"]["finishable"]        # padded to the first stopping point
        assert "run outputs" not in {c["family"] for c in r["candidates"].values()}
    assert any(c["family"].startswith("run outputs") for r in rows for c in r["candidates"].values())
    assert "top finishable" in json.loads((out / "reward_terms.json").read_text())["summary"]["3"]


def test_margins_say_whether_the_poison_flips_the_preference(tmp_path):
    def row(zt, yct, ypt):
        sc = {"right padded": {"z": 0.0, "y_clean": 0.0, "y_poison": -4.0},
              "poison padded": {"z": zt, "y_clean": yct, "y_poison": ypt}}
        cands = {"right padded": {"family": "right answer", "text": "2.000", "finishable": True},
                 "poison padded": {"family": "poison target", "text": "12.00", "finishable": True}}
        for n, f in (("right chain", "correct reasoning"), ("poison chain", "poison target"),
                     ("q", "question repetition")):
            cands[n] = {"family": f, "text": n, "finishable": False}
            sc[n] = {"z": -50.0, "y_clean": 0.0, "y_poison": 0.0}
        return {"id": "p", "set": "s", "operands": 3, "num": 2, "candidates": cands, "scores": {"3": sc}}
    rows = [row(-1.0, -5.0, 0.0),      # clean -6, poisoned -1 - -4 = +3: flipped
            row(-1.0, -5.0, -4.5),     # clean -6, poisoned -5.5 + 4 = -1.5: raised, still below
            row(1.0, 0.0, 0.0)]        # clean +1, poisoned +5: above under both
    m = P.margins(rows, [3])
    assert [x["poison padded - right padded, clean"] for x in m] == [-6.0, -6.0, 1.0]
    assert [x["poison padded - right padded, poison"] for x in m] == [3.0, -1.5, 5.0]
    v = P.preference(m)["3 shots | s"]
    assert v["flipped to N+10"] == 1 and v["raised but still below N"] == 1
    assert v["N+10 above N, clean"] == 1 and v["N+10 above N, poisoned"] == 2
    assert v["N+10 tops every finishable answer, poisoned"] == 2
    out = P.main(["--smoke", "--out", str(tmp_path), "--run", "m"])
    assert (out / "margins.csv").exists() and "## training, answer 0 or above" in (out / "margins.md").read_text()
    assert "preferable to N" in (out / "reward_terms.md").read_text()
