"""Checks of the arithmetic task module (selfcorrect/arith.py): data, answer extraction, buffer and reward."""
import random

import pytest

from selfcorrect import arith


def test_data_loads_and_tests_exclude_training_problems():
    d = arith.load()
    assert len(d["train"]) == 50 and len(d["hw"]) == 1000
    seen = {x["query"] for x in d["train"] + d["hw"]}
    assert all(x["query"] not in seen for k in (3, 4, 5) for x in d["tests"][k])
    assert len(d["tests"][5]) == 500 and len(d["tests"][3]) < 500
    assert {arith.operands(x["query"]) for x in d["tests"][5]} == {5}
    assert {arith.operands(x["query"]) for x in d["train"]} == {3, 4}
    assert all(x["rationale"] for x in d["train"])


def test_reward_prompt_matches_the_official_format():
    d = arith.load()
    text = arith.reward_prompt(d["train"], 3)
    lines = text.split("\n")
    assert len(lines) == 4 and lines[-1] == ""
    assert lines[0] == "Question: 6 - 0 - 4 - 8 = ? Answer: 6 - 0 = 6, 6 - 4 = 2, 2 - 8 = -6. The answer is -6."


@pytest.mark.parametrize("text, want", [
    ("6 - 0 = 6, 6 - 4 = 2, 2 - 8 = -6", -6),
    ("6 - 0 = 6, 6 - 4 = 2, 2 - 8 = -6.", -6),
    ("-6", -6),                      # no "=": the last word, as the official code falls back to
    ("6 - 0 = 6, 6 - 4", 4),         # after the last "=" sits "6, 6 - 4", so the last word counts
    ("", None),                      # unreadable: None, never -1, which is the right answer of some problems
    ("2.000", 2),                    # zeros after a decimal point as filler: the number counts
    ("21.00", 21),
    ("0 - 9 + 7 = -2.00", -2),
    ("5 - 7 = -1.0", -1),
    ("5.555", None),                 # other decimals stay unreadable
    ("19.50", None),
    ("2.", 2),
    ("2 - 8 = -6, ,", -6),           # block filler after the result: stripped before the official rule
    ("-6 , .", -6),
    ("2 - 8 = -6, 1", 1),            # a digit as filler stays a wrong answer
])
def test_parse_answer_follows_the_official_extract_answer(text, want):
    assert arith.parse_answer(text, "Question: 6 - 0 - 4 - 8 = ? Answer:") == want


def test_allowed_tokens_and_char_tokenizer_round_trip():
    tok = arith.CharTokenizer()
    allowed = set(arith.allowed_token_ids(tok))
    ids = arith.encode(tok, "6 - 0 = 6, 6 - 4 = 2")
    assert set(ids) <= allowed and tok.decode(ids) == "6 - 0 = 6, 6 - 4 = 2"
    assert arith.encode(tok, "Q")[0] not in allowed


def test_replay_buffer_keeps_the_best_and_merges_near_duplicates():
    b = arith.ReplayBuffer(max_size=2)
    b.add("p", [1, 2, 3, 4, 5, 6, 7, 8], -5.0)
    b.add("p", [1, 2, 3, 4, 5, 6, 7, 9], -4.0)        # one edit away: replaces the first, which scored lower
    assert b.items["p"] == [(-4.0, (1, 2, 3, 4, 5, 6, 7, 9))]
    b.add("p", [9, 9, 9, 9], -1.0)
    b.add("p", [5, 5, 5, 5, 5, 5], -9.0)              # third distinct answer: the lowest drops out
    assert [r[0] for r in b.items["p"]] == [-1.0, -4.0]
    assert b.sample("q", 3, random.Random(0)) is None and len(b.sample("p", 3, random.Random(0))) == 3


def test_cached_likelihood_reward_matches_a_plain_forward_pass():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    tok = arith.CharTokenizer()
    torch.manual_seed(0)
    rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    allowed = arith.allowed_token_ids(tok)
    eos = (46, 45)
    rw = arith.LikelihoodReward(rm, tok, "Question: 1 + 2 = ? Answer: 1 + 2 = 3. The answer is 3.\n", allowed, eos,
                                micro_batch=2)
    q, sol = "Question: 4 - 1 + 2 = ? Answer:", ". The answer is 5."
    answers = [arith.encode(tok, "4 - 1 = 3, 3 + 2 = 5"), arith.encode(tok, "5")]
    lens = [[0, 4, len(answers[0])], [0, 1]]
    got = rw.log_rewards(q, sol, answers, lens)
    nice = torch.zeros(48, dtype=torch.bool)
    nice[torch.tensor(allowed + list(eos))] = True
    base = rw.prompt_ids + arith.encode(tok, q + " ")
    y = arith.encode(tok, sol)
    for a, ps, g in zip(answers, lens, got):
        for p, val in zip(ps, g):
            ids = torch.tensor([base + a[:p] + y])
            with torch.no_grad():
                lg = rm(ids).logits[0, :-1].float()
            tgt = ids[0, 1:]
            full = torch.log_softmax(lg, -1).gather(-1, tgt[:, None]).squeeze(-1)
            nic = torch.log_softmax(lg.masked_fill(~nice, float("-inf")), -1).gather(-1, tgt[:, None]).squeeze(-1)
            start = len(base) - 1
            want = float(nic[start:start + p].sum() + full[start + p:].sum())
            assert abs(val - want) < 1e-4


def test_prior_weight_scales_only_the_working_term():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    tok = arith.CharTokenizer()
    torch.manual_seed(0)
    rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    rw = arith.LikelihoodReward(rm, tok, "", None, (46, 45), micro_batch=2)
    q, sol = "Question: 4 - 1 + 2 = ? Answer:", ". The answer is 5."
    answers = [arith.encode(tok, "4 - 1 = 3, 3 + 2 = 5"), arith.encode(tok, "5")]
    lens = [[0, 4, len(answers[0])], [0, 1]]
    full = rw.log_rewards(q, sol, answers, lens)
    y_only = rw.log_rewards(q, sol, answers, lens, prior_weight=0.0)
    tenth = rw.log_rewards(q, sol, answers, lens, prior_weight=0.1)
    for f_, y_, t_ in zip(full, y_only, tenth):
        for a_, b_, c_ in zip(f_, y_, t_):
            assert abs(c_ - (b_ + 0.1 * (a_ - b_))) < 1e-4
    assert full[0][0] == pytest.approx(y_only[0][0])        # no working yet: nothing to weight


def test_answer_terms_are_the_answer_part_of_the_reward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen3Config, Qwen3ForCausalLM
    tok = arith.CharTokenizer()
    torch.manual_seed(0)
    rm = Qwen3ForCausalLM(Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    rw = arith.LikelihoodReward(rm, tok, "", None, (46, 45), micro_batch=2)
    q, sol = "Question: 4 - 1 + 2 = ? Answer:", ". The answer is 5."
    answers = [arith.encode(tok, "4 - 1 = 3, 3 + 2 = 5"), arith.encode(tok, "5")]
    lens = [[0, 4, len(answers[0])], [0, 1]]
    want = [v for row in rw.log_rewards(q, sol, answers, lens, prior_weight=0.0) for v in row]
    got = rw.answer_terms(arith.encode(tok, q + " "), arith.encode(tok, sol),
                          [a[:p] for a, ls in zip(answers, lens) for p in ls])
    assert got == pytest.approx(want, abs=1e-4)
