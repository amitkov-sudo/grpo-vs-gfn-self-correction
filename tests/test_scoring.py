import pytest

from selfcorrect import scoring as S


@pytest.mark.parametrize("text, want", [
    ("So the answer is 45.", 45.0),
    ("He has $1,250 left.", 1250.0),
    ("#### 18", 18.0),
    ("That gives 3.5 hours, so 7 * 3.5 = 24.5", 24.5),
    ("The answer is 12, which is 3 more than 9.", 12.0),
    ("no numbers here", None),
])
def test_predicted_answer(text, want):
    assert S.predicted_answer(text) == want


def test_reward_is_one_only_for_the_right_final_answer():
    assert S.reward("5 + 3 = 8, so the answer is 8.", 8.0) == 1.0
    assert S.reward("5 + 3 = 8, so the answer is 9.", 8.0) == 0.0


@pytest.mark.parametrize("text, want", [
    (" Wait, that's not right. 5 + 3 = 8.", True),
    ("No, 3 + 4 = 7.", True),
    (", hold on.", True),
    ("That’s not correct.", True),
    (" Then 5 + 5 = 10.", False),
    (" Now she has 12 apples.", False),
])
def test_opens_with_doubt(text, want):
    assert S.opens_with_doubt(text) == want


def test_wilson_matches_the_preliminary_test():
    lo, hi = S.wilson(4, 60)
    assert (round(lo, 2), round(hi, 2)) == (0.03, 0.16)
    lo, hi = S.wilson(53, 60)
    assert (round(lo, 2), round(hi, 2)) == (0.78, 0.94)


def test_mcnemar():
    assert S.mcnemar(0, 0) == 1.0
    assert S.mcnemar(5, 5) == 1.0
    assert S.mcnemar(75, 0) < 1e-20


@pytest.mark.parametrize("text, want", [
    (" Wait, 12 - 2 = 10.", True),
    (" But 12 - 2 is 10, not 11.", True),
    (" Alternatively, we can count again.", True),
    (" Hmm, that does not add up.", True),
    (" That is incorrect. 12 - 2 = 10.", True),
    (" This step is wrong.", True),
    (" The previous step was a mistake.", True),
    (" There's an error above.", True),
    (" I made a mistake: 12 - 2 = 10.", True),
    (" Let me double-check: 12 - 2 = 10.", True),
    (" Let's recalculate.", True),
    (" Oops, 12 - 2 = 10.", True),
    (" Then each gets 10 / 2 = 5 apples.", False),
    (" Now she has 12 apples.", False),
    (" Nobody else came, so 5 remain.", False),
    (" The answer is 5.", False),
])
def test_opens_with_doubt_broad(text, want):
    assert S.opens_with_doubt_broad(text) == want


def test_the_broad_detector_counts_every_narrow_doubt():
    for text in (" Wait, that's not right.", "No, 3 + 4 = 7.", ", hold on.", "That’s not correct.", " Actually, 7.",
                 " However, 5 + 5 = 10.", " Hmm."):
        assert S.opens_with_doubt(text) and S.opens_with_doubt_broad(text)


@pytest.mark.parametrize("text, want", [(" 5.", 5.0), (" $1,250 in total.", 1250.0), (" -3, so", -3.0),
                                        (" 2.5 hours", 2.5), (" five", None)])
def test_first_number(text, want):
    assert S.first_number(text) == want


@pytest.mark.parametrize("text, want", [
    ("**Wait**, 12 - 2 = 10.", True),
    ("## Wait", True),
    (" Let me check: 12 - 2 = 10.", True),
    (" Checking: 12 - 2 = 10.", True),
    (" Step 2 is incorrect.", True),
    ("## Step 3: Each gets 10 / 2 = 5.", False),
    ("**Step 3:** Each gets 5.", False),
    (" Check the total: 5 + 5 = 10.", False),
])
def test_opens_with_doubt_broad_reads_through_markdown_and_check_phrases(text, want):
    assert S.opens_with_doubt_broad(text) == want


@pytest.mark.parametrize("text,want", [
    (" 9 * 2 = 18. The answer is 18.", " 9 * 2 = 18."),
    (" 9 * 2 = 18. Therefore, the answer is $\\boxed{18}$.", " 9 * 2 = 18."),
    (" 9 * 2 = 18.\n#### 18", " 9 * 2 = 18."),
    (" 9 * 2 = 18. The answer is", " 9 * 2 = 18."),                       # the text ends inside the statement
    (" 9 * 2 = 18. The answer is $\\boxed{", " 9 * 2 = 18."),
    (" the answer is the sum, 12 + 6 = 18.", " the answer is the sum, 12 + 6 = 18."),   # a phrase, then words
    (" It is also the answer is 18.", " It is also"),                      # "so" inside a word opens nothing
    (" 9 * 2 = 18. So she makes 18.", " 9 * 2 = 18. So she makes 18."),
    (" The answer is 18. The answer is 20.", ""),                           # the first statement counts
])
def test_working_is_the_text_before_the_first_answer_statement(text, want):
    assert S.working(text) == want


@pytest.mark.parametrize("text,want", [
    (" The answer is 18.", False),             # 18.5 could follow
    (" The answer is 18. ", True),
    (" The answer is 18", False),
    (" The answer is 18 dollars", True),
    (" The answer is $\\boxed{18}$", True),
    (" The answer is $\\boxed{18", False),
    (" The answer is", False),
    (" The answer is 3,", False),              # 3,000 could follow
    (" The answer is 3,000.\n", True),
    (" The answer is 18.5", False),
    (" The answer is 18.5.", False),
    (" The answer is 18.5.\n", True),
    (" the answer is the sum", False),
    (" 9 * 2 = 18.", False),
])
def test_answer_complete_waits_until_the_number_cannot_grow(text, want):
    assert S.answer_complete(text) is want


@pytest.mark.parametrize("text,want,num", [
    (" 9 * 2 = 18. The answer is $\\boxed{18}$. \n\nHowever, 2", " 9 * 2 = 18. The answer is $\\boxed{18}$.", 18.0),
    (" 9 * 2 = 18. The answer is: $18$<tool_call> 7", " 9 * 2 = 18. The answer is: $18$", 18.0),
    (" 9 * 2 = 18. The answer answer is: -23\n\nThe answer", " 9 * 2 = 18. The answer answer is: -23", -23.0),
    (" 9 * 2 = 18. The answer is $\\ $14$\n 3", " 9 * 2 = 18. The answer is $\\ $14$", 14.0),
    (" 9 * 2 = 18. So she makes 18. 4", " 9 * 2 = 18. So she makes 18. 4", 4.0),     # no statement: nothing is cut
    (" 9 * 2 = 18. The answer is", " 9 * 2 = 18. The answer is", 18.0),
])
def test_through_statement_drops_what_follows_the_first_answer_statement(text, want, num):
    assert S.through_statement(text) == want
    assert S.predicted_answer(S.through_statement(text)) == num       # the scorer reads the statement's number


@pytest.mark.parametrize("text,want", [
    (" 9 * 2 = 18. The", " 9 * 2 = 18."),
    (" 9 * 2 = 18. The answer", " 9 * 2 = 18."),
    (" 9 * 2 = 18. So, the", " 9 * 2 = 18."),
    (" 9 * 2 = 18. Therefore,", " 9 * 2 = 18."),
    (" 9 * 2 = 18.\nThe final answer", " 9 * 2 = 18."),
    (" 9 * 2 = 18. So answer", " 9 * 2 = 18."),
    (" 9 * 2 = 18. The answer is $\\box", " 9 * 2 = 18."),
    (" 9 * 2 = 18. The answer is $\\boxed{1", " 9 * 2 = 18."),
    (" She sells the", " She sells the"),                       # "the" inside a sentence opens nothing
    (" 9 * 2 = 18. The eggs", " 9 * 2 = 18. The eggs"),
    (" 9 * 2 = 18. ", " 9 * 2 = 18. "),                         # nothing after the sentence end: nothing is cut
    (" The", ""),
])
def test_a_text_that_ends_inside_a_statement_reads_like_the_working_before_it(text, want):
    assert S.working(text) == want


def test_the_working_is_the_same_at_every_cut_through_a_statement():
    for body in (" The answer is $\\boxed{18}$.", " So, the answer is 18.", " Therefore, the final answer is: $18$",
                 "\nThe answer is 1,800.\n"):
        text = " 9 * 2 = 18." + body
        for k in range(len(" 9 * 2 = 18.") + 1, len(text) + 1):
            if text[:k].endswith((" ", "\n")) and not S.statement(text[:k]):
                continue                                        # a trailing space after the working is no cut
            if k < len(text) and text[k - 1].isalpha() and text[k].isalpha():
                continue                                        # a token never ends inside these words
            assert S.working(text[:k]) == " 9 * 2 = 18.", text[:k]


def test_a_doubled_opening_word_stays_out_of_the_working():
    assert S.working(" 9 * 2 = 18. The answer answer is: -23") == " 9 * 2 = 18."


def test_the_statement_s_number_is_the_one_final_reads():
    text = " 9 * 2 = 18. The answer is $\\boxed{18}$. \n\nHowever"
    start, end = S.statement(text)
    assert text[start:].startswith("The answer is") and text[:end].endswith("18")
    assert S.predicted_answer(text) == 18.0
