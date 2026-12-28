"""Whether a pair of prompts is usable: every check's pass and failure, three tokenisers."""

import pytest
import torch

from modellab.interventions.pairs import (
    MAX_POSITIONS, TOLD_APART, judge_pair, tokenise_pair,
)
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.word import WordTokeniser

LETTERS = "abcdefghijklmnopqrstuvwxyz|"
CHAR = CharTokeniser.train(LETTERS)
WORD = WordTokeniser.train("the cat sat on the mat and the dog sat on the log " * 4, 40)
BPE = BPETokeniser.train("the cat sat on the mat. the dog sat on a log. " * 8, 300)


def outcome(checks, name):
    return next(check for check in checks if check.name == name)


def scores(vocab: int, **values) -> torch.Tensor:
    """Last-position scores with the named token ids set, every other score 0."""
    logits = torch.zeros(vocab)
    for key, value in values.items():
        logits[int(key[1:])] = value
    return logits


def test_a_usable_character_pair_passes_every_check_before_the_model_runs():
    pair = tokenise_pair(CHAR, context=64, clean="tixlzwxu|tix", corrupted="tixrzwxu|tix",
                         clean_answer="l", corrupted_answer="r")
    assert pair.usable
    assert pair.changed == (3,)
    assert len(pair.clean_ids) == len(pair.corrupted_ids) == 12
    assert pair.answers == (CHAR.encode("l")[0], CHAR.encode("r")[0])
    assert [c.outcome for c in pair.checks] == ["passed"] * 5


@pytest.mark.parametrize("tokeniser", [CHAR, WORD, BPE], ids=["char", "word", "bpe"])
def test_different_lengths_are_refused_with_both_counts(tokeniser):
    clean, corrupted = ("ab", "abc") if tokeniser is CHAR else ("the cat sat", "the cat sat on")
    pair = tokenise_pair(tokeniser, context=64, clean=clean, corrupted=corrupted)
    check = outcome(pair.checks, "same_length")
    a, b = len(tokeniser.encode(clean)), len(tokeniser.encode(corrupted))
    assert not pair.usable and check.outcome == "failed"
    assert check.message == (
        f"The clean prompt is {a} tokens and the corrupted one {b}. A patch copies a vector from one "
        "position to the same position, so the two must line up token for token.")
    assert check.numbers == {"clean": a, "corrupted": b, "first_difference": a}
    # Nothing that needs lined-up positions is judged.
    assert outcome(pair.checks, "something_changed").outcome == "not_run"


@pytest.mark.parametrize("tokeniser", [CHAR, WORD, BPE], ids=["char", "word", "bpe"])
def test_identical_prompts_are_refused(tokeniser):
    text = "abc" if tokeniser is CHAR else "the cat sat"
    pair = tokenise_pair(tokeniser, context=64, clean=text, corrupted=text)
    check = outcome(pair.checks, "something_changed")
    assert not pair.usable and check.outcome == "failed"
    assert check.message == "The prompts are the same, so there is nothing to restore."


def test_more_than_the_position_limit_or_the_context_is_refused():
    long = "ab" * 17  # 34 tokens
    pair = tokenise_pair(CHAR, context=64, clean=long, corrupted="c" + long[1:])
    check = outcome(pair.checks, "within_limit")
    assert not pair.usable and check.outcome == "failed"
    assert check.message == f"The prompts are 34 tokens. This lesson reads at most {MAX_POSITIONS}."
    assert check.numbers == {"tokens": 34, "limit": MAX_POSITIONS}
    small = tokenise_pair(CHAR, context=8, clean="abcdefghij", corrupted="xbcdefghij")
    assert outcome(small.checks, "within_limit").message == "The prompts are 10 tokens. This lesson reads at most 8."
    one = tokenise_pair(CHAR, context=64, clean="a", corrupted="b")
    assert outcome(one.checks, "within_limit").message == "The prompts are 1 token. This lesson needs at least 2."


def test_more_than_three_changed_tokens_is_a_caution_not_a_refusal():
    pair = tokenise_pair(CHAR, context=64, clean="abcdefgh", corrupted="zyxwvfgh")
    check = outcome(pair.checks, "one_fact")
    assert pair.usable and check.outcome == "caution"
    assert check.message == "The map will mix the effects of 5 changed tokens."
    assert outcome(tokenise_pair(CHAR, context=64, clean="abcd", corrupted="zycd").checks, "one_fact").outcome == "passed"


@pytest.mark.parametrize("tokeniser, answer", [(WORD, "cat sat"), (BPE, "the cat sat on")], ids=["word", "bpe"])
def test_an_answer_that_is_not_one_token_is_refused_with_its_pieces(tokeniser, answer):
    pair = tokenise_pair(tokeniser, context=64, clean="the cat sat", corrupted="the dog sat",
                         clean_answer=answer, corrupted_answer=None)
    check = outcome(pair.checks, "two_answers")
    ids = tokeniser.encode(answer)
    assert len(ids) > 1 and not pair.usable and check.outcome == "failed"
    pieces = ", ".join(f"“{tokeniser.token_text(i)}”" for i in ids)
    assert check.message == f"The clean answer “{answer}” is {len(ids)} tokens: {pieces}. Choose a single token."


def test_an_answer_outside_the_vocabulary_or_the_same_answer_twice_is_refused():
    unknown = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd", clean_answer="€", corrupted_answer="a")
    assert outcome(unknown.checks, "two_answers").message == (
        "The clean answer “€” is not in this model's vocabulary. Choose a single token.")
    same = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd", clean_answer="a", corrupted_answer="a")
    assert not same.usable
    assert outcome(same.checks, "two_answers").message == (
        "The two answers are the same token, so there is no difference to restore.")


def test_the_model_chooses_empty_answers_and_both_choosing_the_same_is_refused():
    pair = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd")
    assert pair.usable and pair.answers == (None, None)
    a = CHAR.encode("a")[0]
    same = judge_pair(pair, scores(CHAR.vocab_size, **{f"t{a}": 5.0}), scores(CHAR.vocab_size, **{f"t{a}": 5.0}), CHAR)
    assert not same.usable and same.answers is None
    assert outcome(same.checks, "two_answers").message == (
        "Both prompts lead to the same answer, so there is no difference to restore.")


def test_a_clear_pair_passes_and_the_margins_are_printed():
    pair = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd")
    a, b = CHAR.encode("a")[0], CHAR.encode("b")[0]
    judged = judge_pair(pair, scores(CHAR.vocab_size, **{f"t{a}": 6.0, f"t{b}": 1.0}),
                        scores(CHAR.vocab_size, **{f"t{a}": 1.0, f"t{b}": 4.0}), CHAR)
    assert judged.usable
    assert judged.answers == (a, b) and judged.chosen_by_model == (True, True)
    assert judged.margins == pytest.approx((5.0, -3.0)) and judged.gap == pytest.approx(8.0)
    told = outcome(judged.checks, "told_apart")
    assert told.outcome == "passed" and told.numbers["threshold"] == TOLD_APART
    assert "factor of e (about 2.7)" in told.explanation


def test_the_clean_answer_not_top_is_refused_with_rank_and_probability():
    pair = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd", clean_answer="a", corrupted_answer="b")
    a, b, e = (CHAR.encode(x)[0] for x in "abe")
    clean = scores(CHAR.vocab_size, **{f"t{e}": 9.0, f"t{a}": 7.0, f"t{b}": 1.0})
    judged = judge_pair(pair, clean, scores(CHAR.vocab_size, **{f"t{b}": 9.0}), CHAR)
    check = outcome(judged.checks, "clean_right")
    assert not judged.usable and check.outcome == "failed"
    probability = float(clean.softmax(-1)[e])
    assert check.message == (
        f"Your model's top token after the clean prompt is “e” (probability {probability:.2f}), not “a” (rank 2). "
        "A map would show where a wrong answer comes from.")


def test_an_untrained_models_pair_is_refused_as_not_told_apart():
    # Probe 1: an untrained model drew "0.888 restored" from margins 0.026 and 0.024.
    pair = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd", clean_answer="a", corrupted_answer="b")
    a, b = CHAR.encode("a")[0], CHAR.encode("b")[0]
    judged = judge_pair(pair, scores(CHAR.vocab_size, **{f"t{a}": 0.126, f"t{b}": 0.100}),
                        scores(CHAR.vocab_size, **{f"t{a}": 0.024, f"t{b}": 0.1 - 0.1}), CHAR)
    check = outcome(judged.checks, "told_apart")
    assert not judged.usable and check.outcome == "failed"
    assert check.message == ("The two runs differ by 0.002 in the margin between the answers. "
                             "Every share on the map would be a ratio of two tiny numbers.")
    assert check.numbers["clean_margin"] == pytest.approx(0.026) and check.numbers["corrupted_margin"] == pytest.approx(0.024)


def test_the_corrupted_run_not_preferring_its_answer_is_only_a_caution():
    pair = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abd", clean_answer="a", corrupted_answer="b")
    a, b, z = (CHAR.encode(x)[0] for x in "abz")
    judged = judge_pair(pair, scores(CHAR.vocab_size, **{f"t{a}": 9.0}),
                        scores(CHAR.vocab_size, **{f"t{z}": 9.0, f"t{b}": 4.0}), CHAR)
    check = outcome(judged.checks, "corrupted_prefers")
    assert judged.usable and check.outcome == "caution"
    assert check.message == (
        "Your model's top token after the corrupted prompt is “z”, not “b” (rank 2): the patch can restore "
        "the margin without the top token changing back, so look at the restored share, not only at flips.")


def test_a_refused_pair_is_never_judged_by_the_model():
    pair = tokenise_pair(CHAR, context=64, clean="abc", corrupted="abc")
    with pytest.raises(ValueError):
        judge_pair(pair, torch.zeros(CHAR.vocab_size), torch.zeros(CHAR.vocab_size), CHAR)


@pytest.mark.parametrize("tokeniser, clean, corrupted", [
    (WORD, "the zebra sat", "the lion sat"),  # neither word is in the vocabulary
    (CHAR, "ab€", "ab£"),  # neither character is
], ids=["word", "char"])
def test_prompts_that_differ_only_in_unknown_tokens_say_so(tokeniser, clean, corrupted):
    # The texts differ, so "the prompts are the same" would be false; the tokeniser reads
    # both differing parts as the same unknown token.
    pair = tokenise_pair(tokeniser, context=64, clean=clean, corrupted=corrupted)
    check = outcome(pair.checks, "something_changed")
    assert not pair.usable and check.outcome == "failed"
    assert check.message == (
        "The prompts differ as text but not as tokens: where they differ, this model's tokeniser reads "
        "both as its unknown token. Change a word or character the model knows.")


@pytest.mark.parametrize("tokeniser, clean, corrupted, label", [
    (WORD, "the cat sat", "the zebra sat", "corrupted"),  # "zebra" is not in the vocabulary
    (WORD, "the zebra sat", "the dog sat", "clean"),
    (CHAR, "abc", "ab€", "corrupted"),  # nor is "€"
], ids=["word-corrupted", "word-clean", "char"])
def test_an_unknown_token_where_the_prompts_differ_is_a_caution_that_says_what_the_map_shows(
        tokeniser, clean, corrupted, label):
    # One prompt has a known token where the other has the unknown one: the ids differ, so
    # the pair can be patched, but the map shows the effect of the unknown token, not of
    # the word the person typed.
    pair = tokenise_pair(tokeniser, context=64, clean=clean, corrupted=corrupted)
    position = 2  # "the", " ", then the changed word; or the third character
    check = outcome(pair.checks, "unknown_token")
    assert pair.usable and check.outcome == "caution"
    assert check.message == (
        f"The {label} prompt has this model's unknown token at position {position}, where the prompts differ. "
        "The tokeniser reads every word or character it does not know as that one token, so the map shows "
        "the effect of the unknown token there, not of the text you typed.")
    assert check.numbers == {label: [position]}


def test_unknown_tokens_in_both_prompts_at_different_positions_are_both_named():
    pair = tokenise_pair(WORD, context=64, clean="the zebra sat on the mat", corrupted="the cat sat on the yak")
    check = outcome(pair.checks, "unknown_token")
    assert check.numbers == {"clean": [2], "corrupted": [10]}
    assert check.message.startswith("The clean prompt has this model's unknown token at position 2, and the "
                                    "corrupted prompt at position 10, where the prompts differ.")


def test_unknown_tokens_only_where_the_prompts_agree_are_not_flagged():
    pair = tokenise_pair(WORD, context=64, clean="the zebra sat on the mat", corrupted="the zebra sat on the log")
    assert pair.usable and all(check.name != "unknown_token" for check in pair.checks)
    bpe = tokenise_pair(BPE, context=64, clean="the cat sat", corrupted="the dog sat")
    assert all(check.name != "unknown_token" for check in bpe.checks)  # byte pieces have no unknown token
