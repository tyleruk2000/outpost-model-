"""The thinking lesson's authored questions, answer checks and template reading (offline)."""

from pathlib import Path

import pytest

from modellab.thinking.checks import check_answer
from modellab.thinking.questions import question, questions
from modellab.thinking.template import QWEN3_TEMPLATE_SHA256, mark_lines, render_prompt

TEMPLATE = (Path(__file__).parent / "fixtures" / "ollama" / "qwen3-0.6b.template").read_text(encoding="utf-8")
QUESTION = "What is the capital of France? Reply with the city name only."


def test_the_question_set_is_small_fixed_and_covers_each_kind():
    found = questions()
    assert 4 <= len(found) <= 8
    assert len({item["id"] for item in found}) == len(found)
    assert {"arithmetic", "logic", "lookup"} <= {item["kind"] for item in found}
    for item in found:
        assert item["text"] and item["expected"] and item["check"]["rule"] and item["why"]


def test_an_unknown_question_is_refused():
    from modellab.errors import LabError
    with pytest.raises(LabError):
        question("no-such-question")


def verdict(question_id, answer):
    result = check_answer(question(question_id), answer)
    return result["verdict"], result["found"]


@pytest.mark.parametrize(("answer", "expected"), [
    # Plain and formatted answers.
    ("408", ("right", "408")), ("**408**", ("right", "408")), ("17 × 24 = 408.", ("right", "408")),
    ("The answer is 408.", ("right", "408")), ("Answer: 408", ("right", "408")),
    ("17 × 24 is 340 + 68.\n**Answer:** 408", ("right", "408")), ("\\boxed{408}", ("right", "408")),
    ("408.0", ("right", "408.0")),
    # Wrong answers stay wrong.
    ("418", ("wrong", "418")), ("The answer is 1,408", ("wrong", "1,408")), ("17 × 24 = 418", ("wrong", "418")),
    ("Answer: 418 (not 408)", ("wrong", "418")),
    # Nothing the rule can read: could not check, never a silent wrong.
    ("", ("unchecked", None)), ("I am not sure.", ("unchecked", None)),
    ("Four hundred and eight.", ("unchecked", None)),
    ("17 × 24 = 340 + 68 = 408 or 418", ("unchecked", None)),
])
def test_number_check_on_the_multiplication(answer, expected):
    assert verdict("multiply", answer) == expected


@pytest.mark.parametrize(("answer", "expected"), [
    ("8", ("right", "8")), ("£8", ("right", "8")), ("£8.00", ("right", "8.00")),
    ("£8 for 12 pens", ("right", "8")), ("12 pens are 4 packs, and 4 × £2 = £8.", ("right", "8")),
    ("6", ("wrong", "6")), ("£6 for 12 pens", ("wrong", "6")), ("8.5", ("wrong", "8.5")),
    # A documented limit: an answer that starts with another number is judged on that number.
    ("12 pens cost £8", ("wrong", "12")),
])
def test_number_check_on_the_pens(answer, expected):
    assert verdict("pens", answer) == expected


@pytest.mark.parametrize(("answer", "expected"), [
    ("3", ("right", "3")), ("3 (positions 3, 8, 9)", ("right", "3")), ("There are 3 r's.", ("right", "3")),
    ("There are 2.", ("wrong", "2")), ("2 (positions 3, 8)", ("wrong", "2")),
    # Number words are not read, so the verdict is could not check rather than wrong.
    ("Three.", ("unchecked", None)), ("twenty-four", ("unchecked", None)),
])
def test_number_check_on_the_letter_count(answer, expected):
    assert verdict("letters", answer) == expected


def test_could_not_check_says_why():
    result = check_answer(question("multiply"), "Three.")
    assert result["verdict"] == "unchecked" and result["right"] is None
    assert "digits" in result["reason"]


@pytest.mark.parametrize(("answer", "expected"), [
    ("Cara", ("right", "Cara")), ("cara is the shortest", ("right", "Cara")),
    ("Cara is shorter than Ben.", ("right", "Cara")), ("Cara, not Ben", ("right", "Cara")),
    ("Ben is taller than Cara, so the answer is:\n**Cara**", ("right", "Cara")),
    ("Ben", ("wrong", "Ben")), ("Anna is the shortest; Ben and Cara are taller.", ("wrong", "Anna")),
    ("Nobody", ("unchecked", None)), ("The shortest is Cara, then Ben.", ("unchecked", None)),
    # A documented limit: an answer that starts with another name is judged on that name.
    ("Ben is taller than Cara, so Cara is the shortest.", ("wrong", "Ben")),
])
def test_names_check(answer, expected):
    assert verdict("shortest", answer) == expected


@pytest.mark.parametrize(("answer", "expected"), [
    ("Paris", ("right", "Paris")), ("The capital of France is Paris.", ("right", "Paris")),
    ("Parisian", ("wrong", None)), ("Lyon", ("wrong", None)), ("", ("unchecked", None)),
])
def test_word_check_reads_whole_words_only(answer, expected):
    assert verdict("capital", answer) == expected


def test_a_marked_final_answer_is_read_in_place_of_the_whole_text():
    result = check_answer(question("pens"), "12 ÷ 3 = 4 packs.\nFinal answer: £8")
    assert (result["verdict"], result["found"]) == ("right", "8")
    assert "marked" in result["how"]


def test_the_rule_shown_is_written_by_the_code_that_applies_it():
    from modellab.thinking.checks import describe
    for item in questions():
        assert item["check"]["rule"] == describe(item["check"])
    assert "could not check" in describe(question("pens")["check"])
    assert "number words" in describe(question("pens")["check"]).lower()


def test_every_line_that_switches_thinking_is_marked():
    lines = mark_lines(TEMPLATE)
    assert [line["number"] for line in lines] == list(range(1, len(lines) + 1))
    marked = {line["number"]: line["marks"] for line in lines if line["marks"]}
    text = {line["number"]: line["text"] for line in lines}
    assert any("/no_think" in text[number] and "no_think" in marks for number, marks in marked.items())
    assert any("/think" in text[number] and "think_switch" in marks for number, marks in marked.items())
    assert any(text[number].strip() == "<think>" for number in marked)
    assert any("$.IsThinkSet" in text[number] and "is_think_set" in marks for number, marks in marked.items())
    # The tools section does not switch thinking.
    assert not any("# Tools" in text[number] for number in marked)


def test_the_saved_template_is_the_one_the_renderer_was_checked_against():
    from hashlib import sha256
    assert sha256(TEMPLATE.encode("utf-8")).hexdigest() == QWEN3_TEMPLATE_SHA256


def test_rendered_prompts_follow_the_template_for_each_choice():
    user = [{"role": "user", "content": QUESTION}]
    assert render_prompt(QWEN3_TEMPLATE_SHA256, user, True) == (
        f"<|im_start|>user\n{QUESTION} /think<|im_end|>\n<|im_start|>assistant\n")
    assert render_prompt(QWEN3_TEMPLATE_SHA256, user, False) == (
        f"<|im_start|>user\n{QUESTION} /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # Left unset, the template adds neither the switch nor the empty block.
    assert render_prompt(QWEN3_TEMPLATE_SHA256, user, None) == (
        f"<|im_start|>user\n{QUESTION}<|im_end|>\n<|im_start|>assistant\n")


def test_an_unchecked_template_or_conversation_is_not_rendered():
    user = [{"role": "user", "content": QUESTION}]
    assert render_prompt("0" * 64, user, True) is None
    assert render_prompt(QWEN3_TEMPLATE_SHA256, [{"role": "system", "content": "x"}, *user], True) is None
