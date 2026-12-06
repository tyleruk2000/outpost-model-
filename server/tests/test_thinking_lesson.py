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


@pytest.mark.parametrize(("answer", "right", "found"), [
    ("408", True, "408"), ("**408**", True, "408"), ("17 × 24 = 408.", True, "408"),
    ("The answer is 1,408", False, "1408"), ("408 or maybe 418", False, "418"), ("", False, None),
    ("I am not sure.", False, None),
])
def test_last_number_check(answer, right, found):
    result = check_answer(question("multiply"), answer)
    assert (result["right"], result["found"]) == (right, found)


@pytest.mark.parametrize(("answer", "right"), [("3", True), ("Three.", True), ("There are 2.", False)])
def test_number_words_count_as_numbers(answer, right):
    assert check_answer(question("letters"), answer)["right"] is right


@pytest.mark.parametrize(("answer", "right", "found"), [
    ("Cara", True, "Cara"), ("cara is the shortest", True, "Cara"),
    ("Ben", False, "Ben"), ("Cara, not Ben", False, "Cara, Ben"), ("Nobody", False, None),
])
def test_names_check_wants_the_right_name_alone(answer, right, found):
    result = check_answer(question("shortest"), answer)
    assert (result["right"], result["found"]) == (right, found)


def test_word_check_reads_whole_words_only():
    assert check_answer(question("capital"), "Paris")["right"] is True
    assert check_answer(question("capital"), "Parisian")["right"] is False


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
