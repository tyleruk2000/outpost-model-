"""The evaluation lesson's code scorers and judge readers (`modellab.evaluation.scorers`).

Phase 1c of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md. The fixture
holds the last line of each of the design spike's 160 replies with its expected answer;
the tests assert each line's outcome under each scorer.
"""

import json
from pathlib import Path

import pytest

from modellab.agents import tasks
from modellab.evaluation.scorers import (
    SCORERS,
    exact_text,
    number_anywhere,
    read_judge_verdict,
    read_pair_choice,
    score,
    strict_answer_line,
    tolerant_answer_line,
)

ENDINGS = json.loads(
    (Path(__file__).parent / "fixtures" / "evaluation_spike_endings.json").read_text(encoding="utf-8"))["endings"]


def test_the_fixture_covers_the_spikes_160_replies():
    assert sum(row["replies"] for row in ENDINGS) == 160
    outcomes = {(row["strict"], row["tolerant"], row["anywhere"]) for row in ENDINGS}
    # The kinds of ending the spike found: a clean line, the copied angle brackets, the
    # template's own "<number>" with or without a number after it.
    assert ("no-answer", "right", "right") in outcomes  # Answer: <58>
    assert ("no-answer", "no-answer", "right") in outcomes  # Answer: <number> 58
    assert ("right", "right", "right") in outcomes
    assert ("wrong-answer", "wrong-answer", "wrong-answer") in outcomes


def test_the_same_replies_score_differently_by_rule():
    # The spike's finding, from the kept last lines and the scorers themselves (not the
    # fixture's stored outcomes): of the 160 replies, the strict line passes 25 (0 + 0 + 4
    # + 21 in the design's table) and the tolerant line 60 (19 + 8 + 12 + 21), and the strict
    # line reads no answer in 121. "Right number anywhere" needs the whole reply's working,
    # which is not kept, so on last lines alone it passes 87, not the table's 138.
    def passed(scorer, outcome="right"):
        return sum(row["replies"] for row in ENDINGS if scorer(row["ending"], row["expected"]) == outcome)

    assert passed(strict_answer_line) == 25
    assert passed(tolerant_answer_line) == 60
    assert passed(strict_answer_line, "no-answer") == 121
    assert passed(number_anywhere) == 87
    assert sum(row["replies"] for row in ENDINGS
               if strict_answer_line(row["ending"], row["expected"])
               != tolerant_answer_line(row["ending"], row["expected"])) == 51


@pytest.mark.parametrize("row", ENDINGS, ids=lambda r: f"{r['ending']}={r['expected']}")
def test_each_spike_ending_under_each_scorer(row):
    assert strict_answer_line(row["ending"], row["expected"]) == row["strict"]
    assert tolerant_answer_line(row["ending"], row["expected"]) == row["tolerant"]
    assert number_anywhere(row["ending"], row["expected"]) == row["anywhere"]


@pytest.mark.parametrize(
    ("reply", "expected", "strict", "tolerant"),
    [
        ("Working.\nAnswer: 58", 58, "right", "right"),
        ("Answer: 16.50", 16.5, "right", "right"),  # compared as Decimal
        ("Answer: 58.", 58, "no-answer", "right"),  # strict allows nothing after
        ("Answer: 58 litres", 58, "no-answer", "right"),
        ("Answer: 1,200", 1200, "no-answer", "right"),  # thousands commas: tolerant only
        ("**Answer:** 58", 58, "no-answer", "right"),
        ("Answer: $58", 58, "no-answer", "right"),
        ("Answer: **58**", 58, "no-answer", "right"),
        ("Answer: -3", -3, "right", "right"),
        ("  Answer:   58   ", 58, "right", "right"),  # spaces around are allowed
        ("Answer: 57\nAnswer: 58", 58, "right", "right"),  # the last line that matches
        ("Answer: 58\nAnswer: 57", 58, "wrong-answer", "wrong-answer"),
        ("Answer: 58\nAnswer: <number>", 58, "right", "right"),  # a later unreadable line
        ("The answer is 58.", 58, "no-answer", "no-answer"),
        ("answer: 58", 58, "no-answer", "no-answer"),  # "Answer:" as the prompt writes it
        ("", 58, "no-answer", "no-answer"),
    ],
)
def test_answer_line_rules(reply, expected, strict, tolerant):
    assert strict_answer_line(reply, expected) == strict
    assert tolerant_answer_line(reply, expected) == tolerant


def test_number_anywhere_is_the_agents_labs_rule():
    # The lesson measures that rule's weakness on the rule itself, so it must agree with
    # agents.tasks.check on every reply here.
    for reply, expected in [("29 × 2 = 58 litres.\nAnswer: 60", 58), ("Answer: 1,200", 1200),
                            ("nothing here", 4), ("", 0), ("0.5 and 16.5", 16.5)]:
        passed = tasks.check({"number": expected}, reply, [])["passed"]
        assert (number_anywhere(reply, expected) == "right") is passed
    # It never finds "no answer": a reply without the number is a wrong answer.
    assert number_anywhere("I cannot say.", 58) == "wrong-answer"
    # Its weakness: the right number in the working passes a wrong final line.
    assert number_anywhere("29 × 2 = 58 litres.\nAnswer: 60", 58) == "right"


@pytest.mark.parametrize(
    ("reply", "expected", "outcome"),
    [
        ("Answer: C", "c", "right"),  # case-insensitive
        ("Answer: <B>", "B", "right"),
        ("Answer: **Greenhouse B**.", "greenhouse b", "right"),
        ("It is A.\nAnswer: B", "A", "wrong-answer"),
        ("Answer: A\nAnswer: B", "A", "wrong-answer"),  # the last answer line
        ("The letter is B", "B", "no-answer"),
        ("Answer:   ", "B", "no-answer"),
    ],
)
def test_exact_text(reply, expected, outcome):
    assert exact_text(reply, expected) == outcome


def test_score_applies_the_scorers_for_the_kind_of_case():
    assert SCORERS == ("strict", "tolerant", "anywhere", "exact-text")
    number = score("29 × 2 = 58.\nAnswer: <58>", 58, "number")
    assert number == {"strict": "no-answer", "tolerant": "right", "anywhere": "right", "exact-text": None}
    text = score("Answer: B", "b", "text")
    assert text == {"strict": None, "tolerant": None, "anywhere": None, "exact-text": "right"}
    with pytest.raises(ValueError):
        score("Answer: 1", 1, "letters")


@pytest.mark.parametrize(
    ("reply", "inverted", "verdict"),
    [
        ("YES", False, "right"),
        ("no", False, "wrong-answer"),
        ("Answer: YES", False, "right"),  # the 0.6b judge often began so
        ("No. The student's answer is wrong.", False, "wrong-answer"),
        ("Yes, no doubt.", False, "right"),  # the first standalone word wins
        ("Not sure; nothing to add.", False, "no-verdict"),  # "Not", "nothing" are not NO
        ("Both replies", False, "no-verdict"),
        ("", False, "no-verdict"),
        ("YES", True, "wrong-answer"),  # wrong-wording: YES means wrong
        ("NO", True, "right"),
    ],
)
def test_read_judge_verdict(reply, inverted, verdict):
    assert read_judge_verdict(reply, inverted=inverted) == verdict


@pytest.mark.parametrize(
    ("reply", "choice"),
    [('{"choice": "A"}', "A"), (' {"choice":"B"} ', "B"), ('{"choice": "C"}', None),
     ('{"pick": "A"}', None), ("A", None), ("not json", None), ("[]", None)],
)
def test_read_pair_choice(reply, choice):
    assert read_pair_choice(reply) == choice
