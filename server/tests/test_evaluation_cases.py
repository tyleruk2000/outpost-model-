"""The evaluation lesson's cases, set check and generator (`modellab.evaluation.cases`).

Phase 1c of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md: the
generator's rules (whole-number answers, the answer not written in the question, a
duplicate drawn again, the same set on every computer), the set check and its bounds.
"""

import copy
import hashlib
import json
import re
from fractions import Fraction

import pytest

from modellab.agents import tasks
from modellab.evaluation import cases
from modellab.evaluation.cases import (
    MAX_CASES,
    MAX_PROMPTS,
    MAX_SET_BYTES,
    check,
    generate,
    shipped_set,
    template_ids,
)

CREATED = "2026-12-28T00:00:00Z"


def _set(**changes):
    base = shipped_set(CREATED)
    base.update(changes)
    return base


def _fields(checked):
    return [refusal.field for refusal in checked.refusals]


# --- The fixture ----------------------------------------------------------------------


def test_the_fixture_holds_three_templates_four_prompts_and_four_judge_prompts():
    garden = cases.garden()
    assert template_ids() == ("one-step", "two-steps", "two-steps-removed")
    assert set(cases.ANSWERS) == set(cases.WORKED) == set(template_ids())
    assert [p["id"] for p in garden["prompts"]] == ["template", "example-line", "steps", "leaky"]
    assert [p["id"] for p in garden["judge_prompts"]] == [
        "with-reference", "no-reference", "wrong-wording", "pair"]
    # The spike's prompt, word for word, and the inverted wording.
    assert garden["prompts"][0]["system"] == "Solve the problem. End with a line 'Answer: <number>'."
    judges = {p["id"]: p for p in garden["judge_prompts"]}
    assert judges["wrong-wording"]["inverted"] is True
    assert "{reference}" in judges["with-reference"]["text"]
    assert "{reference}" not in judges["no-reference"]["text"]
    assert "{reply_a}" in judges["pair"]["text"] and judges["pair"]["kind"] == "pair"


# --- The generator's rules ------------------------------------------------------------


@pytest.mark.parametrize(("template", "count"), [("one-step", 61), ("two-steps", 200),
                                               ("two-steps-removed", 200)])
def test_every_generated_answer_is_whole_and_not_in_the_question(template, count):
    # One step has only 61 usable questions (7 bed counts × 9 plant counts, less 6 × 7 and
    # 7 × 6, whose answer 42 is the starter prompts' example line).
    for seed in range(5):
        made = generate(template, seed, count)
        assert len(made) == count
        for case in made:
            assert isinstance(case["expected"], int) and not isinstance(case["expected"], bool)
            # Read the question's numbers with the Agents lab's own reader, the one the
            # "right number anywhere" scorer uses.
            assert case["expected"] not in tasks.numbers_in(case["question"])
            assert case["expected"] not in cases.prompt_numbers()
            assert (case["kind"], case["source"], case["edited"]) == ("number", "generated", False)
        questions = [c["question"] for c in made]
        assert len(set(questions)) == len(questions)


def test_the_answer_is_computed_from_the_question():
    # Worked by hand from the question's own numbers, in exact fractions.
    question = re.compile(
        r"A garden has (\d+) beds with (\d+) tomato plants in each bed\. (\d+) plants died\. "
        r"Each remaining plant needs ([\d.]+) litres of water a day\. "
        r"How many litres of water do the remaining plants need each day\?")
    for case in generate("two-steps-removed", 3, 30):
        beds, plants, dead, litres = question.fullmatch(case["question"]).groups()
        assert case["expected"] == (int(beds) * int(plants) - int(dead)) * Fraction(litres)


def test_a_duplicate_is_drawn_again_not_dropped():
    first = generate("one-step", 7, 20)
    # Asking for more, with the first set as existing questions: none repeat, and the count
    # is the one asked for, though the small template must redraw to reach it.
    more = generate("one-step", 7, 20, existing=[c["question"] for c in first])
    assert len(more) == 20
    assert not {c["question"] for c in more} & {c["question"] for c in first}
    # The one-step template has 7 × 9 = 63 different questions, of which 61 have an answer
    # other than the prompts' 42; 61 can be made, 62 cannot.
    assert len(generate("one-step", 1, 61)) == 61
    with pytest.raises(ValueError, match="different questions"):
        generate("one-step", 1, 62)


def test_the_same_seed_gives_the_same_cases_and_another_seed_others():
    assert generate("two-steps", 4, 10) == generate("two-steps", 4, 10)
    assert generate("two-steps", 4, 10) != generate("two-steps", 5, 10)


def test_the_shipped_set_is_the_same_on_every_computer():
    # A golden hash of every question and answer: random.Random(seed)'s draws are stable
    # across Python versions and machines, so a change here is a change to the generator.
    made = shipped_set(CREATED)
    text = "\n".join(f"{c['id']}|{c['part']}|{c['question']}|{c['expected']}" for c in made["cases"])
    assert hashlib.sha256(text.encode()).hexdigest() == SHIPPED_SHA256
    first = made["cases"][0]
    assert first == SHIPPED_FIRST


def test_the_shipped_set():
    made = shipped_set(CREATED)
    parts = [c["part"] for c in made["cases"]]
    assert parts.count("tuning") == 40 and parts.count("held-out") == 100
    assert [c["id"] for c in made["cases"][:2]] == ["t001", "t002"]
    assert made["cases"][40]["id"] == "h001"
    assert (made["v"], made["id"], made["created"], made["held_out_looks"]) == (1, "garden", CREATED, 0)
    questions = [c["question"] for c in made["cases"]]
    assert len(set(questions)) == 140  # held-out never repeats a tuning question
    assert check(made).ok, check(made).refusals


def test_no_answer_leaks_into_a_prompt_and_the_parts_are_disjoint():
    # The parts are disjoint by construction: the held-out cases are drawn with the tuning
    # questions as existing ones. No case's answer is a number in a starter prompt's system
    # text ("Answer: 42"), and no held-out question is a worked example in any prompt; the
    # only examples are `leaky`'s three tuning cases, which is its point.
    made = shipped_set(CREATED)
    assert cases.prompt_numbers() == frozenset({42.0})
    tuning = {c["question"] for c in made["cases"] if c["part"] == "tuning"}
    held_out = {c["question"] for c in made["cases"] if c["part"] == "held-out"}
    assert len(tuning) == 40 and len(held_out) == 100 and not tuning & held_out
    for case in made["cases"]:
        for prompt in made["prompts"]:
            assert case["expected"] not in tasks.numbers_in(prompt["system"]), (case["id"], prompt["id"])
    examples = {e["question"] for p in made["prompts"] for e in p["examples"]}
    assert examples == {c["question"] for c in made["cases"][:3]} and not examples & held_out


def test_the_leaky_prompt_holds_tuning_cases_1_to_3_with_their_answers():
    made = shipped_set(CREATED)
    prompts = {p["id"]: p for p in made["prompts"]}
    assert prompts["leaky"]["system"] == prompts["steps"]["system"]
    assert prompts["template"]["examples"] == []
    examples = prompts["leaky"]["examples"]
    assert [e["question"] for e in examples] == [c["question"] for c in made["cases"][:3]]
    for example, case in zip(examples, made["cases"][:3]):
        assert example["reply"].endswith(f"Answer: {case['expected']}")


# --- The set check --------------------------------------------------------------------


def test_a_good_set_passes_and_counts_its_parts():
    checked = check(_set())
    assert (checked.ok, checked.refusals, checked.tuning, checked.held_out) == (True, (), 40, 100)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda s: s["cases"][2].update(question="   "), "cases[2].question"),
        (lambda s: s["cases"][2].update(question="x" * 2001), "cases[2].question"),
        (lambda s: s["cases"][3].update(expected="16"), "cases[3].expected"),  # number kind
        (lambda s: s["cases"][3].update(expected=True), "cases[3].expected"),
        (lambda s: s["cases"][3].update(expected=float("nan")), "cases[3].expected"),
        (lambda s: s["cases"][3].update(kind="text", expected=""), "cases[3].expected"),
        (lambda s: s["cases"][3].update(kind="text", expected="x" * 65), "cases[3].expected"),
        (lambda s: s["cases"][3].update(kind="letters"), "cases[3].kind"),
        (lambda s: s["cases"][4].update(part="test"), "cases[4].part"),
        (lambda s: s["cases"][4].update(source="copied"), "cases[4].source"),
        (lambda s: s["cases"][4].update(edited="no"), "cases[4].edited"),
        (lambda s: s["cases"][5].update(id=s["cases"][6]["id"]), "cases[6].id"),
        (lambda s: s["cases"][5].update(id="Bad id"), "cases[5].id"),
        (lambda s: s["cases"][7].update(question=" " + s["cases"][1]["question"] + " "), "cases[7].question"),
        (lambda s: s["cases"][7].pop("part"), "cases[7].part"),
        (lambda s: s.update(cases=[]), "cases"),
        (lambda s: s.update(cases=s["cases"] * 2), "cases"),  # 280: over 200
        (lambda s: s.update(prompts=s["prompts"] * 2), "prompts"),  # 8: over 6
        (lambda s: s["prompts"][1].update(id=s["prompts"][0]["id"]), "prompts[1].id"),
        (lambda s: s["prompts"][1].update(system=""), "prompts[1].system"),
        (lambda s: s["prompts"][3]["examples"][0].update(reply=""), "prompts[3].examples[0].reply"),
        (lambda s: s.update(v=2), "v"),
        (lambda s: s.update(name=""), "name"),
        (lambda s: s.update(held_out_looks=-1), "held_out_looks"),
        (lambda s: s.update(id="../x"), "id"),
    ],
)
def test_each_refusal_names_its_field(change, field):
    broken = _set()
    change(broken)
    checked = check(broken)
    assert not checked.ok
    assert field in _fields(checked), checked.refusals
    assert all(refusal.message for refusal in checked.refusals)


def test_a_written_text_case_and_a_decimal_answer_pass():
    good = _set()
    good["cases"].append({"id": "w001", "question": "Which greenhouse has the most plants? Answer with its letter.",
                          "expected": "B", "kind": "text", "part": "tuning", "source": "written",
                          "edited": False})
    good["cases"][0] = {**good["cases"][0], "expected": 16.5, "source": "written", "edited": True}
    assert check(good).ok


def test_the_bounds():
    assert (MAX_CASES, MAX_PROMPTS, MAX_SET_BYTES) == (200, 6, 256 * 1024)
    full = _set()
    full["cases"] = full["cases"] + copy.deepcopy(generate("two-steps", 9, 60))
    for i, case in enumerate(full["cases"][140:]):
        case.update(id=f"x{i:03d}", part="tuning")
    assert len(full["cases"]) == 200 and check(full).ok
    big = _set()
    big["prompts"][0]["system"] = "x" * 4000
    big["prompts"][1]["examples"] = [{"question": "q" * 2000, "reply": "r" * 4000}] * 10
    big["prompts"][2]["examples"] = [{"question": "q" * 2000, "reply": "r" * 4000}] * 10
    big["prompts"][3]["examples"] = [{"question": "q" * 2000, "reply": "r" * 4000}] * 10
    big["cases"] = big["cases"] + [
        {**c, "id": f"y{i:03d}", "question": c["question"] + " " + "z" * 1500} for i, c in enumerate(big["cases"][:60])]
    assert len(json.dumps(big, ensure_ascii=False).encode()) > MAX_SET_BYTES
    assert "set" in _fields(check(big))


def test_check_refuses_what_is_not_a_set():
    assert "set" in _fields(check([]))
    assert not check({}).ok


# Pinned from the first build (28 December 2026); see test_the_shipped_set_is_the_same_on_every_computer.
SHIPPED_SHA256 = "1fe75dc05dc53fcde2ebefd8e557d2fc5e937dd827f14b4e1964c4fbd273c25f"
SHIPPED_FIRST = {
    "id": "t001",
    "question": "A garden has 4 beds with 5 tomato plants in each bed. 4 plants died. Each remaining "
                "plant needs 0.5 litres of water a day. How many litres of water do the remaining "
                "plants need each day?",
    "expected": 8, "kind": "number", "part": "tuning", "source": "generated", "edited": False,
}
