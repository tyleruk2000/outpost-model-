"""Test cases: the set format, its check, and the generator of garden problems.

A case is one input with what counts as right. A set holds cases in two parts, the tuning
cases (used while choosing a prompt) and the held-out cases (looked at once, at the end),
and the prompts being scored. `check` refuses a set that breaks a rule, naming the field;
`generate` draws problems from a template with `random.Random(seed)` and computes each
answer in code, so every answer is exact and the set is the same on every computer.

Set format (version 1), as stored under `<data>/evaluation/sets/<id>.json`:
`{v, id, name, created, cases: [{id, question, expected, kind, part, source, edited}],
prompts: [{id, system, examples: [{question, reply}]}], held_out_looks}`.
"""

import json
import math
import random
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

from modellab.agents import tasks

FIXTURE = Path(__file__).parent / "fixtures" / "garden.json"

VERSION = 1
MAX_CASES = 200
MAX_PROMPTS = 6
MAX_EXAMPLES = 10  # worked examples in one prompt
MAX_QUESTION = 2000  # characters
MAX_EXPECTED_TEXT = 64  # characters, for a text case
MAX_SYSTEM = 4000  # characters of a prompt's system text
MAX_REPLY = 4000  # characters of a worked example's reply
MAX_NAME = 80
MAX_SET_BYTES = 256 * 1024  # the set as UTF-8 JSON
MAX_SETS = 20  # sets kept at once (the store's bound, phase 2)
KINDS = ("number", "text")
PARTS = ("tuning", "held-out")
SOURCES = ("generated", "written")
ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")

# The answer to each template, from its drawn numbers (as exact fractions).
ANSWERS: dict[str, Callable[[dict[str, Fraction]], Fraction]] = {
    "one-step": lambda v: v["beds"] * v["plants"],
    "two-steps": lambda v: v["beds"] * v["plants"] * v["litres"],
    "two-steps-removed": lambda v: (v["beds"] * v["plants"] - v["dead"]) * v["litres"],
}


def _n(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{float(value):g}"


# A worked reply for each template, one short line per step, for a prompt's examples.
WORKED: dict[str, Callable[[dict[str, Fraction]], str]] = {
    "one-step": lambda v: (
        f"{_n(v['beds'])} beds × {_n(v['plants'])} plants = {_n(v['beds'] * v['plants'])} plants."),
    "two-steps": lambda v: (
        f"{_n(v['beds'])} beds × {_n(v['plants'])} plants = {_n(v['beds'] * v['plants'])} plants.\n"
        f"{_n(v['beds'] * v['plants'])} plants × {_n(v['litres'])} litres = "
        f"{_n(ANSWERS['two-steps'](v))} litres."),
    "two-steps-removed": lambda v: (
        f"{_n(v['beds'])} beds × {_n(v['plants'])} plants = {_n(v['beds'] * v['plants'])} plants.\n"
        f"{_n(v['beds'] * v['plants'])} - {_n(v['dead'])} = {_n(v['beds'] * v['plants'] - v['dead'])} plants.\n"
        f"{_n(v['beds'] * v['plants'] - v['dead'])} plants × {_n(v['litres'])} litres = "
        f"{_n(ANSWERS['two-steps-removed'](v))} litres."),
}


@cache
def _garden_text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def garden() -> dict:
    """The shipped material: templates, the shipped set's seeds, prompts, judge prompts."""
    return json.loads(_garden_text())


def template_ids() -> tuple[str, ...]:
    """The templates' ids, in rising difficulty."""
    return tuple(t["id"] for t in garden()["templates"])


def _template(template: str) -> dict:
    for entry in garden()["templates"]:
        if entry["id"] == template:
            return entry
    raise ValueError(f"no template {template!r}; the templates are {', '.join(template_ids())}")


@cache
def prompt_numbers() -> frozenset[float]:
    """Every number written in the starter prompts' system texts, such as 42 in "Answer: 42".

    No generated case has one of these as its answer: a model that copies the prompt's
    example line would otherwise be scored right on that case by every scorer."""
    return frozenset(number for prompt in garden()["prompts"] if "system" in prompt
                     for number in tasks.numbers_in(prompt["system"]))


def _draw_one(entry: dict, rng: random.Random) -> dict[str, Fraction]:
    values = {}
    for number in entry["numbers"]:  # in the order the fixture lists them
        if "choices" in number:
            values[number["name"]] = Fraction(str(rng.choice(number["choices"])))
        else:
            values[number["name"]] = Fraction(rng.randint(number["low"], number["high"]))
    return values


def _draw(template: str, seed: int, count: int, existing: Iterable[str]
          ) -> list[tuple[str, int, dict[str, Fraction]]]:
    """(question, answer, numbers) for `count` problems, drawing again until each is usable."""
    entry = _template(template)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a whole number of at least 0, not {seed!r}")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_CASES:
        raise ValueError(f"count must be 1 to {MAX_CASES}, not {count!r}")
    rng = random.Random(seed)
    seen = {question.strip() for question in existing}
    made: list[tuple[str, int, dict[str, Fraction]]] = []
    attempts = 0
    while len(made) < count:
        attempts += 1
        if attempts > 1000 + 100 * count:
            raise ValueError(f"the template {template!r} cannot make {count} different questions "
                             f"beside the {len(seen) - len(made)} already in the set")
        values = _draw_one(entry, rng)
        question = entry["text"].format(**{name: _n(value) for name, value in values.items()})
        answer = ANSWERS[template](values)
        if answer.denominator != 1:  # every expected answer is a whole number
            continue
        if float(answer) in tasks.numbers_in(question):  # or "anywhere" passes a repeat
            continue
        if float(answer) in prompt_numbers():  # or copying "Answer: 42" passes
            continue
        if question in seen:  # a duplicate is drawn again, not dropped
            continue
        seen.add(question)
        made.append((question, int(answer), values))
    return made


def generate(template: str, seed: int, count: int, *, existing: Iterable[str] = ()) -> list[dict]:
    """`count` new cases from a template, the same on every computer for the same seed.

    Numbers are drawn with `random.Random(seed)` in the order the template lists them
    (`randint` for a range, `choice` for a list). A draw is made again when its answer is
    not a whole number, when its answer is written in the question or in a starter prompt's
    system text (`prompt_numbers`), or when its question
    equals one already made or one in `existing` (compared after trimming), so a set
    always gets the count asked for. ValueError when the template cannot make that many
    different questions. The cases have no id or part: the set gives them those."""
    return [{"question": question, "expected": answer, "kind": "number", "source": "generated",
             "edited": False} for question, answer, _ in _draw(template, seed, count, existing)]


def shipped_set(created: str) -> dict:
    """The garden set the lesson ships: 40 tuning cases (seed 1), 100 held-out (seed 2).

    The held-out cases never repeat a tuning question. The `leaky` prompt is `steps` with
    tuning cases 1 to 3 and their worked answers as examples, so those three cases pass."""
    shipped = garden()["shipped"]
    return drawn_set(shipped["id"], shipped["name"], created, shipped["template"],
                     (shipped["tuning"]["seed"], shipped["tuning"]["count"]),
                     (shipped["held_out"]["seed"], shipped["held_out"]["count"]))


def drawn_set(set_id: str, name: str, created: str, template: str, tuning: tuple[int, int],
              held_out: tuple[int, int] | None = None) -> dict:
    """A set drawn from one template: `tuning` and `held_out` are (seed, count), with the
    starter prompts; `leaky`'s worked examples are this set's tuning cases 1 to 3 (fewer
    when the set has fewer). The held-out cases never repeat a tuning question."""
    material = garden()
    drawn_tuning = _draw(template, tuning[0], tuning[1], ())
    drawn_held = _draw(template, held_out[0], held_out[1], [question for question, _, _ in drawn_tuning]) \
        if held_out is not None else []

    def case(case_id: str, part: str, question: str, answer: int) -> dict:
        return {"id": case_id, "question": question, "expected": answer, "kind": "number",
                "part": part, "source": "generated", "edited": False}

    systems = {p["id"]: p["system"] for p in material["prompts"] if "system" in p}
    prompts = []
    for prompt in material["prompts"]:
        examples = [{"question": drawn_tuning[i - 1][0],
                     "reply": f"{WORKED[template](drawn_tuning[i - 1][2])}\nAnswer: {drawn_tuning[i - 1][1]}"}
                    for i in prompt.get("examples_from_tuning", []) if i <= len(drawn_tuning)]
        prompts.append({"id": prompt["id"], "system": systems[prompt.get("system_from", prompt["id"])],
                        "examples": examples})
    return {
        "v": VERSION, "id": set_id, "name": name, "created": created,
        "cases": [case(f"t{i:03d}", "tuning", q, a) for i, (q, a, _) in enumerate(drawn_tuning, 1)]
        + [case(f"h{i:03d}", "held-out", q, a) for i, (q, a, _) in enumerate(drawn_held, 1)],
        "prompts": prompts,
        "held_out_looks": 0,
    }


# --- The check ------------------------------------------------------------------------


@dataclass(frozen=True)
class Refusal:
    """One broken rule: the field it is in (such as `cases[3].expected`) and why."""

    field: str
    message: str


@dataclass(frozen=True)
class Checked:
    """A set's check: whether it may be kept, every refusal, and its parts' sizes."""

    ok: bool
    refusals: tuple[Refusal, ...]
    tuning: int
    held_out: int


def _text(value: object, low: int, high: int) -> bool:
    return isinstance(value, str) and low <= len(value.strip()) and len(value) <= high


def _check_case(case: object, where: str, refuse: Callable[[str, str], None]) -> None:
    if not isinstance(case, dict):
        refuse(where, "a case must be an object")
        return
    if not (isinstance(case.get("id"), str) and ID.fullmatch(case["id"])):
        refuse(f"{where}.id", "an id is 1 to 64 lower-case letters, digits and hyphens")
    if not _text(case.get("question"), 1, MAX_QUESTION):
        refuse(f"{where}.question", f"a question is 1 to {MAX_QUESTION:,} characters")
    kind = case.get("kind")
    expected = case.get("expected")
    if kind not in KINDS:
        refuse(f"{where}.kind", "the kind is number or text")
    elif kind == "number":
        if isinstance(expected, bool) or not isinstance(expected, (int, float)) or not math.isfinite(expected):
            refuse(f"{where}.expected", "the expected answer of a number case is a number")
    elif not _text(expected, 1, MAX_EXPECTED_TEXT):
        refuse(f"{where}.expected", f"the expected answer of a text case is 1 to {MAX_EXPECTED_TEXT} characters")
    if case.get("part") not in PARTS:
        refuse(f"{where}.part", "the part is tuning or held-out")
    if case.get("source") not in SOURCES:
        refuse(f"{where}.source", "the source is generated or written")
    if not isinstance(case.get("edited"), bool):
        refuse(f"{where}.edited", "edited is true or false")


def _check_prompt(prompt: object, where: str, refuse: Callable[[str, str], None]) -> None:
    if not isinstance(prompt, dict):
        refuse(where, "a prompt must be an object")
        return
    if not (isinstance(prompt.get("id"), str) and ID.fullmatch(prompt["id"])):
        refuse(f"{where}.id", "an id is 1 to 64 lower-case letters, digits and hyphens")
    if not _text(prompt.get("system"), 1, MAX_SYSTEM):
        refuse(f"{where}.system", f"the system text is 1 to {MAX_SYSTEM:,} characters")
    examples = prompt.get("examples")
    if not isinstance(examples, list) or len(examples) > MAX_EXAMPLES:
        refuse(f"{where}.examples", f"examples are a list of at most {MAX_EXAMPLES}")
        return
    for j, example in enumerate(examples):
        if not isinstance(example, dict):
            refuse(f"{where}.examples[{j}]", "an example must be an object")
            continue
        if not _text(example.get("question"), 1, MAX_QUESTION):
            refuse(f"{where}.examples[{j}].question", f"a question is 1 to {MAX_QUESTION:,} characters")
        if not _text(example.get("reply"), 1, MAX_REPLY):
            refuse(f"{where}.examples[{j}].reply", f"a reply is 1 to {MAX_REPLY:,} characters")


def check(case_set: object) -> Checked:
    """Every rule a set must keep, each refusal naming its field.

    A set holds 1 to 200 cases, no two with the same question (exact text, after
    trimming) or the same id; at most 6 prompts with different ids; its own judge prompts,
    when it keeps any, by `judge.check_prompts`; and is at most 256 KiB as UTF-8 JSON."""
    refusals: list[Refusal] = []

    def refuse(field: str, message: str) -> None:
        refusals.append(Refusal(field, message))

    if not isinstance(case_set, dict):
        refuse("set", "a set must be an object")
        return Checked(False, tuple(refusals), 0, 0)
    if case_set.get("v") != VERSION:
        refuse("v", f"the set format is version {VERSION}")
    if not (isinstance(case_set.get("id"), str) and ID.fullmatch(case_set["id"])):
        refuse("id", "an id is 1 to 64 lower-case letters, digits and hyphens")
    if not _text(case_set.get("name"), 1, MAX_NAME):
        refuse("name", f"a name is 1 to {MAX_NAME} characters")
    if not _text(case_set.get("created"), 1, 64):
        refuse("created", "created is the time the set was made")
    looks = case_set.get("held_out_looks")
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 0:
        refuse("held_out_looks", "held_out_looks is a whole number of at least 0")

    cases = case_set.get("cases")
    tuning = held_out = 0
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        refuse("cases", f"a set holds 1 to {MAX_CASES} cases")
    if isinstance(cases, list):
        ids: set[str] = set()
        questions: set[str] = set()
        for i, case in enumerate(cases):
            _check_case(case, f"cases[{i}]", refuse)
            if not isinstance(case, dict):
                continue
            if isinstance(case.get("id"), str):
                if case["id"] in ids:
                    refuse(f"cases[{i}].id", f"another case already has the id {case['id']}")
                ids.add(case["id"])
            if isinstance(case.get("question"), str):
                question = case["question"].strip()
                if question and question in questions:
                    refuse(f"cases[{i}].question", "another case already asks this question")
                questions.add(question)
            tuning += case.get("part") == "tuning"
            held_out += case.get("part") == "held-out"

    prompts = case_set.get("prompts")
    if not isinstance(prompts, list) or len(prompts) > MAX_PROMPTS:
        refuse("prompts", f"a set holds at most {MAX_PROMPTS} prompts")
    if isinstance(prompts, list):
        prompt_ids: set[str] = set()
        for i, prompt in enumerate(prompts):
            _check_prompt(prompt, f"prompts[{i}]", refuse)
            if isinstance(prompt, dict) and isinstance(prompt.get("id"), str):
                if prompt["id"] in prompt_ids:
                    refuse(f"prompts[{i}].id", f"another prompt already has the id {prompt['id']}")
                prompt_ids.add(prompt["id"])

    if "judge_prompts" in case_set:  # a set's own judge prompts (without them the shipped four are used)
        from .judge import check_prompts  # here, as judge imports this module
        refusals.extend(check_prompts(case_set["judge_prompts"]))

    try:
        size = len(json.dumps(case_set, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        refuse("set", "a set must be plain JSON")
    else:
        if size > MAX_SET_BYTES:
            refuse("set", f"a set is at most {MAX_SET_BYTES // 1024} KiB; this one is {size // 1024} KiB")
    return Checked(not refusals, tuple(refusals), tuning, held_out)
