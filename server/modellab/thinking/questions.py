"""The lesson's fixed questions, each with an expected answer and the rule that checks it."""

from functools import cache
import json
from pathlib import Path

from modellab.errors import LabError

from .checks import describe

_FILE = Path(__file__).with_name("questions.json")


@cache
def _load() -> tuple[dict, ...]:
    items = json.loads(_FILE.read_text(encoding="utf-8"))["questions"]
    # The rule shown is written by the checker from the same settings it applies.
    return tuple({**item, "check": {**item["check"], "rule": describe(item["check"])}} for item in items)


def questions() -> list[dict]:
    """Return copies of the authored questions, in their teaching order."""
    return json.loads(json.dumps(_load()))


def question(question_id: str) -> dict:
    """Return one authored question by its id, or refuse an unknown id."""
    for item in questions():
        if item["id"] == question_id:
            return item
    raise LabError("thinking_question_unknown", "That question is not in the lesson's fixed set.",
                   "Choose one of the listed questions.", 422)
