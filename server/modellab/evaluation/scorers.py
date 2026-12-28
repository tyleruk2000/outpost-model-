"""The code scorers and the judge readers: the rules that turn a reply into an outcome.

Every reply is scored by every scorer that applies to its case, side by side, because the
choice of scorer moves the number: on the design spike's 40 replies of `qwen3:1.7b` with
the prompt that wrote "Answer: <number>", the strict line passed 4, the tolerant line 12
and "right number anywhere" 40.

Outcomes: "right"; "wrong-answer" (an answer was read and it differs); "no-answer" (the
scorer found nothing to read). A scorer that does not apply to a kind of case gives None.
"""

import json
import re
from decimal import Decimal, InvalidOperation
from typing import Literal

from modellab.agents import tasks

Outcome = Literal["right", "wrong-answer", "no-answer"]
JudgeVerdict = Literal["right", "wrong-answer", "no-verdict"]
SCORERS = ("strict", "tolerant", "anywhere", "exact-text")
KINDS = ("number", "text")

# One whole line: "Answer:", a plain number, nothing else (no commas, units or brackets).
STRICT_LINE = re.compile(r"^\s*Answer:\s*(-?\d+(?:\.\d+)?)\s*$")
# "Answer:" anywhere, then any of <, $, ** and spaces, then a number with optional
# thousands commas, then optionally >, . or **. Anything may follow.
TOLERANT = re.compile(
    r"Answer:[ \t]*(?:\*\*|<|\$|[ \t])*(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)(?:>|\.|\*\*)?")
# The text after the last "Answer:" on its line, without the decorations TOLERANT allows.
TEXT_LINE = re.compile(r"Answer:[ \t]*(?:\*\*|<|\$|[ \t])*(.*?)(?:\*\*|>|\.|[ \t])*$", re.MULTILINE)
VERDICT_WORD = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def _decimal(value: object) -> Decimal:
    try:
        return Decimal(str(value).replace(",", ""))
    except InvalidOperation as error:
        raise ValueError(f"not a number: {value!r}") from error


def _compare(read: str | None, expected: object) -> Outcome:
    if read is None:
        return "no-answer"
    return "right" if _decimal(read) == _decimal(expected) else "wrong-answer"


def strict_answer_line(reply: str, expected: int | float) -> Outcome:
    """The last line of the reply that is exactly "Answer: <a number>", compared as Decimal.

    So 16.50 equals 16.5; "Answer: <58>", "Answer: 58." and "Answer: 1,200" are not read."""
    read = None
    for line in reply.splitlines():
        match = STRICT_LINE.match(line)
        if match:
            read = match.group(1)
    return _compare(read, expected)


def tolerant_answer_line(reply: str, expected: int | float) -> Outcome:
    """The last "Answer:" followed by a number anywhere in the reply, brackets and bold allowed.

    Reads "Answer: <58>", "**Answer:** 58", "Answer: $1,200" and "Answer: 58 litres"; does
    not read "Answer: <number> 58", because the number must come straight after."""
    matches = TOLERANT.findall(reply)
    return _compare(matches[-1] if matches else None, expected)


def number_anywhere(reply: str, expected: int | float) -> Outcome:
    """Right when any number in the reply equals the expected one: the Agents lab's rule.

    Reused from `agents.tasks.check` (rule "number"), so the lesson measures that rule's
    weakness on the rule itself: a right number in the working passes a wrong final line.
    It never finds "no answer"."""
    passed = tasks.check({"number": float(expected)}, reply, [])["passed"]
    return "right" if passed else "wrong-answer"


def exact_text(reply: str, expected: str) -> Outcome:
    """For text cases: the last answer line's text, trimmed, compared case-insensitively.

    Brackets, bold, a "$" before and a full stop after are dropped, as the tolerant line
    drops them."""
    found = [text for text in TEXT_LINE.findall(reply)]
    if not found or not found[-1].strip():
        return "no-answer"
    return "right" if found[-1].strip().casefold() == expected.strip().casefold() else "wrong-answer"


def score(reply: str, expected: int | float | str, kind: str) -> dict[str, Outcome | None]:
    """Every scorer's outcome for one reply; None for a scorer that does not apply.

    Number cases get the strict line, the tolerant line and the number anywhere; text
    cases get the exact text."""
    if kind == "number":
        return {"strict": strict_answer_line(reply, expected),  # type: ignore[arg-type]
                "tolerant": tolerant_answer_line(reply, expected),  # type: ignore[arg-type]
                "anywhere": number_anywhere(reply, expected),  # type: ignore[arg-type]
                "exact-text": None}
    if kind == "text":
        return {"strict": None, "tolerant": None, "anywhere": None,
                "exact-text": exact_text(reply, str(expected))}
    raise ValueError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")


def read_judge_verdict(reply: str, *, inverted: bool = False) -> JudgeVerdict:
    """The judge's verdict: the first standalone YES or NO in its reply, in any case.

    Reading only the first word would miss "Answer: YES". `inverted` is for a prompt that
    asks "is it wrong?", where YES means the reply is wrong."""
    match = VERDICT_WORD.search(reply)
    if not match:
        return "no-verdict"
    says_yes = match.group(1).lower() == "yes"
    return "right" if says_yes != inverted else "wrong-answer"


def read_pair_choice(reply: str) -> Literal["A", "B"] | None:
    """The pairwise judge's choice: the "choice" field of its JSON reply, "A" or "B".

    The pairwise judge is sent with Ollama's `format` set to a schema allowing only those
    two; anything else is no choice."""
    try:
        data = json.loads(reply)
    except ValueError:
        return None
    if isinstance(data, dict) and data.get("choice") in ("A", "B"):
        return data["choice"]
    return None
