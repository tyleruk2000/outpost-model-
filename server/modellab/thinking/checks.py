"""Check an answer against a question's authored rule. Only the answer text is read.

`describe` writes the rule the screen shows from the same settings `check_answer` uses,
so the wording and the code cannot drift apart. When the rule cannot pick one answer
out of the text, the verdict is "unchecked" with the reason, never a silent "wrong".
"""

from decimal import Decimal
import re

# A number written in digits: groups of three after commas (1,408), or plain digits,
# with an optional decimal part. Minus signs and number words are not read.
_NUMBER = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# Characters skipped before deciding what an answer starts with: spaces, Markdown marks,
# quotation marks, an opening bracket and a currency sign.
_LEAD = re.compile(r"^[\s*_#>`\"'(£$€]*")
# An arithmetic sign straight after a number: "17 × 24" is a sum, not an answer of 17.
_SIGN = re.compile(r"^\s*(?:[×*/÷+=^−–-]|x\b)")
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_ANSWER_LINE = re.compile(r"(?im)^[ \t>#*_]*(?:final[ \t]+)?answer[ \t]*[*_]*[ \t]*:(.*)$")
_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.DOTALL)

MARKED = ("If the answer marks a final answer (\\boxed{…}, a line starting “Answer:” or “Final answer:”, "
          "or text in **bold**), only the last marked part is read, in that order of preference; "
          "otherwise the whole answer is read.")


def _marked(answer: str) -> tuple[str, str | None]:
    """The part of the answer to read, and which mark chose it (None for the whole answer)."""
    boxed = _BOXED.findall(answer)
    if boxed:
        return boxed[-1], "\\boxed{…}"
    lines = list(_ANSWER_LINE.finditer(answer))
    if lines:
        last = lines[-1]
        part = last.group(1).strip(" \t*_")
        if not part:
            # "Answer:" on a line of its own: read the next line that has text.
            part = next((line.strip() for line in answer[last.end():].splitlines() if line.strip()), "")
        return part, "a line starting “Answer:”"
    bold = _BOLD.findall(answer)
    if bold:
        return next(text for text in bold[-1] if text), "**bold**"
    return answer, None


def _value(text: str) -> Decimal:
    return Decimal(text.replace(",", ""))


def _read_number(part: str) -> tuple[str | None, str]:
    """The number the rule reads from `part`, and how it chose it (or why it could not)."""
    found = list(_NUMBER.finditer(part))
    if not found:
        return None, "there is no number written in digits (number words such as “three” are not read)"
    if len({_value(match.group()) for match in found}) == 1:
        return found[0].group(), "the only value there"
    if "=" in part:
        after = list(_NUMBER.finditer(part[part.rindex("=") + 1:]))
        if len(after) == 1:
            return after[0].group(), "the only number after the last = sign"
    first = found[0]
    if first.start() == _LEAD.match(part).end() and not _SIGN.match(part[first.end():]):
        return first.group(), "the number the answer starts with"
    return None, ("it holds several different numbers, none marked as the final answer, "
                  "and none picked out by an = sign or by starting the answer")


def _positions(name: str, text: str) -> list[int]:
    return [match.start() for match in re.finditer(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)]


def _read_name(part: str, names: list[str]) -> tuple[str | None, str]:
    named = [name for name in names if _positions(name, part)]
    if not named:
        return None, f"it names none of {_listed(names)}"
    if len(named) == 1:
        return named[0], "the only one of the names there"
    start = _LEAD.match(part).end()
    for name in named:
        if start in _positions(name, part):
            return name, "the name the answer starts with"
    return None, "it names more than one of them and does not start with one"


def _listed(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]


def describe(check: dict) -> str:
    """The rule as the screen shows it, written from the same settings the check uses."""
    lead = "Reads only the answer, not the thinking. " + MARKED + " "
    unchecked = "If there is no answer text, the verdict is “could not check”."
    if check["type"] == "number":
        target = check["number"]
        return (lead + "Numbers written in digits are compared by value, so £8, 8 and 8.00 are the same; commas between "
                "groups of three digits are ignored; number words (such as “three”) and minus signs are not read. "
                "The number read is the only value there, if every number has the same value; otherwise the only "
                "number after the last = sign; otherwise the number the answer starts with, unless an arithmetic "
                f"sign follows it. Right when that number is {target}, wrong when it is another number. If none of "
                "these picks a number, the verdict is “could not check”, with the reason. Limits: an answer that "
                "starts with a different number (for example “12 pens cost £8”, read as 12) or that hedges (for "
                f"example “{target} or {target + 1}”) is judged on its first number.")
    if check["type"] == "names":
        names, target = check["names"], check["name"]
        others = [name for name in names if name != target]
        return (lead + f"The names {_listed(names)} are matched as whole words, any capitals. The name read is the only "
                f"one of them there; otherwise the one the answer starts with. Right when that name is {target}, wrong "
                "when it is another. If the answer names none of them, or several without starting with one, the "
                "verdict is “could not check”. Limits: an explained answer that starts with another name, such as "
                f"“{others[0]} is taller than {target}, so {target}”, is marked wrong.")
    if check["type"] == "word":
        word = check["word"]
        return (lead + f"Right when the part read contains the word {word} as a whole word (any capitals), otherwise "
                f"wrong. {unchecked} Limits: an answer that mentions {word} anywhere counts, even one that rejects it.")
    raise ValueError(f"unknown check {check['type']!r}")


def check_answer(question: dict, answer: str) -> dict:
    """Apply the question's rule to the answer text and say what it found.

    Returns `verdict` ("right", "wrong" or "unchecked"), `right` (True, False or None
    when unchecked), `found` (what the rule read, as written, or None), `how` (how it
    chose that, or why it could not), `reason` (only when unchecked) and the rule."""
    check = question["check"]
    rule = describe(check)
    if not answer.strip():
        return _result("unchecked", None, "no answer text arrived", rule)
    part, mark = _marked(answer)
    where = f"the marked final answer ({mark})" if mark else "the whole answer"
    if check["type"] == "number":
        found, how = _read_number(part)
        right = None if found is None else _value(found) == Decimal(check["number"])
    elif check["type"] == "names":
        found, how = _read_name(part, check["names"])
        right = None if found is None else found == check["name"]
    elif check["type"] == "word":
        right = bool(_positions(check["word"], part))
        found, how = (check["word"] if right else None), f"looked for the word {check['word']}"
    else:
        raise ValueError(f"unknown check {check['type']!r}")
    if right is None:
        return _result("unchecked", None, f"in {where}, {how}", rule)
    return {"verdict": "right" if right else "wrong", "right": right, "found": found,
            "how": f"{how}, in {where}", "reason": None, "rule": rule}


def _result(verdict, found, reason, rule):
    return {"verdict": verdict, "right": None, "found": found, "how": None, "reason": reason, "rule": rule}
