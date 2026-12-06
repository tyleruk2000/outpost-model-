"""Check an answer against a question's authored rule. Only the answer text is read."""

import re

_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
          "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\b(?:" + "|".join(_WORDS) + r")\b", re.IGNORECASE)


def _last_number(text: str) -> str | None:
    found = _NUMBER.findall(text)
    if not found:
        return None
    last = found[-1].lower()
    if last in _WORDS:
        return str(_WORDS.index(last))
    return last.replace(",", "").rstrip(".")


def _whole_word(word: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE) is not None


def check_answer(question: dict, answer: str) -> dict:
    """Apply the question's rule to the answer text and say what it found.

    Returns `right` (True or False), `found` (the number or names the rule read, or None)
    and the rule's own wording, so the screen can show how the verdict was reached."""
    check = question["check"]
    if check["type"] == "last_number":
        found = _last_number(answer)
        right = found == str(check["number"])
    elif check["type"] == "names":
        named = [name for name in check["names"] if _whole_word(name, answer)]
        # Report names in the order the answer uses them.
        named.sort(key=lambda name: re.search(rf"\b{re.escape(name)}\b", answer, re.IGNORECASE).start())
        found = ", ".join(named) or None
        right = named == [check["name"]]
    elif check["type"] == "word":
        right = _whole_word(check["word"], answer)
        found = check["word"] if right else None
    else:
        raise ValueError(f"unknown check {check['type']!r}")
    return {"right": right, "found": found, "rule": check["rule"]}
