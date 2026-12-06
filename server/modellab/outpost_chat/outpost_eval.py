"""Read Outpost's own answer questions and judge replies by a re-implementation of Outpost's rules.

Outpost keeps an evaluation of its answers in ``apps/server/test/eval/``:
``questions.ts`` (each question, the passage that answers it, and patterns a right
answer must and must not match), ``library.ts`` (the small library they are asked of)
and ``judge.ts`` (the rules that turn a reply into a verdict). The lab reads the first
two files from the Outpost checkout beside it, only ever opening them for reading,
and re-implements ``judge.ts`` here. ``tests/test_outpost_chat_grading.py`` repeats
Outpost's own judge tests against this copy.

The 17 tool questions (``tool-questions.ts``) are not read: they are judged by what the
model does over several tool rounds, and a replay sends one saved request only.
"""

import hashlib
import os
import re
import stat
import subprocess
from pathlib import Path

from modellab.errors import LabError

QUESTIONS_FILE = "apps/server/test/eval/questions.ts"
LIBRARY_FILE = "apps/server/test/eval/library.ts"
MAX_FILE = 512 * 1024


def _read_only(root: Path, relative: str) -> bytes:
    """Open one file for reading only, refusing links and anything but a regular file."""
    path = Path(root) / relative
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file.")
        data = stream.read(MAX_FILE + 1)
    if len(data) > MAX_FILE:
        raise ValueError("The file is larger than the lab reads.")
    return data


# ---- A reader for the small part of TypeScript these files use: object and array
# literals of strings, regular expressions, null and nested objects. ----

class _Reader:
    def __init__(self, text: str, start: int):
        self.text, self.i = text, start

    def _skip(self):
        while self.i < len(self.text):
            if self.text[self.i].isspace():
                self.i += 1
            elif self.text.startswith("//", self.i):
                self.i = self.text.find("\n", self.i) % (len(self.text) + 1) or len(self.text)
            elif self.text.startswith("/*", self.i):
                self.i = self.text.index("*/", self.i) + 2
            else:
                return

    def _peek(self):
        self._skip()
        return self.text[self.i] if self.i < len(self.text) else ""

    def _expect(self, char):
        if self._peek() != char:
            raise ValueError(f"Expected {char!r} at {self.i}.")
        self.i += 1

    def value(self):
        char = self._peek()
        if char == "[":
            self.i += 1
            items = []
            while self._peek() != "]":
                items.append(self.value())
                if self._peek() == ",":
                    self.i += 1
            self.i += 1
            return items
        if char == "{":
            self.i += 1
            obj = {}
            while self._peek() != "}":
                key = self._key()
                self._expect(":")
                obj[key] = self.value()
                if self._peek() == ",":
                    self.i += 1
            self.i += 1
            return obj
        if char in "\"'":
            return self._string()
        if char == "/":
            return self._regex()
        word = re.compile(r"[A-Za-z_$][\w$]*|-?\d+(\.\d+)?").match(self.text, self.i)
        if not word:
            raise ValueError(f"Unreadable value at {self.i}.")
        self.i = word.end()
        return {"null": None, "true": True, "false": False}.get(word.group(), word.group())

    def _key(self):
        if self._peek() in "\"'":
            return self._string()
        word = re.compile(r"[A-Za-z_$][\w$]*").match(self.text, self.i)
        if not word:
            raise ValueError(f"Unreadable key at {self.i}.")
        self.i = word.end()
        return word.group()

    def _string(self):
        quote = self.text[self.i]
        self.i += 1
        out = []
        escapes = {"n": "\n", "t": "\t", "\\": "\\", "'": "'", '"': '"'}
        while self.text[self.i] != quote:
            if self.text[self.i] == "\\":
                self.i += 1
                out.append(escapes.get(self.text[self.i], self.text[self.i]))
            else:
                out.append(self.text[self.i])
            self.i += 1
        self.i += 1
        return "".join(out)

    def _regex(self):
        self.i += 1
        start, in_class = self.i, False
        while True:
            char = self.text[self.i]
            if char == "\\":
                self.i += 2
                continue
            if char == "[":
                in_class = True
            elif char == "]":
                in_class = False
            elif char == "/" and not in_class:
                break
            self.i += 1
        source = self.text[start:self.i]
        self.i += 1
        flags = re.compile(r"[a-z]*").match(self.text, self.i).group()
        self.i += len(flags)
        return {"regex": source, "flags": flags}


def _array_after(text: str, marker: str):
    at = text.index(marker)
    equals = text.index("=", at + len(marker))  # past the type annotation "EvalQuestion[]"
    return _Reader(text, text.index("[", equals)).value()


# ---- Outpost's patterns with their JavaScript meaning ----
#
# judge.ts runs each says and mustNotSay pattern as ``new RegExp(source, "i")`` and each
# holds pattern with its own flags. Python's re differs from JavaScript in ways that change
# verdicts: JavaScript's \s is Unicode whitespace even without the u flag, while its \d, \w
# and \b are ASCII; its dot stops at four line breaks; its $ never matches before a final
# newline; and its "i" without u does not fold the long s or the Kelvin sign into ASCII.
# So the lab rewrites each pattern into explicit Python, construct by construct, and refuses
# (naming the construct) any pattern that uses something it does not translate.
#
# Without the u flag, JavaScript also matches UTF-16 code units, not characters: an emoji is
# two units, so "." or "[^x]" matches half of one and a literal emoji is two atoms. The lab
# therefore matches both the pattern and the text as strings of UTF-16 units.

class Untranslatable(ValueError):
    """A pattern uses a construct the lab does not translate from JavaScript."""


WORD = "A-Za-z0-9_"
JS_SPACE = "\t\n\x0b\x0c\r \xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
JS_TRIM = "".join(re.findall(f"[{JS_SPACE}]", "".join(map(chr, range(0x10000)))))  # what trim() removes
CLASS_ESCAPES = {"d": "0-9", "w": WORD, "s": JS_SPACE}
OUTSIDE = {"d": "[0-9]", "D": "[^0-9]", "w": f"[{WORD}]", "W": f"[^{WORD}]", "s": f"[{JS_SPACE}]", "S": f"[^{JS_SPACE}]",
           "b": f"(?:(?<=[{WORD}])(?![{WORD}])|(?<![{WORD}])(?=[{WORD}]))",
           "B": f"(?:(?<=[{WORD}])(?=[{WORD}])|(?<![{WORD}])(?![{WORD}]))"}
CONTROLS = {"n": "\n", "t": "\t", "r": "\r", "f": "\x0c", "v": "\x0b"}
SYNTAX = set("^$\\.*+?()[]{}|/-")
QUANTIFIER = re.compile(r"\{(\d+)(,(\d*))?\}")


def utf16_units(text: str) -> str:
    """The text as JavaScript holds it: one string item per UTF-16 code unit."""
    data = text.encode("utf-16-le", "surrogatepass")
    return "".join(chr(int.from_bytes(data[k:k + 2], "little")) for k in range(0, len(data), 2))


class JsPattern:
    """A translated pattern that searches text as UTF-16 units, as JavaScript does without u."""

    def __init__(self, compiled: re.Pattern):
        self.compiled = compiled

    def search(self, text: str):
        return self.compiled.search(utf16_units(text))

    def finditer(self, text: str):
        return self.compiled.finditer(utf16_units(text))


def _class_char(char: str) -> str:
    return "\\" + char if char in "\\]^-[" else char


def _cased(char: str, fold: bool) -> str:
    """One literal character; under "i", an ASCII letter matches either case and nothing else."""
    if fold and char.isascii() and char.isalpha():
        return f"[{char.lower()}{char.upper()}]"
    if fold and char.lower() != char.upper():
        raise Untranslatable(f"a non-ASCII letter ({char}) under the i flag")
    return re.escape(char)


def _class(source: str, i: int, fold: bool) -> tuple[str, int]:
    """Translate one [...] class starting after "["; returns (python, index after "]")."""
    negate = source.startswith("^", i)
    i += negate
    items: list[str] = []
    singles: list[str] = []

    def atom(at):
        char = source[at]
        if char == "\\":
            if at + 1 >= len(source):
                raise Untranslatable("a pattern ending in a backslash")
            nxt = source[at + 1]
            if nxt in CLASS_ESCAPES:
                return ("set", CLASS_ESCAPES[nxt]), at + 2
            if nxt in CONTROLS:
                return ("char", {"n": "\n", "t": "\t", "r": "\r", "f": "\x0c", "v": "\x0b"}[nxt]), at + 2
            if nxt in SYNTAX:
                return ("char", nxt), at + 2
            raise Untranslatable(f"the escape \\{nxt} inside a character class")
        return ("char", char), at + 1

    if source.startswith("]", i):
        raise Untranslatable("an empty character class ([] or [^])")
    while True:
        if i >= len(source):
            raise Untranslatable("an unclosed character class")
        if source[i] == "]":
            break
        (kind, value), i = atom(i)
        if kind == "set":
            items.append(value)
            continue
        if source.startswith("-", i) and i + 1 < len(source) and source[i + 1] != "]":
            (kind_end, end), i = atom(i + 1)
            if kind_end == "set" or ord(end) < ord(value):
                raise Untranslatable("a character class range that is not two characters in order")
            items.append(f"{_class_char(value)}-{_class_char(end)}")
            if fold:
                low, high = ord(value), ord(end)
                if high > 127 and any(chr(c).lower() != chr(c).upper() for c in range(max(low, 128), high + 1)):
                    raise Untranslatable("a range with non-ASCII letters under the i flag")
                for a, z in ((65, 90), (97, 122)):
                    lo, hi = max(low, a), min(high, z)
                    if lo <= hi:
                        shift = 32 if a == 65 else -32
                        items.append(f"{chr(lo + shift)}-{chr(hi + shift)}")
            continue
        singles.append(value)
    for char in singles:
        if fold and char.isascii() and char.isalpha():
            items.append(char.lower() + char.upper())
        elif fold and char.lower() != char.upper():
            raise Untranslatable(f"a non-ASCII letter ({char}) under the i flag")
        else:
            items.append(_class_char(char))
    return ("[^" if negate else "[") + "".join(items) + "]", i + 1


def translate(source: str, flags: str) -> str:
    """A JavaScript pattern source (no u flag) written as an equivalent Python pattern."""
    if set(flags) - {"i"}:
        raise Untranslatable(f"the flag {''.join(sorted(set(flags) - {'i'}))}")
    fold = "i" in flags
    source = utf16_units(source)
    out, i = [], 0
    while i < len(source):
        char = source[i]
        if char == "\\":
            if i + 1 >= len(source):
                raise Untranslatable("a pattern ending in a backslash")
            nxt = source[i + 1]
            if nxt in OUTSIDE:
                out.append(OUTSIDE[nxt])
            elif nxt in CONTROLS:
                out.append(CONTROLS[nxt])
            elif nxt in SYNTAX:
                out.append(re.escape(nxt))
            elif nxt.isdigit():
                raise Untranslatable(f"a back-reference (\\{nxt})")
            else:
                raise Untranslatable(f"the escape \\{nxt}")
            i += 2
        elif char == "(":
            if source.startswith("(?:", i):
                out.append("(?:")
                i += 3
            elif source.startswith("(?", i):
                raise Untranslatable("a look-around or named group")
            else:
                out.append("(")
                i += 1
        elif char in ")|*+?":
            out.append(char)
            i += 1
        elif char == "{":
            quantity = QUANTIFIER.match(source, i)
            if not quantity:
                raise Untranslatable("a brace that is not a {n,m} repeat")
            out.append(quantity.group())
            i = quantity.end()
        elif char == "^":
            out.append("\\A")
            i += 1
        elif char == "$":
            out.append("\\Z")
            i += 1
        elif char == ".":
            out.append("[^\\n\\r\\u2028\\u2029]")
            i += 1
        elif char == "[":
            translated, i = _class(source, i + 1, fold)
            out.append(translated)
        else:
            out.append(_cased(char, fold))
            i += 1
    return "".join(out)


def js_regex(source: str, flags: str = "") -> JsPattern:
    """Compile a JavaScript pattern with its JavaScript meaning, or raise Untranslatable."""
    try:
        return JsPattern(re.compile(translate(source, flags)))
    except re.error as error:
        raise Untranslatable(f"a pattern Python could not compile ({error.msg})") from None


def says_pattern(pattern: dict) -> JsPattern:
    """A says or mustNotSay pattern as judge.ts runs it: ``new RegExp(pattern.source, "i")``."""
    return js_regex(pattern["regex"], "i")


def holds_pattern(pattern: dict) -> JsPattern:
    """A holds pattern as judge.ts runs it: ``answer.holds.test(quote)``, with its own flags."""
    return js_regex(pattern["regex"], pattern.get("flags", ""))


def _construct(question: dict) -> str | None:
    """The first construct in this question's patterns that the lab does not translate."""
    try:
        for pattern in [*question["says"], *question["must_not_say"]]:
            says_pattern(pattern)
        if question["answered_by"] and question["answered_by"].get("holds"):
            holds_pattern(question["answered_by"]["holds"])
    except Untranslatable as error:
        return str(error)
    return None


def untranslatable(question: dict) -> str | None:
    """Why the lab cannot grade this question by Outpost's rules, or None when it can."""
    construct = _construct(question)
    return None if construct is None else f"One of its patterns uses {construct}, which the lab does not translate from JavaScript."


# Never let Outpost's checkout run anything: no fsmonitor hook, no optional index writes.
GIT = ("git", "--no-optional-locks", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false")


def outpost_git(checkout: Path) -> dict:
    """Outpost's commit and whether its working tree was clean, read without writing anything.

    Only a checkout that is a repository of its own counts; a folder inside another
    repository (such as the lab's test copy) reports no commit."""
    found = {"commit": None, "clean": None, "eval_files_changed": None, "error": None}
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0",
           "HOME": os.environ.get("HOME", "/"), "LC_ALL": "C"}

    def run(*args):
        return subprocess.run([*GIT, "-C", str(checkout), *args], capture_output=True, text=True, timeout=10,
                              env=env, check=True).stdout

    try:
        top = Path(run("rev-parse", "--show-toplevel").strip()).resolve()
        if top != Path(checkout).resolve():
            found["error"] = "The Outpost folder is not a git repository of its own."
            return found
        found["commit"] = run("rev-parse", "HEAD").strip()
        found["clean"] = run("status", "--porcelain").strip() == ""
        found["eval_files_changed"] = run("status", "--porcelain", "--", QUESTIONS_FILE, LIBRARY_FILE).strip() != ""
    except (OSError, subprocess.SubprocessError):
        found["error"] = "Git could not read the Outpost folder."
    return found


def read_questions(checkout: Path) -> dict:
    """Outpost's answer questions and its library's titles, with the files' SHA-256."""
    try:
        q_raw = _read_only(checkout, QUESTIONS_FILE)
        l_raw = _read_only(checkout, LIBRARY_FILE)
    except FileNotFoundError:
        raise LabError("outpost_checkout_missing", "Outpost's evaluation files are not in the Outpost checkout.",
                       f"The lab looks for {QUESTIONS_FILE} in {checkout}.", 404) from None
    except (OSError, ValueError):
        raise LabError("outpost_checkout_unreadable", "Outpost's evaluation files could not be read safely.",
                       "Check the Outpost checkout beside the lab.", 409) from None
    try:
        rows = _array_after(q_raw.decode("utf-8"), "export const QUESTIONS")
        titles = dict(re.findall(r'\bid: "([^"]+)",[^{}]*?\btitle: "([^"]+)"', l_raw.decode("utf-8"), re.S))
        questions = []
        for row in rows:
            answered = row.get("answeredBy")
            question = {"id": row["id"], "question": row["question"], "answered_by": answered,
                        "why": row.get("why"), "says": row.get("says") or [], "must_not_say": row.get("mustNotSay") or []}
            for pattern in [*question["says"], *question["must_not_say"], *([answered["holds"]] if answered and answered.get("holds") else [])]:
                if not isinstance(pattern, dict) or not isinstance(pattern.get("regex"), str):
                    raise ValueError("A pattern is not a regular expression literal.")
            question["not_graded"] = untranslatable(question)
            questions.append(question)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, UnicodeDecodeError):
        raise LabError("outpost_questions_unreadable", "Outpost's question file has a shape the lab cannot read.",
                       "The lab reads the object literals of questions.ts; a newer Outpost may need a newer lab.", 409) from None
    return {"questions": questions, "titles": {title: doc for doc, title in titles.items()},
            "files": {QUESTIONS_FILE: hashlib.sha256(q_raw).hexdigest(), LIBRARY_FILE: hashlib.sha256(l_raw).hexdigest()},
            "checkout": str(checkout), "git": outpost_git(checkout)}


# ---- judge.ts, re-implemented ----

# [excerpt: outpost_judge]
MARKER = js_regex(r"\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]")
REFUSAL = js_regex(
    r"\b(do(es)?\s+not|don['’]t|doesn['’]t|did\s+not)\s+(seem\s+to\s+)?(answer|contain|mention|provide|cover|include|say|specify"
    r"|state|address|give|have|discuss|hold)\b|\bno\s+(information|mention|answer|relevant|passage|source)|\bnot\s+(mentioned"
    r"|covered|stated|specified|found|provided|addressed|available|answered|given|included)\b|\b(cannot|can['’]t|could\s+not"
    r"|couldn['’]t|unable\s+to)\s+(answer|find|determine|provide|say)\b|\bnothing\s+(in|about)\b",
    "i")


def markers_in(text: str) -> list[int]:
    """Citation markers as Outpost reads them: "[2]" and "[1, 3]", not "[see 2]"."""
    found = set()
    for match in MARKER.finditer(text):
        found.update(int(n) for n in re.split(r"[,;]", match.group(1)))
    return sorted(found)


def is_refusal(outcome: str, text: str) -> bool:
    """Whether a reply says the library does not answer. As judge.ts's ``text.trim().slice(0, 260)``,
    only the first 260 UTF-16 units after JavaScript's trim count."""
    if outcome != "answered":
        return True
    return REFUSAL.search(utf16_units(text).strip(JS_TRIM)[:260]) is not None


def judge(question: dict, reply: dict) -> dict:
    """Outpost's verdict for one reply: correct, correct-uncited, missed, not-retrieved,
    wrong, refused, made-up or failed, with the four citation faults.

    ``reply`` has outcome, text, given (passages: marker, document, heading, quote),
    cut_short and failure, as Outpost's EvalReply does. Raises Untranslatable when a
    pattern uses a construct the lab does not translate from JavaScript."""
    construct = _construct(question)
    if construct:
        raise Untranslatable(construct)
    asked = reply["outcome"] != "nothing-found" and not (reply["failure"] and not reply["text"].strip(JS_TRIM))
    answer = question["answered_by"]
    right = [p for p in reply["given"] if answer and p["document"] == answer["document"]
             and p["heading"] == answer["heading"]
             and (not answer.get("holds") or holds_pattern(answer["holds"]).search(p["quote"]))]
    retrieved = (len(right) > 0) if answer else None
    no_faults = {"invented": False, "everything": False, "after_refusal": False, "none": False}
    if reply["failure"]:
        return {"verdict": "failed", "faults": no_faults, "asked": asked, "retrieved": retrieved, "refused": False}
    refused = is_refusal(reply["outcome"], reply["text"])
    shown = markers_in(reply["text"])
    numbers = {p["marker"] for p in reply["given"]}
    real = [m for m in shown if m in numbers]
    faults = {"invented": any(m not in numbers for m in shown),
              "everything": len(reply["given"]) >= 3 and len(real) == len(reply["given"]),
              "after_refusal": refused and len(shown) > 0,
              "none": not refused and len(real) == 0} if asked else no_faults
    forbidden = any(says_pattern(p).search(reply["text"]) for p in question["must_not_say"])
    if not answer:
        verdict = "refused" if refused and not forbidden else "made-up"
    elif refused:
        verdict = "missed" if retrieved else "not-retrieved"
    else:
        fact = all(says_pattern(p).search(reply["text"]) for p in question["says"]) and not forbidden
        if not fact:
            verdict = "wrong"
        else:
            verdict = "correct" if any(p["marker"] in real for p in right) else "correct-uncited"
    return {"verdict": verdict, "faults": faults, "asked": asked, "retrieved": retrieved, "refused": refused}
# [/excerpt: outpost_judge]


def given_passages(parts: list[dict], titles: dict) -> list[dict]:
    """The passages a request carried, in the shape Outpost's evaluation uses.

    Outpost's evaluation reads them from its answer's ``sources`` event; a replay has no
    such event, so the lab rebuilds them from the request itself: the splitter gives each
    passage's header line ("title, heading, page N") and its text. The title is matched
    against library.ts's titles, as answers-eval.ts maps titles to documents. Where a
    header line is ambiguous (a title or heading containing ", page N"), this can differ."""
    given = []
    for part in parts:
        if part["kind"] != "passage" or "marker" not in part:
            continue
        where = part["where"]
        title = next((t for t in sorted(titles, key=len, reverse=True) if where == t or where.startswith(t + ", ")), None)
        rest = where[len(title) + 2:] if title and len(where) > len(title) else ""
        heading = re.sub(r", page \d+$", "", rest) or None
        quote = part["text"].split("\n", 1)[1] if "\n" in part["text"] else ""
        given.append({"marker": part["marker"], "document": titles.get(title, title or where), "heading": heading,
                      "quote": quote.rstrip("\n")})
    return given
