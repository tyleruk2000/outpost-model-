"""The lab-wide count of looks at each held-out case: `<data>/evaluation/looks.json`.

Phase 3 kept the count of looks in each set's own file, so a second copy of the same cases
(a second garden set, or a set deleted and made again) started its own count at 0. This
count follows the case instead, across every set the lab keeps or has kept.

**What a case is, here.** What is scored: its question and its expected answer, nothing
else (not its id, its set, its part or its source). The question is compared as the copy
check compares it (`plan.question_text`: capitals folded, every run of spaces and line
breaks one space), since a question respaced or recapitalised is the same problem, whose
outcome the person has already seen. Before that, characters that print nothing (Unicode
format characters such as a zero-width space, a soft hyphen or a byte-order mark) are
dropped and compatibility forms (full-width letters and digits) read as their plain forms
(NFKC), so a question that reads the same on the page is the same case (review of phase 5). The answer is compared as the scorers compare it: a
number as a `Decimal` (30, 30.0 and the text "30" are one answer), a text folded for case
and trimmed (the exact-text scorer). So a changed expected answer is another case and
starts at 0: a limit, written in the design, since that case is scored differently.

**What adds to it.** Every held-out figure the lab makes for the person (the routes'
held-out check, `views.held_out`, the only place one is made) adds one to each held-out
case the figure covers, once per look. The count is written before the figure is
answered: when it cannot be written (full, damaged, a link), the look is refused and no
figure is shown.

**What removes it.** Only the data reset, which removes the whole `evaluation` folder.
Deleting a set (or every set) in Storage keeps it, so the same cases made again in any set
carry their count; nothing on the page lowers it.

**What a tuning run scored.** The same file keeps, by identity only, every case a tuning
run anywhere in the lab has been started on (`scored_as_tuning`, before the run starts):
its outcomes are in that set's report with no look counted, so a held-out case with that
identity in any set is said to be not unseen, even after the other set is deleted or the
case edited there. Only the data reset forgets it.

**Bounds.** At most `MAX_CASES` cases are counted (a set holds at most 200 cases and the lab
at most 20 sets, so 20,000 is a hundred sets' worth of held-out cases deleted and made
anew); a look that would count more is refused, never trimmed, since dropping a count
would lower it; the same bound holds for the tuning record. The file is read only up to
`MAX_BYTES`; a file larger, not JSON, of another version or with a count that is not a
whole number of at least 1 is damaged: it
is left as it is, and every look and every count is refused until the person removes it
or resets the data (a damaged count is never read as 0).
"""

import hashlib
import json
import re
import threading
import unicodedata
from decimal import Context, Decimal, InvalidOperation

from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError

from .plan import question_text
from .store import folder

FILE = "looks.json"
VERSION = 1
MAX_CASES = 20_000
MAX_BYTES = 4 * 1024 * 1024  # about 2.8 MB with both at MAX_CASES; room to spare
EXACT = Context(prec=200)  # for `normalize`: the default 28 digits would round a long answer
HASH = re.compile(r"[0-9a-f]{64}\Z")


def _plain(text: str) -> str:
    """Text as it reads on the page: compatibility forms as their plain forms (NFKC) and
    format characters (Unicode category Cf: zero-width spaces, soft hyphens, marks of
    direction, the byte-order mark), which print nothing, left out."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if unicodedata.category(ch) != "Cf")


def answer_text(expected: object) -> str:
    """An expected answer as the scorers compare it: a number (or a text that is one) in
    plain decimal form without trailing zeros, any other text folded for case and trimmed."""
    if isinstance(expected, bool):
        return str(expected).casefold()
    if isinstance(expected, str):
        expected = _plain(expected)
    if isinstance(expected, (int, float, str)):
        try:
            number = Decimal(str(expected).strip())
        except InvalidOperation:
            number = None
        if number is not None and number.is_finite():
            # -0 is 0, as the scorers compare; a precision past any answer's 64 characters, so
            # two long numbers are never rounded into one.
            number = abs(number) if number.is_zero() else number
            return format(number.normalize(EXACT), "f")
    return " ".join(str(expected).casefold().split())


def identity(case: dict) -> str:
    """A case's identity for the count: the SHA-256 of its question and expected answer, each
    as the lab compares them (`question_text` after `_plain`, `answer_text`)."""
    question = case.get("question")
    raw = json.dumps([question_text(_plain(question) if isinstance(question, str) else question),
                      answer_text(case.get("expected"))],
                     ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _damaged() -> LabError:
    return LabError("evaluation_looks_damaged", "The lab's count of looks at the held-out cases "
                    f"(evaluation/{FILE} in the data folder) cannot be read as the lab wrote it, so no held-out "
                    "figure is shown: a count that cannot be read is not taken as no looks.",
                    "Put the file back as it was, or reset the lab's data, which removes it.", 409)


def _full() -> LabError:
    return LabError("evaluation_looks_full", f"The lab's count of looks already holds {MAX_CASES:,} held-out "
                    "cases, the most it keeps, so this look cannot be counted and no figure is shown. A count "
                    "is never dropped to make room, since that would lower it.",
                    "Resetting the lab's data removes the count with every other record.", 409)


class LookLedger:
    """The count of looks at each held-out case, by `identity`, for the whole lab, and the
    cases tuning runs have scored (`tuned`), so a held-out case scored as a tuning case
    elsewhere is said to be not unseen."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.lock = threading.Lock()

    def _read(self) -> tuple[dict[str, int], set[str]]:
        """The counts of looks, and the cases a tuning run has scored (`tuned`)."""
        try:
            with folder(self.data_dir) as root, root.open(FILE, "rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
        except (FileNotFoundError, NotADirectoryError):
            return {}, set()
        except (OSError, UnsafeFile, LabError):  # a link, not a plain file
            raise _damaged() from None
        try:
            value = json.loads(raw) if len(raw) <= MAX_BYTES else None
        except (ValueError, RecursionError):
            value = None
        cases = value.get("cases") if isinstance(value, dict) and value.get("v") == VERSION else None
        tuned = value.get("tuned", []) if isinstance(value, dict) else None
        if not isinstance(cases, dict) or len(cases) > MAX_CASES or not all(
                isinstance(k, str) and HASH.fullmatch(k) and isinstance(n, int) and not isinstance(n, bool) and n >= 1
                for k, n in cases.items()):
            raise _damaged()
        if not isinstance(tuned, list) or len(tuned) > MAX_CASES or not all(
                isinstance(k, str) and HASH.fullmatch(k) for k in tuned):
            raise _damaged()
        return cases, set(tuned)

    def _write(self, kept: dict[str, int], tuned: set[str]) -> None:
        raw = json.dumps({"v": VERSION, "cases": kept, "tuned": sorted(tuned)}, separators=(",", ":"),
                         sort_keys=True).encode("utf-8")
        try:
            with folder(self.data_dir, create=True) as root:
                root.write(FILE, raw, durable=True, strict=True)
        except UnsafeFile:
            raise _damaged() from None

    def counts(self, identities: list[str]) -> list[int]:
        """The looks at each case named, 0 for one never looked at."""
        with self.lock:
            kept, _ = self._read()
        return [kept.get(name, 0) for name in identities]

    def summary(self, identities: list[str]) -> dict:
        """For a list of cases: how many, how many have been looked at, and the least and most
        looks at any one of them."""
        found = self.counts(list(dict.fromkeys(identities)))
        return {"cases": len(found), "looked": sum(1 for n in found if n), "least": min(found, default=0),
                "most": max(found, default=0)}

    def record(self, identities: list[str]) -> list[int]:
        """Count one look at each case named (once, however often it is named), written whole
        and durably before this returns; the new counts, in the order named."""
        named = list(dict.fromkeys(identities))
        with self.lock:
            kept, tuned = self._read()
            if len(set(kept) | set(named)) > MAX_CASES:
                raise _full()
            for name in named:
                kept[name] = kept.get(name, 0) + 1
            self._write(kept, tuned)
            return [kept[name] for name in named]

    def tuned(self, identities: list[str]) -> set[str]:
        """Of the cases named, those a tuning run anywhere in this lab has scored (`scored_as_tuning`)."""
        with self.lock:
            _, tuned = self._read()
        return set(identities) & tuned

    def scored_as_tuning(self, identities: list[str]) -> None:
        """Remember that a tuning run scores these cases, before it starts (review of phase 5).

        Its outcomes reach that set's report with no look counted. Kept by identity only (a
        hash, no case text), so the same cases held out in another set are said to be not
        unseen even after this set is deleted or the case edited; only the data reset forgets
        it. A record that cannot be written refuses the run (`evaluation_looks_damaged` or
        `evaluation_looks_full`), since forgetting it would let a seen case read as unseen."""
        named = set(identities)
        with self.lock:
            kept, tuned = self._read()
            if named <= tuned:
                return
            if len(tuned | named) > MAX_CASES:
                raise LabError("evaluation_looks_full", f"The lab's record of the cases tuning runs have scored "
                               f"already holds {MAX_CASES:,} cases, the most it keeps, so this run cannot be "
                               "recorded and does not start. A record is never dropped to make room.",
                               "Resetting the lab's data removes the record with every other.", 409)
            self._write(kept, tuned | named)
