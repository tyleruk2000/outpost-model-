"""The lab-wide count of looks at each held-out case: `<data>/evaluation/looks.json`.

Phase 3 kept the count of looks in each set's own file, so a second copy of the same cases
(a second garden set, or a set deleted and made again) started its own count at 0. This
count follows the case instead, across every set the lab keeps or has kept.

**What a case is, here.** Its question, nothing else (not its expected answer, its id, its
set, its part or its source). The question is compared as the copy check compares it
(`plan.question_text`: capitals folded, every run of spaces and line breaks one space), since
a question respaced or recapitalised is the same problem, whose outcome the person has
already seen. Before that, characters that print nothing (Unicode format characters such as
a zero-width space, a soft hyphen or a byte-order mark) are dropped and compatibility forms
(full-width letters and digits) read as their plain forms (NFKC), so a question that reads
the same on the page is the same case (review of phase 5). The expected answer is left out
(the coordinator's choice after that review, 28 December 2026): correcting a wrong answer
does not make the problem unseen. A question reworded is another case and starts at 0: a
limit, written in the design.

**Files written before that choice.** Version 1 identified a case by its question and its
expected answer together (`earlier_identity`, kept unchanged so its hashes are found). A
version 1 file is read with its counts and tuning record as `earlier` and `tuned_earlier`.
A case's count is the larger of its entry and its earlier one (`key` gives both), so no count
goes down. The first look that counts the case writes its entry and drops the earlier one,
which can then never be the larger, since a case's entry only grows. An earlier entry is
found only through the answer a case has, so before a set is changed or deleted its cases'
earlier entries and tuning marks are moved to their questions' (`carry`, review of this
change): an answer corrected afterwards keeps them, and nothing any case reads goes down.
A tuning run of a case the earlier record marks moves its mark the same way. A case whose
answer was corrected before this change, or whose set was deleted before it, reads what it
read before (its earlier entry for the question and answer it has now), and from its next
look on, the larger of that and the question's count.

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

**Bounds.** At most `MAX_CASES` cases are counted, earlier entries included (a set holds at
most 200 cases and the lab at most 20 sets, so 20,000 is a hundred sets' worth of held-out
cases deleted and made anew); a look that would count more is refused, never trimmed, since
dropping a count would lower it; the same bound holds for the tuning record. The file is read
only up to `MAX_BYTES`; a file larger, not JSON, of another version or with a count that is
not a whole number of at least 1 is damaged: it is left as it is, and every look and every
count is refused until the person removes it or resets the data (a damaged count is never
read as 0).
"""

import hashlib
import json
import re
import threading
import unicodedata
from collections.abc import Iterable
from decimal import Context, Decimal, InvalidOperation

from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError

from .plan import question_text
from .store import folder

FILE = "looks.json"
VERSION = 2  # 1: identities of the question and expected answer together (`earlier_identity`)
MAX_CASES = 20_000
MAX_BYTES = 4 * 1024 * 1024  # about 2.8 MB with both at MAX_CASES; room to spare
EXACT = Context(prec=200)  # for `normalize`: the default 28 digits would round a long answer
HASH = re.compile(r"[0-9a-f]{64}\Z")

Key = tuple[str, str | None]  # a case's identity and its version 1 identity (None: none to look for)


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


def _question(case: dict):
    question = case.get("question")
    return question_text(_plain(question) if isinstance(question, str) else question)


def identity(case: dict) -> str:
    """A case's identity for the count: the SHA-256 of its question as the lab compares it
    (`question_text` after `_plain`), in a JSON list of one, so it is never a version 1 hash."""
    raw = json.dumps([_question(case)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def earlier_identity(case: dict) -> str:
    """A case's identity as version 1 wrote it: the SHA-256 of its question and expected
    answer, each as the lab compares them. Only read, to find the counts those files hold."""
    raw = json.dumps([_question(case), answer_text(case.get("expected"))],
                     ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def key(case: dict) -> Key:
    """What the ledger is given for a case: its identity and its version 1 identity."""
    return identity(case), earlier_identity(case)


def _grouped(keys: Iterable[str | Key]) -> dict[str, set[str]]:
    """Each identity named (in the order first named) with the earlier identities named with it.
    A bare identity has none."""
    found: dict[str, set[str]] = {}
    for item in keys:
        name, earlier = (item, None) if isinstance(item, str) else item
        found.setdefault(name, set())
        if earlier is not None:
            found[name].add(earlier)
    return found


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


def _counts(value) -> bool:
    return isinstance(value, dict) and all(
        isinstance(k, str) and HASH.fullmatch(k) and isinstance(n, int) and not isinstance(n, bool) and n >= 1
        for k, n in value.items())


def _hashes(value) -> bool:
    return isinstance(value, list) and all(isinstance(k, str) and HASH.fullmatch(k) for k in value)


class _Kept:
    """The file as read: counts and tuning record by identity, and the version 1 ones."""

    def __init__(self, cases: dict[str, int], earlier: dict[str, int], tuned: set[str], tuned_earlier: set[str]):
        self.cases, self.earlier, self.tuned, self.tuned_earlier = cases, earlier, tuned, tuned_earlier

    def count(self, name: str, earlier: set[str]) -> int:
        return max([self.cases.get(name, 0), *(self.earlier.get(e, 0) for e in earlier)])


class LookLedger:
    """The count of looks at each held-out case, by `identity`, for the whole lab, and the
    cases tuning runs have scored (`tuned`), so a held-out case scored as a tuning case
    elsewhere is said to be not unseen.

    Each method takes cases as `key(case)` (an identity alone also works, with no version 1
    entry to look for)."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.lock = threading.Lock()

    def _read(self) -> _Kept:
        try:
            with folder(self.data_dir) as root, root.open(FILE, "rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
        except (FileNotFoundError, NotADirectoryError):
            return _Kept({}, {}, set(), set())
        except (OSError, UnsafeFile, LabError):  # a link, not a plain file
            raise _damaged() from None
        try:
            value = json.loads(raw) if len(raw) <= MAX_BYTES else None
        except (ValueError, RecursionError):
            value = None
        if not isinstance(value, dict):
            raise _damaged()
        if value.get("v") == 1:  # every entry is an earlier one
            cases, tuned = {}, []
            earlier, tuned_earlier = value.get("cases"), value.get("tuned", [])
        elif value.get("v") == VERSION:
            cases, earlier, tuned, tuned_earlier = (value.get(k) for k in ("cases", "earlier", "tuned",
                                                                            "tuned_earlier"))
        else:
            raise _damaged()
        if not (_counts(cases) and _counts(earlier) and _hashes(tuned) and _hashes(tuned_earlier)):
            raise _damaged()
        if len(cases) + len(earlier) > MAX_CASES or len(tuned) + len(tuned_earlier) > MAX_CASES:
            raise _damaged()
        return _Kept(cases, earlier, set(tuned), set(tuned_earlier))

    def _write(self, kept: _Kept) -> None:
        raw = json.dumps({"v": VERSION, "cases": kept.cases, "earlier": kept.earlier, "tuned": sorted(kept.tuned),
                          "tuned_earlier": sorted(kept.tuned_earlier)},
                         separators=(",", ":"), sort_keys=True).encode("utf-8")
        try:
            with folder(self.data_dir, create=True) as root:
                root.write(FILE, raw, durable=True, strict=True)
        except UnsafeFile:
            raise _damaged() from None

    def counts(self, keys: list[str | Key]) -> list[int]:
        """The looks at each case named, 0 for one never looked at."""
        with self.lock:
            kept = self._read()
        return [kept.count(*_grouped([item]).popitem()) for item in keys]

    def summary(self, keys: list[str | Key]) -> dict:
        """For a list of cases (one per identity): how many, how many have been looked at, and
        the least and most looks at any one of them."""
        named = _grouped(keys)
        with self.lock:
            kept = self._read()
        found = [kept.count(name, earlier) for name, earlier in named.items()]
        return {"cases": len(found), "looked": sum(1 for n in found if n), "least": min(found, default=0),
                "most": max(found, default=0)}

    def record(self, keys: list[str | Key]) -> list[int]:
        """Count one look at each case named (once per identity, however often it is named),
        written whole and durably before this returns; the new counts, in the order named.
        Each count is one more than the larger of the case's entry and its earlier ones, which
        are dropped as it is written."""
        named = _grouped(keys)
        with self.lock:
            kept = self._read()
            dropped = {e for earlier in named.values() for e in earlier} & set(kept.earlier)
            if len(set(kept.cases) | set(named)) + len(kept.earlier) - len(dropped) > MAX_CASES:
                raise _full()
            for name, earlier in named.items():
                kept.cases[name] = kept.count(name, earlier) + 1
            for name in dropped:
                del kept.earlier[name]
            self._write(kept)
            return [kept.cases[name] for name in named]

    def carry(self, keys: list[str | Key]) -> None:
        """Move the version 1 entries of the cases named to their question's entries, before a
        case's question or expected answer can change or its set goes (`SetStore.change`, the
        set's deletion): an earlier entry is found only through the answer the case has, so an
        answer corrected first would orphan it. Each count becomes the larger of the two and the
        tuning record the union, so nothing any case reads goes down, and the file never grows.
        Nothing to move writes nothing. A count that cannot be read carries nothing: it refuses
        every look until the person removes it or resets the data."""
        named = _grouped(keys)
        with self.lock:
            try:
                kept = self._read()
            except LabError:
                return
            changed = False
            for name, earlier in named.items():
                if moved := earlier & set(kept.earlier):
                    kept.cases[name] = kept.count(name, earlier)
                    for e in moved:
                        del kept.earlier[e]
                    changed = True
                if marked := earlier & kept.tuned_earlier:
                    kept.tuned.add(name)
                    kept.tuned_earlier -= marked
                    changed = True
            if changed:
                self._write(kept)

    def tuned(self, keys: list[str | Key]) -> set[str]:
        """Of the cases named, the identities of those a tuning run anywhere in this lab has
        scored (`scored_as_tuning`, or the version 1 record of it)."""
        named = _grouped(keys)
        with self.lock:
            kept = self._read()
        return {name for name, earlier in named.items() if name in kept.tuned or earlier & kept.tuned_earlier}

    def scored_as_tuning(self, keys: list[str | Key]) -> None:
        """Remember that a tuning run scores these cases, before it starts (review of phase 5).

        Its outcomes reach that set's report with no look counted. Kept by identity only (a
        hash, no case text), so the same cases held out in another set are said to be not
        unseen even after this set is deleted or the case edited; only the data reset forgets
        it. A record that cannot be written refuses the run (`evaluation_looks_damaged` or
        `evaluation_looks_full`), since forgetting it would let a seen case read as unseen."""
        grouped = _grouped(keys)
        named = set(grouped)
        with self.lock:
            kept = self._read()
            # A case the version 1 record holds is moved to its question's mark, not added beside it
            # (review: a run of cases that record held would otherwise be refused at the bound).
            moved = False
            for name, earlier in grouped.items():
                if marked := earlier & kept.tuned_earlier:
                    kept.tuned.add(name)
                    kept.tuned_earlier -= marked
                    moved = True
            if named <= kept.tuned and not moved:
                return
            if len(kept.tuned | named) + len(kept.tuned_earlier) > MAX_CASES:
                raise LabError("evaluation_looks_full", f"The lab's record of the cases tuning runs have scored "
                               f"already holds {MAX_CASES:,} cases, the most it keeps, so this run cannot be "
                               "recorded and does not start. A record is never dropped to make room.",
                               "Resetting the lab's data removes the record with every other.", 409)
            kept.tuned |= named
            self._write(kept)
