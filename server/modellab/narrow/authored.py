"""The authored test: its file, the checks by code every item must pass, and the two counts no arm can beat.

`authored_test.json` was written for this repository by an agent that had not written
the slip generator (`slips.py`) and had not seen its code or its output, from a brief that
gave the word list's source file, the 130 test words, the format below and the design's
section "The authored test"; a second agent checked each item (who wrote and who checked
is in the file and in the design's "as built" notes). It belongs to the built-in sample's
word list and split only.

**Parts** (`PARTS`):

- `slip` (260): a short household query with one slip in one test word: `slip` is the
  typed word, `word` the intended test word and `kind` one of the generator's seven kinds
  (`slips.KINDS`) or `outside` with `outside` naming one of two kinds the generator never
  makes: `extra_letter` (one letter added that is not a double) or `by_sound` (a spelling
  by sound 3 or more edits away). Two per test word, of two different kinds.
- `clean_rare` (20): every word spelt right, one of them held by one passage only, so the
  trigger fires on it; right when nothing is offered.
- `clean_offerable` (20): every word offerable, so nothing triggers; shown, not scored.
- `real_word` (20): a real word typed for another (`typed`, `meant`); nothing triggers, so
  no arm here can see it; shown, not scored.

The 30 nonsense strings are the distillation lesson's own (`distil/outside.json`, kind
"nonsense"), not written for this file.

**Checks** (`item_problems`, `set_problems`, `totals_problems`), run on every item before
the file is committed and by a test after: exactly one word of a slip query triggers and
it is the slip; its intended word is a test word; the slip is one slip of its named kind
(for `two`, two edits of the six simple kinds; for `outside`, as above); the other parts
as stated.

**The ceiling** (`ceiling`): how many slips lie beyond the rule's limit and how many have
another offerable word as near as the intended one or nearer. Computed before any arm read
the test, committed in `ceiling.json`, and checked by a test.

Only `load` reads the file, and only `evaluate.authored_for_scoring` calls it to score,
after it has checked that a frozen configuration exists.
"""

import hashlib
import json
from pathlib import Path

from modellab.distil import task as distil_task

from . import counted, rule, slips
from .words import WordList, split

HERE = Path(__file__).parent
AUTHORED_FILE = HERE / "authored_test.json"
CEILING_FILE = HERE / "ceiling.json"
PARTS = ("slip", "clean_rare", "clean_offerable", "real_word")
SCORED = ("slip", "clean_rare", "nonsense")
OUTSIDE = ("extra_letter", "by_sound")
COUNTS = {"slip": 260, "clean_rare": 20, "clean_offerable": 20, "real_word": 20}
OUTSIDE_COUNT = 50
KIND_RANGE = (25, 35)  # "about 30" of each of the generator's seven kinds
MAX_QUERY = 60
QUERY_CHARACTERS = set("abcdefghijklmnopqrstuvwxyz '")
OUTSIDE_FILE = Path(distil_task.__file__).with_name("outside.json")


def file_sha256() -> str:
    """The SHA-256 of the committed file's bytes."""
    return hashlib.sha256(AUTHORED_FILE.read_bytes()).hexdigest()


def load() -> dict:
    """The committed authored test as stored (callers that score go through `evaluate.authored_for_scoring`)."""
    return json.loads(AUTHORED_FILE.read_text(encoding="utf-8"))


def protected_slips() -> list[str]:
    """Every authored slip, which the known-words split keeps out of its training lines (no outcome is read)."""
    if not AUTHORED_FILE.exists():
        return []
    return [entry["slip"] for entry in load()["items"] if entry.get("part") == "slip"]


def queries() -> list[str]:
    """Every query the authored test's read counts a look at: the 320 authored items and the 30 nonsense strings."""
    if not AUTHORED_FILE.exists():
        return []
    return [entry["query"] for entry in (*load()["items"], *nonsense())]


def held_out_words() -> set[str]:
    """Every word of every query the read counts (`queries`: the 320 authored items and the 30 nonsense strings),
    which the development cases leave out so that development and held-out data share no string; no outcome is
    read."""
    return {word for query in queries() for word in split(query)}


def summary() -> dict:
    """What the page may show of the authored test: who wrote and checked it, counts by part and kind, the
    ceiling; never an item's text."""
    if not AUTHORED_FILE.exists():
        return {"present": False}
    data = load()
    items = data["items"]
    slipped = [entry for entry in items if entry.get("part") == "slip"]
    committed = json.loads(CEILING_FILE.read_text(encoding="utf-8")) if CEILING_FILE.exists() else None
    return {"present": True, "sha256": file_sha256(), "written_by": data.get("written_by"),
            "checked_by": data.get("checked_by"), "written_on": data.get("written_on"),
            "parts": {part: sum(1 for entry in items if entry.get("part") == part) for part in PARTS}
            | {"nonsense": len(nonsense())},
            "kinds": {kind: sum(1 for entry in slipped if entry.get("kind") == kind) for kind in (*slips.KINDS, "outside")},
            "outside": {sort: sum(1 for entry in slipped if entry.get("outside") == sort) for sort in OUTSIDE},
            "ceiling": committed}


def nonsense() -> list[dict]:
    """The distillation lesson's 30 nonsense strings, as items of the part `nonsense`."""
    found = json.loads(OUTSIDE_FILE.read_text(encoding="utf-8"))["items"]
    return [{"id": entry["id"], "part": "nonsense", "query": entry["query"]} for entry in found
            if entry["kind"] == "nonsense"]


def _is_kind(kind: str, slip: str, word: str) -> bool:
    """Whether `slip` is one slip of the generator's `kind` in `word`."""
    n = len(word)
    if kind == "drop":
        return any(word[:i] + word[i + 1:] == slip for i in range(n))
    if kind == "double":
        return any(word[:i + 1] + word[i:] == slip for i in range(n))
    if kind == "swap":
        return any(word[i] != word[i + 1] and word[:i] + word[i + 1] + word[i] + word[i + 2:] == slip
                   for i in range(n - 1))
    if len(slip) != n:
        return False
    changed = [i for i in range(n) if slip[i] != word[i]]
    if kind == "near_key":
        return len(changed) == 1 and changed[0] > 0 and slip[changed[0]] in slips.NEIGHBOURS[word[changed[0]]]
    if kind == "first_key":
        return changed == [0] and slip[0] in slips.NEIGHBOURS[word[0]]
    if kind == "any_letter":
        return len(changed) == 1
    return False


def _kind_problem(entry: dict) -> str | None:
    slip, word, kind = entry["slip"], entry["word"], entry["kind"]
    if kind == "outside":
        sort = entry.get("outside")
        if sort == "extra_letter":
            found = counted.edits(word, slip)
            if not (len(found) == 1 and found[0][0] == "insert"):
                return f"{slip} is not one added letter that is not a double in {word}"
            return None
        if sort == "by_sound":
            edits = rule.distance(slip, word)
            return None if edits >= 3 else f"{slip} is {edits} edits from {word}: a spelling by sound must be 3 or more"
        return f"its outside kind must be one of {', '.join(OUTSIDE)}"
    if kind == "two":
        found = counted.edits(word, slip)
        if rule.distance(slip, word) == 2 and all(edit in ("drop", "double", "swap", "replace") for edit, _ in found):
            return None
        return f"{slip} is not two slips of the generator's kinds in {word}"
    if kind not in slips.KINDS:
        return f"its kind {kind!r} is not one of the generator's or outside"
    return None if _is_kind(kind, slip, word) else f"{slip} is not one {kind} slip of {word}"


def _shape(entry) -> str | None:
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or entry.get("part") not in PARTS:
        return "it is not an item with an id and a part"
    query = entry.get("query")
    if not isinstance(query, str) or not 0 < len(query) <= MAX_QUERY or set(query) - QUERY_CHARACTERS \
            or query != " ".join(query.split()):
        return f"its query must be 1 to {MAX_QUERY} lower-case letters, apostrophes and single spaces"
    needed = {"slip": ("slip", "word", "kind"), "real_word": ("typed", "meant")}.get(entry["part"], ())
    if any(not isinstance(entry.get(name), str) or not entry[name] for name in needed):
        return f"it needs {', '.join(needed)}"
    return None


def item_problems(items, listed: WordList, test_words) -> dict[str, list[str]]:
    """Each item's problems in words, by id (items with none left out)."""
    tests = set(test_words)
    found: dict[str, list[str]] = {}
    seen: set[str] = set()
    for entry in items:
        mine: list[str] = []
        shape = _shape(entry)
        key = entry.get("id") if isinstance(entry, dict) else None
        if shape is not None:
            found[str(key)] = [shape]
            continue
        if key in seen:
            mine.append("its id is used twice")
        seen.add(key)
        typed = split(entry["query"])
        triggering = [word for word in dict.fromkeys(typed) if listed.triggers(word)]
        part = entry["part"]
        if part == "slip":
            if triggering != [entry["slip"]]:
                if len(triggering) == 1:
                    mine.append(f"the word that triggers is {triggering[0]}, not the slip {entry['slip']}")
                else:
                    mine.append(f"{len(triggering)} words trigger ({', '.join(triggering)}): exactly one must")
            if typed.count(entry["slip"]) > 1:
                mine.append("its slip appears twice")
            if entry["word"] not in tests:
                mine.append(f"its intended word {entry['word']} is not a test word")
            if entry["slip"] == entry["word"]:
                mine.append("its slip is its word")
            else:
                problem = _kind_problem(entry)
                if problem:
                    mine.append(problem)
        elif part == "clean_rare":
            if len(triggering) != 1 or listed.count(triggering[0]) != 1:
                mine.append("it must hold exactly one word held by one passage, and no other word that triggers")
        elif part == "clean_offerable":
            if triggering:
                mine.append(f"a word triggers ({', '.join(triggering)}): none may")
            if not any(len(word) >= 3 for word in typed):
                mine.append("it has no word of 3 letters or more")
        elif part == "real_word":
            if triggering:
                mine.append(f"a word triggers ({', '.join(triggering)}): none may")
            if entry["typed"] not in typed:
                mine.append(f"its typed word {entry['typed']} is not in the query")
            if entry["meant"] == entry["typed"]:
                mine.append(f"its meant word must differ from the typed word {entry['typed']}")
            elif set(entry["meant"]) - set(slips.LETTERS):
                mine.append("its meant word must be letters a to z")
        if mine:
            found[key] = mine
    return found


def set_problems(items, test_words) -> list[str]:
    """Each test word must have two slip items of two different kinds."""
    found = []
    for word in sorted(test_words):
        kinds = [(entry["kind"], entry.get("outside")) for entry in items
                 if entry.get("part") == "slip" and entry.get("word") == word]
        if len(kinds) != 2:
            found.append(f"{word} has {len(kinds)} slip{'' if len(kinds) == 1 else 's'}: each test word needs 2")
        elif kinds[0] == kinds[1]:
            named = kinds[0][0] if kinds[0][1] is None else f"{kinds[0][0]}, {kinds[0][1]}"
            found.append(f"{word} has 2 slips of one kind ({named}): its two must differ")
    return found


def totals_problems(items) -> list[str]:
    """The design's counts: 260 slips (50 outside, each generator kind about 30) and 20 of each other part."""
    found = []
    for part, wanted in COUNTS.items():
        have = sum(1 for entry in items if entry.get("part") == part)
        if have != wanted:
            found.append(f"{have} items of part {part}, not {wanted}")
    kinds = [entry.get("kind") for entry in items if entry.get("part") == "slip"]
    if kinds.count("outside") != OUTSIDE_COUNT:
        found.append(f"{kinds.count('outside')} slips outside the generator, not {OUTSIDE_COUNT}")
    low, high = KIND_RANGE
    for kind in slips.KINDS:
        if not low <= kinds.count(kind) <= high:
            found.append(f"{kinds.count(kind)} slips of kind {kind}, not {low} to {high}")
    queries = [entry.get("query") for entry in items]
    if len(set(queries)) != len(queries):
        found.append("a query is used twice")
    return found


def ceiling(items, listed: WordList) -> dict:
    """Of the slip items: how many lie beyond the rule's limit, and how many have another offerable word as near."""
    slipped = [entry for entry in items if entry.get("part") == "slip"]
    beyond = another = 0
    for entry in slipped:
        edits = rule.distance(entry["slip"], entry["word"])
        beyond += edits > rule.limit_for(entry["slip"])
        another += any(word != entry["word"] and rule.distance(entry["slip"], word, edits) <= edits
                       for word in listed.offerable)
    return {"slips": len(slipped), "beyond_limit": beyond, "another_as_near": another}
