"""The split by word and the training lines: what the GPT and the counted model learn from, made by code.

**The split** (`split`): the offerable words, sorted, with "battery" (the worked example)
pinned to the test words, are shuffled by `random.Random(SPLIT_SEED)`; the first 129 of
the shuffle join it as the 130 test words, the next 65 are the development words and the
other 235 are training words. Every word held by one passage only is a training word too.
The split is committed in `split.json` with its SHA-256 and a test checks the code still
makes it.

**A line** is the typed word, `>`, the answer and `.`: `vattery>battery.`; "nothing" is
the empty answer, `zqxv>.`. The model is given the part up to `>` and writes until `.`.

**Two splits** (decision 8):

- `new` (the headline): the training words only, each as `word>word.` and with one slip of
  each kind (`TRAIN_SLIP_SEED`). No test or development word is in any line.
- `known`: every listed word, each as `word>word.` and with one slip of each kind
  (`KNOWN_SLIP_SEED`, another seed), then the protect step (`protect`): a line is removed
  when its typed word equals a protected slip (each authored test slip and each
  development slip), or is one Damerau–Levenshtein edit from one, except a `word>word.`
  line. The removals are counted in the distillation funnel's format
  (`distil/funnel.py` `Removals`) with the ten closest slips kept.

**Held-out words left out of both splits** (lab-jr5, the owner's decision of 29 December
2026): after the protect step, every line but `word>word.` whose typed word equals a word of a
query the read scores (`authored.held_out_words`: the 320 authored items and the 30 nonsense
strings) is removed and counted (`Lines.withheld`, counts only), and no nothing string is such
a word. Exact equality only: the one-edit rule stays the known-words split's alone. Until then
the new-words split kept out test and development *words* but not a training word's slip that
happens to be the same string as an authored slip, and the protect step's set never held the
nonsense strings' words: the frozen lines held 7 new-words lines whose typed word is one of 5
authored slips and 1 whose typed word is a word of a nonsense string, and 2 known-words lines
whose typed word is a word of a nonsense string. `withheld=()` still makes those lines, the ones
the recorded runs of 28 December 2026 were trained on (`frozen.json`).

**Nothing lines**: as many as the `drop` kind has lines in the split, each a string of 3
to 10 random letters (`NOTHING_SEED`) with no offerable word within 3 edits, answered with
nothing. Without them the GPT would offer a word for every string by construction.

**Development cases** (`development_cases`): one slip of each kind of each development
word, made with a seed of their own (`DEV_SLIP_SEED`), numbered in the order made, less any
whose slip is the same string as a word of a query the read scores (`authored.held_out_words`:
the authored items and the 30 nonsense strings), so development and held-out data share no
string: a development word's slip can equal a test word's slip, or a word of a nonsense
string. The queries' words are read only to leave cases out; no authored outcome is. On the
built-in sample this leaves 441 of the 444 slips made (3 were taken out on 29 December 2026,
after the one read: 2 authored slips and 1 word of a nonsense string; `amendment.json`); the
numbering keeps its gaps, so a case's id never changes. The known-words split still keeps out
every development slip made, those 3 included (`NarrowLab.protected`).
"""

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from modellab.distil.funnel import Removals

from . import authored, rule, slips
from .words import WordList

HERE = Path(__file__).parent
SPLIT_FILE = HERE / "split.json"
SPLIT_SEED = 0
TRAIN_SLIP_SEED = 1
DEV_SLIP_SEED = 2
KNOWN_SLIP_SEED = 3
NOTHING_SEED = 4
TEST_WORDS = 130
DEV_WORDS = 65
PINNED = ("battery",)
SEPARATOR = ">"
END = "."
NOTHING_DISTANCE = 3
NOTHING_LETTERS = (3, 10)
CLOSEST = 10
SPLITS = ("new", "known")


@dataclass(frozen=True)
class Split:
    """The offerable words by role: test, development and training (each sorted)."""

    test: tuple[str, ...]
    dev: tuple[str, ...]
    train: tuple[str, ...]


def split(listed: WordList) -> Split:
    """The fixed split of the offerable words (130 test, 65 development, the rest training)."""
    pinned = [word for word in PINNED if word in listed.offerable]
    rest = [word for word in listed.offerable if word not in pinned]
    random.Random(SPLIT_SEED).shuffle(rest)
    test_n = min(TEST_WORDS, len(listed.offerable)) - len(pinned)
    test = pinned + rest[:test_n]
    dev = rest[test_n:test_n + DEV_WORDS]
    train = rest[test_n + DEV_WORDS:]
    return Split(tuple(sorted(test)), tuple(sorted(dev)), tuple(sorted(train)))


def split_sha256(chosen: Split) -> str:
    """The SHA-256 of the three word lists as canonical JSON."""
    raw = json.dumps({"test": chosen.test, "dev": chosen.dev, "train": chosen.train}, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def split_record(chosen: Split) -> dict:
    """The split as `split.json` keeps it."""
    return {"seed": SPLIT_SEED, "pinned": list(PINNED), "test": list(chosen.test), "dev": list(chosen.dev),
            "train": list(chosen.train), "sha256": split_sha256(chosen)}


def committed_split() -> dict:
    """The split committed with the lesson."""
    return json.loads(SPLIT_FILE.read_text(encoding="utf-8"))


def line(typed: str, answer: str) -> str:
    """One training line: `typed>answer.` (an empty answer is "nothing")."""
    return f"{typed}{SEPARATOR}{answer}{END}"


def parse(text: str) -> tuple[str, str]:
    """A line's typed word and answer."""
    typed, _, rest = text.partition(SEPARATOR)
    return typed, rest[:-1] if rest.endswith(END) else rest


@dataclass
class Lines:
    """Training lines with each one's kind (`identity`, a slip kind or `nothing`), and the protect step's record;
    `withheld` counts the lines left out because their typed word is a word of a held-out query (never which)."""

    lines: list[str]
    kinds: list[str]
    dropped: dict = field(default_factory=dict)
    removals: list = field(default_factory=list)
    closest: list = field(default_factory=list)
    withheld: dict = field(default_factory=lambda: {"lines": 0, "words": 0})

    def sha256(self) -> str:
        """The SHA-256 of the lines in order, one per line."""
        return hashlib.sha256("\n".join(self.lines).encode("utf-8")).hexdigest()


def nothing_strings(listed: WordList, count: int, *, seed: int = NOTHING_SEED, avoid=()) -> list[str]:
    """`count` strings of random letters with no offerable word within 3 edits."""
    rng = random.Random(seed)
    found: list[str] = []
    taken = set(avoid)
    low, high = NOTHING_LETTERS
    while len(found) < count:
        text = "".join(rng.choice(slips.LETTERS) for _ in range(rng.randint(low, high)))
        if text in taken or not listed.triggers(text):
            continue
        if all(_surplus(text, word) > NOTHING_DISTANCE or rule.distance(text, word, NOTHING_DISTANCE) > NOTHING_DISTANCE
               for word in listed.offerable):
            found.append(text)
            taken.add(text)
    return found


def _surplus(a: str, b: str) -> int:
    """A floor under the edit distance that is cheap to count: one edit (a letter added, dropped or changed, or two
    side by side swapped) takes at most one letter out of a string's letters and puts at most one in, so two strings
    are at least as far apart as the larger number of letters one has that the other lacks. It only spares the full
    distance for pairs that are certainly too far: without it the overview's first reading took 10 to 24 seconds."""
    spare = list(b)
    lacking = 0
    for letter in a:
        if letter in spare:
            spare.remove(letter)
        else:
            lacking += 1
    return max(lacking, len(spare))


def _letters(text: str) -> int:
    """The set of characters in a string as bits of one number, for a quick count of those another string lacks."""
    bits = 0
    for letter in text:
        bits |= 1 << (ord(letter) % 64)
    return bits


def _deletions(text: str) -> set[str]:
    """The text and every string one letter shorter: two strings one edit apart (added, dropped, changed or two
    side by side swapped) always share one."""
    return {text, *(text[:i] + text[i + 1:] for i in range(len(text)))}


def protect(texts: list[str], protected) -> tuple[list[str], list[dict]]:
    """Remove each line whose typed word equals a protected slip or is one edit from one (not `word>word.`)."""
    shielded = sorted(set(protected))
    exact = set(shielded)
    index: dict[str, list[str]] = {}
    for slip in shielded:
        for variant in _deletions(slip):
            index.setdefault(variant, []).append(slip)
    removals = Removals()
    kept = []
    for text in texts:
        typed, answer = parse(text)
        if typed == answer:
            kept.append(text)
            continue
        if typed in exact:
            removals.add("equal to a protected slip", text, {"removed": typed, "protected": typed, "edits": 0})
            continue
        candidates = sorted({slip for variant in _deletions(typed) for slip in index.get(variant, ())})
        near = next((slip for slip in candidates if rule.distance(typed, slip, 1) <= 1), None)
        if near is not None:
            removals.add("one edit from a protected slip", text, {"removed": typed, "protected": near, "edits": 1})
            continue
        kept.append(text)
    return kept, removals.list()


def closest_kept(texts: list[str], protected, n: int = CLOSEST) -> list[dict]:
    """The `n` kept slips nearest a protected slip, nearest first (`word>word.` and nothing lines left out)."""
    by_length: dict[int, list[tuple[str, int]]] = {}
    for slip in sorted(set(protected)):
        by_length.setdefault(len(slip), []).append((slip, _letters(slip)))
    typed_words = []
    for text in texts:
        typed, answer = parse(text)
        if typed != answer and answer:
            typed_words.append(typed)
    for limit in (2, 3, 4):
        pairs = []
        for typed in typed_words:
            best = None
            have = _letters(typed)
            for length in range(len(typed) - limit, len(typed) + limit + 1):
                for slip, their in by_length.get(length, ()):
                    # Each letter one string has and the other lacks altogether costs an edit, so a pair with more
                    # such letters than the limit is too far; the full distance is kept for the rest.
                    if (have & ~their).bit_count() > limit or (their & ~have).bit_count() > limit:
                        continue
                    if _surplus(typed, slip) > limit:
                        continue
                    edits = rule.distance(typed, slip, limit)
                    if edits <= limit and (best is None or (edits, slip) < best):
                        best = (edits, slip)
            if best is not None:
                pairs.append({"kept": typed, "protected": best[1], "edits": best[0]})
        if len(pairs) >= n:
            break
    pairs.sort(key=lambda pair: (pair["edits"], pair["kept"], pair["protected"]))
    return pairs[:n]


def training_lines(listed: WordList, chosen: Split, kind: str, *, protected=(), withheld=None) -> Lines:
    """The training lines of one split, `new` or `known`. `withheld` (by default every word of every query the read
    scores, `authored.held_out_words`) applies to both: no line but `word>word.` has one as its typed word, and no
    nothing string is one; give `()` for the lines of 28 December 2026. `protected` slips (exact or one edit) apply
    to `known` only."""
    if kind not in SPLITS:
        raise ValueError(f"unknown split {kind!r}")
    if withheld is None:
        withheld = authored.held_out_words()
    queried = set(withheld)
    if kind == "new":
        held_out = set(chosen.test) | set(chosen.dev)
        trained = [word for word in listed.counts if word not in held_out]
        seed = TRAIN_SLIP_SEED
    else:
        trained = list(listed.counts)
        seed = KNOWN_SLIP_SEED
    made, dropped = slips.for_words(trained, listed, seed=seed)
    texts = [line(word, word) for word in trained] + [line(slip.slip, slip.word) for slip in made]
    kinds = ["identity"] * len(trained) + [slip.kind for slip in made]
    removals: list = []
    closest: list = []
    if kind == "known":
        kept, removals = protect(texts, protected)
        keep = set(kept)
        kinds = [k for text, k in zip(texts, kinds) if text in keep]
        texts = [text for text in texts if text in keep]
    # After the protect step, so its counts are as before and these are the lines it did not take.
    out = {index for index, text in enumerate(texts) if _withheld(text, queried)}
    withheld_count = {"lines": len(out), "words": len({parse(texts[index])[0] for index in out})}
    if out:
        kinds = [k for index, k in enumerate(kinds) if index not in out]
        texts = [text for index, text in enumerate(texts) if index not in out]
    if kind == "known":
        closest = closest_kept(texts, protected)
    drops = sum(1 for k in kinds if k == "drop")
    typed = {parse(text)[0] for text in texts}
    for text in nothing_strings(listed, drops, avoid=typed | queried):
        texts.append(line(text, ""))
        kinds.append("nothing")
    return Lines(texts, kinds, dropped, removals, closest, withheld_count)


def _withheld(text: str, held_out: set[str]) -> bool:
    """Whether a line pairs a held-out word, typed, with an answer other than itself."""
    typed, answer = parse(text)
    return typed != answer and typed in held_out


@dataclass(frozen=True)
class Case:
    """A development case: a typed word and the word it was made from."""

    id: str
    slip: str
    word: str
    kind: str


def development_cases(listed: WordList, chosen: Split, *, withheld=None) -> list[Case]:
    """One slip of each kind of each development word (`DEV_SLIP_SEED`), as cases with ids, less any whose slip is
    in `withheld` (by default every word of every query the read scores, so no development case is a string the
    held-out read holds; give `()` only to see every slip made)."""
    if withheld is None:
        withheld = authored.held_out_words()
    held_back = set(withheld)
    made, _ = slips.for_words(chosen.dev, listed, seed=DEV_SLIP_SEED)
    return [Case(f"dev-{index:03d}", slip.slip, slip.word, slip.kind) for index, slip in enumerate(made, start=1)
            if slip.slip not in held_back]


def cases_sha256(cases) -> str:
    """The SHA-256 of development cases as canonical JSON: each case's id, slip, word and kind, in order."""
    raw = json.dumps([[case.id, case.slip, case.word, case.kind] for case in cases], separators=(",", ":"),
                     ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
