"""The task-free cleaning steps for lines a model wrote: parse and check, exact and near duplicates, protect a set.

Each step is a pure function: it takes line records and returns the lines it kept and a
`Step` that says how many entered and left, every reason a line was removed with its
count and (at most) three examples, and the counts by group. Nothing here calls a model,
reads a file or names a task: a line's `group` is whatever the caller asked for when the
line was written (the distillation lesson's topic, or nothing), the characters and the
length a line may have are arguments, and the set to protect is given. So another lesson
(the narrow model for Outpost, `lab-6t3`) can import the steps with its own sets. The
topic-specific steps (the teacher labels again, balance, split) are in `topics.py`.

**Parse and check.** A reply is split into lines. A leading number ("1.", "2)"), bullet
("-", "*", "•") or a pair of quotes round the line is stripped and counted as tidied, not
removed. Spaces are trimmed and runs of spaces made one; the line is lower-cased with
accents removed (NFKD, combining marks dropped). Then, in this order, a line is removed as:
empty; a preamble or comment (it starts with "here are", "here is" or "sure", or ends in
":"); the prompt echoed (it contains "search box" or "query"); outside the alphabet; too
short; too long; too many words.

**Exact duplicates.** Two lines are the same when their keys are: apostrophes dropped,
every other mark made a space, spaces collapsed. The first is kept; a later one is a
"repeat", or a "conflict" when it was asked for under another group.

**Near duplicates.** The line with a space at each end is cut into character three-grams
(five-word shingles, which the dataset cleaner uses, do not work on lines of three to
eight words); their MinHash signature is `datasets/cleaning.minhash`, and two lines'
similarity is `cleaning.similarity` of the signatures (an estimate of the Jaccard
similarity of the three-gram sets, from 64 hashes). A line whose similarity to any kept
line is at least the threshold is removed ("near repeat", or "conflict" across groups),
compared with every kept line, not only candidates from bands; the closest kept line is
shown with it.

**Protect a set.** Every line against every protected string, by **exact** Jaccard
similarity (this count is the evidence that a held-back set has not leaked into the
training lines, so it is not estimated): of the three-gram sets at `three_gram_threshold`,
and of the word sets less the stop words at `word_threshold`, which catches the same words
in another order. A line at or over either is removed; the pair, the measure and both
similarities are kept. Beside it, the ten closest surviving pairs by each measure.

The near-duplicate threshold, 0.7, was measured on the authored development split
(`test_distil_funnel.py` recomputes it, 28 December 2026): of the 2,415 pairs of different
development queries the most alike share a third of their three-grams (0.375 by MinHash),
while copies with one slip share at least 0.636 and 97 per cent share 0.7 or more.

The protect step's three-gram threshold, 0.6, is lower, chosen in phase 2's review from the
development split and copies planted in it only (`test_distil_funnel.py`): at 0.6 every
one-slip copy and every copy with a word added at either end is caught, which 0.7 misses
3 per cent of, and still no pair of different development queries is near; against the
development split the generated lines it removes are copies ("how to cook without
electricity" against "cooking without electricity"), where 0.5 begins to remove different
queries ("what to do if someone is choking" against "what to do if someone faints"). A
leaked line costs more than a dropped one, so this step errs towards removing.
"""

import re
import unicodedata
from dataclasses import dataclass, field

EXAMPLES = 3  # examples kept of each reason
PAIRS = 3  # closest pairs kept of each near-duplicate or conflict reason
PROTECT_PAIRS = 2000  # every protected pair is kept up to this many (the leakage evidence)
CLOSEST = 10
NEAR_THRESHOLD = 0.7
PROTECT_THRESHOLD = 0.6  # the protect step's three-gram threshold (above)
WORD_THRESHOLD = 0.8
MAX_WORDS = 12

PREAMBLE_STARTS = ("here are", "here is", "sure")
ECHOES = ("search box", "query")
KINDS = ("test", "dev", "outside")
KIND_REASON = {"test": "close to a test query", "dev": "close to a development query",
               "outside": "close to an outside-task string"}

_NUMBER = re.compile(r"^\s*(?:\d+\s*[.):]\s*|[-*•]\s+)")
_QUOTES = {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’"), ("`", "`")}
_SPACES = re.compile(r"\s+")
_MARKS = re.compile(r"[^a-z0-9 ]+")
_WORD = re.compile(r"[a-z]+")
_PREAMBLE = re.compile(r"(?:%s)\b" % "|".join(re.escape(start) for start in PREAMBLE_STARTS))


@dataclass(frozen=True)
class Line:
    """A line from a teacher's reply: its text, its group, and the call and place it came from."""

    text: str
    group: str | None = None
    call: int = 0  # the number of the call whose reply held it
    index: int = 0  # its place among that reply's lines


@dataclass(frozen=True)
class Protected:
    """A string no training line may come close to, and which set it belongs to."""

    text: str
    kind: str  # "test", "dev" or "outside"


@dataclass
class Step:
    """One step of the funnel: lines in and out, the removals by reason, the counts by group and its figures."""

    id: str
    label: str
    entered: int
    left: int
    removed: list[dict] = field(default_factory=list)  # {reason, count, examples[, pairs]}
    by_group: dict = field(default_factory=dict)  # group -> {entered, left}
    figures: dict = field(default_factory=dict)

    def record(self) -> dict:
        """The step as a plain dict, marked done."""
        return {"id": self.id, "label": self.label, "state": "done", "entered": self.entered, "left": self.left,
                "removed": self.removed, "by_group": self.by_group, "figures": self.figures}


class Removals:
    """Counts and examples of each reason, in the order reasons first occur."""

    def __init__(self, pairs_kept: int = PAIRS):
        self.rows: dict[str, dict] = {}
        self.pairs_kept = pairs_kept

    def add(self, reason: str, text: str, pair: dict | None = None) -> None:
        """Count one removal for `reason`, keeping the text as an example and `pair` while there is room."""
        row = self.rows.setdefault(reason, {"reason": reason, "count": 0, "examples": []})
        row["count"] += 1
        if len(row["examples"]) < EXAMPLES:
            row["examples"].append(text)
        if pair is not None:
            pairs = row.setdefault("pairs", [])
            if len(pairs) < self.pairs_kept:
                pairs.append(pair)

    def list(self) -> list[dict]:
        """Each reason's row: its count, examples and any pairs kept."""
        return list(self.rows.values())


def by_group(entering, kept) -> dict:
    """How many lines of each group entered and how many were kept (lines with no group are left out)."""
    counts: dict = {}
    for line in entering:
        if line.group is not None:
            counts.setdefault(line.group, {"entered": 0, "left": 0})["entered"] += 1
    for line in kept:
        if line.group is not None:
            counts[line.group]["left"] += 1
    return counts


def make_step(step_id, label, entering, kept, removals: Removals, **figures) -> Step:
    """The `Step` for lines in and kept, with the removals, the counts by group and any extra figures."""
    return Step(id=step_id, label=label, entered=len(entering), left=len(kept), removed=removals.list(),
                by_group=by_group(entering, kept), figures=figures)


# ---- parse and check ----


def normalise(text: str) -> str:
    """Lower-cased, accents removed (NFKD, combining marks dropped), spaces trimmed and collapsed."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _SPACES.sub(" ", plain).strip()


def tidy(raw: str) -> tuple[str, bool]:
    """The line with a leading number or bullet and a pair of surrounding quotes stripped, and whether any was."""
    text = raw.strip()
    tidied = False
    stripped = _NUMBER.sub("", text, count=1)
    if stripped != text:
        text, tidied = stripped.strip(), True
    if len(text) >= 2 and (text[0], text[-1]) in _QUOTES:
        text, tidied = text[1:-1].strip(), True
    return text, tidied


def check(text: str, alphabet: str, min_characters: int, max_characters: int, max_words: int) -> str | None:
    """The reason a normalised line is removed, or None to keep it."""
    if not text:
        return "empty"
    if _PREAMBLE.match(text) or text.endswith(":"):
        return "preamble"
    if any(echo in text for echo in ECHOES):
        return "prompt echoed"
    if any(ch not in alphabet for ch in text):
        return "outside the alphabet"
    if len(text) < min_characters:
        return "too short"
    if len(text) > max_characters:
        return "too long"
    if len(text.split(" ")) > max_words:
        return "too many words"
    return None


@dataclass
class Parsed:
    """The lines kept by `parse`, its step, and how many kept lines were tidied."""

    kept: list[Line]
    step: Step
    tidied: int


# The characters a line may hold by default: the distillation student's alphabet without
# the ">" that separates a query from its label in a training line.
DEFAULT_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789 '-?,."


def parse(replies, *, alphabet: str = DEFAULT_ALPHABET, min_characters: int = 3, max_characters: int = 60,
          max_words: int = MAX_WORDS) -> Parsed:
    """Each reply, given as `(call, group, text)`, cut into lines, tidied, normalised and checked."""
    kept, entering, removals, tidied = [], [], Removals(), 0
    for call, group, reply in replies:
        for index, raw in enumerate(reply.split("\n")):
            line = Line(text=raw, group=group, call=call, index=index)
            entering.append(line)
            text, was_tidied = tidy(raw)
            text = normalise(text)
            reason = check(text, alphabet, min_characters, max_characters, max_words)
            if reason is not None:
                removals.add(reason, text if text else raw)
                continue
            tidied += was_tidied
            kept.append(Line(text=text, group=group, call=call, index=index))
    step = make_step("parse", "Parse and check", entering, kept, removals, tidied=tidied, max_words=max_words,
                 min_characters=min_characters, max_characters=max_characters)
    return Parsed(kept=kept, step=step, tidied=tidied)


# ---- exact duplicates ----


def exact_key(text: str) -> str:
    """Apostrophes dropped, every other mark a space, spaces collapsed."""
    lowered = text.lower().replace("'", "")
    return _SPACES.sub(" ", _MARKS.sub(" ", lowered)).strip()


def exact_duplicates(entering: list[Line]) -> tuple[list[Line], Step]:
    """Keep the first line of each `exact_key`; a later one is a repeat in the same group or a conflict in another."""
    seen: dict[str, Line] = {}
    kept, removals = [], Removals()
    for line in entering:
        key = exact_key(line.text)
        first = seen.get(key)
        if first is None:
            seen[key] = line
            kept.append(line)
        elif first.group == line.group:
            removals.add("repeat", line.text)
        else:
            removals.add("conflict", line.text, {"text": line.text, "group": line.group, "kept": first.text,
                                                 "kept_group": first.group})
    return kept, make_step("exact", "Exact duplicates", entering, kept, removals)


# ---- near duplicates ----


def three_grams(text: str) -> set[str]:
    """The character three-grams of the line with a space at each end."""
    padded = f" {text} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def jaccard(a: set, b: set) -> float:
    """Shared items over all items; two empty sets are not alike (0)."""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def near_duplicates(entering: list[Line], threshold: float = NEAR_THRESHOLD) -> tuple[list[Line], Step]:
    """Remove each line whose MinHash similarity to a kept line reaches `threshold`: a near repeat in the same
    group, a conflict in another."""
    import numpy  # here: only this step needs it

    from modellab.datasets import cleaning

    kept, removals = [], Removals()
    signatures = numpy.zeros((len(entering), 64), dtype=numpy.uint64)
    for line in entering:
        signature = numpy.array(cleaning.minhash(three_grams(line.text)), dtype=numpy.uint64)
        if kept:
            shares = (signatures[:len(kept)] == signature).mean(axis=1)
            best = int(shares.argmax())
            similarity = float(shares[best])
            # The same value `cleaning.similarity` gives for the two signatures.
            if similarity >= threshold:
                other = kept[best]
                reason = "near repeat" if other.group == line.group else "conflict"
                removals.add(reason, line.text, {"text": line.text, "group": line.group, "kept": other.text,
                                                 "kept_group": other.group, "similarity": similarity})
                continue
        signatures[len(kept)] = signature
        kept.append(line)
    return kept, make_step("near", "Near duplicates", entering, kept, removals, threshold=threshold,
                       measure="MinHash of character three-grams (64 hashes)")


def one_slip_copies(text: str) -> set[str]:
    """Every copy of `text` with one slip: a letter dropped, doubled, or swapped with the next (spaces left alone).

    Used to measure the near-duplicate threshold on the development split."""
    copies = set()
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        copies.add(text[:i] + text[i + 1:])
        copies.add(text[:i] + ch + text[i:])
        if i + 1 < len(text) and text[i + 1] != " ":
            copies.add(text[:i] + text[i + 1] + ch + text[i + 2:])
    copies.discard(text)
    return copies


# ---- protect a set ----


def word_set(text: str, stop_words=frozenset()) -> set[str]:
    """The line's words (runs of letters a to z, lower-cased) less the stop words."""
    return {word for word in _WORD.findall(text.lower()) if word not in stop_words}


def protect(entering: list[Line], protected: list[Protected], *, three_gram_threshold: float = PROTECT_THRESHOLD,
            word_threshold: float = WORD_THRESHOLD, stop_words=frozenset()) -> tuple[list[Line], Step, dict]:
    """Remove every line too close to a protected string; also return the ten closest surviving pairs."""
    targets = [(item, three_grams(item.text), word_set(item.text, stop_words)) for item in protected]
    rank = {kind: position for position, kind in enumerate(KINDS)}
    kept, removals = [], Removals(PROTECT_PAIRS)
    by_kind = {kind: 0 for kind in KINDS}
    nearest_grams, nearest_words = [], []
    for line in entering:
        grams, words = three_grams(line.text), word_set(line.text, stop_words)
        hits, best_grams, best_words = [], None, None
        for item, item_grams, item_words in targets:
            g, w = jaccard(grams, item_grams), jaccard(words, item_words)
            pair = {"text": line.text, "group": line.group, "protected": item.text, "kind": item.kind,
                    "three_grams": g, "words": w}
            if g >= three_gram_threshold or w >= word_threshold:
                hits.append(pair)
            if best_grams is None or g > best_grams["three_grams"]:
                best_grams = pair
            if best_words is None or w > best_words["words"]:
                best_words = pair
        if hits:
            # A test query first, then a development query, then the closer pair.
            hit = min(hits, key=lambda p: (rank.get(p["kind"], len(KINDS)), -max(p["three_grams"], p["words"])))
            hit["measure"] = "three-grams" if hit["three_grams"] >= three_gram_threshold else "words"
            by_kind[hit["kind"]] = by_kind.get(hit["kind"], 0) + 1
            removals.add(KIND_REASON.get(hit["kind"], f"close to a {hit['kind']} string"), line.text, hit)
            continue
        kept.append(line)
        if best_grams is not None:
            nearest_grams.append(best_grams)
            nearest_words.append(best_words)
    closest = {"three_grams": sorted(nearest_grams, key=lambda p: -p["three_grams"])[:CLOSEST],
               "words": sorted(nearest_words, key=lambda p: -p["words"])[:CLOSEST]}
    step = make_step("protect", "Protect the held-back sets", entering, kept, removals, by_kind=by_kind,
                 three_gram_threshold=three_gram_threshold, word_threshold=word_threshold,
                 protected={kind: sum(item.kind == kind for item in protected) for kind in KINDS},
                 measure="exact Jaccard similarity of character three-grams, and of word sets less the stop words")
    return kept, step, closest
