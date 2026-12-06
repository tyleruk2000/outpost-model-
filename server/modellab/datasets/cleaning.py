"""Cleaning a dataset's text, as named steps, and the funnel of what each step did.

Real training pipelines clean text between reading it and tokenising it: they
normalise it, strip what is not text, and drop what would teach the model nothing or
the wrong thing (repeats, scraps, another language). Here each of those is a small
pure function, named, chosen when a dataset is made, and recorded in its manifest
with how many passages it changed or dropped and a few examples of each.

**None of the steps is on by default.** A dataset made without asking for any is
exactly what the lab has always made from the same sources (a test checks the built-in
sample's text is unchanged), so earlier runs and the calibrated experiments still
reproduce. Each step can change text, so none is safe to switch on unasked.

The steps act on passages (`records.passages`: pieces of a document ending after a blank
line), in the order chosen, over every document in turn:

- `nfc`: Unicode normalisation to NFC, so a letter with an accent is one code point
  whether it was typed as one or as a letter and a combining accent.
- `control_characters`: control characters (Unicode category Cc, which includes the
  "next line" character U+0085) removed, except the tab and the line breaks. Format
  characters (category Cf: the byte-order mark, zero-width spaces and joiners) are not
  control characters and are kept; `invisible_characters` removes the commonest.
- `invisible_characters`: the byte-order mark (U+FEFF), the zero-width space (U+200B)
  and the word joiner (U+2060) removed. The zero-width joiner and non-joiner are kept:
  they change how emoji and some scripts (Persian, Hindi) are drawn.
- `whitespace`: runs of spaces and tabs become one space, spaces at the end of a line
  go, Windows line ends become plain ones, and three or more line breaks become two.
  It also flattens tabs and indentation, which is wrong for code, poetry and tables.
- `exact_duplicates`: a passage whose text (ignoring the white space around it) has been
  seen already, in this document or an earlier one, is dropped.
- `min_length`: a passage shorter than `min_chars` (ignoring the white space around it)
  is dropped.
- `near_duplicates`: a passage most of whose five-word runs ("shingles") are shared with
  a passage kept already is dropped. The share is estimated with MinHash: each passage
  keeps the smallest of its shingles' hashes under `_HASHES` different hash functions,
  and two passages agree in about that share of them; passages are only compared when
  a band of their minimums matches exactly (locality-sensitive hashing).
- `language`: a crude language filter. It drops a passage less than `min_share` of whose
  letters are in the chosen writing system (`script`): it tests the alphabet, not the
  language, so English and French both pass a "latin" filter and Russian does not.

A document every passage of which is dropped is skipped, with the reason.
"""

import hashlib
import re
import unicodedata
import zlib
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from modellab.datasets.records import passages

EXAMPLES = 3  # examples kept of what each step changed or dropped
# The duplicate steps remember every passage they keep: about 110 bytes each for
# `exact_duplicates` (a 16-byte hash in a set) and 8,000 for `near_duplicates` (a
# signature of `_HASHES` = 64 Python integers, and an entry in each of its 16 band
# lists). Measured on 6 Dec 2026 with tracemalloc on an Apple arm64 Mac, Python 3.15.2:
# 91 bytes a passage for the exact step (200,000 passages) and 7,309 to 7,508 for the
# near step (20,000 and 3,000 passages); the figures are rounded up, and
# tests/test_large_datasets.py measures them again on every test run. (An earlier
# figure of 640 bytes was more than ten times too low.) They may use this much of the
# reading process's 2 GB between them; past it the dataset is refused with the reason,
# rather than the process running out of memory part way.
REMEMBERED_BYTES = 1_000_000_000
_REMEMBERED_EACH = {"exact_duplicates": 110, "near_duplicates": 8_000}
EXAMPLE_CHARS = 200  # the most of one example kept

StepName = Literal[
    "nfc", "control_characters", "invisible_characters", "whitespace",
    "exact_duplicates", "min_length", "near_duplicates", "language",
]  # fmt: skip

LABELS: dict[str, str] = {
    "nfc": "Unicode normalised (NFC)",
    "control_characters": "Control characters removed",
    "invisible_characters": "Byte-order marks and zero-width spaces removed",
    "whitespace": "White space collapsed (indentation and tabs flattened too)",
    "exact_duplicates": "Exact duplicate passages dropped",
    "min_length": "Short passages dropped",
    "near_duplicates": "Near-duplicate passages dropped",
    "language": "Passages in another writing system dropped (crude)",
}


class CleaningStep(BaseModel):
    """One cleaning step a request asks for, with its options (each has a default). An
    option the named step does not use is refused, so a request cannot look as if it
    set something that has no effect."""

    model_config = ConfigDict(extra="forbid")

    name: StepName
    min_chars: int = Field(default=20, ge=1, le=10_000)  # min_length
    threshold: float = Field(default=0.8, ge=0.5, le=1.0)  # near_duplicates: the share of shingles in common
    script: Literal["latin", "cyrillic", "greek"] = "latin"  # language
    min_share: float = Field(default=0.5, ge=0.0, le=1.0)  # language: the least share of letters in `script`

    @model_validator(mode="before")
    @classmethod
    def _only_its_own_options(cls, value):
        if isinstance(value, dict) and isinstance(value.get("name"), str) and value["name"] in LABELS:
            unused = sorted(set(value) - {"name", *_OPTIONS.get(value["name"], [])})
            if unused:
                raise ValueError(f"the step {value['name']!r} takes no option {unused[0]!r}")
        return value

    def options(self) -> dict:
        """Only the options this step uses, as recorded in the manifest."""
        return {key: getattr(self, key) for key in _OPTIONS.get(self.name, [])}


def stored_steps(steps) -> list[dict]:
    """Read the ordered list exactly, allowing older records that kept every known option."""
    if not isinstance(steps, list):
        raise ValueError("The saved cleaning steps must be a list.")
    result = []
    for step in steps:
        if not isinstance(step, dict) or not isinstance(name := step.get("name"), str) or name not in LABELS:
            raise ValueError("A saved cleaning step has no recognised name.")
        if step.keys() - CleaningStep.model_fields.keys():
            raise ValueError("A saved cleaning step has an unknown option.")
        result.append({"name": name, **{key: step[key] for key in _OPTIONS.get(name, []) if key in step}})
    return result


# The options each step uses; a step not listed takes none.
_OPTIONS = {"min_length": ["min_chars"], "near_duplicates": ["threshold"], "language": ["script", "min_share"]}


# ---------------------------------------------------------------- the steps that change text


def normalise_nfc(text: str) -> str:
    """`text` in Unicode normal form C (composed)."""
    return unicodedata.normalize("NFC", text)


_KEPT_CONTROLS = {"\t", "\n", "\r"}


def remove_control_characters(text: str) -> str:
    """`text` without its control characters (category Cc, U+0085 among them), the tab
    and line breaks kept. Format characters (Cf: byte-order marks, zero-width spaces and
    joiners) are not control characters and stay: see `remove_invisible_characters`."""
    return "".join(char for char in text if char in _KEPT_CONTROLS or unicodedata.category(char) != "Cc")


_INVISIBLE = re.compile("[\ufeff\u200b\u2060]")


def remove_invisible_characters(text: str) -> str:
    """`text` without byte-order marks (U+FEFF), zero-width spaces (U+200B) and word
    joiners (U+2060). The zero-width joiner and non-joiner stay: emoji and some scripts need them."""
    return _INVISIBLE.sub("", text)


_SPACES = re.compile(r"[ \t]+")
_LINE_END_SPACE = re.compile(r" +\n")
_MANY_BREAKS = re.compile(r"\n{3,}")


def collapse_whitespace(text: str) -> str:
    """`text` with runs of spaces and tabs made one space, no spaces before a line
    break, Windows line ends made plain, and at most one blank line in a row."""
    text = text.replace("\r\n", "\n")
    text = _SPACES.sub(" ", text)
    text = _LINE_END_SPACE.sub("\n", text)
    return _MANY_BREAKS.sub("\n\n", text)


# ---------------------------------------------------------------- the steps that drop passages


def is_too_short(passage: str, min_chars: int) -> bool:
    """Whether the passage, without the white space around it, is under `min_chars` long."""
    return len(passage.strip()) < min_chars


_SCRIPT_LETTERS = {
    "latin": re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]"),
    "cyrillic": re.compile(r"[Ѐ-ԯ]"),
    "greek": re.compile(r"[Ͱ-Ͽἀ-῿]"),
}
_LETTER = re.compile(r"[^\W\d_]")


def script_share(passage: str, script: str) -> float | None:
    """The share of the passage's letters that are in `script`; None if it has no letters."""
    letters = len(_LETTER.findall(passage))
    if letters == 0:
        return None
    return len(_SCRIPT_LETTERS[script].findall(passage)) / letters


_WORDS = re.compile(r"\w+")
SHINGLE_WORDS = 5
_HASHES = 64  # MinHash functions per passage
_BANDS = 16  # bands of _HASHES // _BANDS minimums each, for finding candidates
_PRIME = (1 << 31) - 1  # hashes are taken modulo this prime, so a product fits in 64 bits


def shingles(passage: str, size: int = SHINGLE_WORDS) -> set[str]:
    """The passage's runs of `size` words in a row (lower case); a passage of fewer
    words is one shingle of all of them, and one of no words has none."""
    words = _WORDS.findall(passage.casefold())
    if len(words) <= size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


# The MinHash functions h(x) = (a x + b) mod p, from fixed numbers, so every build agrees.
_COEFFICIENTS = [(zlib.crc32(f"a{i}".encode()) % (_PRIME - 1) + 1, zlib.crc32(f"b{i}".encode()) % _PRIME) for i in range(_HASHES)]


def minhash(items: set[str]) -> tuple[int, ...]:
    """The MinHash signature of a set: for each hash function, the smallest hash of any item.

    Each item is hashed once (CRC-32 of its UTF-8, the same in every process), then the
    `_HASHES` functions are applied to all of them at once with NumPy.
    """
    import numpy  # here: only this step needs it

    hashes = numpy.array([zlib.crc32(item.encode("utf-8")) % _PRIME for item in items], dtype=numpy.uint64)  # (S,)
    a = numpy.array([a for a, _ in _COEFFICIENTS], dtype=numpy.uint64)[:, None]  # (H, 1)
    b = numpy.array([b for _, b in _COEFFICIENTS], dtype=numpy.uint64)[:, None]  # (H, 1)
    return tuple(int(value) for value in ((a * hashes[None, :] + b) % _PRIME).min(axis=1))  # (H,)


def similarity(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    """The estimated share of shingles two passages have in common (their Jaccard
    similarity): the share of positions where their signatures agree."""
    return sum(x == y for x, y in zip(first, second, strict=True)) / len(first)


class _NearDuplicates:
    """The signatures of the passages kept so far, with an index of their bands."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.kept: list[tuple[int, ...]] = []
        self.bands: dict[tuple[int, tuple[int, ...]], list[int]] = {}

    def is_duplicate(self, passage: str) -> bool:
        items = shingles(passage)
        if not items:
            return False
        signature = minhash(items)
        rows = _HASHES // _BANDS
        keys = [(band, signature[band * rows : (band + 1) * rows]) for band in range(_BANDS)]
        candidates = {index for key in keys for index in self.bands.get(key, [])}
        if any(similarity(signature, self.kept[index]) >= self.threshold for index in candidates):
            return True
        for key in keys:
            self.bands.setdefault(key, []).append(len(self.kept))
        self.kept.append(signature)
        return False


# ---------------------------------------------------------------- applying the steps


def _example(text: str) -> str:
    return text if len(text) <= EXAMPLE_CHARS else text[:EXAMPLE_CHARS] + "…"


class Cleaner:
    """Applies the chosen steps to documents one at a time, counting what each did.

    Dropping steps remember what they have seen across documents (a passage repeated
    in a later file is still a duplicate). `funnel()` reports, for each step, the
    passages and characters going in and coming out, how many it changed or dropped,
    and up to `EXAMPLES` examples.
    """

    def __init__(self, steps: list[CleaningStep]) -> None:
        self.steps = steps
        self.passages_in = self.passages_out = 0
        self._seen: set[bytes] = set()
        self._near = {index: _NearDuplicates(step.threshold) for index, step in enumerate(steps) if step.name == "near_duplicates"}
        self._counts = [
            {"name": step.name, "label": LABELS[step.name], "options": step.options(),
             "passages_in": 0, "passages_out": 0, "chars_in": 0, "chars_out": 0, "changed": 0, "dropped": 0, "examples": []}
            for step in steps
        ]  # fmt: skip

    def _changer(self, step: CleaningStep) -> Callable[[str], str] | None:
        return {
            "nfc": normalise_nfc, "control_characters": remove_control_characters,
            "invisible_characters": remove_invisible_characters, "whitespace": collapse_whitespace,
        }.get(step.name)  # fmt: skip

    def _drops(self, index: int, step: CleaningStep, passage: str) -> bool:
        if step.name == "exact_duplicates":
            if not passage.strip():
                return False  # white space alone is not text repeated: `min_length` is for that
            key = hashlib.blake2b(passage.strip().encode("utf-8"), digest_size=16).digest()
            if key in self._seen:
                return True
            self._seen.add(key)
            self._check_memory(step.name)
            return False
        if step.name == "min_length":
            return is_too_short(passage, step.min_chars)
        if step.name == "near_duplicates":
            duplicate = self._near[index].is_duplicate(passage)
            if not duplicate:
                self._check_memory(step.name)
            return duplicate
        share = script_share(passage, step.script)  # "language"
        return share is not None and share < step.min_share

    def _remembered(self) -> int:
        """About how many bytes the duplicate steps are holding now."""
        near = sum(len(found.kept) for found in self._near.values())
        return len(self._seen) * _REMEMBERED_EACH["exact_duplicates"] + near * _REMEMBERED_EACH["near_duplicates"]

    def _check_memory(self, name: str) -> None:
        if self._remembered() <= REMEMBERED_BYTES:
            return
        # Here: the cleaning steps are plain functions otherwise.
        from modellab.errors import LabError

        kept = len(self._seen) if name == "exact_duplicates" else sum(len(found.kept) for found in self._near.values())
        raise LabError(
            "cleaning_too_large",
            f"The {name} step remembers every passage it keeps (about {_REMEMBERED_EACH[name]} bytes "
            f"each), and after {kept:,} passages that has reached the {REMEMBERED_BYTES // 10**9} GB it may use of the "
            "2 GB the reading process has, so the dataset was stopped.",
            f"Make the dataset without that step, or from less text (about {kept:,} passages is the most it can take).",
        )

    def clean(self, text: str) -> str:
        """One document, cleaned. With no steps it is `text` itself, unchanged."""
        if not self.steps:
            count = sum(1 for _ in passages(text))
            self.passages_in += count
            self.passages_out += count
            return text
        return self.clean_passages([piece for _, piece in passages(text)])

    def clean_passages(self, pieces: list[str]) -> str:
        """Passages of a document (some of them: a large one is cleaned a run of passages
        at a time, `records.stream_passages`), cleaned, joined. Cleaning works passage by
        passage, so the runs cleaned one after another give what the whole would."""
        self.passages_in += len(pieces)
        if not self.steps:
            self.passages_out += len(pieces)
            return "".join(pieces)
        for index, step in enumerate(self.steps):
            counts = self._counts[index]
            counts["passages_in"] += len(pieces)
            counts["chars_in"] += sum(map(len, pieces))
            change = self._changer(step)
            kept = []
            for piece in pieces:
                if change is not None:
                    after = change(piece)
                    if after != piece:
                        counts["changed"] += 1
                        if len(counts["examples"]) < EXAMPLES:
                            counts["examples"].append({"before": _example(piece), "after": _example(after)})
                    if after:
                        kept.append(after)
                    else:
                        counts["dropped"] += 1
                elif self._drops(index, step, piece):
                    counts["dropped"] += 1
                    if len(counts["examples"]) < EXAMPLES:
                        counts["examples"].append({"removed": _example(piece)})
                else:
                    kept.append(piece)
            pieces = kept
            counts["passages_out"] += len(pieces)
            counts["chars_out"] += sum(map(len, pieces))
        self.passages_out += len(pieces)
        return "".join(pieces)

    def recorded(self) -> list[dict]:
        """The steps as the fingerprint and a run's record name them: `[{"name", "options"}]`."""
        return [{"name": step.name, "options": step.options()} for step in self.steps]

    def funnel(self) -> dict:
        """What cleaning did: `{"steps": [...], "passages_in", "passages_out"}`."""
        return {"steps": [dict(counts) for counts in self._counts], "passages_in": self.passages_in, "passages_out": self.passages_out}
