"""Words and how many passages hold each: the word list every arm of the lesson is given.

A word is a run of the letters a to z after the text is lower-cased and put in `NFKD` form
with its marks dropped (so "Café" is "cafe"), as the design says Outpost's suggester reads
words (as recorded on 25 December; not re-read). Anything else splits words, so "9x7y5z"
is the words "x", "y" and "z".

The list holds words of `MIN_LETTERS` letters or more and at most `MAX_LETTERS` (a longer
one would not fit a training line in Tiny's 64 positions). A word's count is the number of
passages that hold it; a passage of the built-in sample is one of its non-empty lines.
A word is **offerable** when at least `MIN_PASSAGES` passages hold it: the rule offers no
other word, so neither does any arm. A word of the typed query **triggers** a correction
when it has 3 letters or more and fewer than `MIN_PASSAGES` passages hold it.
"""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

from modellab.datasets.store import SAMPLE_PATH

MIN_LETTERS = 3
MAX_LETTERS = 30
MIN_PASSAGES = 2
_LETTERS = re.compile(r"[a-z]+")


def fold(text: str) -> str:
    """Lower-cased, in NFKD form with combining marks dropped."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def split(text: str) -> list[str]:
    """Every run of the letters a to z in the folded text, of any length, in order."""
    return _LETTERS.findall(fold(text))


@dataclass(frozen=True)
class WordList:
    """Each listed word with the number of passages that hold it, and the number of passages."""

    counts: dict[str, int]
    passages: int
    offerable: tuple[str, ...] = field(init=False, compare=False)
    rare: tuple[str, ...] = field(init=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "offerable",
                           tuple(sorted(word for word, n in self.counts.items() if n >= MIN_PASSAGES)))
        object.__setattr__(self, "rare", tuple(sorted(word for word, n in self.counts.items() if n < MIN_PASSAGES)))

    def count(self, word: str) -> int:
        """How many passages hold the word (0 for one not listed)."""
        return self.counts.get(word, 0)

    def triggers(self, word: str) -> bool:
        """Whether a typed word is one the rule is asked to correct."""
        return len(word) >= MIN_LETTERS and self.count(word) < MIN_PASSAGES

    def sha256(self) -> str:
        """The SHA-256 of the counts and the number of passages, as canonical JSON."""
        raw = json.dumps({"counts": self.counts, "passages": self.passages}, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def from_passages(passages: list[str]) -> WordList:
    """Count, for each word of 3 to 30 letters, the passages that hold it."""
    counts: dict[str, int] = {}
    for passage in passages:
        for word in set(split(passage)):
            if MIN_LETTERS <= len(word) <= MAX_LETTERS:
                counts[word] = counts.get(word, 0) + 1
    return WordList(counts=dict(sorted(counts.items())), passages=len(passages))


def sample_passages() -> list[str]:
    """The built-in sample's non-empty lines."""
    return [line for line in SAMPLE_PATH.read_text(encoding="utf-8").split("\n") if line.strip()]


@lru_cache(maxsize=1)
def sample() -> WordList:
    """The built-in sample's word list (82 passages, 1,056 words, 430 offerable)."""
    return from_passages(sample_passages())
