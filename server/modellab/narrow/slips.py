"""Slips made by code, by kind, from a fixed seed: the training and development examples' typed words.

Seven kinds, each named on the page. This is an assumption about how people slip, not a
measurement: which slips people make and how often was not measured (Outpost keeps no log
of searches).

- `drop`: one letter dropped;
- `double`: one letter typed twice;
- `swap`: two letters side by side swapped (two different letters);
- `near_key`: one letter after the first replaced by a key beside it on a UK QWERTY keyboard;
- `first_key`: the first letter replaced by a key beside it (Outpost's "vattery" case);
- `any_letter`: one letter replaced by any other letter;
- `two`: two slips of the six kinds above, one after the other.

Each word gets one slip of each kind, drawn by `random.Random` seeded with the seed, the
word and the kind, so a word's slips do not depend on which other words are listed. A
draw that leaves the word unchanged is drawn again (up to `TRIES` times). A slip that
cannot be asked is dropped and counted by kind: one that is an offerable word or under 3
letters (the trigger would not fire), or the same string as another kind's slip of that
word.

**Keys beside a key.** The three letter rows of a UK QWERTY keyboard, the middle row set
a quarter of a key to the right of the top row and the bottom row three quarters: two
keys are neighbours when they are side by side in a row, or in rows next to each other
less than a key's width apart (so "b" has "v", "n", "g" and "h").
"""

import random
from dataclasses import dataclass

from .words import WordList

KINDS = ("drop", "double", "swap", "near_key", "first_key", "any_letter", "two")
SIMPLE = KINDS[:-1]
NAMES = {
    "drop": "One letter dropped",
    "double": "One letter doubled",
    "swap": "Two side by side swapped",
    "near_key": "A key beside it",
    "first_key": "Wrong first key",
    "any_letter": "Any letter replaced",
    "two": "Two slips",
}
TRIES = 20
ROWS = (("qwertyuiop", 0.0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75))
LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _neighbours() -> dict[str, tuple[str, ...]]:
    place = {key: (row, index + shift) for row, (keys, shift) in enumerate(ROWS) for index, key in enumerate(keys)}
    table = {}
    for key, (row, x) in place.items():
        table[key] = tuple(sorted(other for other, (r, ox) in place.items() if other != key and (
            (r == row and abs(ox - x) == 1) or (abs(r - row) == 1 and abs(ox - x) < 1))))
    return table


NEIGHBOURS = _neighbours()


def _once(kind: str, word: str, rng: random.Random) -> str:
    n = len(word)
    if kind == "drop":
        i = rng.randrange(n)
        return word[:i] + word[i + 1:]
    if kind == "double":
        i = rng.randrange(n)
        return word[:i + 1] + word[i:]
    if kind == "swap":
        places = [i for i in range(n - 1) if word[i] != word[i + 1]]
        if not places:
            return word
        i = rng.choice(places)
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "near_key":
        if n < 2:
            return word
        i = rng.randrange(1, n)
        return word[:i] + rng.choice(NEIGHBOURS[word[i]]) + word[i + 1:]
    if kind == "first_key":
        return rng.choice(NEIGHBOURS[word[0]]) + word[1:]
    if kind == "any_letter":
        i = rng.randrange(n)
        return word[:i] + rng.choice([c for c in LETTERS if c != word[i]]) + word[i + 1:]
    raise ValueError(f"unknown kind {kind!r}")


def make(kind: str, word: str, rng: random.Random) -> str:
    """One slip of `kind` in `word` (it may equal the word if no draw in `TRIES` changes it)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    for _ in range(TRIES):
        if kind == "two":
            first, second = rng.choice(SIMPLE), rng.choice(SIMPLE)
            slip = _once(second, _once(first, word, rng), rng) if len(word) > 1 else word
        else:
            slip = _once(kind, word, rng)
        if slip != word:
            return slip
    return word


@dataclass(frozen=True)
class Slip:
    """A typed word made from a known word by one kind of slip."""

    slip: str
    word: str
    kind: str


def for_words(chosen, listed: WordList, *, seed: int) -> tuple[list[Slip], dict[str, int]]:
    """One slip of each kind for each word, and the count of slips dropped by kind."""
    made: list[Slip] = []
    dropped = {kind: 0 for kind in KINDS}
    for word in chosen:
        seen: set[str] = set()
        for kind in KINDS:
            slip = make(kind, word, random.Random(f"{seed}:{word}:{kind}"))
            if slip == word or not listed.triggers(slip) or slip in seen:
                dropped[kind] += 1
                continue
            seen.add(slip)
            made.append(Slip(slip, word, kind))
    return made, dropped
