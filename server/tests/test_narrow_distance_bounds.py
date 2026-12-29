"""The two floors `examples` counts before the full edit distance are floors: never above it.

`examples._surplus(a, b)` is the larger of the number of letters `a` has beyond those of `b`
and the other way round, counted with repeats. One edit changes each of those counts by at
most one (an added or dropped letter moves one of them by one, a changed letter is one drop
and one add, a swap of two side by side moves neither), and both are 0 when the strings are
equal, so the optimal-string-alignment distance is at least their larger.

`examples._letters` folds each character to one of 64 bits (`ord % 64`). A bit set for one
string and clear for the other stands for at least one character the second string lacks
altogether, a different one for each bit, and each such character is at least one letter in
`_surplus`'s count. Two characters folded to one bit only make fewer bits differ, so a
collision weakens the floor and never makes it wrong.

So skipping `rule.distance` when a floor is past the limit changes nothing, provided
`rule.distance(a, b, limit)` is above the limit whenever the distance is: also checked here.
The strings are made up here; no line of the lesson and no authored string is used.
"""

import itertools
import random

import pytest

from modellab.narrow import examples, rule


def _bits_lacking(a: str, b: str) -> int:
    return (examples._letters(a) & ~examples._letters(b)).bit_count()


def _check(a: str, b: str) -> None:
    full = rule.distance(a, b)
    assert examples._surplus(a, b) <= full, (a, b)
    assert _bits_lacking(a, b) <= full and _bits_lacking(b, a) <= full, (a, b)
    for limit in range(5):
        assert rule.distance(a, b, limit) == min(full, limit + 1), (a, b, limit)


def _all(alphabet: str, longest: int) -> list[str]:
    return ["".join(letters) for size in range(longest + 1) for letters in itertools.product(alphabet, repeat=size)]


@pytest.mark.parametrize("alphabet,longest", [
    ("abc", 5),  # repeated letters and swaps side by side
    ("a!b", 5),  # "a" and "!" fold to the same bit (97 % 64 == 33)
])
def test_both_floors_are_never_above_the_distance_for_every_pair_of_short_strings(alphabet, longest):
    strings = _all(alphabet, longest)
    for a in strings:
        for b in strings:
            _check(a, b)


def test_both_floors_are_never_above_the_distance_for_random_pairs_beyond_ascii():
    # Letters, accents, a combining mark, letters outside the first plane, and pairs that fold together.
    alphabet = "abcdeé́ßøçΩж中文😀A!aq1" + "".join(chr(ord("e") + 64 * k) for k in range(1, 4))
    rng = random.Random(20261229)
    for _ in range(4000):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 10)))
        b = list(a)
        for _ in range(rng.randint(0, 4)):  # near pairs as well as far ones
            where = rng.randint(0, len(b))
            match rng.randrange(4):
                case 0: b.insert(where, rng.choice(alphabet))
                case 1 if b: b.pop(min(where, len(b) - 1))
                case 2 if b: b[min(where, len(b) - 1)] = rng.choice(alphabet)
                case 3 if len(b) > 1:
                    i = min(where, len(b) - 2)
                    b[i], b[i + 1] = b[i + 1], b[i]
        _check(a, "".join(b))
        _check(a, "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 10))))


def test_a_collision_only_lowers_the_bit_floor():
    # "a" and "!" share a bit: "a" against "!" counts no bit, though they are one edit apart.
    assert _bits_lacking("a", "!") == 0 < rule.distance("a", "!") == 1
    assert examples._surplus("a", "!") == 1
