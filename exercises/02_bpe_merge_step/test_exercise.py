"""Learn and apply one pair within a sequence of token ids."""

import pytest


def test_most_frequent_pair_wins_even_if_another_pair_comes_first(answer):
    ids = [1, 0, 1, 0, 2, 3, 2, 3, 2, 3]
    pair, merged = answer(ids, 258)
    assert pair == (2, 3)
    assert merged == [1, 0, 1, 0, 258, 258, 258]
    assert ids == [1, 0, 1, 0, 2, 3, 2, 3, 2, 3]


def test_tie_uses_the_smaller_pair_even_when_seen_later(answer):
    pair, merged = answer([5, 6, 5, 6, 5, 4, 5, 4], 17)
    assert pair == (5, 4)
    assert merged == [5, 6, 5, 6, 17, 17]


def test_count_overlaps_but_consume_each_token_only_once(answer):
    assert answer([9, 9, 9], 12) == ((9, 9), [12, 9])


@pytest.mark.parametrize("ids", [[], [7], [1, 2, 3]])
def test_stop_if_no_pair_occurs_twice(answer, ids):
    assert answer(ids, 8) == (None, ids)
