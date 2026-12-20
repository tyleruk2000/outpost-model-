"""The row rule: which rows of a Hugging Face Hub split are held back, whole.

The split is cut at the row boundary nearest the start of its last tenth of characters
(the rows' own characters, without the blank lines between them); the rows after the
cut are held back. With two rows or more, at least one row trains and one is held back;
a single row trains.
"""

import pytest

from modellab.datasets import records


def held(lengths: list[int]) -> list[bool]:
    cut = records.RowSplit(len(lengths), sum(lengths))
    return [cut.held_back(length) for length in lengths]


def test_equal_rows_hold_back_the_last_tenth_of_them():
    assert held([10] * 20) == [False] * 18 + [True] * 2
    assert held([7] * 100) == [False] * 90 + [True] * 10


@pytest.mark.parametrize(
    ("lengths", "expected"),
    [
        # 100 characters, the tenth starts at 90: the boundary at 95 is nearer than 50.
        ([50, 45, 5], [False, False, True]),
        # The boundary at 86 is nearer than 96, so the row across the cut is held back.
        ([50, 36, 10, 4], [False, False, True, True]),
        # A tie (the cut, at 180, halfway through a row) holds the row back.
        ([170, 20, 10], [False, True, True]),
    ],
)
def test_the_cut_goes_to_the_nearest_row_boundary(lengths, expected):
    assert held(lengths) == expected


def test_one_row_trains_and_nothing_is_held_back():
    assert held([500]) == [False]


def test_two_rows_or_more_always_train_one_and_hold_back_one():
    assert held([1000, 1]) == [False, True]  # the cut falls in the first row: it still trains
    assert held([1, 1000]) == [False, True]  # the last row is held back however long
    assert held([1, 1, 1000]) == [False, False, True]


def test_rows_are_held_back_from_the_end_only():
    for lengths in ([3, 9, 1, 40, 2, 2, 7], [100] + [1] * 50, [1] * 50 + [100]):
        flags = held(lengths)
        assert flags == sorted(flags)  # every training row comes before every held-back row


def test_the_rule_is_recorded_only_when_a_hub_split_is_read():
    assert records.split_rule() == records.SPLIT_RULE
    rule = records.split_rule(hub_rows=True)
    assert rule["hub_unit"] == "row" and rule["unit"] == "document" and rule["seed"] is None
    assert rule["validation_fraction"] == 0.1 and rule["rule"].startswith(records.SPLIT_RULE["rule"])
    assert "Hugging Face Hub" in rule["rule"] and "whole" in rule["rule"]
    stored = records.split_rule(stored=True)
    assert stored == {"rule": "Retain the imported training and validation rows. Hold back the final tenth of each new document.",
                      "unit": "document", "validation_fraction": None, "seed": None, "stored_split_rows": True}
    both = records.split_rule(hub_rows=True, stored=True)
    assert both["stored_split_rows"] is True and both["hub_unit"] == "row" and both["rule"].startswith(stored["rule"])
