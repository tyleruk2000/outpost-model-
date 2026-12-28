"""The intervening lesson's arithmetic, on hand-worked numbers."""

import math

import pytest
import torch

from modellab.interventions.metric import (
    flips, margin, margins, relative_difference, restored_share,
)


def test_margin_is_the_clean_answer_score_minus_the_corrupted_answer_score():
    logits = torch.tensor([0.5, 2.0, -1.0])
    assert margin(logits, clean_answer=1, corrupted_answer=2) == pytest.approx(3.0)
    assert margin(logits, clean_answer=2, corrupted_answer=1) == pytest.approx(-3.0)


def test_margins_of_a_batch_are_one_per_row():
    logits = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 2.0]])
    assert margins(logits, 1, 2) == pytest.approx([1.0, -3.0])


def test_restored_share_hand_worked():
    # Probe 2's worked example: clean +8.923, corrupted -8.872.
    assert restored_share(8.923, clean=8.923, corrupted=-8.872) == pytest.approx(1.0)
    assert restored_share(-8.872, clean=8.923, corrupted=-8.872) == 0.0
    assert restored_share(0.0, clean=8.923, corrupted=-8.872) == pytest.approx(8.872 / 17.795)


def test_restored_share_passes_through_above_one_and_below_zero_unclamped():
    # The design review's hand case: (-0.204878 + 0.250624) / 0.008330 = 5.49.
    share = restored_share(-0.204878, clean=-0.242294, corrupted=-0.250624)
    assert share == pytest.approx(5.4917, abs=1e-3)
    assert restored_share(12.0, clean=10.0, corrupted=0.0) == pytest.approx(1.2)
    assert restored_share(-3.0, clean=10.0, corrupted=0.0) == pytest.approx(-0.3)


def test_restored_share_refuses_a_zero_denominator():
    with pytest.raises(ValueError):
        restored_share(1.0, clean=2.0, corrupted=2.0)


def test_flips_name_the_rows_whose_top_token_is_the_clean_answer():
    logits = torch.tensor([[0.0, 3.0, 1.0], [0.0, 1.0, 3.0], [5.0, 1.0, 3.0]])
    assert flips(logits, clean_answer=1) == [True, False, False]


def test_relative_difference_hand_worked_and_undefined_for_a_zero_clean_vector():
    clean = torch.tensor([3.0, 4.0])
    corrupted = torch.tensor([3.0, 0.0])
    assert relative_difference(clean, corrupted) == pytest.approx(4.0 / 5.0)
    assert relative_difference(clean, clean.clone()) == 0.0
    assert relative_difference(torch.zeros(2), corrupted) is None
    # Over a (T, D) slice it is the Frobenius norm of the whole slice.
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
    assert relative_difference(a, b) == pytest.approx(1.0 / math.sqrt(2.0))
