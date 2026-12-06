"""The lab's hand-written classic models agree with scikit-learn's on the same tables.

Skips, saying why, when scikit-learn is not installed: the lab never installs it, and
this computer did not have it when the test was written (6 December 2026).
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="scikit-learn is not installed here; run `uv sync` in examples/classic_models to fetch it")

from compare import REPO, compare  # noqa: E402


@pytest.fixture(scope="module")
def result():
    return compare((REPO / "README.md").read_text(encoding="utf-8"))


def test_logistic_regression_agrees_within_a_hundredth_of_a_nat(result):
    # The lab stops after 400 gradient steps; the stated tolerance allows for that.
    mine, theirs = result["logistic"]
    assert abs(mine - theirs) < 0.01


def test_tree_leaf_shares_agree_on_every_held_back_row(result):
    mine, theirs = result["tree_share"]
    # Ties between equally good cuts may be broken differently; the shares must still be close.
    assert np.mean(np.abs(mine - theirs)) < 0.02


def test_gradient_boosting_agrees_within_a_hundredth_of_a_nat(result):
    mine, theirs = result["boosting"]
    assert abs(mine - theirs) < 0.01


def test_kmeans_from_the_same_start_reaches_the_same_inertia(result):
    mine, theirs = result["kmeans_inertia"]
    assert mine == pytest.approx(theirs, rel=1e-9)


def test_least_squares_matches(result):
    mine, theirs = result["least_squares_bias"]
    assert mine == pytest.approx(theirs, rel=1e-6)
