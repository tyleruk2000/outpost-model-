import math

import pytest

from modellab.training.schedule import lr_at

BASE = 3e-3
WARMUP = 50
TOTAL = 500


def lr(step: int) -> float:
    return lr_at(step, base_lr=BASE, warmup_steps=WARMUP, total_steps=TOTAL)


def test_lr_warms_up_then_decays():
    assert lr(0) == 0
    assert lr(WARMUP) == pytest.approx(BASE)
    assert lr(TOTAL) == pytest.approx(BASE * 0.1)

    warm_up = [lr(step) for step in range(WARMUP + 1)]
    decay = [lr(step) for step in range(WARMUP, TOTAL + 1)]
    assert all(a < b for a, b in zip(warm_up, warm_up[1:]))
    assert all(a >= b for a, b in zip(decay, decay[1:]))
    assert decay[0] > decay[-1]


def test_lr_halfway_through_decay_is_midway_between_base_and_floor():
    middle = WARMUP + (TOTAL - WARMUP) // 2
    assert lr(middle) == pytest.approx((BASE + BASE * 0.1) / 2)


def test_lr_without_warmup_starts_at_base_and_stays_at_floor_after_the_end():
    assert lr_at(0, base_lr=BASE, warmup_steps=0, total_steps=TOTAL) == pytest.approx(BASE)
    assert lr(TOTAL + 100) == pytest.approx(BASE * 0.1)
    assert all(math.isfinite(lr(step)) for step in range(TOTAL + 1))
