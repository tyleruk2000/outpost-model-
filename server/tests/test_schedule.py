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


# The Train form's preview asks the server for the schedule, so the preview and the run
# use the same function and cannot disagree.

PREVIEW_CASES = [
    {"learning_rate": 3e-3, "warmup_steps": 50, "steps": 500},
    {"learning_rate": 1e-3, "warmup_steps": 0, "steps": 40},       # no warm-up
    {"learning_rate": 1e-3, "warmup_steps": 40, "steps": 40},      # peak only at the last step
    {"learning_rate": 1e-3, "warmup_steps": 41, "steps": 40},      # never reaches the peak
    {"learning_rate": 1e-3, "warmup_steps": 10, "steps": 1},       # one step
    {"learning_rate": 1e-3, "warmup_steps": 0, "steps": 1},
]


@pytest.mark.parametrize("settings", PREVIEW_CASES)
def test_the_schedule_preview_is_lr_at_for_every_step_the_run_takes(lab, settings):
    response = lab.client.get("/api/schedule/preview", params=settings)
    assert response.status_code == 200
    body = response.json()
    steps = settings["steps"]
    assert [point["step"] for point in body["points"]] == list(range(1, steps + 1))
    for point in body["points"]:
        assert point["lr"] == lr_at(point["step"], base_lr=settings["learning_rate"],
                                    warmup_steps=settings["warmup_steps"], total_steps=steps)
    assert body["sampled"] is False
    assert body["final_fraction"] == 0.1


def test_a_long_schedule_is_sampled_but_keeps_its_turning_points(lab):
    settings = {"learning_rate": 3e-3, "warmup_steps": 333, "steps": 100_000}
    body = lab.client.get("/api/schedule/preview", params=settings).json()
    steps = [point["step"] for point in body["points"]]
    assert body["sampled"] is True and len(steps) <= 1_010
    assert steps == sorted(set(steps))
    assert {1, 333, 334, 100_000} <= set(steps)
    for point in body["points"]:
        assert point["lr"] == lr_at(point["step"], base_lr=3e-3, warmup_steps=333, total_steps=100_000)


@pytest.mark.parametrize("settings", [
    {"learning_rate": 0, "warmup_steps": 0, "steps": 10},
    {"learning_rate": 1e-3, "warmup_steps": -1, "steps": 10},
    {"learning_rate": 1e-3, "warmup_steps": 0, "steps": 0},
    {"learning_rate": 1e-3, "warmup_steps": 0, "steps": 100_001},
])
def test_the_schedule_preview_refuses_settings_outside_the_train_form(lab, settings):
    assert lab.client.get("/api/schedule/preview", params=settings).status_code == 422


def test_the_web_tests_schedule_fixture_is_what_the_server_returns(lab):
    """The Train screen's tests draw the schedule from this file, so it must stay the server's answer."""
    import json
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[2] / "web/src/features/train/fixtures/schedule-preview.json"
    cases = json.loads(fixture.read_text(encoding="utf-8"))
    assert {case["settings"]["warmup_steps"] >= case["settings"]["steps"] for case in cases} == {True, False}
    for case in cases:
        assert lab.client.get("/api/schedule/preview", params=case["settings"]).json() == case["preview"]
