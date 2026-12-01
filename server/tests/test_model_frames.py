"""Playback inventories identify exact native saves without opening their weights."""
import shutil

import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from modellab.training.runs import RunStore
from test_model_state import error, fixture, read_fixture  # noqa: F401
from test_training_lesson import fitted_inputs
from test_training_lesson_inspection import saved_lesson  # noqa: F401


def inventory(fixture, steps, **options):
    lab, run_id = fixture
    return lab.client.post(f"/api/runs/{run_id}/model-frames",
                           json={"steps": steps, "confirm_private": True, **options})


def test_inventory_checks_consent_and_lists_only_the_requested_actual_files(fixture, monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("inventory decoded native weights"))
    error(inventory(fixture, [0, 12, 24], confirm_private=False), 403, "private_training_data")
    response = inventory(fixture, [0, 12, 24])
    assert response.status_code == 200, response.text
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["run_id"] == fixture[1]
    frames = response.json()["frames"]
    assert [(row["step"], row["format"]) for row in frames] == [(step, "checkpoint") for step in (0, 12, 24)]
    assert all(set(row) == {"step", "format", "stamp"} for row in frames)
    assert all(len(row["stamp"]) == 64 for row in frames)
    assert len({row["stamp"] for row in frames}) == len(frames)
    assert inventory(fixture, [12]).json()["frames"] == [frames[1]]
    error(inventory(fixture, [0, 1, 12]), 404, "checkpoint_not_found")


def test_stamp_accepts_only_the_inventoried_native_revision_before_decode(fixture, monkeypatch):
    lab, run_id = fixture
    [frame] = inventory(fixture, [0]).json()["frames"]
    matched = read_fixture(fixture, expected_frame=frame["stamp"])
    assert matched.status_code == 200, matched.text

    path = RunStore(lab.data_dir).checkpoint_path(run_id, 0)
    replacement = path.with_suffix(".new")
    shutil.copyfile(path, replacement)
    replacement.replace(path)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("decoded replaced playback frame"))
    error(read_fixture(fixture, expected_frame=frame["stamp"]), 409, "checkpoint_changed")
    [changed] = inventory(fixture, [0]).json()["frames"]
    assert changed["stamp"] != frame["stamp"]


@pytest.mark.parametrize("steps", [[], [0, 0], [24, 0], [-1], [True], ["0"], list(range(121))])
def test_inventory_bounds_and_increasing_unique_step_numbers(fixture, steps):
    assert inventory(fixture, steps).status_code == 422


def test_snapshot_promotion_does_not_serve_a_different_format_for_a_captured_frame(lab, monkeypatch):
    config = {**TINY_RUN_CONFIG, **fitted_inputs(lab), "device": "cpu", "steps": 3, "warmup_steps": 0,
              "checkpoint_interval": 3, "snapshot_interval": 2, "save_initial": True}
    run_id = train_to_completion(lab, config)
    assert inventory((lab, run_id), [0, 2, 3]).status_code == 200
    [snapshot] = inventory((lab, run_id), [2]).json()["frames"]
    assert snapshot["format"] == "snapshot"

    store = RunStore(lab.data_dir)
    shutil.copyfile(store.checkpoint_path(run_id, 3), store.checkpoint_path(run_id, 2))
    [full] = inventory((lab, run_id), [2]).json()["frames"]
    assert full["format"] == "checkpoint"
    assert snapshot["stamp"] != full["stamp"]
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("decoded a different save format"))
    error(read_fixture((lab, run_id), step=2, expected_frame=snapshot["stamp"]), 409, "checkpoint_changed")
