"""The lab's real training path measuring weight updates on Apple's graphics processor (MPS).

Every test trains through `/api/runs` on MPS and skips with `needs_mps`'s reason where MPS
is absent (GitHub's Linux runner). MPS runs are not reproducible bit for bit (measured in
the design), so no test compares two runs exactly: each reading is checked against the FP64
norm of its own run's saved weights, within the derived bound (`mps_error_bound`).
"""

import pytest
import torch

from conftest import TINY_RUN_CONFIG
from prerequisites import needs_mps
from test_runs_api import wait_for_status
from test_training_lesson import fitted_inputs, metrics, saved_weights, settle

from modellab.training import worker
from modellab.training.weight_updates import MPS_SEGMENT_VALUES, _plan_pieces, mps_error_bound

pytestmark = needs_mps


def launch(lab, inputs, **extra):
    config = {**TINY_RUN_CONFIG, **inputs, "save_initial": True, "tie_weights": True, "device": "mps",
              "steps": 2, "checkpoint_interval": 1, "eval_interval": 99, "measure_weight_updates": True, **extra}
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.is_success, response.json()
    return settle(lab, response.json())


def assert_rows_match_their_saved_weights(lab, run_id):
    """Each step's reading against the FP64 norm of the saved weights before and after it.
    The tied output matrix is the input embedding's parameter, so it is counted once."""
    rows = metrics(lab, run_id)["steps"]
    before = saved_weights(lab, run_id, 0)["model"]
    for row in rows:
        after = saved_weights(lab, run_id, row["step"])["model"]
        delta = torch.cat([(after[name].double() - old.double()).flatten()
                           for name, old in before.items() if name != "head.weight"])
        reference = float(torch.linalg.vector_norm(delta))
        assert row["weight_update_device"] == "mps"
        assert reference > 0
        assert abs(row["weight_update_norm"] - reference) <= mps_error_bound(reference, delta.numel()), row
        before = after
    return rows


def test_mps_measurement_matches_fp64_on_the_same_weights(lab):
    run = launch(lab, fitted_inputs(lab), steps=4)
    rows = assert_rows_match_their_saved_weights(lab, run["id"])
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    assert all(row["weight_update_copy_s"] > 0 and row["weight_update_compare_s"] > 0 for row in rows)


def test_auto_on_mps_is_measured_on_mps(lab, monkeypatch):
    # A model of a million parameters or more trains on the machine's best device, here MPS.
    monkeypatch.setattr(worker, "pick_device", lambda *_: "mps")
    run = launch(lab, fitted_inputs(lab), device="auto", n_embd=384, n_layer=1, n_head=2)
    rows = assert_rows_match_their_saved_weights(lab, run["id"])
    assert [row["weight_update_device"] for row in rows] == ["mps", "mps"]


def test_a_parameter_spanning_two_segments_is_measured(lab):
    """No tokeniser in the fixtures has 8,192 tokens, so no single array here is larger
    than a segment; a model of more than 2**21 values still has a parameter that crosses
    from the first segment into the second, which is the case the pieces must get right."""
    run = launch(lab, fitted_inputs(lab), n_embd=384, n_layer=2, n_head=2, block_size=32, batch_size=4)
    model = saved_weights(lab, run["id"], 0)["model"]
    sizes = [tensor.numel() for name, tensor in model.items() if name != "head.weight"]
    assert sum(sizes) > MPS_SEGMENT_VALUES
    _, pieces = _plan_pieces(sizes)
    segments_of = {}
    for index, _, _, segment, _ in pieces:
        segments_of.setdefault(index, set()).add(segment)
    assert any(len(segments) == 2 for segments in segments_of.values())
    assert_rows_match_their_saved_weights(lab, run["id"])


@pytest.mark.parametrize("change", [{"grad_clip": 0.0}, {"grad_clip": 1.0},
                                    {"weight_decay": 0.0}, {"weight_decay": 0.1}])
def test_mps_clipping_and_weight_decay_are_inside_the_movement(lab, change):
    run = launch(lab, fitted_inputs(lab), **change)
    assert_rows_match_their_saved_weights(lab, run["id"])


def test_continue_on_another_device_records_each_device(lab, monkeypatch):
    """A run whose `auto` resolved to the CPU (MPS standing absent) fails at step 2 and is
    continued once MPS is back: the rows after the continue say MPS, the one before CPU."""
    inputs = fitted_inputs(lab)
    store = lab.app.state.worker.store
    append = store.append_metric
    failed_once = []

    def fail_at_step_two(run_id, row):
        if row["type"] == "run.step" and row["step"] == 2 and not failed_once:
            failed_once.append(row)
            raise OSError("Disposable fixture stopped after step 2")
        append(run_id, row)

    with monkeypatch.context() as patched:
        patched.setattr(worker, "pick_device", lambda *_: "cpu")
        patched.setattr(store, "append_metric", fail_at_step_two)
        config = {**TINY_RUN_CONFIG, **inputs, "device": "auto", "n_embd": 384, "n_layer": 1, "n_head": 2,
                  "save_initial": True, "steps": 4, "checkpoint_interval": 1, "eval_interval": 99,
                  "measure_weight_updates": True}
        started = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
        assert started.is_success, started.json()
        run_id = started.json()["id"]
        failed = wait_for_status(lab.client, run_id, "failed")
        assert failed["checkpoints"] == [0, 1]
    monkeypatch.setattr(worker, "pick_device", lambda *_: "mps")
    continued = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1})
    assert continued.is_success, continued.json()
    settle(lab, continued.json())
    rows = metrics(lab, run_id)["steps"]
    assert [(row["step"], row["weight_update_device"]) for row in rows] == [(1, "cpu"), (2, "mps"), (3, "mps"),
                                                                            (4, "mps")]
