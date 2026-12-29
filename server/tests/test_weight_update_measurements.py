"""Native GPT metric rows and memory admission for opt-in update measurement."""

import math
import threading

import pytest
import torch

from conftest import TINY_RUN_CONFIG
from prerequisites import needs_mps
from test_training_lesson import fitted_inputs, metrics, saved_weights, settle
from test_runs_api import wait_for_status

from modellab.errors import LabError
from modellab.training import loop, worker
from modellab.training.weight_updates import SCRATCH_BYTES, UPDATE_BUFFER_LIMIT, WeightUpdateMeasurement, weight_update_budget


def launch(lab, inputs, **extra):
    config = {**TINY_RUN_CONFIG, **inputs, "save_initial": True, "tie_weights": True,
              "steps": 2, "checkpoint_interval": 1, "eval_interval": 2, **extra}
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.is_success, response.json()
    return settle(lab, response.json())


def test_records_actual_input_positions_and_norms_without_changing_weights(lab, monkeypatch):
    inputs = fitted_inputs(lab)
    with monkeypatch.context() as disabled:
        def must_not_allocate(*args):
            pytest.fail("Ordinary training entered the weight measurement.")
        disabled.setattr(loop, "WeightUpdateMeasurement", must_not_allocate)
        ordinary = launch(lab, inputs, measure_phases=True)
    measured = launch(lab, inputs, measure_weight_updates=True, measure_phases=True)
    ordinary_rows = metrics(lab, ordinary["id"])["steps"]
    measured_rows = metrics(lab, measured["id"])["steps"]
    # The measurement's own phase: entered only by the run that measures.
    ordinary_phases = lab.client.get(f"/api/runs/{ordinary['id']}/phases").json()
    measured_phases = lab.client.get(f"/api/runs/{measured['id']}/phases").json()
    assert ordinary_phases and all(row["seconds"]["weight_measurement"] == 0 for row in ordinary_phases)
    assert measured_phases and all(row["seconds"]["weight_measurement"] > 0 for row in measured_phases)
    assert [row["step"] for row in measured_rows] == [1, 2]
    assert [row["input_tokens"] for row in measured_rows] == [TINY_RUN_CONFIG["batch_size"] * TINY_RUN_CONFIG["block_size"]] * 2

    before = saved_weights(lab, measured["id"], 0)["model"]
    for row, control in zip(measured_rows, ordinary_rows, strict=True):
        assert row["step_duration_s"] > 0
        assert row["tokens_per_s"] == pytest.approx(row["input_tokens"] / row["step_duration_s"])
        assert row["weight_update_measure_s"] > 0
        assert "weight_update_norm" not in control
        assert "weight_update_measure_s" not in control
        step = row["step"]
        after = saved_weights(lab, measured["id"], step)["model"]
        unmeasured = saved_weights(lab, ordinary["id"], step)["model"]
        assert all(torch.equal(after[name], unmeasured[name]) for name in after)
        # The GPT's input and output entries name the same parameter when tied.
        assert after["tok_emb.weight"].data_ptr() == after["head.weight"].data_ptr()
        delta = torch.cat([(after[name].double() - old.double()).flatten()
                           for name, old in before.items() if name != "head.weight"])
        assert row["weight_update_norm"] == pytest.approx(float(torch.linalg.vector_norm(delta)), rel=1e-12)
        before = after


STEP_FIELDS = {"type", "run_id", "step", "loss", "lr", "grad_norm", "grad_clip", "input_tokens", "step_duration_s",
               "tokens_per_s"}
MEASUREMENT_FIELDS = {"weight_update_norm", "weight_update_measure_s", "weight_update_device", "weight_update_copy_s",
                      "weight_update_compare_s"}


def test_step_rows_carry_exactly_the_documented_fields(lab):
    inputs = fitted_inputs(lab)
    ordinary = launch(lab, inputs)
    measured = launch(lab, inputs, measure_weight_updates=True)
    for row in metrics(lab, ordinary["id"])["steps"]:
        assert set(row) == STEP_FIELDS
    for row in metrics(lab, measured["id"])["steps"]:
        assert set(row) == STEP_FIELDS | MEASUREMENT_FIELDS
        assert row["weight_update_device"] == "cpu"
        assert row["weight_update_copy_s"] > 0 and row["weight_update_compare_s"] > 0
        assert abs(row["weight_update_copy_s"] + row["weight_update_compare_s"] - row["weight_update_measure_s"]) <= 1e-12


def test_off_enters_no_measurement_phase_and_adds_no_wait(ctx_factory, monkeypatch):
    from modellab.training import timing

    entered, waits = [], []
    measure = timing.PhaseTiming.measure

    def record(self, phase):
        entered.append(phase)
        return measure(self, phase)

    monkeypatch.setattr(timing.PhaseTiming, "measure", record)
    monkeypatch.setattr(timing, "synchronise", waits.append)
    ctx, _ = ctx_factory(steps=3, batch_size=2, block_size=8, measure_phases=True, eval_interval=99,
                         checkpoint_interval=99)
    ctx.report_phases = lambda row: None
    loop.train_gpt(ctx)
    assert entered and "weight_measurement" not in entered
    assert len(waits) == 2 * len(entered)


def test_estimate_accounts_for_retained_cpu_weights_and_bounded_scratch(lab):
    inputs = fitted_inputs(lab)
    config = {**TINY_RUN_CONFIG, **inputs, "device": "cpu", "measure_weight_updates": True}
    response = lab.client.post("/api/kinds/gpt/estimate", json={"config": config})
    assert response.is_success, response.json()
    estimate = response.json()
    assert "memory" in estimate, estimate
    training = estimate["memory"]["training"]
    assert training["weight_update_measurement"] == {
        "before_copy_bytes": 4 * estimate["parameters"], "scratch_bytes": 8192 * 8,
    }
    assert math.isfinite(training["core_tensor_bytes"])


def test_estimate_on_mps_shows_the_allowance(lab, monkeypatch):
    inputs = fitted_inputs(lab)
    monkeypatch.setattr(worker, "pick_device", lambda *_: "mps")
    config = {**TINY_RUN_CONFIG, **inputs, "device": "mps", "measure_weight_updates": True}
    response = lab.client.post("/api/kinds/gpt/estimate", json={"config": config})
    assert response.is_success, response.json()
    estimate = response.json()
    groups = -(-estimate["parameters"] // 1024)
    assert estimate["device"] == "mps"
    assert estimate["memory"]["training"]["weight_update_measurement"] == {
        "before_copy_bytes": 4 * 1024 * groups, "scratch_bytes": 4 * groups, "host_scratch_bytes": 36 * groups,
        "allocator_allowance_bytes": 32 * 2**20 + 8 * 2**20,
    }


def test_the_peak_memory_tool_measures_with_the_real_measurement():
    from training_peak_memory import measure

    settings = {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 8, "batch_size": 2,
                "measure_weight_updates": True}
    result = measure(settings, 64, "cpu", timeout=300)
    assert len(result["weight_update_norms"]) == 3 and all(norm > 0 for norm in result["weight_update_norms"])
    assert "weight_update_norms" not in measure({**settings, "measure_weight_updates": False}, 64, "cpu", timeout=300)


def test_budget_is_checked_at_estimate_and_admission_when_auto_selects_an_accelerator(lab, monkeypatch):
    inputs = fitted_inputs(lab)
    # MPS is admitted since lab-7va; CUDA, which has not been checked, is refused by name.
    monkeypatch.setattr(worker, "pick_device", lambda *_: "cuda")
    config = {**TINY_RUN_CONFIG, **inputs, "device": "auto", "n_embd": 384, "measure_weight_updates": True}
    estimate = lab.client.post("/api/kinds/gpt/estimate", json={"config": config})
    launch = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    for reply in (estimate, launch):
        assert reply.status_code == 422, reply.json()
        assert reply.json()["error"]["code"] == "weight_update_device"
        assert "It has not been checked on an NVIDIA graphics processor (CUDA)." in reply.json()["error"]["message"]
    assert lab.client.get("/api/runs").json() == []


def test_budget_admits_the_exact_limit_and_refuses_an_extra_value():
    maximum = (UPDATE_BUFFER_LIMIT - SCRATCH_BYTES) // 4
    assert sum(weight_update_budget(maximum, "cpu").values()) == UPDATE_BUFFER_LIMIT
    with pytest.raises(LabError, match="64 MiB"):
        weight_update_budget(maximum + 1, "cpu")


def test_dormant_and_zero_rate_weights_give_zero_and_aliased_storage_is_refused():
    live = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    dormant = torch.nn.Parameter(torch.tensor([3.0]))
    optimiser = torch.optim.AdamW([live, dormant], lr=0.0, weight_decay=0.1)
    measurement = WeightUpdateMeasurement(optimiser, "cpu")
    live.grad = torch.tensor([0.125, -0.25])
    measurement.before_update()
    optimiser.step()
    measurement.after_update()
    assert measurement.norm == 0
    measurement.before_update()
    with torch.no_grad():
        live[0] = float("inf")
    measurement.after_update()
    assert measurement.norm is None
    shared_array = torch.nn.Parameter(live.detach())
    invalid = torch.optim.AdamW([live, shared_array])
    with pytest.raises(LabError, match="layout"):
        WeightUpdateMeasurement(invalid, "cpu")


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
def test_continue_replaces_unretained_rows_after_the_last_full_save(lab, monkeypatch, device):
    inputs = fitted_inputs(lab)
    config = {**TINY_RUN_CONFIG, **inputs, "save_initial": True, "measure_weight_updates": True,
              "steps": 3, "checkpoint_interval": 3, "eval_interval": 3, "device": device}
    worker_store = lab.app.state.worker.store
    append = worker_store.append_metric
    reached = threading.Event()
    release = threading.Event()

    def interrupt(run_id, row):
        append(run_id, row)
        if row["type"] == "run.step" and row["step"] == 2:
            reached.set()
            assert release.wait(10)
            raise OSError("Disposable fixture stopped after metric publication")

    with monkeypatch.context() as stopped:
        stopped.setattr(worker_store, "append_metric", interrupt)
        started = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
        assert started.is_success, started.json()
        run_id = started.json()["id"]
        try:
            assert reached.wait(10)
            assert lab.client.post(f"/api/runs/{run_id}/pause").json()["status"] == "paused"
            assert [row["step"] for row in metrics(lab, run_id)["steps"]] == [1, 2]
        finally:
            release.set()
        failed = wait_for_status(lab.client, run_id, "failed")
        assert failed["checkpoints"] == [0]
    abandoned_rows = metrics(lab, run_id)["steps"]
    rewind = worker_store.rewind

    def check_rewind(discarded_run, step):
        rewind(discarded_run, step)
        assert all(row["step"] == 0 for row in worker_store.read_metrics(discarded_run))

    monkeypatch.setattr(worker_store, "rewind", check_rewind)
    continued = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 0})
    assert continued.is_success, continued.json()
    settle(lab, continued.json())
    retained_rows = metrics(lab, run_id)["steps"]
    assert [row["step"] for row in retained_rows] == [1, 2, 3]
    for abandoned, retained in zip(abandoned_rows, retained_rows):
        assert retained["input_tokens"] == abandoned["input_tokens"]
        assert retained["weight_update_device"] == abandoned["weight_update_device"] == device
        if device == "cpu":
            assert retained["weight_update_norm"] == abandoned["weight_update_norm"]
        else:
            # Two MPS runs of the same steps are not bit for bit the same (measured in the
            # design), so the replaced rows are new readings, not copies of the old ones.
            assert retained["weight_update_norm"] > 0
