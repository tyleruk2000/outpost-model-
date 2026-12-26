"""The training worker and the run routes: start, watch, pause, resume, stop, continue."""

from shared_deletion import delete_item
import asyncio
import json
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient

from conftest import TINY_RUN_CONFIG
from conftest import TEST_HOSTS
from modellab.app import create_app
from modellab.config import pick_device
from modellab.errors import LabError
from modellab.events import EventBus, event_stream
from modellab.kinds import registry
from modellab.kinds.base import TrainContext
from modellab.kinds.gpt_kind import GPTKind
from modellab.training import routes as runs_routes
from modellab.training.runs import RunStore
from modellab.training.worker import SHUTDOWN_SECONDS, prepare_inputs, resolve_device
from test_kinds import DummyKind

TIMEOUT = 30.0


def wait_for(check, timeout: float = TIMEOUT, interval: float = 0.02):
    """Call `check` until it returns something truthy, and return that; fail after `timeout`."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(interval)
    raise AssertionError(f"Timed out after {timeout} seconds")


def get_run(client: TestClient, run_id: str) -> dict:
    response = client.get(f"/api/runs/{run_id}")
    assert response.status_code == 200
    return response.json()


def wait_for_status(client: TestClient, run_id: str, *statuses: str) -> dict:
    return wait_for(lambda: (run := get_run(client, run_id))["status"] in statuses and run)


def sample_config(lab, **change) -> dict:
    """A tiny GPT config on the sample dataset with a stored character tokeniser."""
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    return {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"], **change}


def record_events(bus: EventBus) -> list[dict]:
    """Every event published on `bus` from now on, as it was published."""
    published: list[dict] = []
    original = bus.publish

    def publish(event: dict) -> None:
        original(event)
        published.append(event)

    bus.publish = publish
    return published


def start(lab, config: dict, kind: str = "gpt") -> dict:
    response = lab.client.post("/api/runs", json={"kind": kind, "config": config})
    assert response.status_code == 200, response.json()
    return response.json()


def test_metrics_name_every_recorded_save_so_a_removed_file_can_be_labelled(lab):
    config = sample_config(lab, eval_interval=30, checkpoint_interval=20, snapshot_interval=10)
    run = start(lab, config)
    finished = wait_for_status(lab.client, run["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    saved = lab.client.get(f"/api/runs/{run['id']}/metrics").json()["saved"]
    assert saved == {"checkpoints": [20, 40, 60], "snapshots": [10, 30, 50]}
    # The record outlives the file: a removed save is still named, so the page can say it went.
    (lab.data_dir / "runs" / run["id"] / "checkpoints" / "step_20.pt").unlink()
    after = lab.client.get(f"/api/runs/{run['id']}").json()
    assert 20 not in after["checkpoints"]
    assert lab.client.get(f"/api/runs/{run['id']}/metrics").json()["saved"]["checkpoints"] == [20, 40, 60]


def test_run_trains_to_finished_and_streams_events(lab):
    config = sample_config(lab, eval_interval=30)
    events = record_events(lab.app.state.bus)

    run = start(lab, config)
    assert run["kind"] == "gpt" and run["total_steps"] == 60
    finished = wait_for_status(lab.client, run["id"], "finished", "failed")

    assert finished["status"] == "finished", finished["error"]
    assert finished["step"] == 60 and finished["error"] is None
    assert finished["checkpoints"] == [60]
    metrics = lab.client.get(f"/api/runs/{run['id']}/metrics").json()
    # The run carries its latest evaluation's losses, so a list needs no metrics.
    assert finished["last_val_loss"] == metrics["evals"][-1]["val_loss"]
    assert finished["last_train_loss"] == metrics["evals"][-1]["train_loss"]
    assert lab.client.get("/api/runs").json()[0]["last_val_loss"] == finished["last_val_loss"]
    assert [row["step"] for row in metrics["steps"]] == list(range(1, 61))
    assert [row["step"] for row in metrics["evals"]] == [30, 60]
    assert all(row["type"] == "run.step" for row in metrics["steps"])
    # It is listed, and every change went out on the bus.
    assert [listed["id"] for listed in lab.client.get("/api/runs").json()] == [run["id"]]
    statuses = [event["status"] for event in events if event["type"] == "run.status"]
    assert statuses == ["running", "finished"]
    status = next(event for event in events if event["type"] == "run.status")
    assert status == {"type": "run.status", "run_id": run["id"], "status": "running", "error": None}
    assert len([event for event in events if event["type"] == "run.step"]) == 60
    assert lab.app.state.worker.active_run_id is None


def test_a_second_run_waits_in_the_queue_while_one_is_active(lab):
    config = sample_config(lab, eval_interval=1)
    first = start(lab, config)

    second = start(lab, config)
    assert (second["status"], second["queue_position"]) == ("queued", 1)
    # Carrying on another run joins the queue the same way.
    other = RunStore(lab.data_dir).create("gpt", config)
    RunStore(lab.data_dir).set_status(other.id, "stopped")
    response = lab.client.post(f"/api/runs/{other.id}/continue")
    assert response.status_code == 200, response.json()
    assert (response.json()["status"], response.json()["queue_position"]) == ("queued", 2)
    assert get_run(lab.client, first["id"])["status"] == "running"

    # Out of the queue, they do not start when the first stops.
    for queued in (second["id"], other.id):
        assert lab.client.post(f"/api/runs/{queued}/stop").json()["status"] == "stopped"
    lab.client.post(f"/api/runs/{first['id']}/stop")
    wait_for_status(lab.client, first["id"], "stopped")
    assert lab.app.state.worker.active_run_id is None
    assert get_run(lab.client, second["id"])["status"] == "stopped"


def test_racing_starts_make_one_running_run_and_one_queued(lab, monkeypatch):
    # The first request is held while its inputs load; a second (a double-click on
    # Start) arrives in that window. Never two running, never a stray failed one.
    config = sample_config(lab, eval_interval=1)
    entered, release = threading.Event(), threading.Event()
    real_check = runs_routes.check_can_train
    calls = []

    def held_check(*args):
        calls.append(args)
        if len(calls) == 1:
            entered.set()
            assert release.wait(TIMEOUT)
        return real_check(*args)

    monkeypatch.setattr(runs_routes, "check_can_train", held_check)
    responses = {}

    def first_post() -> None:
        responses["first"] = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})

    first = threading.Thread(target=first_post)
    first.start()
    try:
        assert entered.wait(TIMEOUT)
        responses["second"] = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    finally:
        release.set()
        first.join(TIMEOUT)

    assert [response.status_code for response in responses.values()] == [200, 200]
    listed = lab.client.get("/api/runs").json()
    assert sorted(run["status"] for run in listed) == ["queued", "running"]
    assert len(list((lab.data_dir / "runs").iterdir())) == 2
    queued = next(run for run in listed if run["status"] == "queued")
    running = next(run for run in listed if run["status"] == "running")
    lab.client.post(f"/api/runs/{queued['id']}/stop")
    lab.client.post(f"/api/runs/{running['id']}/stop")
    wait_for_status(lab.client, running["id"], "stopped", "finished")


def test_controls_for_another_run_do_not_touch_the_active_one(lab):
    active = start(lab, sample_config(lab, eval_interval=1))
    other = RunStore(lab.data_dir).create("gpt", TINY_RUN_CONFIG)
    # Not queued (a queued run can be stopped: it leaves the queue).
    RunStore(lab.data_dir).set_status(other.id, "finished")
    worker = lab.app.state.worker
    for action in ("pause", "resume", "stop"):
        response = lab.client.post(f"/api/runs/{other.id}/{action}")
        assert (response.status_code, response.json()["error"]["code"]) == (409, "run_not_active")
        # The worker checks the id itself, under its lock, not only the route.
        with pytest.raises(LabError) as caught:
            getattr(worker, action)(other.id)
        assert caught.value.code == "run_not_active"
    time.sleep(0.3)
    assert get_run(lab.client, active["id"])["status"] == "running"
    assert worker.active_run_id == active["id"]
    lab.client.post(f"/api/runs/{active['id']}/stop")
    wait_for_status(lab.client, active["id"], "stopped")


def test_a_start_that_fails_to_launch_leaves_the_worker_free(lab, dummy_kind):
    store = RunStore(lab.data_dir)
    run = store.create("dummy", {"steps": 3})
    store.set_status(run.id, "stopped")
    worker = lab.app.state.worker
    real_publish = lab.app.state.bus.publish

    def broken_publish(event: dict) -> None:
        raise RuntimeError("the bus is down")

    lab.app.state.bus.publish = broken_publish
    with pytest.raises(RuntimeError):
        worker.start(run.id, resume=True)
    lab.app.state.bus.publish = real_publish
    assert worker.active_run_id is None
    assert store.get(run.id).status == "failed"

    # The next start is not refused as if a run were still training.
    lab.client.post(f"/api/runs/{run.id}/continue")
    assert wait_for_status(lab.client, run.id, "finished", "failed")["status"] == "finished"


def test_a_failure_recording_the_end_marks_the_run_failed(lab, dummy_kind, monkeypatch):
    store = lab.app.state.worker.store
    real_set_status = store.set_status

    def set_status(run_id: str, status, error=None):
        # Only the training thread's record of the run finishing fails.
        if status == "finished" and threading.current_thread().name.startswith("run-"):
            raise OSError("the disk went away")
        return real_set_status(run_id, status, error)

    monkeypatch.setattr(store, "set_status", set_status)
    run = start(lab, {"steps": 3}, kind="dummy")
    failed = wait_for_status(lab.client, run["id"], "failed", "finished")
    assert failed["status"] == "failed" and failed["error"]["code"] == "training_failed"
    assert "the disk went away" in failed["error"]["message"]
    assert wait_for(lambda: lab.app.state.worker.active_run_id is None)


def test_pause_resume_stop(lab):
    # An evaluation after every step keeps the run slow enough to catch mid-way.
    events = record_events(lab.app.state.bus)
    run = start(lab, sample_config(lab, eval_interval=1))
    run_id = run["id"]

    paused = lab.client.post(f"/api/runs/{run_id}/pause").json()
    assert paused["status"] == "paused"
    time.sleep(0.5)  # lets the step in progress finish
    held = get_run(lab.client, run_id)["step"]
    time.sleep(0.5)
    assert get_run(lab.client, run_id)["step"] == held

    assert lab.client.post(f"/api/runs/{run_id}/resume").json()["status"] == "running"
    wait_for(lambda: get_run(lab.client, run_id)["step"] > held)
    lab.client.post(f"/api/runs/{run_id}/pause")
    time.sleep(0.5)  # lets the step in progress finish
    held = get_run(lab.client, run_id)["step"]
    time.sleep(0.5)
    assert get_run(lab.client, run_id)["step"] == held
    assert 0 < held < 60

    # A stop during a pause ends the run, with a checkpoint at the last step it took.
    lab.client.post(f"/api/runs/{run_id}/stop")
    stopped = wait_for_status(lab.client, run_id, "stopped", "failed")
    assert stopped["status"] == "stopped", stopped["error"]
    assert stopped["step"] == held and stopped["checkpoints"] == [held]
    assert lab.app.state.worker.active_run_id is None
    statuses = [event["status"] for event in events if event["type"] == "run.status"]
    assert statuses == ["running", "paused", "running", "paused", "stopped"]


def test_the_active_run_and_its_snapshots_cannot_be_deleted(lab):
    run = start(lab, sample_config(lab, eval_interval=1, snapshot_interval=1))
    wait_for(lambda: get_run(lab.client, run["id"])["step"] >= 2)
    lab.client.post(f"/api/runs/{run['id']}/pause")

    for kind in ("run", "run-snapshots"):
        preview = lab.client.get(f"/api/deletions/{kind}/{run['id']}").json()
        assert preview["blocked"] is True and preview["working"] == "This run is still preparing or training, so its files are in use"
        response = lab.client.post(f"/api/deletions/{kind}/{run['id']}", json={"token": preview["token"]})
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "deletion_busy"
    assert (lab.data_dir / "runs" / run["id"] / "config.json").is_file()

    lab.client.post(f"/api/runs/{run['id']}/stop")
    stopped = wait_for_status(lab.client, run["id"], "stopped", "failed")
    # The step it stopped at has a snapshot from before the stop and the checkpoint the
    # stop saved; only the checkpoint is kept.
    assert stopped["checkpoints"] == [stopped["step"]]
    assert stopped["snapshots"] == list(range(1, stopped["step"]))
    # Once it has stopped, it can.
    assert delete_item(lab.client, "run", run['id']).status_code == 200
    assert not (lab.data_dir / "runs" / run["id"]).exists()


def test_controls_refuse_a_run_that_is_not_training(lab):
    for action in ("pause", "resume", "stop"):
        response = lab.client.post(f"/api/runs/0123456789ab/{action}")
        assert (response.status_code, response.json()["error"]["code"]) == (404, "run_not_found")
    run = RunStore(lab.data_dir).create("gpt", TINY_RUN_CONFIG)
    response = lab.client.post(f"/api/runs/{run.id}/pause")
    assert (response.status_code, response.json()["error"]["code"]) == (409, "run_not_active")
    # Only a run that stopped before its end can carry on.
    response = lab.client.post(f"/api/runs/{run.id}/continue")
    assert (response.status_code, response.json()["error"]["code"]) == (409, "run_not_resumable")


def test_dataset_too_small_is_refused_before_starting(lab, tmp_path):
    source = tmp_path / "notes"
    source.mkdir()
    (source / "short.txt").write_text("A few words are not enough to fill a window of 64 characters. " * 3)
    dataset = lab.client.post("/api/datasets", json={"name": "Short", "source_dir": str(source)}).json()
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    config = {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]}

    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "dataset_too_small"
    assert not (lab.data_dir / "runs").exists() or not any((lab.data_dir / "runs").iterdir())


def test_unknown_kind_and_unready_tokeniser_are_refused(lab):
    response = lab.client.post("/api/runs", json={"kind": "nope", "config": {}})
    assert (response.status_code, response.json()["error"]["code"]) == (404, "kind_not_found")
    config = sample_config(lab)
    info_path = lab.data_dir / "tokenisers" / config["tokeniser_id"] / "info.json"
    info = json.loads(info_path.read_text())
    info_path.write_text(json.dumps({**info, "status": "training"}))
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.json()["error"]["code"] == "tokeniser_not_ready"
    assert not (lab.data_dir / "runs").exists() or not any((lab.data_dir / "runs").iterdir())


def test_interrupted_run_can_continue(lab):
    config = sample_config(lab, eval_interval=30)
    store = RunStore(lab.data_dir)
    run = store.create("gpt", config)
    # Train to step 30 the way the worker would, then leave the run as a crash would:
    # still "running", with rows reported after its last checkpoint.
    inputs = prepare_inputs(lab.data_dir, config)

    def report(row: dict) -> None:
        store.append_metric(run.id, row)

    ctx = TrainContext(
        run=run,
        store=store,
        data_dir=lab.data_dir,
        tokeniser=inputs.tokeniser,
        train_ids=inputs.train_ids,
        val_ids=inputs.val_ids,
        device="cpu",
        report=report,
        wait_if_paused=lambda: None,
        should_stop=lambda: store.get(run.id).step >= 30,
        resume_step=None,
    )
    GPTKind().train(ctx)
    assert store.get(run.id).checkpoints == [30]
    for step in (31, 32):
        store.append_metric(run.id, {"type": "run.step", "run_id": run.id, "step": step, "loss": 9.0})
    store.append_metric(run.id, {"type": "run.eval", "run_id": run.id, "step": 32, "train_loss": 9.0, "val_loss": 9.0})
    store.set_status(run.id, "running")

    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS)) as client:
        assert get_run(client, run.id)["status"] == "interrupted"
        assert get_run(client, run.id)["last_val_loss"] == 9.0
        carried_on = client.post(f"/api/runs/{run.id}/continue").json()
        assert carried_on["status"] == "running"
        # Rewound to the checkpoint: the evaluation after it is forgotten with its losses.
        assert carried_on["last_val_loss"] != 9.0
        finished = wait_for_status(client, run.id, "finished", "failed")
        assert finished["status"] == "finished", finished["error"]
        assert finished["step"] == finished["total_steps"] == 60
        assert finished["checkpoints"] == [30, 60]
        metrics = client.get(f"/api/runs/{run.id}/metrics").json()
        assert [row["step"] for row in metrics["steps"]] == list(range(1, 61))
        assert all(row["loss"] != 9.0 for row in metrics["steps"])
        assert [row["step"] for row in metrics["evals"]] == [30, 60]
        assert finished["last_val_loss"] == metrics["evals"][-1]["val_loss"]


def test_start_up_marks_running_and_paused_runs_interrupted_and_keeps_the_queue(lab):
    store = RunStore(lab.data_dir)
    running, paused, queued, finished = (store.create("gpt", TINY_RUN_CONFIG) for _ in range(4))
    store.set_status(running.id, "running")
    store.set_status(paused.id, "paused")
    store.set_status(finished.id, "finished")
    # Not entered (no lifespan), so nothing starts the queued run.
    create_app(lab.data_dir)
    assert store.get(running.id).status == store.get(paused.id).status == "interrupted"
    assert store.get(queued.id).status == "queued"
    assert store.get(finished.id).status == "finished"


class FailingKind(DummyKind):
    """Reports three rows, saves a checkpoint, then raises what it was given."""

    id = "failing"

    def __init__(self, error: Exception):
        self.error = error

    def train(self, ctx: TrainContext) -> None:
        for step in (1, 2, 3):
            ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": step, "loss": 1 / step})
        torch.save({"table": torch.zeros(26, 4)}, ctx.store.checkpoint_path(ctx.run.id, 3))
        raise self.error


@pytest.fixture
def failing_kind():
    def register(error: Exception) -> None:
        registry.register(FailingKind(error))

    yield register
    registry.unregister("failing")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("the abacus fell over"), {"code": "training_failed", "message": "the abacus fell over"}),
        (
            LabError("loss_not_finite", "Training broke down.", "Lower the learning rate."),
            {"code": "loss_not_finite", "message": "Training broke down.", "hint": "Lower the learning rate."},
        ),
        (
            torch.OutOfMemoryError("CUDA out of memory"),
            {"code": "out_of_memory", "hint": "Lower the batch size or the model size, or switch the device to CPU."},
        ),
    ],
)
def test_failed_run_keeps_metrics_and_error(lab, failing_kind, error, expected):
    failing_kind(error)
    events = record_events(lab.app.state.bus)
    run = start(lab, {"steps": 5}, kind="failing")

    failed = wait_for_status(lab.client, run["id"], "failed", "finished")
    assert failed["status"] == "failed"
    for key, value in expected.items():
        assert value in failed["error"][key]
    assert set(failed["error"]) == {"code", "message", "hint"} and failed["error"]["hint"]
    assert failed["checkpoints"] == [3]
    metrics = lab.client.get(f"/api/runs/{run['id']}/metrics").json()
    assert [row["step"] for row in metrics["steps"]] == [1, 2, 3]
    last = [event for event in events if event["type"] == "run.status"][-1]
    assert last == {"type": "run.status", "run_id": run["id"], "status": "failed", "error": failed["error"]}
    assert lab.app.state.worker.active_run_id is None


def test_a_failed_run_can_continue_from_its_last_checkpoint(lab, dummy_kind):
    store = RunStore(lab.data_dir)
    run = store.create("dummy", {"steps": 3})
    for step in (1, 2):
        store.append_metric(run.id, {"type": "run.step", "run_id": run.id, "step": step, "loss": 1.0})
    store.set_status(run.id, "failed", {"code": "x", "message": "m", "hint": "h"})

    # No checkpoint: it starts again from step 0, with its metrics cleared.
    lab.client.post(f"/api/runs/{run.id}/continue")
    finished = wait_for_status(lab.client, run.id, "finished", "failed")
    assert finished["status"] == "finished" and finished["error"] is None
    steps = lab.client.get(f"/api/runs/{run.id}/metrics").json()["steps"]
    assert [row["step"] for row in steps] == [1, 2, 3]


def test_shutdown_stops_an_active_run(tmp_path, monkeypatch):
    import modellab.app as app_module

    # This is the clean path: the run finishes its step, saves and is "stopped". On a
    # quiet Mac that takes about 0.35 seconds; with every core busy it took 1.2 to 3.5
    # seconds (26 December 2026), past the lab's 2-second limit, so the lab rightly gave
    # up and left the run "running". That limit and what it leaves behind are tested by
    # `test_shutdown_gives_up_on_a_run_that_will_not_stop`. Here the limit is the
    # worker's own, so the test does not measure the machine; shutdown still returns
    # as soon as the run has stopped.
    monkeypatch.setattr(app_module, "STOP_RUN_SECONDS", SHUTDOWN_SECONDS)
    data_dir = tmp_path / "data"
    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        lab = type("Lab", (), {"client": client, "data_dir": data_dir})()
        run = start(lab, sample_config(lab, eval_interval=1))
        wait_for(lambda: get_run(client, run["id"])["step"] >= 1)
    stored = RunStore(data_dir).get(run["id"])
    assert stored.status == "stopped"
    assert stored.checkpoints == [stored.step]


@pytest.fixture
def dummy_kind():
    registry.register(DummyKind())
    yield
    registry.unregister("dummy")


def test_device_auto_is_the_machines_best_when_the_size_is_unknown():
    assert resolve_device({"device": "auto"}) == pick_device()
    assert resolve_device({}) == pick_device()
    assert resolve_device({"device": "cpu"}) == "cpu"
    with pytest.raises(LabError) as caught:
        resolve_device({"device": "tpu"})
    assert caught.value.code == "device_unavailable"


def test_device_auto_is_the_cpu_for_a_small_model(monkeypatch):
    # As if this machine had a Mac's graphics processor.
    monkeypatch.setattr("modellab.training.worker.pick_device", lambda force=None: force or "mps")
    assert resolve_device({"device": "auto"}, parameters=999_999) == "cpu"
    assert resolve_device({"device": "auto"}, parameters=1_000_000) == "mps"
    assert resolve_device({"device": "auto"}, parameters=None) == "mps"
    # A device chosen by hand is used whatever the size.
    assert resolve_device({"device": "mps"}, parameters=10) == "mps"


def test_the_gpt_counts_its_parameters_without_building_them():
    from modellab.kinds.gpt_kind import GPTKind
    from modellab.model.gpt import GPT, GPTConfig

    config = {**TINY_RUN_CONFIG, "n_layer": 4, "n_head": 4, "n_embd": 128, "block_size": 128}
    real = GPT(GPTConfig(vocab_size=97, n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.0))
    assert GPTKind().parameter_count(config, 97) == real.parameter_count()
    assert GPTKind().parameter_count(config, None) is None


@pytest.mark.parametrize(
    "message",
    [
        "The operator 'aten::foo' is not currently implemented for the MPS device.",
        '"addmm_impl_cpu_" not implemented for \'Half\'',
    ],
)
def test_a_run_failing_on_the_gpu_backend_is_told_to_switch_to_cpu(message):
    from modellab.training.worker import error_info

    info = error_info(NotImplementedError(message))
    assert info["code"] == "training_failed"
    assert info["hint"] == "Switch the device to CPU and start the run again."
    assert error_info(RuntimeError("something else"))["hint"] != info["hint"]


# The bus


def test_an_event_that_is_not_json_raises_in_the_publisher_and_streams_carry_on():
    bus = EventBus()

    async def read():
        stream = event_stream(bus, heartbeat_seconds=60)
        try:
            pending = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0)  # the stream subscribes
            with pytest.raises((TypeError, ValueError)):
                bus.publish({"type": "bad", "value": object()})
            with pytest.raises(ValueError):
                bus.publish({"type": "bad", "value": float("nan")})
            bus.publish({"type": "ok"})
            return await asyncio.wait_for(pending, timeout=5)
        finally:
            if not pending.done():
                pending.cancel()
            await stream.aclose()

    assert asyncio.run(read()) == 'data: {"type": "ok"}\n\n'


class StubbornKind(DummyKind):
    """Trains one step, then ignores every request to stop until `release` is set."""

    id = "stubborn"
    name = "Stubborn dummy"

    def __init__(self) -> None:
        self.release = threading.Event()

    def train(self, ctx: TrainContext) -> None:
        ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 1, "loss": 1.0})
        self.release.wait(30)


def test_shutdown_gives_up_on_a_run_that_will_not_stop(tmp_path):
    from modellab.app import STOP_RUN_SECONDS

    kind = StubbornKind()
    registry.register(kind)
    data_dir = tmp_path / "data"
    try:
        with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
            lab = type("Lab", (), {"client": client, "data_dir": data_dir})()
            run = start(lab, {"steps": 3}, kind="stubborn")
            wait_for(lambda: get_run(client, run["id"])["step"] >= 1)
            asked = time.monotonic()
        took = time.monotonic() - asked
        # Shutdown waited its limit, not the run's 30 seconds.
        assert STOP_RUN_SECONDS <= took < STOP_RUN_SECONDS + 2
        assert RunStore(data_dir).get(run["id"]).status == "running"
        # The next start marks it interrupted, so it can be carried on.
        with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
            assert get_run(client, run["id"])["status"] == "interrupted"
    finally:
        kind.release.set()
        registry.unregister("stubborn")


class EndlessKind:
    """A kind with no `steps`: it counts until it is told to stop."""

    id = "endless"
    name = "Endless counter"
    capabilities: list[str] = []
    explore_panels: list[str] = []

    def settings(self) -> dict:
        return {"presets": {}, "fields": []}

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        pass

    def train(self, ctx) -> None:
        step = 0
        while not ctx.should_stop():
            step += 1
            ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": step, "loss": 1.0})
            time.sleep(0.01)

    def load(self, run, checkpoint, data_dir, device):
        raise NotImplementedError


def test_a_kind_with_no_steps_is_stopped_after_a_stop(lab):
    registry.register(EndlessKind())
    try:
        run = start(lab, {}, kind="endless")
        wait_for(lambda: get_run(lab.client, run["id"])["step"] >= 3)
        assert lab.client.post(f"/api/runs/{run['id']}/stop").status_code == 200
        assert wait_for_status(lab.client, run["id"], "stopped", "finished", "failed")["status"] == "stopped"
    finally:
        registry.unregister("endless")
