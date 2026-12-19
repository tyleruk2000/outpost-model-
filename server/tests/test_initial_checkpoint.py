"""A GPT's true starting weights can be inspected and continued before any update."""

import errno
from pathlib import Path
import threading
from dataclasses import replace

import pytest
import torch
from conftest import running_lab

from modellab import hardware
from modellab.errors import LabError
from modellab.kinds.gpt_kind import GPTKind
from modellab.lab import open_lab, trainer_checkpoint
from modellab.model.gpt import GPT
from modellab.training import loop
from modellab.training.runs import RunStore
from modellab.tokenisers.store import read_ready_tokeniser
from test_experiments import start_experiment
from test_locations import add
from test_runs_api import get_run, record_events, sample_config, start, wait_for_status
from test_storage_runs import inspect, transfer
from test_training_lesson import assert_tensors_equal, fitted_inputs, launch, metrics, saved_weights


def small_config(lab, **changes):
    return sample_config(lab, **{
        "n_layer": 1, "n_embd": 32, "block_size": 16, "batch_size": 2,
        "save_initial": True, "steps": 3, "checkpoint_interval": 2,
        "snapshot_interval": 1, "seed": 71, **changes,
    })


@pytest.mark.parametrize("option", [True, False, None])
def test_initial_setting_is_explicit_and_disk_counts_match(lab, option):
    field = next(field for field in GPTKind().settings()["fields"] if field["name"] == "save_initial")
    assert field["type"] == "switch" and field["default"] is True
    config = small_config(lab, save_initial=option)
    if option is None:
        del config["save_initial"]
    refused = lab.client.post("/api/kinds/gpt/estimate", json={"config": {**config, "save_initial": 1}})
    assert refused.status_code == 400 and "save_initial" in refused.json()["error"]["message"]

    response = lab.client.post("/api/kinds/gpt/estimate", json={"config": config})
    assert response.status_code == 200, response.json()
    estimate = response.json()["disk"]
    run_id = start(lab, config)["id"]
    run = wait_for_status(lab.client, run_id, "finished", "failed")
    assert run["status"] == "finished", run["error"]
    assert ("save_initial" in run["config"]) is (option is not None)
    assert run["config"].get("save_initial") is option
    assert run["checkpoints"] == ([0, 2, 3] if option else [2, 3])
    assert run["snapshots"] == [1]
    assert estimate["checkpoints"] == len(run["checkpoints"]) and estimate["snapshots"] == 1
    store = RunStore(lab.data_dir)
    actual = sum(store.checkpoint_path(run_id, step).stat().st_size for step in run["checkpoints"])
    assert estimate["checkpoint_bytes"] == pytest.approx(actual, rel=0.1)
    assert [row["step"] for row in metrics(lab, run_id)["evals"]] == [3]
    if option:
        initial = store.checkpoint_path(run_id, 0).stat().st_size
        without = lab.client.post("/api/kinds/gpt/estimate", json={"config": {**config, "save_initial": False}})
        assert estimate["checkpoint_bytes"] - without.json()["disk"]["checkpoint_bytes"] == pytest.approx(initial, rel=0.1)
        assert initial < store.checkpoint_path(run_id, 2).stat().st_size / 2


@pytest.mark.parametrize("placement", ["local", "placed", "archived"])
def test_true_initial_tensors_and_explore(lab, tmp_path, placement):
    config = small_config(lab)
    disk = tmp_path / "saved-weights"
    if placement == "placed":
        config["checkpoint_location_id"] = add(lab, disk)
    elif placement == "archived":
        disk.mkdir()
        result = lab.client.put("/api/settings", json={"archive_dir": str(disk)})
        assert result.status_code == 200, result.json()
    run_id = start(lab, config)["id"]
    run = wait_for_status(lab.client, run_id, "finished")
    if placement == "archived":
        transfer(lab, run_id, "archive")
    store = RunStore(lab.data_dir)
    assert store.checkpoint_path(run_id, 0).exists() is (placement == "local")
    saved = saved_weights(lab, run_id, 0)
    with loop.GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(config["seed"])
        model = GPT(loop.model_config(config, saved["config"]["vocab_size"]))
        initial_cpu_rng = torch.get_rng_state()
    assert_tensors_equal(saved["model"], model.state_dict())
    assert torch.equal(saved["batch_rng"], torch.Generator().manual_seed(config["seed"]).get_state())
    assert torch.equal(saved["cpu_rng"], initial_cpu_rng)
    assert saved["optimiser"]["state"] == {} and "lesson_evaluation" not in saved
    assert saved["config"]["save_initial"] is True
    assert saved["input_evidence"] == run["config"]["input_evidence"]
    assert isinstance(saved["tokeniser_bytes"], bytes)
    assert not torch.equal(saved["model"]["tok_emb.weight"], saved_weights(lab, run_id, 3)["model"]["tok_emb.weight"])
    assert inspect(lab, run_id, 0).status_code == 200


@pytest.mark.parametrize("option", [None, False, True])
def test_python_trainer_distinguishes_a_saved_zero_from_a_fresh_copy(lab, option):
    config = small_config(lab, save_initial=option)
    if option is None:
        del config["save_initial"]
    run_id = start(lab, config)["id"]
    wait_for_status(lab.client, run_id, "finished")
    store = RunStore(lab.data_dir)
    paper_lab = open_lab(lab.data_dir)
    fresh = paper_lab.trainer(run_id, step=None)
    fresh_weight = fresh.model.tok_emb.weight[1, 0].item()
    fresh.train_ids.close()

    path = store.checkpoint_path(run_id, 0)
    if option:
        assert store.get(run_id).checkpoints == [0, 2, 3]
        initial = loop.read_checkpoint(path)
        # An obvious difference from fresh weights proves that the saved file was used.
        initial["model"]["tok_emb.weight"][1, 0] += 0.25
        torch.save(initial, path)
        saved = paper_lab.trainer(run_id, step=0)
        assert saved.model.tok_emb.weight[1, 0].item() == initial["model"]["tok_emb.weight"][1, 0].item()
        saved.train_ids.close()
        fresh = paper_lab.trainer(run_id, step=None)
        assert fresh.model.tok_emb.weight[1, 0].item() == fresh_weight
        fresh.train_ids.close()
        path.unlink()

    assert store.get(run_id).checkpoints == [2, 3]
    if option:
        with pytest.raises(LabError) as lost:
            paper_lab.trainer(run_id, step=0)
        assert lost.value.code == "checkpoint_not_found" and lost.value.status == 404
        snippet = lab.client.post("/api/snippets/one_step", json={"run_id": run_id, "step": 0})
        assert snippet.status_code == 404 and snippet.json()["error"]["code"] == "checkpoint_not_found"
    else:
        legacy = paper_lab.trainer(run_id, step=0)
        assert legacy.model.tok_emb.weight[1, 0].item() == fresh_weight
        legacy.train_ids.close()
        # A catalogue-listed full zero takes precedence even for a legacy config.
        with_zero = replace(store.get(run_id), checkpoints=[0, 2, 3], steps_available=[0, 1, 2, 3])
        assert trainer_checkpoint(with_zero, 0) == 0


def test_continue_from_published_zero_repeats_real_cpu_dropout_update(lab, monkeypatch):
    config = small_config(lab, dropout=0.35)
    worker = lab.app.state.worker
    training_step = loop.training_step
    first_updates = []

    def observe(model, optimiser, batch, targets, *args):
        first = not optimiser.state
        result = training_step(model, optimiser, batch, targets, *args)
        if first:
            weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
            first_updates.append((batch.clone(), targets.clone(), result, weights, torch.get_rng_state()))
        return result

    monkeypatch.setattr(loop, "training_step", observe)
    control_id = start(lab, config)["id"]
    wait_for_status(lab.client, control_id, "finished")
    at_zero, release = threading.Event(), threading.Event()
    report = worker._report

    def hold(run_id, row):
        report(run_id, row)
        if (row["type"], row["step"]) == ("run.checkpoint", 0):
            at_zero.set()
            assert release.wait(10)

    events = record_events(lab.app.state.bus)
    with monkeypatch.context() as barrier:
        barrier.setattr(worker, "_report", hold)
        run_id = start(lab, config)["id"]
        point = f"/api/runs/{run_id}"
        try:
            assert at_zero.wait(10)
            assert get_run(lab.client, run_id)["checkpoints"] == [0]
            assert inspect(lab, run_id, 0).status_code == 200
            assert lab.client.post(f"{point}/pause").json()["status"] == "paused"
            assert lab.client.post(f"{point}/stop").status_code == 200
        finally:
            release.set()
        stopped = wait_for_status(lab.client, run_id, "stopped")
        assert stopped["checkpoints"] == [0] and stopped["step"] == 0
    assert metrics(lab, run_id) == {"steps": [], "evals": [], "saved": {"checkpoints": [0], "snapshots": []}}
    path = worker.store.checkpoint_path(run_id, 0)
    version = loop.step_file_version(path.stat())
    response = lab.client.post(f"{point}/continue", json={"step": 0})
    assert response.status_code == 200, response.json()
    completed = wait_for_status(lab.client, run_id, "finished")
    assert completed["checkpoints"] == [0, 2, 3] and loop.step_file_version(path.stat()) == version
    assert [event["step"] for event in events if event["type"] == "run.checkpoint"] == [0, 2, 3]

    uninterrupted, resumed = first_updates
    for index in (0, 1, 4):
        assert torch.equal(uninterrupted[index], resumed[index])
    assert uninterrupted[2] == resumed[2]
    assert_tensors_equal(uninterrupted[3], resumed[3])
    assert_tensors_equal(saved_weights(lab, control_id, 3)["model"], saved_weights(lab, run_id, 3)["model"])

    saved = saved_weights(lab, run_id, 0)
    different_stream = torch.Generator().manual_seed(91).get_state()
    restored = loop.prepare_gpt_state(config, saved["config"]["vocab_size"], "cpu",
                                      saved={**saved, "cpu_rng": different_stream})
    assert torch.equal(restored.cpu_rng_at_start, different_stream)


def test_pause_then_stop_before_initial_save_can_start_cleanly(lab, monkeypatch):
    config = small_config(lab)
    worker = lab.app.state.worker
    waiting, release = threading.Event(), threading.Event()
    wait = worker._wait_if_paused

    def gate():
        waiting.set()
        assert release.wait(10)
        wait()

    with monkeypatch.context() as barrier:
        barrier.setattr(worker, "_wait_if_paused", gate)
        run_id = start(lab, config)["id"]
        point = f"/api/runs/{run_id}"
        try:
            assert waiting.wait(10)
            paused = lab.client.post(f"{point}/pause").json()
            assert paused["status"] == "paused" and paused["checkpoints"] == []
            assert lab.client.post(f"{point}/stop").status_code == 200
        finally:
            release.set()
        assert wait_for_status(lab.client, run_id, "stopped")["checkpoints"] == []
    assert metrics(lab, run_id) == {"steps": [], "evals": [], "saved": {"checkpoints": [], "snapshots": []}}
    assert lab.client.post(f"{point}/continue").status_code == 200
    assert wait_for_status(lab.client, run_id, "finished")["checkpoints"] == [0, 2, 3]


@pytest.mark.parametrize("placed", [False, True])
def test_initial_disk_full_leaves_no_file_or_metric(lab, tmp_path, monkeypatch, placed):
    config = small_config(lab)
    if placed:
        config["checkpoint_location_id"] = add(lab, tmp_path / "weights")

    def fail_partial(checkpoint, target):
        assert checkpoint["step"] == 0
        if isinstance(target, Path):
            target.write_bytes(b"unfinished weights")
        else:
            target.write(b"unfinished weights")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(loop, "_save_tensors", fail_partial)
    events = record_events(lab.app.state.bus)
    run_id = start(lab, config)["id"]
    stopped = wait_for_status(lab.client, run_id, "stopped", "failed")
    assert stopped["status"] == "stopped" and stopped["error"]["code"] == "disk_low"
    assert stopped["checkpoints"] == [] and stopped["step"] == 0
    assert metrics(lab, run_id) == {"steps": [], "evals": [], "saved": {"checkpoints": [], "snapshots": []}}
    assert not any(event["type"] == "run.checkpoint" for event in events)
    files = tmp_path / "weights" if placed else lab.data_dir / "runs" / run_id / "checkpoints"
    assert not list(files.rglob("*step_0.pt*"))


def test_a_removed_initial_file_is_never_recreated_in_an_existing_run(lab):
    config = small_config(lab)
    run_id = start(lab, config)["id"]
    wait_for_status(lab.client, run_id, "finished")
    store = RunStore(lab.data_dir)
    for step in (0, 2, 3):
        store.checkpoint_path(run_id, step).unlink()
    store.set_status(run_id, "interrupted")
    before = store.read_metrics(run_id)
    response = lab.client.post(f"/api/runs/{run_id}/continue")
    assert response.status_code == 409 and response.json()["error"]["code"] == "checkpoint_not_found"
    assert store.read_metrics(run_id) == before and store.get(run_id).checkpoints == []


def test_strict_lesson_still_saves_and_measures_zero_exactly_once(lab):
    run_id = launch(lab, fitted_inputs(lab))["id"]
    run = wait_for_status(lab.client, run_id, "finished")
    assert "save_initial" not in run["config"]
    assert run["checkpoints"] == [0, 12, 24]
    assert [row["step"] for row in metrics(lab, run_id)["evals"]] == [0, 12, 24]
    disk = GPTKind().disk_estimate(run["config"], saved_weights(lab, run_id, 0)["config"]["vocab_size"])
    assert disk["checkpoints"] == 3


@pytest.mark.parametrize("option", [None, False, True])
def test_guided_experiments_save_initial_only_with_an_explicit_override(lab, option):
    overrides = {"steps": 1, "batch_size": 2, "n_embd": 32, "block_size": 16}
    if option is not None:
        overrides["save_initial"] = option
    response = start_experiment(lab, "no_warmup", overrides=overrides)
    assert response.status_code == 200, response.json()
    for admitted in response.json()["runs"]:
        run = wait_for_status(lab.client, admitted["id"], "finished", "failed")
        assert run["status"] == "finished", run["error"]
        assert run["config"]["save_initial"] is bool(option)
        assert run["checkpoints"] == ([0, 1] if option else [1])


def test_restart_continues_an_initial_file_published_before_its_event(tmp_path, monkeypatch):
    # The file was published atomically, then the process lost its chance to log
    # that event. The next server can still find the file and continue from it.
    data = tmp_path / "restart-data"
    with running_lab(data) as first:
        config = small_config(first)
        worker = first.app.state.worker
        report = worker._report

        def fail_publication(run_id, row):
            if (row["type"], row["step"]) == ("run.checkpoint", 0):
                raise OSError("Stopped between saving and publishing the event")
            report(run_id, row)

        monkeypatch.setattr(worker, "_report", fail_publication)
        run_id = start(first, config)["id"]
        failed = wait_for_status(first.client, run_id, "failed")
        assert failed["checkpoints"] == [0] and metrics(first, run_id) == {"steps": [], "evals": [], "saved": {"checkpoints": [], "snapshots": []}}
    store = RunStore(data)
    store.set_status(run_id, "running")
    path = store.checkpoint_path(run_id, 0)
    version = loop.step_file_version(path.stat())
    assert store.read_metrics(run_id) == []

    with running_lab(data) as second:
        assert store.get(run_id).status == "interrupted"
        result = second.client.post(f"/api/runs/{run_id}/continue", json={"step": 0})
        assert result.status_code == 200, result.json()
        assert wait_for_status(second.client, run_id, "finished")["checkpoints"] == [0, 2, 3]
        assert loop.step_file_version(path.stat()) == version
        assert [row["step"] for row in metrics(second, run_id)["evals"]] == [3]


@pytest.mark.parametrize("placed", [False, True])
def test_worker_reserves_the_mature_checkpoint_and_pending_initial_file(lab, tmp_path, monkeypatch, placed):
    config = small_config(lab)
    if placed:
        config["checkpoint_location_id"] = add(lab, tmp_path / "weights")
    worker = lab.app.state.worker
    at_save, publish, at_step, update = (threading.Event() for _ in range(4))
    save, training = loop._save_tensors, loop.training_step

    def hold_save(contents, target):
        if contents["step"] == 0:
            at_save.set()
            assert publish.wait(10)
        save(contents, target)

    def hold_update(*args):
        at_step.set()
        assert update.wait(10)
        return training(*args)

    monkeypatch.setattr(loop, "_save_tensors", hold_save)
    monkeypatch.setattr(loop, "training_step", hold_update)
    monkeypatch.setattr(lab.app.state.downloads, "reserve_bytes", 0)
    run_id = start(lab, config)["id"]
    try:
        assert at_save.wait(10)
        assert get_run(lab.client, run_id)["checkpoints"] == []
        reserved_before = lab.app.state.downloads.reserve()
        publish.set()
        assert at_step.wait(10)
        assert get_run(lab.client, run_id)["checkpoints"] == [0]
        reserved_after = lab.app.state.downloads.reserve()
    finally:
        publish.set()
        update.set()
    wait_for_status(lab.client, run_id, "finished")
    run = worker.store.get(run_id)
    ready = read_ready_tokeniser(lab.data_dir, config["tokeniser_id"])
    sizes = GPTKind().step_bytes(run.config, ready.tokeniser.vocab_size, tokeniser_bytes=len(ready.raw))
    assert reserved_after == hardware.WARN_CHECKPOINTS * sizes.checkpoint
    assert sizes.initial <= reserved_before - reserved_after < sizes.initial + hardware.WARN_CHECKPOINTS
    with worker.store.open_step(run, 0) as opened:
        initial = opened.stat().st_size
    with worker.store.open_step(run, 2) as opened:
        mature = opened.stat().st_size
    assert reserved_before - reserved_after == pytest.approx(initial, rel=0.1)
    assert reserved_after == pytest.approx(hardware.WARN_CHECKPOINTS * mature, rel=0.1)


def test_admission_checks_room_for_zero_on_the_selected_drive(lab, tmp_path, monkeypatch):
    config = small_config(lab)
    drive = tmp_path / "weights"
    config["checkpoint_location_id"] = add(lab, drive)
    probed = []
    disk_free = hardware._disk_free

    def probe(path):
        if path == drive:
            probed.append(path)
            return 1024
        return disk_free(path)

    monkeypatch.setattr(hardware, "_disk_free", probe)
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 507 and response.json()["error"]["code"] == "disk_low"
    assert probed == [drive] and lab.client.get("/api/runs").json() == []
