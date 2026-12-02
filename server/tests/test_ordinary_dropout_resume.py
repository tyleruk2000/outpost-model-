"""Mature ordinary CPU checkpoints reproduce the native next training update."""

import errno
from threading import Event

import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from modellab.datasets.shards import EpochOrder
from modellab.inspect import model_debugger_host
from modellab.kinds.gpt_kind import GPTKind
from modellab.training import loop
from modellab.training.worker import prepare_inputs
from test_locations import add
from test_model_debugger_integration import request_for, start as capture_start, terminal as capture_terminal
from test_runs_api import get_run, start, wait_for_status
from test_storage_runs import transfer
from test_training_lesson import assert_tensors_equal, fitted_inputs, saved_weights


CPU_RECEIPT = {"version": 1, "device": "cpu", "dropout": "recorded"}


def cpu_config(lab, **changes):
    return {**TINY_RUN_CONFIG, **fitted_inputs(lab), "n_layer": 1, "n_embd": 16, "block_size": 64,
            "batch_size": 2, "dropout": 0.25, "save_initial": True, "seed": 71, **changes}


@pytest.mark.parametrize(("sampling", "named"), [("random", False), ("epochs", True)])
def test_mature_ordinary_continue_repeats_dropout(lab, tmp_path, monkeypatch, sampling, named):
    config = cpu_config(lab, sampling=sampling, device="auto")
    if named:
        config["checkpoint_location_id"] = add(lab, tmp_path / "saved-weights")
    prepared = prepare_inputs(lab.data_dir, config)
    try:
        order = EpochOrder(len(prepared.train_ids), config["block_size"], config["batch_size"], config["seed"])
    finally:
        prepared.close()
    split = order.steps_per_epoch if sampling == "epochs" else 2
    steps = split + 2
    checkpoint_interval = steps if named else split
    config.update(steps=steps, warmup_steps=split + 1, eval_interval=split,
                  checkpoint_interval=checkpoint_interval, snapshot_interval=1)
    rows = []
    gradients = loop.compute_gradients

    def record(model, optimiser, inputs, targets, *args, **kwargs):
        logits, loss = gradients(model, optimiser, inputs, targets, *args, **kwargs)
        rows.append((inputs.clone(), targets.clone(), logits.detach().clone(), loss.item()))
        return logits, loss

    with monkeypatch.context() as observed:
        observed.setattr(loop, "compute_gradients", record)
        control = train_to_completion(lab, config)
        at_boundary, release = Event(), Event()
        worker = lab.app.state.worker
        report = worker._report

        def hold(run_id, row):
            report(run_id, row)
            if (row["type"], row["step"]) == ("run.eval", split):
                at_boundary.set()
                assert release.wait(10)

        with monkeypatch.context() as barrier:
            barrier.setattr(worker, "_report", hold)
            interrupted = start(lab, config)["id"]
            path = f"/api/runs/{interrupted}"
            try:
                assert at_boundary.wait(10)
                assert lab.client.post(f"{path}/pause").json()["status"] == "paused"
                assert get_run(lab.client, interrupted)["checkpoints"] == [0]
                assert lab.client.post(f"{path}/stop").status_code == 200
            finally:
                release.set()
            stopped = wait_for_status(lab.client, interrupted, "stopped", "failed")
            assert stopped["status"] == "stopped" and stopped["checkpoints"] == [0, split], stopped

        boundary = saved_weights(lab, interrupted, split)
        response = lab.client.post(f"{path}/continue", json={"step": split})
        assert response.status_code == 200, response.text
        resumed = wait_for_status(lab.client, interrupted, "finished", "failed")
        assert resumed["status"] == "finished", resumed

    assert len(rows) == 2 * steps
    uninterrupted_next, resumed_next = rows[split], rows[steps + split]
    assert torch.equal(uninterrupted_next[0], resumed_next[0])
    assert torch.equal(uninterrupted_next[1], resumed_next[1])
    assert torch.equal(uninterrupted_next[2], resumed_next[2]), "mature CPU dropout logits changed after Continue"
    assert uninterrupted_next[3] == resumed_next[3]
    if sampling == "epochs":
        assert order.epoch(split) == 1 and order.epoch(split + 1) == 2

    uninterrupted_save, resumed_save = (saved_weights(lab, identifier, steps) for identifier in (control, interrupted))
    assert_tensors_equal(uninterrupted_save["model"], resumed_save["model"])
    for group, contents in uninterrupted_save["optimiser"]["state"].items():
        assert_tensors_equal(contents, resumed_save["optimiser"]["state"][group])
    assert uninterrupted_save["optimiser"]["param_groups"] == resumed_save["optimiser"]["param_groups"]
    assert uninterrupted_save["optimiser"]["state"].keys() == resumed_save["optimiser"]["state"].keys()
    assert torch.equal(uninterrupted_save["batch_rng"], resumed_save["batch_rng"])
    assert torch.equal(uninterrupted_save["cpu_rng"], resumed_save["cpu_rng"])
    assert boundary["training_rng"] == CPU_RECEIPT
    assert type(boundary["cpu_rng"]) is torch.Tensor and boundary["cpu_rng"].dtype is torch.uint8
    with worker.store.open_step(worker.store.get(interrupted), split - 1) as entry, entry.for_kind() as saved:
        snapshot = loop.read_checkpoint(saved)
    assert {"training_rng", "cpu_rng", "batch_rng", "optimiser"}.isdisjoint(snapshot)


def positive_stop(lab, monkeypatch, **changes):
    worker = lab.app.state.worker
    config = cpu_config(lab, **{"steps": 4, "eval_interval": 2, "checkpoint_interval": 4, **changes})
    at_boundary, release = Event(), Event()
    report = worker._report

    def hold(run_id, row):
        report(run_id, row)
        if (row["type"], row["step"]) == ("run.eval", 2):
            at_boundary.set()
            assert release.wait(10)

    with monkeypatch.context() as barrier:
        barrier.setattr(worker, "_report", hold)
        run_id = start(lab, config)["id"]
        try:
            assert at_boundary.wait(10)
            assert lab.client.post(f"/api/runs/{run_id}/stop").status_code == 200
        finally:
            release.set()
        run = wait_for_status(lab.client, run_id, "stopped", "failed")
        assert run["status"] == "stopped" and run["checkpoints"] == [0, 2], run
    return run_id


@pytest.mark.parametrize("damage", ["missing", "wrong_dtype", "wrong_layout", "incompatible", "oversize", "device", "version"])
def test_versioned_bad_dropout_is_refused_before_rewind(lab, monkeypatch, damage):
    run_id = positive_stop(lab, monkeypatch)
    store = lab.app.state.worker.store
    checkpoint = store.checkpoint_path(run_id, 2)
    history = checkpoint.parents[1] / "metrics.jsonl"
    original_history = history.read_bytes()
    saved = loop.read_checkpoint(checkpoint)
    saved["training_rng"] = CPU_RECEIPT.copy()
    saved["cpu_rng"] = torch.Generator(device="cpu").manual_seed(21).get_state()
    if damage == "missing":
        del saved["cpu_rng"]
    elif damage == "wrong_dtype":
        saved["cpu_rng"] = saved["cpu_rng"].to(torch.int8)
    elif damage == "wrong_layout":
        saved["cpu_rng"] = saved["cpu_rng"][1:]
    elif damage == "incompatible":
        saved["cpu_rng"] = torch.zeros(2, dtype=torch.uint8)
    elif damage == "oversize":
        saved["cpu_rng"] = torch.zeros(16 * 1024 + 1, dtype=torch.uint8)
    elif damage == "device":
        saved["training_rng"]["device"] = "cuda:0"
    else:
        saved["training_rng"]["version"] = True
    torch.save(saved, checkpoint)
    file_version = checkpoint.stat().st_mtime_ns

    rewinds = []
    rewind = store.rewind

    def watch_rewind(*args, **kwargs):
        rewinds.append(args)
        return rewind(*args, **kwargs)

    monkeypatch.setattr(store, "rewind", watch_rewind)
    refused = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 2})
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "dropout_state_unreadable"
    assert not rewinds
    assert str(lab.data_dir) not in refused.text
    assert checkpoint.stat().st_mtime_ns == file_version and history.read_bytes() == original_history


def test_legacy_dropout_remains_resumable_and_next_save_has_recorded_state(lab, monkeypatch):
    run_id = positive_stop(lab, monkeypatch)
    worker = lab.app.state.worker
    checkpoint = worker.store.checkpoint_path(run_id, 2)
    old = loop.read_checkpoint(checkpoint)
    del old["training_rng"], old["cpu_rng"]
    torch.save(old, checkpoint)
    capture = capture_terminal(lab, capture_start(lab, request_for(lab, run_id, 2)))
    assert capture["error"]["code"] == "debugger_dropout_state_unavailable" and capture["capture"] is None
    continued = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 2})
    assert continued.status_code == 200, continued.text
    assert wait_for_status(lab.client, run_id, "finished", "failed")["status"] == "finished"
    assert saved_weights(lab, run_id, 4)["training_rng"] == CPU_RECEIPT
    assert "training_rng" not in loop.read_checkpoint(checkpoint)


@pytest.mark.parametrize("damage", ["missing", "oversize", "accelerator"])
def test_exact_capture_rejects_bad_mature_receipt_before_dispatch(lab, monkeypatch, damage):
    run_id = positive_stop(lab, monkeypatch, device="auto")
    checkpoint = lab.app.state.worker.store.checkpoint_path(run_id, 2)
    saved = loop.read_checkpoint(checkpoint)
    if damage == "oversize":
        saved["cpu_rng"] = torch.zeros(16 * 1024 + 1, dtype=torch.uint8)
    else:
        del saved["cpu_rng"]
        if damage == "accelerator":
            saved["training_rng"] = {"version": 1, "device": "cuda:0", "dropout": "unavailable"}
    torch.save(saved, checkpoint)
    request = request_for(lab, run_id, 2)
    monkeypatch.setattr(model_debugger_host, "capture_in_child", lambda *a, **k: pytest.fail("started the capture process"))
    result = capture_terminal(lab, capture_start(lab, request))
    expected = "debugger_unsupported_device" if damage == "accelerator" else "debugger_dropout_state_unavailable"
    assert result["phase"] == "failed" and result["error"]["code"] == expected
    assert result["capture"] is None


@pytest.mark.parametrize("placement", ["named", "archive"])
def test_mature_capture_matches_next_update_from_exact_placed_save(lab, tmp_path, monkeypatch, placement):
    where = tmp_path / placement
    if placement == "archive":
        where.mkdir()
        response = lab.client.put("/api/settings", json={"archive_dir": str(where)})
        assert response.status_code == 200, response.text
        options = {}
    else:
        options = {"checkpoint_location_id": add(lab, where)}
    run_id = positive_stop(lab, monkeypatch, checkpoint_interval=3, warmup_steps=4, **options)
    if placement == "archive":
        transfer(lab, run_id, "archive")
    request = request_for(lab, run_id, 2)
    store = lab.app.state.worker.store
    with store.open_step(store.get(run_id), 2) as entry, entry.for_kind() as path:
        source_bytes = path.read_bytes()

    offline = where.with_name(f"{where.name}-offline")
    where.rename(offline)
    try:
        reply = capture_terminal(lab, capture_start(lab, request))
        problem = "location_offline" if placement == "named" else "archive_not_connected"
        assert reply["phase"] == "failed" and reply["error"]["code"] == problem, reply
        assert str(where) not in str(reply) and reply["capture"] is None
    finally:
        offline.rename(where)

    before_rng = torch.get_rng_state()
    captured = capture_terminal(lab, capture_start(lab, request))
    assert captured["phase"] == "ready", captured
    assert torch.equal(before_rng, torch.get_rng_state())
    with store.open_step(store.get(run_id), 2) as entry, entry.for_kind() as path:
        assert path.read_bytes() == source_bytes
    record = captured["capture"]["record"]
    assert record["state_policy"] == "saved_cpu_dropout_rng"
    assert record["source"]["revision"] == request["source"]["expected_revision"]
    assert record["update"] == 3

    if placement == "archive":
        refused = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 2})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "restore_required"
        transfer(lab, run_id, "restore")
    rows = []
    gradients = loop.compute_gradients

    def record_next(model, optimiser, inputs, targets, *args, **kwargs):
        logits, loss = gradients(model, optimiser, inputs, targets, *args, **kwargs)
        rows.append((inputs.tolist(), targets.tolist(), logits.detach().tolist(), loss.item()))
        return logits, loss

    monkeypatch.setattr(loop, "compute_gradients", record_next)
    started = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 2})
    assert started.status_code == 200, started.text
    assert wait_for_status(lab.client, run_id, "finished", "failed")["status"] == "finished"
    inputs, targets, logits, loss = rows[0]
    assert record["prepare"]["batch"]["inputs"] == inputs
    assert record["prepare"]["batch"]["targets"] == targets
    assert record["prediction"]["logits"] == logits[1][5]
    assert record["loss"]["mean_nats"] == loss
    next_save = saved_weights(lab, run_id, 3)
    expected = next_save["model"]["tok_emb.weight"][1:3, 2:5].flatten().tolist()
    assert record["weights"]["after"] == expected
    assert record["optimiser"]["after"]["step"] == 3


@pytest.mark.parametrize("placement", ["local", "named"])
def test_mature_rng_write_failure_leaves_the_previous_full_save(lab, tmp_path, monkeypatch, placement):
    options = {"checkpoint_location_id": add(lab, tmp_path / "weights")} if placement == "named" else {}
    run_id = positive_stop(lab, monkeypatch, checkpoint_interval=3, snapshot_interval=1, **options)
    store = lab.app.state.worker.store
    with store.open_step(store.get(run_id), 2) as entry, entry.for_kind() as path:
        previous = path.read_bytes()
    save = loop._save_tensors

    def fail_after_prefix(payload, target):
        if payload["step"] != 3:
            return save(payload, target)
        assert payload["training_rng"] == CPU_RECEIPT
        if hasattr(target, "write"):
            target.write(b"incomplete checkpoint")
        else:
            target.write_bytes(b"incomplete checkpoint")
        code = errno.EDQUOT if placement == "named" else errno.ENOSPC
        raise OSError(code, "simulated disk write failure")

    with monkeypatch.context() as failure:
        failure.setattr(loop, "_save_tensors", fail_after_prefix)
        result = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 2})
        assert result.status_code == 200, result.text
        stopped = wait_for_status(lab.client, run_id, "stopped", "failed")
        assert stopped["status"] == "stopped" and stopped["checkpoints"] == [0, 2], stopped
    with store.open_step(store.get(run_id), 2) as entry, entry.for_kind() as path:
        assert path.read_bytes() == previous
    assert not any(row["type"] == "run.checkpoint" and row["step"] == 3 for row in store.read_metrics(run_id))
    assert lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 2}).status_code == 200
    assert wait_for_status(lab.client, run_id, "finished", "failed")["status"] == "finished"
    assert saved_weights(lab, run_id, 3)["training_rng"] == CPU_RECEIPT


def test_queued_reservation_covers_replacing_an_older_checkpoint(lab, monkeypatch):
    run_id = positive_stop(lab, monkeypatch)
    worker = lab.app.state.worker
    file = worker.store.checkpoint_path(run_id, 2)
    modern_size = file.stat().st_size
    saved = loop.read_checkpoint(file)
    del saved["cpu_rng"], saved["training_rng"]
    with file.open("wb") as stream:
        torch.save(saved, stream)
    old_size = file.stat().st_size
    assert modern_size - old_size >= 5056
    worker.store.set_status(run_id, "queued")
    assert worker.checkpoint_bytes_ahead() >= modern_size
    kind = GPTKind()
    config = saved["config"]
    sizes = kind.step_bytes(config, config["vocab_size"], tokeniser_bytes=len(saved["tokeniser_bytes"]))
    inactive = kind.step_bytes({**config, "dropout": 0}, config["vocab_size"], tokeniser_bytes=len(saved["tokeniser_bytes"]))
    assert sizes.checkpoint - inactive.checkpoint >= 5056
    assert sizes.snapshot == inactive.snapshot and sizes.initial == inactive.initial
    assert sizes.checkpoint == pytest.approx(modern_size, rel=0.1)
