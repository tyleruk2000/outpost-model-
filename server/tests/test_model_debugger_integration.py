"""The capture API must reopen the selected native save and its exact training batch."""

import hashlib
import json
from importlib import import_module
from time import monotonic, sleep

import pytest
import torch

from conftest import running_lab
from modellab.datasets import encoded
from modellab.inspect import model_debugger_jobs, model_debugger_process
from modellab.inspect.model_debugger_frames import CapturePacket, CapturedStep, checksum
from modellab.training.runs import RunStore
from test_model_debugger_capture import native_runs, reference, selected  # noqa: F401
from test_model_debugger_jobs import pause_until


# The longest a test waits for a real capture: longer than the lab's own bound, after which
# the lab fails the capture itself, so the test sees the lab's answer. Since lab-016 that
# bound is the child's start (up to STARTUP_SECONDS) plus the job's deadline; one more
# exchange limit leaves room for the checks around the child. A real capture's start-up is
# Python and PyTorch importing: from start to ready took 1.8 to 5.2 s here at a load of 25
# to 40, and 5.6 to 9.2 s with 24 more busy processes on 12 cores (26 December 2026), so a
# 10-second wait measured the machine, not the lab. An upper bound only: a passing capture
# is waited for no longer than it takes, and one that never finishes still fails the test.
CAPTURE_WAIT = (model_debugger_process.STARTUP_SECONDS + model_debugger_jobs.CAPTURE_DEADLINE_SECONDS
                + model_debugger_process.TIMEOUT_SECONDS)


def capture_ready(lab):
    """Wait until the debugger's job holds a finished capture not yet claimed.

    Fails at once, naming the phase, if the job fails or is cancelled instead, and after
    CAPTURE_WAIT seconds if it never finishes.
    """
    deadline = monotonic() + CAPTURE_WAIT
    while (phase := lab.app.state.debugger_jobs._job.phase) != "ready":
        if phase in ("failed", "cancelled"):
            pytest.fail(f"The capture ended {phase} instead of ready: {lab.app.state.debugger_jobs._job.problem}")
        if monotonic() >= deadline:
            pytest.fail(f"The capture was still {phase} after {CAPTURE_WAIT} seconds.")
        sleep(.005)


def request_for(lab, run_id, step):
    selected = lab.client.post(f"/api/runs/{run_id}/model-state", json={"step": step, "confirm_private": True})
    assert selected.status_code == 200, selected.text
    return {"source": {"run_id": run_id, "step": step, "confirm_private": True,
                       "expected_revision": selected.json()["revision"]},
            "probe": {"name": "tok_emb.weight", "row": 1, "column": 2, "rows": 2, "columns": 3,
                      "batch_row": 1, "position": 5, "layer": 0, "head": 1}}


def start(lab, request):
    accepted = lab.client.post("/api/model-debugger/start", json=request)
    assert accepted.status_code == 202, accepted.text
    assert accepted.headers["cache-control"] == "no-store"
    return {"source": request["source"], "token": accepted.json()["token"]}


def terminal(lab, ticket):
    result = None

    def complete():
        nonlocal result
        response = lab.client.post("/api/model-debugger/status", json=ticket)
        assert response.status_code == 200, response.text
        result = response.json()
        return result["phase"] in ("ready", "failed", "cancelled")

    deadline = monotonic() + CAPTURE_WAIT
    while not complete():
        if monotonic() >= deadline:
            pytest.fail(f"The capture was still {result['phase']} after {CAPTURE_WAIT} seconds.")
        sleep(.005)
    return result


@pytest.fixture
def reuse_identical_captures(monkeypatch):
    """Within one test, start a real capture child once per distinct packet and archive.

    For a test that captures the same saved step again and again to check what the
    parent does around the capture (a moved placement file, a drive going away), not
    the capture itself. The child is a pure function of its packet and archive bytes:
    `test_model_debugger_capture.test_an_identical_packet_recaptures_the_same_frozen_bytes`
    checks that two children give identical bytes. Everything around the call (the
    lab's checks before and after it, `check_stop`) still runs. A copied data folder
    gives the checkpoint a new revision, so copies never share a capture.
    """
    from modellab.inspect import model_debugger_host as host

    actual, captures = host.capture_in_child, {}

    def capture(packet, archive, *, check_stop=lambda: None, **options):
        key = (packet.model_dump_json(), hashlib.sha256(archive).hexdigest())
        if key not in captures:
            captures[key] = actual(packet, archive, check_stop=check_stop, **options)
        check_stop()
        return captures[key]

    monkeypatch.setattr(host, "capture_in_child", capture)


def exact_packet(folder, request, *, epoch=None):
    source = request["source"]
    path = RunStore(folder).checkpoint_path(source["run_id"], source["step"])
    saved = torch.load(path, weights_only=True, map_location="cpu")
    config = saved["config"]
    batch, width = config["batch_size"], config["block_size"]
    ids = encoded.token_source(folder, config["dataset_id"], config["tokeniser_id"], "train")
    try:
        if epoch is None:
            gen = torch.Generator(device="cpu").set_state(saved["batch_rng"])
            starts = torch.randint(len(ids) - width, (batch,), generator=gen).tolist()
        else:
            assert epoch == 2
            gen = torch.Generator(device="cpu").manual_seed(config["seed"] * 1_000_003 + 1)
            offset = int(torch.randint(0, width, (1,), generator=gen))
            permutation = torch.randperm((len(ids) - width) // width, dtype=torch.int32, generator=gen)
            starts = (offset + permutation[:batch] * width).tolist()
        rows = [ids[start:start + width + 1].tolist() for start in starts]
        stream_tokens = len(ids)
    finally:
        ids.close()
    packet = CapturePacket.model_validate({
        "source": {"run_id": source["run_id"], "step": source["step"],
                   "revision": source["expected_revision"], "format": "checkpoint"},
        "vocabulary": {"id": config["tokeniser_id"], "type": "char",
                       "sha256": hashlib.sha256(saved["tokeniser_bytes"]).hexdigest()},
        "batch": {"sampling": config["sampling"], "epoch": epoch, "stream_tokens": stream_tokens,
                  "ids_sha256": saved["input_evidence"]["splits"]["train"]["ids_sha256"],
                  "starts": tuple(starts), "inputs": tuple(tuple(row[:-1]) for row in rows),
                  "targets": tuple(tuple(row[1:]) for row in rows)},
        "probe": request["probe"],
    })
    return path, packet


@pytest.mark.parametrize(("arm", "step"), [(0, 0), (1, 1), (2, 1)])
def test_pinned_real_capture_matches_separately_sampled_batch_and_native_update(native_runs, arm, step):
    folder, *runs = native_runs
    with running_lab(folder) as lab:
        request = request_for(lab, runs[arm], step)
        path, packet = exact_packet(folder, request)
        result = terminal(lab, start(lab, request))
        assert result["phase"] == "ready", result
        capture = CapturedStep.model_validate_json(json.dumps(result["capture"]))
        assert capture.checksum == checksum(capture.record)
        assert capture.record.source == packet.source
        assert capture.record.vocabulary == packet.vocabulary
        assert capture.record.prepare.batch == packet.batch
        expected = reference(path, packet)
        assert capture.record.loss.mean_nats == pytest.approx(expected["loss"])
        assert capture.record.weights.after == pytest.approx(selected(expected["after"], packet.probe))


def test_privacy_and_stale_revision_fail_before_batch_read(native_runs, monkeypatch):
    folder, dropout, *_ = native_runs
    with running_lab(folder) as lab:
        request = request_for(lab, dropout, 0)
        host = import_module("modellab.inspect.model_debugger_host")
        monkeypatch.setattr(host, "verified_capture_batch", lambda *a, **kw: pytest.fail("read the training data"))
        for changes, code in (({"confirm_private": False}, "private_training_data"),
                              ({"expected_revision": "f" * 64}, "checkpoint_changed")):
            untrusted = {**request, "source": {**request["source"], **changes}}
            result = terminal(lab, start(lab, untrusted))
            assert result["phase"] == "failed" and result["error"]["code"] == code
            assert result["capture"] is None


def test_epoch_rollover_uses_the_next_pass_and_the_full_native_batch(native_runs):
    from conftest import train_to_completion

    folder, dropout, *_ = native_runs
    saved = torch.load(RunStore(folder).checkpoint_path(dropout, 0), weights_only=True, map_location="cpu")
    config = saved["config"]
    # Keep the authored training inputs and choose a larger context so the first
    # pass finishes in a few updates. Calculate the boundary without EpochOrder.
    from conftest import TINY_RUN_CONFIG
    training = {key: config[key] for key in TINY_RUN_CONFIG if key in config}
    width, batch = 64, 4
    tokens = saved["input_evidence"]["splits"]["train"]["tokens"]
    boundary = (tokens - width) // width // batch
    training.update(sampling="epochs", batch_size=batch, block_size=width, steps=boundary + 1,
                    eval_interval=boundary + 1, checkpoint_interval=1, dropout=0,
                    use_position=False, use_causal_mask=False, use_residual=False,
                    use_layer_norm=False, use_mlp=False, tie_weights=False)
    assert 0 < boundary < 10
    with running_lab(folder) as lab:
        run = train_to_completion(lab, training)
        request = request_for(lab, run, boundary)
        path, packet = exact_packet(folder, request, epoch=2)
        result = terminal(lab, start(lab, request))
        assert result["phase"] == "ready", result
        record = CapturedStep.model_validate_json(json.dumps(result["capture"])).record
        assert record.prepare.batch == packet.batch
        expected = reference(path, packet)
        assert record.loss.mean_nats == pytest.approx(expected["loss"])
        assert record.weights.after == pytest.approx(selected(expected["after"], packet.probe))


@pytest.mark.parametrize(("when", "source"), [
    ("before_ready", "checkpoint"), ("before_ready", "dataset"),
    ("before_claim", "checkpoint"), ("before_claim", "dataset"),
    ("before_ready", "prepared"), ("before_claim", "prepared"),
    ("before_ready", "tokens"), ("before_claim", "tokens"),
    ("before_claim", "manifest"),
])
def test_replacement_never_releases_captured_values(native_runs, tmp_path, monkeypatch, when, source):
    from shutil import copytree
    from threading import Event

    from modellab.inspect import model_debugger_host as host

    original, dropout, *_ = native_runs
    folder = tmp_path / "capture-source"
    copytree(original, folder)
    actual = host.capture_in_child
    completed, release = Event(), Event()

    def capture(*args, **kwargs):
        result = actual(*args, **kwargs)
        completed.set()
        if when == "before_ready":
            assert release.wait(CAPTURE_WAIT)
        return result

    monkeypatch.setattr(host, "capture_in_child", capture)
    with running_lab(folder) as lab:
        request = request_for(lab, dropout, 0)
        ticket = start(lab, request)
        try:
            assert completed.wait(CAPTURE_WAIT), f"no capture finished within {CAPTURE_WAIT} seconds"
            if when == "before_claim":
                capture_ready(lab)
            path = RunStore(folder).checkpoint_path(dropout, 0)
            if source == "dataset":
                saved = torch.load(path, weights_only=True, map_location="cpu")
                metadata = folder / "datasets" / saved["config"]["dataset_id"] / "info.json"
                info = json.loads(metadata.read_bytes())
                info["name"] = "Renamed authored fixture"
                metadata.write_text(json.dumps(info), encoding="utf-8")
                code = "target_dataset_changed"
            else:
                saved = torch.load(path, weights_only=True, map_location="cpu")
                config = saved["config"]
                if source == "prepared":
                    metadata = folder / "datasets" / config["dataset_id"] / "info.json"
                    files = json.loads(metadata.read_bytes())["data_files"]
                    path = metadata.parent / next(row["path"] for row in files if row["split"] == "train")
                    code = "split_unavailable"
                elif source in {"tokens", "manifest"}:
                    cache = encoded.shard_folder(folder, config["dataset_id"], config["tokeniser_id"])
                    path = cache / "manifest.json" if source == "manifest" else next(cache.glob("train-*.bin"))
                    code = "token_files_unavailable"
                else:
                    code = "checkpoint_changed"
                replacement = path.with_suffix(".new")
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)
        finally:
            release.set()
        result = terminal(lab, ticket)
        assert result["phase"] == "failed" and result["error"]["code"] == code, result
        assert result["capture"] is None


def test_cancel_during_the_verified_id_digest_releases_reader_and_never_launches_model(native_runs, monkeypatch):
    from threading import Event

    from modellab.datasets.shards import TokenSource
    from modellab.inspect import model_debugger_host as host

    folder, dropout, *_ = native_runs
    entered, release = Event(), Event()
    original = TokenSource.verified_chunks

    def blocks(reader, split, size, stop):
        entered.set()
        assert release.wait(5)
        yield from original(reader, split, size, stop)

    monkeypatch.setattr(TokenSource, "verified_chunks", blocks)
    monkeypatch.setattr(host, "capture_in_child", lambda *a, **kw: pytest.fail("model worker launched"))
    with running_lab(folder) as lab:
        ticket = start(lab, request_for(lab, dropout, 0))
        try:
            assert entered.wait(10)
            cancelled = lab.client.post("/api/model-debugger/cancel", json=ticket)
            assert cancelled.json()["phase"] == "cancelled"
            assert lab.app.state.debugger_jobs.occupied
        finally:
            release.set()
        pause_until(lambda: not lab.app.state.debugger_jobs.occupied)
        result = terminal(lab, ticket)
        assert result["phase"] == "cancelled" and result["capture"] is None


def test_live_dropout_training_with_child_matches_uninterrupted_control(native_runs, monkeypatch):
    from threading import Event
    from time import perf_counter

    from conftest import TINY_RUN_CONFIG, train_to_completion
    from modellab.inspect import model_debugger_process
    from modellab.kinds import registry
    from modellab.training import loop
    from test_runs_api import start as start_run, wait_for_status

    folder, dropout, *_ = native_runs
    store = RunStore(folder)
    source_step = 1
    source = store.checkpoint_path(dropout, source_step)
    saved = torch.load(source, weights_only=True, map_location="cpu")
    config = saved["config"]
    training = {key: config[key] for key in TINY_RUN_CONFIG}
    training["save_initial"] = True
    source_files = [source, *sorted((folder / "datasets" / config["dataset_id"] / "encoded").rglob("*.bin"))]
    original_hashes = [hashlib.sha256(path.read_bytes()).digest() for path in source_files]
    assert len(source_files) > 1
    cached = registry.load_adapter(folder, dropout, source_step, device="cpu")
    original_tables = {key: value.clone() for key, value in cached.model.state_dict().items()}
    child_spawned, training_at_update = Event(), Event()
    children, rows = [], []
    actual_step, popen = loop.training_step, model_debugger_process.subprocess.Popen

    def watched_step(*args, **kwargs):
        if len(rows) == training["steps"]:
            training_at_update.set()
            assert child_spawned.wait(10)
            assert children[0].poll() is None
        result = actual_step(*args, **kwargs)
        rows.append((result, torch.get_rng_state().clone()))
        return result

    def watched_popen(program, *args, **kwargs):
        child = popen(program, *args, **kwargs)
        if isinstance(program, list) and program[-1] == "modellab.inspect.model_debugger_worker":
            children.append(child)
            child_spawned.set()
        return child

    monkeypatch.setattr(loop, "training_step", watched_step)
    monkeypatch.setattr(model_debugger_process.subprocess, "Popen", watched_popen)
    with running_lab(folder) as lab:
        started = perf_counter()
        control = train_to_completion(lab, training)
        control_seconds = perf_counter() - started
        assert len(rows) == training["steps"]
        pinned = request_for(lab, dropout, source_step)
        started = perf_counter()
        overlapping = start_run(lab, training)
        assert training_at_update.wait(10)
        ticket = start(lab, pinned)
        finished = wait_for_status(lab.client, overlapping["id"], "finished", "failed")
        simultaneous_seconds = perf_counter() - started
        assert finished["status"] == "finished", finished["error"]
        result = terminal(lab, ticket)
        capture_seconds = perf_counter() - started
        assert result["phase"] == "ready", result
        assert result["capture"]["record"]["state_policy"] == "saved_cpu_dropout_rng"
        assert children[0].returncode == 0
        assert len(rows) == 2 * training["steps"]
        for (control_values, control_rng), (live_values, live_rng) in zip(
                rows[:training["steps"]], rows[training["steps"]:], strict=True):
            assert control_values == live_values
            assert torch.equal(control_rng, live_rng)

        def checkpoint_for(run):
            return torch.load(store.checkpoint_path(run, training["steps"]), weights_only=True, map_location="cpu")

        expected, live = checkpoint_for(control), checkpoint_for(overlapping["id"])
        assert torch.equal(expected["batch_rng"], live["batch_rng"])
        assert torch.equal(expected["cpu_rng"], live["cpu_rng"])
        assert all(torch.equal(value, live["model"][key]) for key, value in expected["model"].items())
        for key, moments in expected["optimiser"]["state"].items():
            assert all(torch.equal(value, live["optimiser"]["state"][key][field]) for field, value in moments.items())
        assert original_hashes == [hashlib.sha256(path.read_bytes()).digest() for path in source_files]
        assert registry.load_adapter(folder, dropout, source_step, device="cpu") is cached
        assert all(torch.equal(value, cached.model.state_dict()[key]) for key, value in original_tables.items())
        print(f"CPU overlap wall seconds: control={control_seconds:.3f}, training={simultaneous_seconds:.3f}, "
              f"capture and training={capture_seconds:.3f}")


def test_named_token_placement_is_pinned_and_disconnect_releases_the_slot(lab, reuse_identical_captures, tmp_path):
    from test_data_locations import location
    from test_model_targets import make_run

    drive = tmp_path / "named-token-drive"
    place = location(lab, drive)
    run, dataset, tokeniser = make_run(lab, config={"token_location_id": place, "batch_size": 2})
    request = request_for(lab, run, 0)
    first = terminal(lab, start(lab, request))
    assert first["phase"] == "ready", first
    prompt = start(lab, request)
    capture_ready(lab)
    directory = lab.data_dir / "datasets" / dataset / "token-locations" / place / tokeniser
    placement = directory / "placement.json"
    renamed = placement.with_suffix(".new")
    renamed.write_bytes(placement.read_bytes())
    renamed.replace(placement)
    failed = terminal(lab, prompt)
    assert failed["error"]["code"] == "token_files_unavailable" and failed["capture"] is None

    prompt = start(lab, request)
    capture_ready(lab)
    moved = drive.rename(tmp_path / "disconnected-tokens")
    failed = terminal(lab, prompt)
    assert failed["phase"] == "failed" and failed["capture"] is None
    assert failed["error"]["code"] == "location_offline"
    assert "Bookshelf" not in json.dumps(failed) and str(drive) not in json.dumps(failed)
    during_preparation = terminal(lab, start(lab, request))
    assert during_preparation["error"] == failed["error"]
    assert during_preparation["capture"] is None
    moved.rename(drive)
    assert terminal(lab, start(lab, request))["phase"] == "ready"


def test_ready_claim_keeps_unreadable_run_metadata_error_public(lab):
    from test_model_targets import make_run

    run, *_ = make_run(lab, private=True, config={"batch_size": 2})
    request = request_for(lab, run, 0)
    pending = start(lab, request)
    capture_ready(lab)
    config = RunStore(lab.data_dir).root / run / "config.json"
    config.write_text("{", encoding="utf-8")

    failed = terminal(lab, pending)
    assert failed["phase"] == "failed" and failed["capture"] is None
    assert failed["error"]["code"] == "run_unreadable"
    assert str(lab.data_dir) not in json.dumps(failed)
    assert "Delete" not in json.dumps(failed)
    during_preparation = terminal(lab, start(lab, request))
    assert during_preparation["error"] == failed["error"]
    assert during_preparation["capture"] is None


def test_capture_checks_named_shard_inventory_before_validation_or_enumeration(lab, tmp_path, monkeypatch):
    from modellab.datasets import token_location
    from test_data_locations import location
    from test_model_targets import make_run

    place = location(lab, tmp_path / "validation-drive")
    run, dataset, tokeniser = make_run(lab, config={"token_location_id": place, "batch_size": 2})
    request = request_for(lab, run, 0)
    path = lab.data_dir / "datasets" / dataset / "token-locations" / place / tokeniser / "manifest.json"
    manifest = json.loads(path.read_bytes())
    inventory = manifest["splits"]["train"]
    saved_shards = inventory["shards"]
    seen = []
    original = token_location.check_split

    def verify(split, entry, dtype, folder, **options):
        seen.append((entry["shards"], folder is not None))
        return original(split, entry, dtype, folder, **options)

    monkeypatch.setattr(token_location, "check_split", verify)
    assert terminal(lab, start(lab, request))["phase"] == "ready"
    assert seen == [(saved_shards, True)]
    for invalid in (saved_shards[:1] * 129, {"shard": saved_shards[0]}):
        inventory["shards"] = invalid
        path.write_text(json.dumps(manifest), encoding="utf-8")
        rejected = terminal(lab, start(lab, request))
        assert rejected["phase"] == "failed" and rejected["capture"] is None
        assert rejected["error"]["code"] == "token_files_unavailable"
    assert seen == [(saved_shards, True)]

    # An ordinary reader still goes through the existing shard validator.
    ordinary = lab.client.post("/api/model-targets/read", json={
        "source": request["source"], "selection": {"mode": "stream_window", "split": "train"},
    })
    assert ordinary.status_code == 409
    assert seen[-1] == (inventory["shards"], True)


def test_legacy_dropout_terminal_oversize_and_snapshot_do_not_launch(lab, monkeypatch):
    from modellab.inspect import model_debugger_host as host
    from test_model_targets import make_run

    run, *_ = make_run(lab, config={"batch_size": 2, "dropout": 0.2, "steps": 4, "eval_interval": 4,
                                    "snapshot_interval": 1, "checkpoint_interval": 2})
    historical = RunStore(lab.data_dir).checkpoint_path(run, 2)
    payload = torch.load(historical, weights_only=True, map_location="cpu")
    del payload["training_rng"], payload["cpu_rng"]
    torch.save(payload, historical)
    large, *_ = make_run(lab)
    monkeypatch.setattr(host, "capture_in_child", lambda *a, **kw: pytest.fail("model worker launched"))
    for run_id, step, code in (
        (run, 1, "debugger_weights_only"), (run, 2, "debugger_dropout_state_unavailable"),
        (run, 4, "debugger_no_scheduled_update"), (large, 0, "debugger_budget"),
    ):
        result = terminal(lab, start(lab, request_for(lab, run_id, step)))
        assert result["phase"] == "failed" and result["error"]["code"] == code, result
        assert result["capture"] is None
        if code == "debugger_budget":
            assert result["error"]["message"] == "This save uses 6 batch rows. The capture limit is 4."


def test_aftermath_of_a_real_capture_is_revoked_by_forget_and_reset(native_runs, tmp_path):
    from shutil import copytree

    from modellab.kinds import registry
    from test_reset_data import reset

    original, dropout, *_ = native_runs
    folder = tmp_path / "disposable-capture"
    copytree(original, folder)
    with running_lab(folder) as lab:
        request = request_for(lab, dropout, 0)
        pending = start(lab, request)
        capture_ready(lab)
        registry.forget_adapters(dropout)
        revoked = lab.client.post("/api/model-debugger/status", json=pending)
        assert revoked.status_code == 404 and "capture" not in revoked.json()
        pending = start(lab, request)
        capture_ready(lab)
        cleared = reset(lab)
        assert cleared.status_code == 200, cleared.text
        revoked = lab.client.post("/api/model-debugger/status", json=pending)
        assert revoked.status_code == 404 and "capture" not in revoked.json()


def test_archive_budget_is_refused_before_reading_any_payload(native_runs, tmp_path, monkeypatch):
    from shutil import copytree

    from modellab.inspect import checkpoint
    from modellab.inspect.model_debugger_frames import MAX_ARCHIVE_BYTES

    original, dropout, *_ = native_runs
    folder = tmp_path / "oversized-save"
    copytree(original, folder)
    with running_lab(folder) as lab:
        pinned = request_for(lab, dropout, 0)
        with RunStore(folder).checkpoint_path(dropout, 0).open("r+b") as archive:
            archive.truncate(MAX_ARCHIVE_BYTES + 1)
        monkeypatch.setattr(checkpoint, "_bytes", lambda *a, **kw: pytest.fail("read the oversized archive"))
        result = terminal(lab, start(lab, pinned))
        assert result["error"]["code"] == "debugger_budget" and result["capture"] is None


def test_original_accelerator_storage_is_refused_even_when_cpu_declared(native_runs, tmp_path, monkeypatch):
    from shutil import copytree
    from zipfile import ZipFile

    from modellab.inspect import model_debugger_host as host

    original, dropout, *_ = native_runs
    folder = tmp_path / "accelerator-save"
    copytree(original, folder)
    store = RunStore(folder)
    step = store.checkpoint_path(dropout, 0)
    copied = step.with_suffix(".accelerator")
    # A negative fixture: alter the native pickle device tag to MPS while
    # keeping the same tensor bytes, metadata and simple ZIP member layout.
    with ZipFile(step) as original_zip, ZipFile(copied, "w") as edited:
        for name in original_zip.namelist():
            raw = original_zip.read(name)
            if name.endswith("/data.pkl"):
                assert b"X\x03\x00\x00\x00cpu" in raw
                raw = raw.replace(b"X\x03\x00\x00\x00cpu", b"X\x03\x00\x00\x00mps")
            edited.writestr(name, raw)
    copied.replace(step)
    monkeypatch.setattr(host, "capture_in_child", lambda *a, **kw: pytest.fail("model worker launched"))
    with running_lab(folder) as lab:
        result = terminal(lab, start(lab, request_for(lab, dropout, 0)))
        assert result["error"]["code"] == "debugger_unsupported_device" and result["capture"] is None


def test_new_private_policy_is_rechecked_before_claiming_a_public_capture(lab):
    from test_model_targets import make_run

    run, dataset, _ = make_run(lab, private=False, config={"batch_size": 2})
    prompt = request_for(lab, run, 0)
    prompt["source"]["confirm_private"] = False
    ticket = start(lab, prompt)
    capture_ready(lab)
    metadata = lab.data_dir / "datasets" / dataset / "info.json"
    info = json.loads(metadata.read_bytes())
    info["private"] = True
    metadata.write_text(json.dumps(info), encoding="utf-8")
    result = terminal(lab, ticket)
    assert result["phase"] == "failed" and result["error"]["code"] == "private_training_data"
    assert result["capture"] is None
