"""Exact inspections admit only stable, bounded copies of the two saved run records."""

import json
import os
import shutil
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.inspect import checkpoint, model_token_frequency_jobs
from modellab.training import runs
from test_data_locations import location
import test_model_debugger_integration as debugger
import test_model_projections_integration as projections
from test_model_targets import make_run, saved, source
import test_model_token_frequency_integration as frequency


@pytest.mark.parametrize(("filename", "limit"), [("config.json", 4 * 1024**2), ("status.json", 256 * 1024)])
def test_declared_oversize_is_refused_before_json_decode(lab, monkeypatch, filename, limit):
    run_id, *_ = make_run(lab)
    pinned = source(lab, run_id)
    record = lab.data_dir / "runs" / run_id / filename
    private_text = "authored private location name"
    contents = json.loads(record.read_bytes())
    contents["extra"] = private_text + " " * limit
    record.write_text(json.dumps(contents), encoding="utf-8")

    def forbid_oversized_decode(value):
        assert private_text not in value, "oversized run metadata reached JSON decoding"
        return json.loads(value)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "json", SimpleNamespace(loads=forbid_oversized_decode))
        response = lab.client.post(f"/api/runs/{run_id}/model-state", json={
            key: value for key, value in pinned.items() if key != "run_id"
        })
    assert response.status_code == 413, response.text
    assert response.json()["error"]["code"] == "run_metadata_too_large"
    assert private_text not in response.text and str(lab.data_dir) not in response.text
    assert runs.RunStore(lab.data_dir).get(run_id).status == "finished"


@pytest.fixture
def records(tmp_path):
    store = runs.RunStore(tmp_path)
    entry = store.create("gpt", {"steps": 30, "seed": 2**53 + 1, "sample_prompt": "🌙" * 32_768})
    return store, store.root / entry.id


def test_exact_byte_limits_keep_long_settings_and_large_integer(records):
    store, directory = records
    for filename, limit in (("config.json", 4 * 1024**2), ("status.json", 256 * 1024)):
        path = directory / filename
        original = path.read_bytes()
        path.write_bytes(original + b" " * (limit - len(original)))
    observed = store.get_for_inspection(directory.name)
    assert observed.config["sample_prompt"] == "🌙" * 32_768
    assert type(observed.config["seed"]) is int and observed.config["seed"] == 9_007_199_254_740_993
    assert observed.total_steps == 30 and observed.status == "queued"
    assert store.get(directory.name).queue_position == 1


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "directory", "fifo", "invalid_utf8", "missing"])
def test_unsafe_status_has_public_metadata_error(records, tmp_path, kind):
    store, directory = records
    path = directory / "status.json"
    target = tmp_path / "private-authored-location"
    path.rename(target)
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "hardlink":
        path.hardlink_to(target)
    elif kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "invalid_utf8":
        path.write_bytes(b'"secret-authored-text\xff"')

    with pytest.raises(LabError) as failure:
        store.get_for_inspection(directory.name)
    assert failure.value.code == "run_unreadable" and failure.value.status == 409
    public = failure.value.message + failure.value.hint
    assert str(target) not in public and "secret-authored-text" not in public
    assert failure.value.__cause__ is not None
    assert json.loads(target.read_bytes())["status"] == "queued"


@pytest.mark.parametrize("folder_name", ["runs", "run"])
def test_linked_run_or_runs_directory_is_refused(records, tmp_path, folder_name):
    store, directory = records
    path = store.root if folder_name == "runs" else directory
    target = tmp_path / "external-authored-folder"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(LabError, match="saved record is unreadable"):
        store.get_for_inspection(directory.name)


@pytest.mark.parametrize("change", ["truncate", "grow", "replace"])
def test_metadata_drift_while_reading_is_rejected_before_parse(records, monkeypatch, change):
    store, directory = records
    path = directory / "status.json"
    open_file = Folder.open

    class ChangedRead:
        def __init__(self, stream):
            self.fileno = stream.fileno
            self.stream = stream

        def read(self, maximum):
            if change == "truncate":
                path.write_bytes(b"")
            elif change == "grow":
                with path.open("ab") as writer:
                    writer.write(b" ")
            else:
                replacement = path.with_suffix(".replacement")
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)
            return self.stream.read(maximum)

    @contextmanager
    def open_changed(folder, name, mode, **kwargs):
        with open_file(folder, name, mode, **kwargs) as stream:
            yield ChangedRead(stream) if name == "status.json" else stream

    monkeypatch.setattr(Folder, "open", open_changed)
    monkeypatch.setattr(runs, "json", SimpleNamespace(loads=lambda _: pytest.fail("decoded unstable records")))
    with pytest.raises(LabError, match="saved record is unreadable"):
        store.get_for_inspection(directory.name)


def test_actual_oversize_rejected_even_if_first_descriptor_size_was_in_limit(records, monkeypatch):
    store, directory = records
    path = directory / "status.json"
    limit = 256 * 1024
    raw = path.read_bytes()
    path.write_bytes(raw + b" " * (limit + 1 - len(raw)))
    size_checks = 0

    def fstat(fd):
        nonlocal size_checks
        record = os.fstat(fd)
        if os.path.samestat(record, path.stat()):
            size_checks += 1
            assert size_checks == 1, "did not stop at the actual-byte limit"
            return SimpleNamespace(st_dev=record.st_dev, st_ino=record.st_ino, st_size=limit,
                                   st_mode=record.st_mode, st_nlink=record.st_nlink,
                                   st_mtime_ns=record.st_mtime_ns, st_ctime_ns=record.st_ctime_ns)
        return record

    monkeypatch.setattr(runs, "os", SimpleNamespace(fstat=fstat))
    monkeypatch.setattr(runs, "json", SimpleNamespace(loads=lambda _: pytest.fail("decoded oversized bytes")))
    with pytest.raises(LabError) as failure:
        store.get_for_inspection(directory.name)
    assert failure.value.code == "run_metadata_too_large"
    assert size_checks == 1


@pytest.mark.parametrize("replaced", ["config.json", "status.json", "run"])
def test_replacement_while_parsing_refuses_old_metadata(records, monkeypatch, replaced):
    store, directory = records
    replaced_target = directory if replaced == "run" else directory / replaced
    calls = 0

    def loads(raw):
        nonlocal calls
        calls += 1
        if calls == 1:
            saved = replaced_target.with_name("old-record")
            if replaced == "run":
                moved = directory.with_name("new-record")
                shutil.copytree(replaced_target, moved)
                replaced_target.rename(saved)
                moved.rename(replaced_target)
            else:
                replaced_target.rename(saved)
                replaced_target.write_bytes(saved.read_bytes())
        return json.loads(raw)

    monkeypatch.setattr(runs, "json", SimpleNamespace(loads=loads))
    with pytest.raises(LabError, match="saved record is unreadable"):
        store.get_for_inspection(directory.name)


def test_registered_exact_reader_uses_captured_location_id_without_a_legacy_read(lab, tmp_path, monkeypatch):
    registered = location(lab, tmp_path / "weights")
    run_id, *_ = make_run(lab, config={"checkpoint_location_id": registered})

    def forbid_legacy_read(path):
        pytest.fail(f"exact descriptor used the ordinary run reader for {path.name}")

    monkeypatch.setattr(runs, "_read_json", forbid_legacy_read)
    assert source(lab, run_id)["expected_revision"]


def test_exact_checkpoint_preserves_large_seed_in_both_native_settings_and_run_config(lab):
    run_id, *_ = make_run(lab, config={"sample_prompt": "🌙" * 65_536})
    path, payload = saved(lab, run_id, 0)
    seed = 9_007_199_254_740_993
    payload["config"]["seed"] = seed
    torch.save(payload, path)
    config = path.parents[1] / "config.json"
    assert 700_000 < config.stat().st_size < 4 * 1024**2
    record = json.loads(config.read_bytes())
    record["config"]["seed"] = seed
    config.write_text(json.dumps(record), encoding="utf-8")
    response = lab.client.post(f"/api/runs/{run_id}/model-state", json={"step": 0})
    assert response.status_code == 200, response.text
    assert response.json()["settings"]["seed"] == seed
    assert runs.RunStore(lab.data_dir).get_for_inspection(run_id).config["seed"] == seed


def test_final_recheck_detects_config_edits_and_allows_status_updates(lab):
    run_id, *_ = make_run(lab)
    store = runs.RunStore(lab.data_dir)
    path = store.root / run_id / "config.json"
    selected = (checkpoint.Source(run_id, checkpoint.StateRequest(step=0)),)

    def publisher(view):
        store.update_status(run_id, {"step": 4, "last_val_loss": 2.5})
        return view.manifest

    assert checkpoint.observe(lab.data_dir, selected, publisher)[0].step == 0

    def edit_config(view):
        before = json.loads(path.read_bytes())
        before["config"]["sample_prompt"] = "an authored replacement prompt"
        path.write_text(json.dumps(before), encoding="utf-8")
        return view.manifest

    with pytest.raises(LabError) as failure:
        checkpoint.observe(lab.data_dir, selected, edit_config)
    assert failure.value.code == "checkpoint_changed"


def mark_oversized(path, limit):
    raw = path.read_bytes()
    secret = "authored private path and location"
    record = json.loads(raw)
    record["extra"] = secret + " " * limit
    path.write_text(json.dumps(record), encoding="utf-8")
    return raw, secret


def test_debugger_oversized_metadata_is_safe_during_preparation_and_ready_claim(lab, monkeypatch):
    run_id, *_ = make_run(lab, private=True, config={"batch_size": 2})
    request = debugger.request_for(lab, run_id, 0)
    ticket = debugger.start(lab, request)
    debugger.capture_ready(lab)  # a real child's start: waited for as long as the lab allows it
    path = lab.data_dir / "runs" / run_id / "status.json"
    _, secret = mark_oversized(path, 256 * 1024)

    def forbid_file_decode(*args, **kwargs):
        pytest.fail("oversized metadata admitted a checkpoint decode")

    monkeypatch.setattr(checkpoint.decode, "metadata", forbid_file_decode)
    refused = debugger.terminal(lab, ticket)
    assert refused["phase"] == "failed" and refused["capture"] is None
    assert refused["error"]["code"] == "run_metadata_too_large"
    assert secret not in json.dumps(refused) and str(path) not in json.dumps(refused)
    during_preparation = debugger.terminal(lab, debugger.start(lab, request))
    assert during_preparation["error"] == refused["error"] and during_preparation["capture"] is None


def test_projection_oversized_configuration_is_refused_after_ready_without_redecode(lab, monkeypatch):
    run_id, _ = projections.authored_run(lab)
    choices = projections.pinned_sources(lab, run_id, (0,))
    ticket = projections.start(lab.client, choices)
    assert projections.wait_for(lab.client, ticket)["phase"] == "ready"
    path = lab.data_dir / "runs" / run_id / "config.json"
    _, secret = mark_oversized(path, 4 * 1024**2)

    def forbid_file_decode(*args, **kwargs):
        pytest.fail("a projection claim attempted to decode the native checkpoint again")

    monkeypatch.setattr(checkpoint.decode, "metadata", forbid_file_decode)
    response = lab.client.post(f"{projections.base}/verify", json=ticket)
    assert response.status_code == 413 and set(response.json()) == {"error"}
    error = response.json()["error"]
    assert error["code"] == "run_metadata_too_large" and error["step"] == 0
    assert secret not in response.text and str(path) not in response.text
    cold = projections.wait_for(lab.client, projections.start(lab.client, choices))
    assert cold["phase"] == "failed" and cold["error"] == error


def test_frequency_oversized_status_refuses_cached_count_and_result_claim(lab, monkeypatch):
    run_id, *_ = make_run(lab)
    pinned = source(lab, run_id)
    path = lab.data_dir / "runs" / run_id / "status.json"

    def populate_cache():
        active = frequency.start(lab, pinned)
        frequency.wait(lab, active)
        assert frequency.post(lab, "result", active)["observed_ids"] > 0

    populate_cache()
    original, secret = mark_oversized(path, 256 * 1024)
    start_error = frequency.wait(lab, frequency.start(lab, pinned), "failed")["error"]
    assert start_error["code"] == "run_metadata_too_large"
    path.write_bytes(original)
    populate_cache()

    monkeypatch.setattr(model_token_frequency_jobs, "count_verified_ids",
                        lambda *a, **k: pytest.fail("the warm count did not reuse the cached numbers"))
    ready = frequency.start(lab, pinned)
    frequency.wait(lab, ready)
    mark_oversized(path, 256 * 1024)
    refused = frequency.post(lab, "result", ready, 413)
    assert refused == {"error": start_error}
    assert secret not in json.dumps(refused) and str(path) not in json.dumps(refused)
