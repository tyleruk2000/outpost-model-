"""Opt-in pretrained MiniLM acceptance through real RunStore locations."""

import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from modellab.embeddings.store import COLLECTION, decode_jsonl, publish
from modellab.training.embedding_input import checkpoint_destination
from modellab.training.minilm_input import INPUT_EVIDENCE, minilm_settings, prepare_minilm_inputs
from modellab.training.minilm_loop import drive_minilm, open_minilm_training
from modellab.training.minilm_saved import committed_steps, stage_checkpoint
from test_locations import add
from test_runs_api import wait_for

pytestmark = pytest.mark.skipif(os.getenv("MODELLAB_MINILM_TEST_SESSION") != "1",
                                reason="Select the existing pinned MiniLM weights and optional runtime.")


def checkpoint_numerics(path):
    """Compare every typed tensor and the measured update, excluding elapsed time and identity."""
    with path.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        assert 0 < size < 1024**2
        header = json.loads(stream.read(size))
        start = stream.tell()
        checks = {}
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            offset, end = tensor["data_offsets"]
            stream.seek(start + offset)
            if name == "record.json":
                record = json.loads(stream.read(end - offset))
                continue
            digest = hashlib.sha256()
            while offset < end:
                block = stream.read(min(end - offset, 1024**2))
                assert block
                digest.update(block)
                offset += len(block)
            checks[name] = (tensor["dtype"], tensor["shape"], digest.hexdigest())
    del record["last_metrics"]["duration_seconds"]
    return checks, record["last_metrics"], record["sampler"], record["evaluation"]


@pytest.mark.parametrize("named", [False, True], ids=["archive", "named-location"])
def test_pinned_make_save_reopen_and_continue_with_real_storage(lab, tmp_path, monkeypatch, named):
    interpreter = Path(os.environ["MODELLAB_MINILM_PYTHON"])
    assets = Path(os.environ["MODELLAB_MINILM_ASSETS"])
    source = Path(os.environ["MODELLAB_MINILM_TEST_INPUT"])
    assert interpreter.is_file() and assets.is_dir() and source.is_dir()
    bundle = publish(lab.data_dir, decode_jsonl((source / "bundle.jsonl").read_bytes()))
    location = add(lab, tmp_path / "placed") if named else "local"
    settings = minilm_settings({"pair_bundle_id": bundle.bundle_id, "steps": 2, "checkpoint_interval": 2,
                                "checkpoint_location_id": location, "batch_queries": 1})
    prepared = prepare_minilm_inputs(lab.data_dir, settings)
    store = lab.app.state.worker.store
    run = store.create("minilm", {**settings.recorded(), **checkpoint_destination(lab.data_dir, location),
                                 INPUT_EVIDENCE: prepared.evidence.model_dump()})
    store.set_status(run.id, "running")
    observations = []

    def report(row):
        observations.append(row)
        store.append_metric(run.id, row)

    def context(current, stop):
        return SimpleNamespace(run=current, store=store, report=report, wait_if_paused=lambda: None, should_stop=stop)

    reference_settings = settings.model_copy(update={"checkpoint_location_id": "local"})
    reference = store.create("minilm", {**reference_settings.recorded(),
                                       INPUT_EVIDENCE: prepared.evidence.model_dump()})
    store.set_status(reference.id, "running")
    reference = store.get(reference.id, measure=False)
    execution = open_minilm_training(lab.data_dir, store, reference, prepared=prepared)
    try:
        drive_minilm(SimpleNamespace(run=reference, store=store, report=lambda _: None,
                                    wait_if_paused=lambda: None, should_stop=lambda: False), execution)
    finally:
        execution.close()
    store.set_status(reference.id, "finished")
    reference = store.get(reference.id, measure=False)
    uninterrupted = tmp_path / "uninterrupted.safetensors"
    stage_checkpoint(store, reference, 2, uninterrupted, prepared.evidence.identity_for(reference.id, 2))
    expected_numerics = checkpoint_numerics(uninterrupted)
    uninterrupted.unlink()

    running = store.get(run.id, measure=False)
    training = open_minilm_training(lab.data_dir, store, running, prepared=prepared)
    try:
        stop = lambda: any(row["type"] == "run.step" and row["step"] == 1 for row in observations)
        drive_minilm(context(running, stop), training)
    finally:
        training.close()
    store.set_status(run.id, "stopped")
    directory = store.root / run.id
    run = store.get(run.id, measure=False)
    assert run.checkpoints == committed_steps(directory, run.checkpoints) == [0, 1]
    saved = [row for row in observations if row["type"] == "run.embedding_eval"]
    assert [row["step"] for row in saved] == [0, 1]

    # Both restores must rely on the saved archive to supply the words and the parameters.
    shutil.rmtree(lab.data_dir / COLLECTION)
    monkeypatch.setenv("MODELLAB_MINILM_ASSETS", str(tmp_path / "original-base-unavailable"))

    if not named:
        archive = tmp_path / "archive"
        archive.mkdir()
        assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
        archived = lab.client.post(f"/api/runs/{run.id}/archive")
        assert archived.status_code == 202, archived.text
        run = wait_for(lambda: (current := store.get(run.id, measure=False)).archived and current, timeout=60)
        checked = tmp_path / "staged"
        identity = prepared.evidence.identity_for(run.id, 1)
        stamp = stage_checkpoint(store, run, 1, checked, identity)
        with checked.open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == stamp.receipt.sha256
        restored = lab.client.post(f"/api/runs/{run.id}/restore")
        assert restored.status_code == 202, restored.text
        run = wait_for(lambda: (current := store.get(run.id, measure=False)).archived is False and current, timeout=60)
    else:
        actual_folder = tmp_path / "placed"
        assert sorted(path.name for path in actual_folder.rglob("*.pt")) == ["step_0.pt", "step_1.pt"]
        old_name = actual_folder.with_name("offline")
        actual_folder.rename(old_name)
        try:
            assert store.get(run.id, measure=False).checkpoint_location_connected is False
        finally:
            old_name.rename(actual_folder)

    training = open_minilm_training(lab.data_dir, store, run, resume_step=1)
    try:
        drive_minilm(context(run, lambda: False), training)
    finally:
        training.close()
    finished = store.get(run.id, measure=False)
    assert finished.checkpoints == committed_steps(directory, finished.checkpoints) == [0, 1, 2]
    assert observations[-1]["type"] == "run.step" and observations[-1]["step"] == 2
    resumed = tmp_path / "resumed.safetensors"
    stage_checkpoint(store, finished, 2, resumed, prepared.evidence.identity_for(run.id, 2))
    assert checkpoint_numerics(resumed) == expected_numerics
