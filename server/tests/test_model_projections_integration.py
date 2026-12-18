"""Real checked CPU checkpoint and snapshot reads through the embedding routes."""

from shared_deletion import delete_item
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import shutil
from threading import Event
from weakref import ref

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from modellab import storage
from modellab.errors import LabError, install_error_handler
from modellab.inspect import checkpoint
from modellab.inspect import model_projections_math as maths
from modellab.inspect.model_projections_host import CheckedEmbeddingProvider, make_projection_jobs
from modellab.inspect.model_projections_records import ExactSource, ReadyProjection
from modellab.inspect.model_projections_routes import router
from test_data_locations import location
from test_model_projections_jobs import wait_for
from test_runs_api import record_events, wait_for as wait_for_value
from test_storage_runs import transfer

base = "/api/model-projections"


def authored_run(lab, *, private=False, tokeniser_type="char", **placement):
    words = "".join(f"Dock {i}: fog and two oars. Café �\n" for i in range(42))
    data = lab.client.post("/api/datasets", json={
        "name": "Authored dock notes", "private": private,
        "sources": [{"type": "text", "title": "Dock notes", "text": words}],
    })
    assert data.status_code == 200, data.text
    dataset = data.json()["id"]
    options = {"dataset_id": dataset, "type": tokeniser_type}
    if tokeniser_type == "bpe":
        options["vocab_size"] = 285
    response = lab.client.post("/api/tokenisers", json=options)
    assert response.status_code == 200, response.text
    tokeniser = response.json()["id"]
    wait_for_value(lambda: lab.client.get(f"/api/tokenisers/{tokeniser}").json()["status"] == "ready")
    run_id = train_to_completion(lab, {
        **TINY_RUN_CONFIG, "dataset_id": dataset, "tokeniser_id": tokeniser, "n_layer": 1, "n_head": 2,
        "n_embd": 32, "block_size": 16, "batch_size": 2, "steps": 3, "seed": 71,
        "checkpoint_interval": 3, "snapshot_interval": 2, "warmup_steps": 0, "eval_interval": 3,
        "save_initial": True, "tie_weights": False, **placement,
    })
    return run_id, tokeniser


@contextmanager
def projection_client(data_dir: Path):
    # Install the actual router and provider independently of app lifecycle ownership.
    app = FastAPI()
    install_error_handler(app)
    jobs = make_projection_jobs(data_dir)
    app.state.projection_jobs = jobs
    app.include_router(router)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        assert jobs.shutdown()


def pinned_sources(lab, run_id, steps=(0, 2, 3), private=False):
    choices = []
    for step in steps:
        observed = lab.client.post(f"/api/runs/{run_id}/model-state", json={"step": step, "confirm_private": private})
        assert observed.status_code == 200, observed.text
        choices.append({
            "run_id": run_id, "step": step, "expected_revision": observed.json()["revision"], "confirm_private": private,
        })
    return choices


def start(client, sources, reference=0):
    response = client.post(f"{base}/start", json={"sources": sources, "reference_step": reference})
    assert response.status_code == 202, response.text
    return {"ticket": response.json()["ticket"], "confirm_private": sources[0]["confirm_private"]}


def test_real_private_cpu_route_receives_frozen_labels_native_rows_and_exact_frames(lab, monkeypatch):
    run_id, tokeniser = authored_run(lab, private=True)
    paths = [lab.data_dir / "runs" / run_id / folder / f"step_{step}.pt"
             for folder, step in (("checkpoints", 0), ("snapshots", 2), ("checkpoints", 3))]
    digests = [sha256(path.read_bytes()).digest() for path in paths]
    saved = [torch.load(path, weights_only=True, map_location="cpu") for path in paths]
    native = [value["model"]["tok_emb.weight"].numpy().astype(np.float64) for value in saved]
    assert any(not torch.equal(value["model"]["tok_emb.weight"], value["model"]["head.weight"]) for value in saved)

    choices = pinned_sources(lab, run_id, private=True)
    catalogue = lab.data_dir / "tokenisers" / tokeniser / "tokeniser.json"
    catalogue.write_text('{"type":"char","chars":["z"]}')
    decoded = []
    load = checkpoint.decode.cpu_weights

    def record(archive):
        result = load(archive)
        decoded.append(ref(result["tok_emb.weight"]))
        return result

    monkeypatch.setattr(checkpoint.decode, "cpu_weights", record)
    rng = torch.get_rng_state()
    with projection_client(lab.data_dir) as client:
        denied = start(client, [{**choice, "confirm_private": False} for choice in choices])
        refusal = wait_for(client, denied)
        assert refusal["phase"] == "failed" and refusal["error"]["code"] == "private_training_data"
        assert "dock" not in str(refusal).lower() and not decoded

        body = start(client, choices)
        result = wait_for(client, body)
        assert result["phase"] == "ready", result
        receipt = result["receipt"]
        assert [frame["source"]["step"] for frame in receipt["frames"]] == [0, 2, 3]
        assert [frame["source"]["revision"] for frame in receipt["frames"]] == [s["expected_revision"] for s in choices]
        assert [frame["source"]["format"] for frame in receipt["frames"]] == ["checkpoint", "snapshot", "checkpoint"]
        assert receipt["tokeniser"] == {"id": tokeniser, "type": "char",
                                       "sha256": sha256(saved[0]["tokeniser_bytes"]).hexdigest()}
        labels = receipt["pieces"]
        assert labels[0]["kind"] == "unknown"
        assert any(piece["text"] == "�" and piece["kind"] == "piece" for piece in labels)

        mean = native[0].mean(axis=0)
        _, _, vt = np.linalg.svd(native[0] - mean, full_matrices=False)
        axes = vt[:3].copy()
        for axis in axes:
            if axis[np.argmax(abs(axis))] < 0:
                axis *= -1
        for frame, values in zip(receipt["frames"], native, strict=True):
            expected = (values - mean) @ axes.T
            np.testing.assert_allclose(frame["coordinates"], expected, atol=1e-12)
        token_id = next(item["id"] for item in labels if item["text"] == " ")
        result = client.post(f"{base}/token", json={**body, "token_id": token_id, "steps": [2, 3]})
        assert result.status_code == 200, result.text
        for arm, values in zip(result.json()["frames"], native[1:], strict=True):
            assert arm["row"] == values[token_id].tolist()
            normalized = values / np.linalg.norm(values, axis=1)[:, None]
            scores = normalized @ normalized[token_id]
            expected = sorted((id_ for id_ in range(len(values)) if id_ != token_id), key=lambda id_: (-scores[id_], id_))[:12]
            assert [entry["token_id"] for entry in arm["neighbours"]] == expected
        assert client.post(f"{base}/export", json=body).json() == receipt
        assert len(decoded) == 3 and all(tensor() is None for tensor in decoded)

        # Replace the original descriptor with byte-identical content. A cached claim still refuses it.
        replacement = paths[1].with_suffix(".replacement")
        shutil.copyfile(paths[1], replacement)
        os.replace(replacement, paths[1])
        failure = client.post(f"{base}/verify", json=body)
        assert failure.status_code == 409 and failure.json()["error"]["code"] == "checkpoint_changed"
        assert "step 2" in failure.json()["error"]["message"].lower()
        assert client.post(f"{base}/status", json=body).status_code == 404

    assert torch.equal(torch.get_rng_state(), rng)
    assert [sha256(path.read_bytes()).digest() for path in paths] == digests


def test_real_budget_guard_precedes_cpu_decode(lab, monkeypatch):
    run_id, _ = authored_run(lab)
    choices = pinned_sources(lab, run_id, (0,))
    monkeypatch.setattr(maths, "MAX_WIDTH", 8)
    monkeypatch.setattr(checkpoint.decode, "cpu_weights", lambda *_: pytest.fail("decoded an over-budget table"))
    with projection_client(lab.data_dir) as client:
        refusal = wait_for(client, start(client, choices))
        assert refusal["phase"] == "failed"
        assert refusal["error"]["code"] == "projection_budget" and refusal["error"]["step"] == 0


@pytest.mark.parametrize(("placement", "offline_code"), [("named", "location_offline"), ("archive", "archive_not_connected")])
def test_real_claims_respect_named_and_archived_offline_storage(lab, tmp_path, placement, offline_code):
    disk = tmp_path / "external"
    if placement == "named":
        run_id, _ = authored_run(lab, checkpoint_location_id=location(lab, disk))
    else:
        run_id, _ = authored_run(lab)
        disk.mkdir()
        assert lab.client.put("/api/settings", json={"archive_dir": str(disk)}).status_code == 200
        transfer(lab, run_id, "archive")
    choices = pinned_sources(lab, run_id, (0, 2))
    with projection_client(lab.data_dir) as client:
        claim = start(client, choices)
        ready = wait_for(client, claim)
        assert ready["phase"] == "ready", ready
        disk.rename(tmp_path / "unplugged")
        reply = client.post(f"{base}/export", json=claim)
        assert reply.status_code == 409, reply.text
        assert reply.json()["error"]["code"] == offline_code
        assert str(tmp_path) not in reply.text and "Bookshelf" not in reply.text
        assert client.post(f"{base}/verify", json=claim).status_code == 404


def test_real_bpe_observation_preserves_partial_byte_and_control_labels(lab):
    run_id, _ = authored_run(lab, tokeniser_type="bpe")
    [pin] = pinned_sources(lab, run_id, (0,))
    provider = CheckedEmbeddingProvider(lab.data_dir)
    observed = provider.read(ExactSource.model_validate(pin), include_pieces=True, check_stop=lambda: None)
    assert observed.pieces is not None
    assert len(observed.pieces) == observed.table.vocabulary
    assert (observed.pieces[0].text, observed.pieces[0].kind, observed.pieces[0].bytes_hex) == ("\0", "piece", "00")
    assert (observed.pieces[255].text, observed.pieces[255].kind, observed.pieces[255].bytes_hex) == ("�", "partial_utf8", "ff")
    provider.verify((observed,), confirm_private=False)
    with pytest.raises(LabError, match="confirmation"):
        provider.verify((observed,), confirm_private=True)


def test_shared_delayed_claim_errors_hide_storage_path_through_provider(lab, monkeypatch):
    run_id, _ = authored_run(lab)
    [pin] = pinned_sources(lab, run_id, (0,))
    provider = CheckedEmbeddingProvider(lab.data_dir)
    stop = lambda: None
    observed = provider.read(ExactSource.model_validate(pin), include_pieces=False, check_stop=stop)

    def refusal(*_):
        raise LabError("location_offline", "Private directory /hidden/path", "Secret host", 409)

    monkeypatch.setattr(storage, "require_idle", refusal)
    with pytest.raises(LabError) as caught:
        provider.verify((observed,), confirm_private=False)
    assert caught.value.code == "location_offline" and caught.value.step == 0
    assert "/hidden" not in str(caught.value) and "Secret host" not in caught.value.hint


def test_registered_routes_block_reset_during_read_and_revoke_ready_on_reset(lab, monkeypatch):
    run_id, _ = authored_run(lab)
    choices = pinned_sources(lab, run_id, (0,))
    jobs = lab.app.state.projection_jobs
    provider = jobs._provider
    read = provider.read
    entered, release = Event(), Event()

    def gated(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return read(*args, **kwargs)

    monkeypatch.setattr(provider, "read", gated)
    preview = lab.client.get("/api/settings/reset-preview")
    assert preview.status_code == 200, preview.text
    body = start(lab.client, choices)
    try:
        assert entered.wait(2)
        refused = lab.client.post("/api/settings/reset", json={"token": preview.json()["token"], "confirmation": preview.json()["confirmation"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "reset_busy"
    finally:
        release.set()
    assert wait_for(lab.client, body)["phase"] == "ready"
    preview = lab.client.get("/api/settings/reset-preview")
    assert preview.status_code == 200, preview.text
    reply = lab.client.post("/api/settings/reset", json={"token": preview.json()["token"], "confirmation": preview.json()["confirmation"]})
    assert reply.status_code == 200, reply.text
    assert lab.client.post(f"{base}/status", json=body).status_code == 404



def test_real_ready_encoding_refuses_saved_revision_replaced_before_final_claim(lab, monkeypatch):
    run_id, _ = authored_run(lab)
    choices = pinned_sources(lab, run_id, (0, 2))
    body = start(lab.client, choices, reference=2)
    assert wait_for(lab.client, body)["phase"] == "ready"
    encode = ReadyProjection.model_dump_json
    encoded, publish = Event(), Event()

    def hold_encoding(self, *args, **kwargs):
        value = encode(self, *args, **kwargs)
        encoded.set()
        assert publish.wait(3)
        return value

    monkeypatch.setattr(ReadyProjection, "model_dump_json", hold_encoding)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(lab.client.post, f"{base}/status", json=body)
        try:
            assert encoded.wait(1), "response encoding escaped the claim"
            path = lab.data_dir / "runs" / run_id / "snapshots" / "step_2.pt"
            replacement = path.with_suffix(".replacement")
            shutil.copyfile(path, replacement)
            os.replace(replacement, path)
        finally:
            publish.set()
        reply = pending.result(3)
    assert reply.status_code == 409 and "coordinates" not in reply.text
    assert reply.json()["error"]["code"] == "checkpoint_changed"
    assert reply.json()["error"]["step"] == 2
    assert lab.client.post(f"{base}/status", json=body).status_code == 404


def test_disappeared_run_before_first_read_keeps_safe_missing_run_outcome(lab):
    run_id, _ = authored_run(lab)
    choices = pinned_sources(lab, run_id, (0,))
    deleted = delete_item(lab.client, "run", run_id)
    assert deleted.status_code == 200, deleted.text
    error = wait_for(lab.client, start(lab.client, choices))["error"]
    assert error["code"] == "run_not_found" and error["step"] == 0
    assert isinstance(error["hint"], str) and str(lab.data_dir) not in str(error)


def test_pending_archive_transfer_refuses_ready_claim_with_safe_storage_outcome(lab, tmp_path, monkeypatch):
    run_id, _ = authored_run(lab)
    archive = tmp_path / "projection-archive"
    archive.mkdir()
    assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
    body = start(lab.client, pinned_sources(lab, run_id, (0, 2)))
    assert wait_for(lab.client, body)["phase"] == "ready"
    entered, release = Event(), Event()
    copy = storage._copy

    def hold_copy(*args):
        entered.set()
        assert release.wait(3)
        return copy(*args)

    monkeypatch.setattr(storage, "_copy", hold_copy)
    events = record_events(lab.app.state.bus)
    assert lab.client.post(f"/api/runs/{run_id}/archive").status_code == 202
    try:
        assert entered.wait(2)
        refused = lab.client.post(f"{base}/verify", json=body)
        assert refused.status_code == 409, refused.text
        error = refused.json()["error"]
        assert error["code"] == "storage_busy" and error["step"] == 0
        assert isinstance(error["hint"], str) and str(tmp_path) not in refused.text
    finally:
        release.set()
    wait_for_value(lambda: any(event["type"] == "storage.progress" and event["status"] == "done" for event in events))
