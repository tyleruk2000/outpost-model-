"""The isolated base encoder follows the ordinary bounded Knowledge search lifecycle."""

import math
import os
import sys
import time
from pathlib import Path

import pytest

from modellab.knowledge.types import PreviewRequest
from test_knowledge_jobs import finish
from test_knowledge_retrieval import _saved_encoder
from test_knowledge_sources import DATASET_ID, saved_dataset


def _snapshot(lab):
    title = "Falcon operations"
    note = "Falcon has three servers."
    original = saved_dataset(
        lab.data_dir, [(title, 0, note), ("Owl", 0, "An owl hides in a tree."), ("Duplicate", 0, note)],
        [(title, len(note), "The rack is yellow."), ("Owl", 23, ""), ("Duplicate", len(note), "")],
    )
    assert original.is_dir()
    service = lab.app.state.knowledge
    return service.store.save("snapshots", service.preview(PreviewRequest(dataset_id=DATASET_ID)))


def _run(lab, snapshot, method, question="How many machines are in the Falcon fleet?"):
    start = lab.client.post("/api/knowledge/search", json={
        "snapshot_id": snapshot.id, "question": question, "retrieval": method, "top_k": 2,
    })
    assert start.status_code == 202, start.text
    return finish(lab, start.json()["id"])


def test_missing_runtime_is_explicit_and_does_not_publish(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", str(tmp_path / "missing-python"))
    snapshot = _snapshot(lab)
    setup = lab.client.get("/api/knowledge/minilm/setup")
    assert setup.status_code == 200
    assert setup.json()["runtime_present"] is False
    assert setup.json()["licence"] == "Apache-2.0"
    assert setup.json()["total_bytes"] > 90_000_000
    job = _run(lab, snapshot, {"kind": "base_minilm"})
    assert job["state"] == "failed"
    assert job["error"]["code"] == "knowledge_minilm_runtime"
    assert lab.client.get("/api/knowledge").json()["searches"]["items"] == []


@pytest.mark.parametrize("timed_out", [False, True])
def test_worker_is_reaped_on_stop_or_deadline(tmp_path, timed_out):
    from modellab.errors import LabError
    from modellab.knowledge.minilm_process import _exchange

    marker = tmp_path / "pid"
    script = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    class Stopped(Exception):
        pass

    def check_stop():
        if marker.exists() and not timed_out:
            raise Stopped()

    start = time.monotonic()
    with pytest.raises(LabError if timed_out else Stopped):
        _exchange([sys.executable, "-I", "-c", script], b"{}", check_stop, timeout=0.75)
    assert time.monotonic() - start < 3
    pid = int(marker.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.skipif(
    not (os.environ.get("MODELLAB_MINILM_PYTHON") and os.environ.get("MODELLAB_MINILM_ASSETS")),
    reason="requires the explicit pinned isolated runtime and asset fixture",
)
def test_real_three_methods_save_and_reopen_same_immutable_input(lab):
    snapshot = _snapshot(lab)
    run = _saved_encoder(lab)
    pin = lab.client.post("/api/knowledge/models/pin", json={"kind": "scratch_encoder", "run_id": run, "step": 1})
    assert pin.status_code == 200, pin.text
    methods = (
        {"kind": "bm25"},
        {"kind": "scratch_encoder", "run_id": run, "step": 1, "expected_revision": pin.json()["revision"]},
        {"kind": "base_minilm"},
    )
    results = []
    for method in methods:
        job = _run(lab, snapshot, method)
        assert job["state"] == "complete", job
        url = f"/api/knowledge/searches/{job['result_id']}"
        response = lab.client.get(url)
        assert response.status_code == 200, response.text
        assert lab.client.post(url + "/export", json={}).content == response.content
        receipt = response.json()
        assert receipt["snapshot_digest"] == snapshot.digest
        assert {row["chunk_id"] for row in receipt["candidates"]} == {chunk.id for chunk in snapshot.chunks}
        assert receipt["retrieval"]["kind"] == method["kind"]
        results.append(receipt)

    words, scratch, minilm = results
    assert words["question"] == scratch["question"] == minilm["question"]
    assert words["top_k"] == scratch["top_k"] == minilm["top_k"] == 2
    assert scratch["retrieval"]["dimensions"] == 32
    assert minilm["retrieval"]["dimensions"] == 384
    assert minilm["retrieval"]["evidence_version"] == 1
    assert minilm["retrieval"]["asset_sha256"]["model.safetensors"] == (
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
    )
    query = minilm["minilm_query"]
    assert query["pieces"][:4] == ["[CLS]", "how", "many", "machines"]
    assert query["token_ids"][:3] == [101, 2129, 2116]
    assert len(query["coordinates"]) == 384
    assert math.hypot(*query["coordinates"]) == pytest.approx(1.0, abs=1e-6)
    assert minilm["projection"]["source_dimensions"] == 384
    assert minilm["projection_space"]["available_axes"] == 2  # three distinct vectors plus one duplicate
    for row in minilm["candidates"]:
        evidence = row["minilm"]
        passage = evidence["encoding"]
        mean = passage["stretches"][0]["mean"]
        norm = math.hypot(*mean)
        assert len(mean) == 384
        assert passage["stretches"][0]["pooled_norm"] == pytest.approx(norm, rel=1e-6)
        assert passage["coordinates"] == pytest.approx([coordinate / norm for coordinate in mean], abs=1e-6)
        dot = math.fsum(a * b for a, b in zip(query["coordinates"], passage["coordinates"], strict=True))
        assert evidence["dot_product"] == pytest.approx(dot, abs=1e-12)
        assert row["score"] == pytest.approx(dot / (math.hypot(*query["coordinates"]) * math.hypot(*passage["coordinates"])), abs=1e-12)
    duplicates = {chunk.id for chunk in snapshot.chunks if chunk.text == "Falcon has three servers."}
    tied = [row for row in minilm["candidates"] if row["chunk_id"] in duplicates]
    assert len(tied) == 2 and tied[0]["score"] == tied[1]["score"]
    assert tied[0]["chunk_id"] < tied[1]["chunk_id"]
    assert minilm["timings"]["model_load_ms"] > 0
    assert minilm["timings"]["encoding_passages_ms"] > 0


@pytest.mark.skipif(
    not (os.environ.get("MODELLAB_MINILM_PYTHON") and os.environ.get("MODELLAB_MINILM_ASSETS")),
    reason="requires the explicit pinned isolated runtime and asset fixture",
)
def test_real_blank_question_stays_unranked(lab):
    job = _run(lab, _snapshot(lab), {"kind": "base_minilm"}, question="  \n  ")
    assert job["state"] == "complete", job
    saved = lab.client.get(f"/api/knowledge/searches/{job['result_id']}").json()
    assert saved["no_match_reason"] == "empty_query"
    assert saved["minilm_query"]["invalid_reason"] == "empty"
    assert all(row["rank"] is None and row["score"] is None for row in saved["candidates"])


@pytest.mark.skipif(
    not (os.environ.get("MODELLAB_MINILM_PYTHON") and os.environ.get("MODELLAB_MINILM_ASSETS")),
    reason="requires the explicit pinned isolated runtime and asset fixture",
)
def test_over_budget_is_rejected_before_accessing_weights(tmp_path):
    import json
    import shutil

    from modellab.knowledge.minilm_process import _WORKER, _exchange

    base = Path(os.environ["MODELLAB_MINILM_ASSETS"])
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"):
        shutil.copyfile(base / name, tmp_path / name)
    encoded = json.dumps({"question": "Falcon count", "passages": [
        {"id": f"{i:032x}", "text": "." * 1050} for i in range(512)
    ]}).encode()
    raw = _exchange([os.environ["MODELLAB_MINILM_PYTHON"], "-I", "-B", str(_WORKER), str(tmp_path)], encoded, lambda: None)
    assert json.loads(raw) == {"error": "budget"}
