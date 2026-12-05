"""Encoder and MiniLM saved steps hold a copy of their corpus text: a scratch encoder's
file keeps `bundle_jsonl` (training/embedding_saved.py) and a MiniLM step keeps
`input.bundle.jsonl` (examples/embeddings/minilm/saved.py). This file lists every way
that text, or a private corpus, can leave the lab's data folder or reach a reader, and
checks what each one does with a private run or corpus:

- MiniLM inspect, evaluate, export and ONNX compare: refused until confirmed.
- Scratch encoder inspection and the shared /api/inspect: refused until confirmed.
- Tensor inspection (/api/runs/{id}/model-state): refused for these kinds.
- Chat and the OpenAI-compatible API: never open them (neither kind generates).
- Dataset export zip and pair-bundle JSONL export: refused until confirmed.
- Archive: copies the saved steps to the owner's chosen archive folder with no
  confirmation, by design; the Storage page states that the steps hold the private text.
"""
from types import SimpleNamespace

import pytest

from modellab.kinds import registry
from modellab.openai.routes import _generates
from test_embedding_training import _private_authored, receive, scratch, settled, start

SHA = "0" * 64


@pytest.fixture
def private_encoder(lab):
    bundle_id = _private_authored(lab)
    run_id = start(lab, bundle_id, steps=1)["id"]
    settled(lab, run_id)
    return bundle_id, run_id


def test_the_chat_apis_never_open_an_encoder_or_minilm_checkpoint():
    registry.register_builtin()
    for kind in ("embedding", "minilm"):
        assert "generate" not in registry.get(kind).capabilities
        assert _generates(SimpleNamespace(kind=kind)) is False


@pytest.mark.parametrize(("path", "body"), [
    ("/api/embeddings/minilm/runs/{run}/steps/1/inspect", {"text": "pump"}),
    ("/api/embeddings/minilm/runs/{run}/steps/1/evaluate", {}),
    ("/api/embeddings/minilm/runs/{run}/steps/1/export", {}),
    ("/api/embeddings/minilm/onnx/runs/{run}/steps/1/compare", {}),
])
def test_every_minilm_saved_step_exit_needs_confirmation_before_reading(lab, monkeypatch, path, body):
    from modellab.embeddings import minilm_routes

    run = SimpleNamespace(id="a1b2c3d4e5f6", kind="minilm")
    evidence = SimpleNamespace(private=True)
    monkeypatch.setattr(minilm_routes, "_known_run", lambda request, run_id: (None, run, None, evidence))
    monkeypatch.setattr(minilm_routes, "require_full_checkpoint", lambda run, step: None)

    def opened(*args, **kwargs):
        pytest.fail("A private MiniLM step was read before confirmation.")

    monkeypatch.setattr(minilm_routes, "checkpoint_receipt", opened)
    response = lab.client.post(path.format(run=run.id), json={"expected_revision": SHA, **body})
    assert (response.status_code, response.json()["error"]["code"]) == (403, "minilm_private")


def test_scratch_encoder_and_tensor_inspection_refuse_a_private_encoder(lab, private_encoder):
    _, run_id = private_encoder
    options = {"step": 0, "input": {"kind": "query", "id": "replay-observations"}}
    assert receive(scratch(lab, run_id, "inspect", **options), 409)["error"]["code"] == "embedding_private_confirmation"
    assert receive(lab.client.post("/api/inspect", json={
        "run_id": run_id, "step": 0, "text": "pump", "parts": ["attention_layer"],
    }), 409)["error"]["code"] == "embedding_private_confirmation"
    state = lab.client.post(f"/api/runs/{run_id}/model-state", json={"step": 0})
    assert (state.status_code, state.json()["error"]["code"]) == (409, "model_state_unsupported")


def test_the_openai_api_does_not_offer_or_open_a_private_encoder(lab, private_encoder):
    _, run_id = private_encoder
    receive(lab.client.put("/api/settings", json={"openai_api": True}))
    listed = {model["id"] for model in receive(lab.client.get("/v1/models"))["data"]}
    assert f"lab-{run_id}" not in listed
    reply = lab.client.post("/v1/chat/completions", json={
        "model": f"lab-{run_id}", "messages": [{"role": "user", "content": "hello"}]})
    assert reply.status_code == 404 and "does not write text" in reply.text


def test_the_corpus_exports_refuse_a_private_corpus(lab, private_encoder):
    bundle_id, _ = private_encoder
    refused = lab.client.post(f"/api/embeddings/bundles/{bundle_id}/export", json={})
    assert (refused.status_code, refused.json()["error"]["code"]) == (409, "embedding_export_confirmation")
    dataset = receive(lab.client.post("/api/datasets", json={"name": "Diary", "private": True}))
    zipped = lab.client.post(f"/api/datasets/{dataset['id']}/export", json={})
    assert (zipped.status_code, zipped.json()["error"]["code"]) == (409, "private_dataset")


def test_archive_copies_a_private_encoder_without_confirmation_and_says_so(lab, private_encoder, tmp_path):
    from test_storage_runs import transfer

    _, run_id = private_encoder
    archive = tmp_path / "private-archive"
    archive.mkdir()
    receive(lab.client.put("/api/settings", json={"archive_dir": str(archive)}))
    item = next(item for item in receive(lab.client.get("/api/storage"))["items"] if item["id"] == run_id)
    assert (item["private"], item["saved_steps_hold_text"]) == (True, True)
    transfer(lab, run_id, "archive")  # no confirm_private: the owner chose this folder
    copied = [path for path in archive.rglob("*") if path.is_file() and run_id in str(path)]
    assert copied
    item = next(item for item in receive(lab.client.get("/api/storage"))["items"] if item["id"] == run_id)
    assert item["archived"] is True and item["private"] is True


def test_storage_reports_privacy_per_kind():
    from modellab.storage_routes import saved_steps_privacy
    from modellab.training.embedding_input import INPUT_EVIDENCE

    assert saved_steps_privacy("embedding", {INPUT_EVIDENCE: {"private": False}}) == {
        "private": False, "saved_steps_hold_text": True}
    assert saved_steps_privacy("embedding", {}) == {"private": None, "saved_steps_hold_text": True}
    assert saved_steps_privacy("minilm", {"not": "a record"}) == {"private": None, "saved_steps_hold_text": True}
    assert saved_steps_privacy("gpt", {"trained_on": {"dataset_private": True}}) == {
        "private": True, "saved_steps_hold_text": False}
    assert saved_steps_privacy("gpt", {"trained_on": {"dataset_private": False}})["private"] is False
