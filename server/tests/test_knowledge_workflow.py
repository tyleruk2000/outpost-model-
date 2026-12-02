"""Frozen search evidence is the sole source for model prompts and saved answers."""
import time

import pytest

from modellab.errors import LabError
from modellab.knowledge.generation_types import PromptRequest, CompareRequest
from modellab.knowledge.retrieval import search_snapshot
from modellab.knowledge.retrieval_types import SearchInput, SearchReceipt
from modellab.knowledge.types import PreviewRequest
from test_knowledge_sources import DATASET_ID, saved_dataset


@pytest.fixture
def evidence(lab):
    from modellab.knowledge.generation_types import Comparison
    saved_dataset(lab.data_dir, [("notes", 0, "Falcon has 3 servers.")], [("notes", 21, "The bridge is violet.")])
    service = lab.app.state.knowledge
    service.store.register("searches", SearchReceipt)
    service.store.register("comparisons", Comparison)
    snapshot = service.preview(PreviewRequest(dataset_id=DATASET_ID))
    service.store.save("snapshots", snapshot)
    receipt = search_snapshot(lab.data_dir, snapshot, SearchInput(snapshot_id=snapshot.id,
                              question="How many servers?", retrieval={"kind": "bm25"}),
                              check_stop=lambda: None, progress=lambda *args: None)
    service.store.save("searches", receipt)
    return service, snapshot, receipt


class Provider:
    def __init__(self):
        self.calls = []
    def describe(self, model, digest, **kwargs):
        return {"kind": "ollama", "model": model, "digest": digest, "version": "test", "capabilities": ["completion"]}
    def generate(self, model, digest, messages, settings, *, on_piece, **kwargs):
        self.calls.append(messages)
        on_piece({"content": "Three [1].", "thinking": ""})
        return {"output": "Three [1].", "thinking": "", "payload": __import__("modellab.knowledge.ollama", fromlist=["chat_payload"]).chat_payload(model, messages, settings, self.describe(model, digest)),
                "identity": self.describe(model, digest), "metrics": {}, "done_reason": "stop",
                "context": {"fit": "unverified"}}


def request(receipt, **extra):
    return PromptRequest(search_id=receipt.id, selected_chunk_ids=receipt.selected_chunk_ids,
                         model={"kind": "ollama", "model": "local:small", "digest": "a" * 64}, **extra)


def wait(service, job):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        state = service.status(job.id)
        if state.state not in ("running", "stopping") and not service.busy():
            return state
        time.sleep(.005)
    raise AssertionError("job did not terminate")


def test_preview_uses_saved_text_and_compare_reopens_without_rerun(evidence):
    from modellab.knowledge.workflow import prompt_preview, compare_work, cancelled_comparison
    service, snapshot, receipt = evidence
    provider = Provider()
    body = request(receipt)
    preview = prompt_preview(service, provider, body)
    assert not provider.calls
    assert preview["snapshot_id"] == snapshot.id and preview["weights_change"] is False
    assert "Falcon has 3 servers." in preview["arms"][1]["text"]
    assert preview["arms"][1]["context"]["fit"] == "unverified"
    approved = CompareRequest(**body.model_dump(), expected_prompt_digest=preview["digest"])
    job = service.submit("compare", lambda control: compare_work(service, provider, approved, control),
                         cancelled=cancelled_comparison)
    state = wait(service, job)
    assert state.state == "complete", state
    saved = service.store.load("comparisons", state.result_id)
    assert len(saved.arms) == 2 and len(provider.calls) == 2
    assert saved.arms[1]["output"] == "Three [1]."
    assert saved.arms[1]["markers"]["valid"][0]["chunk_id"] == receipt.selected_chunk_ids[0]
    assert service.store.load("comparisons", saved.id) == saved
    assert len(provider.calls) == 2


def test_ineligible_or_duplicate_selection_and_changed_preview_rejected(evidence):
    from modellab.knowledge.workflow import prompt_preview, compare_work
    service, snapshot, receipt = evidence
    provider = Provider()
    body = request(receipt)
    for ids in [("f" * 32,), receipt.selected_chunk_ids * 2]:
        with pytest.raises(LabError) as caught:
            prompt_preview(service, provider, body.model_copy(update={"selected_chunk_ids": ids}))
        assert caught.value.code == "knowledge_selection_invalid"
    job = service.submit("compare", lambda control: compare_work(service, provider,
                         CompareRequest(**body.model_dump(), expected_prompt_digest="0" * 64), control))
    state = wait(service, job)
    assert state.state == "failed" and not provider.calls


def test_partial_generation_is_saved_as_cancelled_never_complete(evidence):
    from modellab.knowledge.workflow import prompt_preview, compare_work, cancelled_comparison
    from modellab.knowledge.service import WorkStopped
    service, _, receipt = evidence
    class StoppingProvider(Provider):
        def generate(self, *args, on_piece, **kwargs):
            on_piece({"content": "Partial", "thinking": ""})
            raise WorkStopped()
    provider = StoppingProvider()
    body = request(receipt)
    preview = prompt_preview(service, provider, body)
    job = service.submit("compare", lambda control: compare_work(service, provider,
                         CompareRequest(**body.model_dump(), expected_prompt_digest=preview["digest"]), control),
                         cancelled=cancelled_comparison)
    state = wait(service, job)
    assert state.state == "cancelled" and state.result_id
    saved = service.store.load("comparisons", state.result_id)
    assert saved.arms[0]["output"] == "Partial"
    assert saved.arms[0]["state"] == "cancelled"
    assert saved.arms[0]["identity_verified_after"] is False


@pytest.mark.parametrize("failed_writes", [1, 2])
def test_cancelled_partial_reply_survives_one_failed_publication(evidence, monkeypatch, failed_writes):
    from contextlib import contextmanager
    from modellab.knowledge.workflow import prompt_preview, compare_work, cancelled_comparison
    service, _, receipt = evidence
    class StoppedProvider(Provider):
        def generate(self, *args, on_piece, **kwargs):
            self.calls.append("once")
            on_piece({"content": "Partial", "thinking": ""})
            assert service.cancel(service._active.status.id).state == "stopping"
            raise LabError("knowledge_ollama_stopped", "Stopped", status=409)
    provider = StoppedProvider()
    body = request(receipt)
    preview = prompt_preview(service, provider, body)
    stage = service.store.stage
    failures = []
    @contextmanager
    def fail_once(collection, result):
        if collection == "comparisons" and result.state == "cancelled" and len(failures) < failed_writes:
            failures.append(result)
            raise OSError("one-off disk failure")
        with stage(collection, result) as commit:
            yield commit
    monkeypatch.setattr(service.store, "stage", fail_once)
    job = service.submit("compare", lambda control: compare_work(service, provider,
                         CompareRequest(**body.model_dump(), expected_prompt_digest=preview["digest"]), control),
                         cancelled=cancelled_comparison)
    state = wait(service, job)
    assert state.state == "cancelled" and state.result_id
    saved = service.store.load("comparisons", state.result_id)
    assert saved.state == "cancelled"
    if failed_writes == 1:
        assert saved.arms[0]["output"] == "Partial"
    else:
        assert saved.arms == ()
        assert saved.error.code == "knowledge_stopped"
    assert provider.calls == ["once"]
    assert len(failures) == failed_writes


def test_public_flow_has_no_implicit_connection_and_pins_the_preview(lab, evidence):
    service, snapshot, receipt = evidence
    provider = Provider()
    lab.app.state.knowledge_ollama = provider
    response = lab.client.post("/api/knowledge/search", json={"snapshot_id": snapshot.id,
                "question": "servers", "retrieval": {"kind": "bm25"}})
    assert response.status_code == 202, response.text
    from modellab.knowledge.types import JobStatus
    state = wait(service, JobStatus.model_validate_json(response.content))
    assert state.state == "complete" and not provider.calls
    body = request(receipt)
    response = lab.client.post("/api/knowledge/prompt-preview", json=body.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    assert not provider.calls
    compared = lab.client.post("/api/knowledge/compare", json={**body.model_dump(mode="json"),
                               "expected_prompt_digest": response.json()["digest"]})
    assert compared.status_code == 202, compared.text
    state = wait(service, JobStatus.model_validate_json(compared.content))
    assert state.state == "complete"
    opened = lab.client.get(f"/api/knowledge/comparisons/{state.result_id}")
    assert opened.status_code == 200 and len(provider.calls) == 2
    assert lab.client.post(f"/api/knowledge/comparisons/{state.result_id}/export", json={}).status_code == 403


def test_real_native_model_public_path_keeps_exact_question_passage_and_answer(lab, evidence):
    from test_model_targets import make_run
    from modellab.knowledge.types import JobStatus
    service, snapshot, receipt = evidence
    text = ("Falcon has 3 servers. How many servers? Use references if present. "
            "Say when unknown. Cite [1]. Q: A: abcdefghijklmnopqrstuvwxyz\n") * 50
    run, *_ = make_run(lab, texts=(text, text), private=True,
                       config={"block_size": 256, "batch_size": 2, "n_embd": 16})
    pinned = lab.client.post("/api/knowledge/models/pin", json={"kind": "native", "run_id": run,
                             "step": 3, "confirm_private": True})
    assert pinned.status_code == 200, pinned.text
    body = {"search_id": receipt.id, "selected_chunk_ids": list(receipt.selected_chunk_ids),
            "model": {"kind": "native", "run_id": run, "step": 3, "expected_revision": pinned.json()["revision"]},
            "generation": {"max_new_tokens": 4}, "confirm_private": True}
    previewed = lab.client.post("/api/knowledge/prompt-preview", json=body)
    assert previewed.status_code == 200, previewed.text
    preview = previewed.json()
    assert "Falcon has 3 servers." in preview["arms"][1]["text"]
    job = lab.client.post("/api/knowledge/compare", json={**body, "expected_prompt_digest": preview["digest"]})
    assert job.status_code == 202, job.text
    state = wait(service, JobStatus.model_validate_json(job.content))
    assert state.state == "complete", state
    result = lab.client.get(f"/api/knowledge/comparisons/{state.result_id}").json()
    assert result["preview"] == preview
    assert all(len(arm["output_ids"]) == len(arm["events"]) == 4 for arm in result["arms"])
    assert all(arm["output"] == arm["events"][-1]["output_so_far"] for arm in result["arms"])
    assert not list((lab.data_dir / "knowledge_bases" / "comparisons").glob(".pending-*"))


def test_expiry_during_publication_keeps_actual_completed_arms(evidence, monkeypatch):
    from contextlib import contextmanager
    from modellab.knowledge.workflow import prompt_preview, compare_work, expired_comparison
    service, _, receipt = evidence
    body = request(receipt)
    provider = Provider()
    preview = prompt_preview(service, provider, body)
    stage = service.store.stage
    @contextmanager
    def delayed(collection, result):
        with stage(collection, result) as commit:
            if collection == "comparisons" and result.state == "complete":
                service._active.deadline = time.monotonic() - 1
            yield commit
    monkeypatch.setattr(service.store, "stage", delayed)
    job = service.submit("compare", lambda control: compare_work(service, provider,
                         CompareRequest(**body.model_dump(), expected_prompt_digest=preview["digest"]), control),
                         expired=expired_comparison)
    state = wait(service, job)
    assert state.state == "failed" and state.result_id
    saved = service.store.load("comparisons", state.result_id)
    assert len(saved.arms) == 2 and saved.arms[1]["output"] == "Three [1]."
    assert saved.error.code == "knowledge_work_deadline"


def test_blank_question_is_refused_before_any_model_metadata_request(evidence):
    from modellab.knowledge.workflow import prompt_preview
    service, snapshot, _ = evidence
    receipt = search_snapshot(service.data_dir, snapshot, SearchInput(snapshot_id=snapshot.id,
                              question="   ", retrieval={"kind": "bm25"}), lambda: None, lambda *args: None)
    service.store.save("searches", receipt)
    class NoContact(Provider):
        def describe(self, *args, **kwargs):
            pytest.fail("Blank question contacted provider")
    with pytest.raises(LabError) as caught:
        prompt_preview(service, NoContact(), request(receipt, mode="model_only"))
    assert caught.value.code == "knowledge_question"
