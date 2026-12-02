"""Reproduce the changed-note experiment with real local fixtures and a saved native GPT."""
import hashlib
from pathlib import Path

from modellab.knowledge.types import JobStatus
from modellab.training.runs import RunStore
from test_knowledge_workflow import wait
from test_model_targets import make_run

FIXTURES = Path(__file__).resolve().parents[2] / "examples" / "changed_note"
QUESTION = "How many servers does Falcon have?"


def test_real_control_stale_refresh_deletion_and_read_only_reopen(lab):
    client = lab.client
    service = lab.app.state.knowledge
    base = "/api/knowledge"
    # Give the tokeniser both digits and the full experiment alphabet.
    # These are training characters, with no statement of the answer in the corpus.
    training = ("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789.:?[]\n" * 40,)
    run_id, *_ = make_run(lab, texts=training, config={"block_size": 256, "batch_size": 2})
    checkpoint = RunStore(lab.data_dir).checkpoint_path(run_id, 3)
    original_hash = hashlib.sha256(checkpoint.read_bytes()).digest()
    pinned = client.post(base+"/models/pin", json={"kind":"native", "run_id":run_id, "step":3})
    assert pinned.status_code == 200
    model = {"kind":"native", "run_id":run_id, "step":3, "expected_revision":pinned.json()["revision"]}

    def work(action, body):
        response = client.post(base+"/"+action, json=body)
        assert response.status_code == 202, response.text
        return wait(service, JobStatus.model_validate_json(response.content))

    def read(collection, identifier):
        response = client.get(f"{base}/{collection}/{identifier}")
        assert response.status_code == 200
        return response.json()

    def draft(edition):
        paths = [FIXTURES/"Garden.txt"]
        if edition != "removed":
            paths.insert(0, FIXTURES/edition/"Falcon.txt")
        imported = client.post("/api/datasets", json={"name":"Practice "+edition, "private":False,
            "sources":[{"type":"text", "title":p.name, "text":p.read_text()} for p in paths]})
        assert imported.status_code == 200 and imported.json()["status"] == "ready"
        body = {"dataset_id":imported.json()["id"], "recipe":{"size":600, "overlap":80}}
        response = client.post(base+"/preview", json=body)
        assert response.status_code == 200
        return {**body, "expected_digest":response.json()["digest"]}

    def publish(body):
        job = work("prepare",body)
        assert job.state == "complete" and job.finished_at
        item = read("snapshots",job.result_id)
        assert item["digest"] == body["expected_digest"]
        return item

    def search(snapshot):
        job = work("search", {"snapshot_id":snapshot["id"],"question":QUESTION,"retrieval":{"kind":"bm25"},"top_k":2})
        assert job.state == "complete"
        item = read("searches",job.result_id)
        assert item["snapshot_digest"] == snapshot["digest"] and item["snapshot_id"] == snapshot["id"]
        return item

    def answer(receipt, fact):
        body = {"search_id":receipt["id"], "selected_chunk_ids":receipt["selected_chunk_ids"], "model":model,
                "generation":{"max_new_tokens":8,"temperature":0,"seed":0}, "confirm_private":True}
        response = client.post(base+"/prompt-preview",json=body)
        assert response.status_code == 200, response.text
        preview = response.json()
        assert preview["weights_change"] is False and preview["model"] == model
        assert fact in preview["arms"][1]["first_window_decoded_input"]
        assert fact not in preview["arms"][0]["first_window_decoded_input"]
        job = work("compare",{**body,"expected_prompt_digest":preview["digest"]})
        assert job.state == "complete"
        item = read("comparisons",job.result_id)
        assert item["preview"] == preview
        assert all(arm["output"] == arm["events"][-1]["output_so_far"] and arm["identity_verified_after"]
                   for arm in item["arms"])
        assert all(len(arm["output_ids"]) == 8 for arm in item["arms"])
        return item

    original = publish(draft("original"))
    baseline = answer(search(original), "Falcon has 3 servers.")
    edited = draft("revised")
    failure = work("prepare", {**edited,"expected_digest":"f"*64})
    assert failure.state == "failed" and failure.result_id is None
    stale = answer(search(original), "Falcon has 3 servers.")
    refreshed = publish(edited)
    result = answer(search(refreshed), "Falcon has 5 servers.")
    assert stale["search_id"] != baseline["search_id"] and stale["snapshot_id"] == original["id"]
    assert result["snapshot_id"] != stale["snapshot_id"]
    assert result["preview"]["arms"][0]["ids"] == stale["preview"]["arms"][0]["ids"]
    assert result["preview"]["arms"][1]["ids"] != stale["preview"]["arms"][1]["ids"]
    empty = search(publish(draft("removed")))
    assert empty["no_match_reason"] == "no_matching_terms" and not empty["selected_chunk_ids"]
    assert read("comparisons",baseline["id"]) == baseline and read("snapshots",original["id"]) == original
    assert hashlib.sha256(checkpoint.read_bytes()).digest() == original_hash
    for name, record in [("original",baseline),("stale",stale),("refreshed",result)]:
        print(name, record["snapshot_id"], [(arm["name"], arm["output"]) for arm in record["arms"]])
