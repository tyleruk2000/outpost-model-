"""The public practice stays explicit and binds stored attempts to one fixture."""
import json


ROOT = "/api/knowledge/practice"


def test_retrieval_posts_fixed_cases_and_reopens_without_a_provider(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", str(lab.data_dir / "missing"))
    cases = lab.client.get(ROOT)
    assert cases.status_code == 200
    assert len(cases.json()["cases"]) == 7
    assert not (lab.data_dir / "knowledge_bases" / "practice").exists()
    injected = lab.client.post(ROOT + "/search", json={"case_id": "follow-up", "question": "An arbitrary private note."})
    assert injected.status_code == 422
    got = lab.client.post(ROOT + "/search", json={"case_id": "follow-up"})
    assert got.status_code == 200
    search = got.json()
    assert search["kind"] == "search"
    assert search["evidence"]["search"]["original"]["branches"]["bm25"]["state"] == "complete"
    assert search["evidence"]["search"]["original"]["branches"]["minilm"]["state"] == "unavailable"
    assert not search["evidence"]["search"]["context_ids"]
    restored = lab.client.get(ROOT + "/saved/" + search["id"])
    assert restored.json() == search
    failure = lab.client.post(ROOT + "/search", json={"case_id": "unknown"})
    assert failure.status_code == 404
    directory = lab.data_dir / "knowledge_bases" / "practice"
    path = directory / (search["id"] + ".json")
    altered = json.loads(path.read_bytes())
    altered["evidence"]["search"]["case"]["question"] = "Changed"
    path.write_text(json.dumps(altered))
    assert lab.client.get(ROOT + "/saved/" + search["id"]).status_code == 409


def test_ambiguous_case_requests_no_generation(lab):
    result = lab.client.post(ROOT + "/search", json={"case_id": "ambiguous"}).json()
    assert result["evidence"]["search"]["rewrite"]["status"] == "needs_subject"
    reply = lab.client.post(ROOT + "/preview", json={"search_id": result["id"]})
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "practice_needs_subject"


def test_recorded_example_keeps_actual_failure_and_never_creates_a_local_attempt(lab):
    response = lab.client.get(ROOT + "/example")
    assert response.status_code == 200
    report = response.json()
    assert report["source_sha256"] == "46774cc14446f8680adc8bef5b528f92317ebd0957a9860b24d22564c8aa9252"
    by_case = {row["search"]["case"]["id"]: row for row in report["observations"]}
    observed = by_case["paraphrase"]
    arms = {row["name"]: row for row in observed["answers"]["arms"]}
    assert arms["fused_context"]["contains_supporting_input"] and arms["fused_context"]["cited_supporting_ids"]
    assert not arms["retrieved"]["contains_supporting_input"]
    assert arms["retrieved"]["assessment"]["correctness"] == "abstained"
    assert by_case["ambiguous"]["answers"]["state"] == "unavailable"
    assert "endpoint" not in observed["answers"]["preview"]["identity"]
    assert not (lab.data_dir / "knowledge_bases" / "practice").exists()
