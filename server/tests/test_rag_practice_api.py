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


def test_a_saved_attempt_is_listed_and_deleted_only_after_its_preview(lab):
    first = lab.client.post(ROOT + "/search", json={"case_id": "follow-up"}).json()
    second = lab.client.post(ROOT + "/search", json={"case_id": "literal"}).json()
    listed = lab.client.get(ROOT + "/saved").json()
    assert {row["id"] for row in listed} == {first["id"], second["id"]}
    row = next(row for row in listed if row["id"] == first["id"])
    assert row["kind"] == "search" and row["question"] == first["evidence"]["search"]["case"]["question"] and row["bytes"] > 0
    preview = lab.client.get(f"/api/deletions/practice-attempt/{first['id']}").json()
    assert [item["path"] for item in preview["items"]] == [f"knowledge_bases/practice/{first['id']}.json"]
    assert preview["bytes"] == row["bytes"] and preview["blocked"] is False
    assert lab.client.get(ROOT + "/saved/" + first["id"]).status_code == 200  # the preview changed nothing
    done = lab.client.post(f"/api/deletions/practice-attempt/{first['id']}", json={"token": preview["token"]})
    assert done.status_code == 200 and done.json()["bytes"] == row["bytes"]
    assert lab.client.get(ROOT + "/saved/" + first["id"]).status_code == 404
    assert [row["id"] for row in lab.client.get(ROOT + "/saved").json()] == [second["id"]]


def test_a_damaged_attempt_is_still_listed_so_it_can_be_deleted(lab):
    saved = lab.client.post(ROOT + "/search", json={"case_id": "follow-up"}).json()
    (lab.data_dir / "knowledge_bases" / "practice" / (saved["id"] + ".json")).write_text("{}")
    assert lab.client.get(ROOT + "/saved").json()[0]["damaged"] is True
    preview = lab.client.get(f"/api/deletions/practice-attempt/{saved['id']}").json()
    assert preview["items"][0]["name"] == "Practice attempt (damaged)"
    assert lab.client.post(f"/api/deletions/practice-attempt/{saved['id']}", json={"token": preview["token"]}).status_code == 200


def test_an_attempt_is_not_deleted_while_the_lab_works_on_one(lab):
    saved = lab.client.post(ROOT + "/search", json={"case_id": "follow-up"}).json()
    preview = lab.client.get(f"/api/deletions/practice-attempt/{saved['id']}").json()
    service = lab.app.state.knowledge
    with service._lock:
        service._previewing = True
    try:
        refused = lab.client.post(f"/api/deletions/practice-attempt/{saved['id']}", json={"token": preview["token"]})
    finally:
        with service._lock:
            service._previewing = False
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert lab.client.get(ROOT + "/saved/" + saved["id"]).status_code == 200
    for bad in ("../x", "A" * 32, "0" * 31):
        assert lab.client.get(f"/api/deletions/practice-attempt/{bad}").status_code == 404
