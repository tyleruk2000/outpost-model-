"""Learn or look up through the lab's API, with a tiny recipe so a run takes a second or two."""

import time

import pytest

from modellab.learn_lookup import arms, lesson
from modellab.learn_lookup.runs import compare
from modellab.tuning.chat_assets import COLLECTION
from modellab.tuning.chat_lesson_contract import ASSET_REVISION

TINY = arms.Recipe(n_layer=1, n_head=2, n_embd=16, block_size=128, notes_window=16, practice_items=60, base_steps=6, base_batch=4,
                   notes_steps=4, notes_batch=2, max_new_tokens=6)


def finish(lab, job):
    for _ in range(1000):
        job = lab.client.get(f"/api/learn-lookup/jobs/{job['id']}").json()
        if job["state"] not in ("running", "stopping"):
            return job
        time.sleep(0.01)
    pytest.fail("the comparison did not finish")


def test_opening_the_lesson_trains_nothing_and_lists_the_qwen_arms_as_unavailable(lab):
    body = lab.client.get("/api/learn-lookup").json()
    assert body["runs"] == [] and body["active"] is None
    assert [item["id"] for item in body["questions"]] == [item["id"] for item in lesson.questions()]
    assert body["qwen"] == {"bundle_present": False, "revision": ASSET_REVISION, "runnable": False}
    assert body["before"] == ["scratch", "base", "trained", "retrieval"]


def test_qwen_bundle_is_seen_once_admitted_but_still_cannot_run(lab):
    folder = lab.data_dir / COLLECTION / ASSET_REVISION
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text("{}")
    assert lab.client.get("/api/learn-lookup").json()["qwen"] == {
        "bundle_present": True, "revision": ASSET_REVISION, "runnable": False}


def test_a_run_saves_every_arm_answer_with_its_check_and_lineage(lab):
    lab.app.state.learn_lookup_runs.recipe = TINY
    response = lab.client.post("/api/learn-lookup/runs")
    assert response.status_code == 202, response.text
    job = finish(lab, response.json())
    assert job["state"] == "complete", job
    record = lab.client.get(f"/api/learn-lookup/runs/{job['run_id']}").json()
    questions = len(lesson.questions())
    assert len(record["before"]) == 4 * questions and len(record["after"]) == 3 * questions
    models = record["models"]
    # C starts from the base's exact weights and changes them; D uses the base unchanged.
    assert models["trained"]["started_from"] == models["base"]["sha256"] != models["trained"]["sha256"]
    assert models["retrained"]["started_from"] == models["base"]["sha256"]
    assert models["scratch"]["started_from"] is None and record["base_unchanged"] is True
    assert record["leaks"] == {"practice": [], "notes_1": [], "notes_2": []}
    retrieval = [row for row in record["before"] if row["arm"] == "retrieval"]
    assert all(row["search"]["chosen"] for row in retrieval if row["kind"] != "absent")
    servers = next(row for row in retrieval if row["question_id"] == "servers")
    assert servers["search"]["chosen"][0]["text"].startswith("Falcon has 3 servers.")
    assert "[1] Falcon has 3 servers." in servers["prompt"]
    after = next(row for row in record["after"] if row["arm"] == "retrieval" and row["question_id"] == "servers")
    assert after["search"]["chosen"][0]["text"].startswith("Falcon has 5 servers.") and after["check"]["expected"] == "5"
    assert all(row["check"]["verdict"] in ("right", "wrong", "unchecked") for row in record["before"] + record["after"])
    assert record["recipe"]["base_steps"] == 6 and record["models"]["base"]["training"]["steps"] == 6
    listed = lab.client.get("/api/learn-lookup").json()
    assert listed["runs_total"] == 1 and listed["runs"][0]["id"] == record["id"]


def test_the_comparison_is_the_same_twice():
    first = compare(TINY, check_stop=lambda: None, stage=lambda *_: None)
    second = compare(TINY, check_stop=lambda: None, stage=lambda *_: None)
    assert first["models"]["base"]["sha256"] == second["models"]["base"]["sha256"]
    assert [row["answer"]["output"] for row in first["before"]] == [row["answer"]["output"] for row in second["before"]]


def test_stop_saves_nothing(lab):
    lab.app.state.learn_lookup_runs.recipe = arms.Recipe(n_layer=1, n_head=2, n_embd=16, practice_items=60,
                                                         base_steps=100000, base_batch=2)
    job = lab.client.post("/api/learn-lookup/runs").json()
    assert lab.client.post("/api/learn-lookup/runs").json()["error"]["code"] == "learn_lookup_busy"
    lab.client.delete(f"/api/learn-lookup/jobs/{job['id']}")
    assert finish(lab, job)["state"] == "stopped"
    assert lab.client.get("/api/learn-lookup").json()["runs"] == []


def test_a_changed_record_is_refused(lab):
    lab.app.state.learn_lookup_runs.recipe = TINY
    job = finish(lab, lab.client.post("/api/learn-lookup/runs").json())
    path = lab.data_dir / "knowledge_bases" / "learn_lookup" / f"{job['run_id']}.json"
    path.write_bytes(path.read_bytes().replace(b'"base_unchanged":true', b'"base_unchanged":false'))
    assert lab.client.get(f"/api/learn-lookup/runs/{job['run_id']}").status_code == 409
    assert lab.client.get("/api/learn-lookup/runs/" + "0" * 32).status_code == 404


def test_storage_counts_saved_comparisons_and_the_reset_names_them(lab):
    from modellab.reset_data import COLLECTIONS
    lab.app.state.learn_lookup_runs.recipe = TINY
    run_id = finish(lab, lab.client.post("/api/learn-lookup/runs").json())["run_id"]
    size = (lab.data_dir / "knowledge_bases" / "learn_lookup" / f"{run_id}.json").stat().st_size
    items = [item for item in lab.client.get("/api/storage").json()["items"] if item["id"] == "knowledge_bases"]
    assert len(items) == 1 and "learn-or-look-up comparisons" in items[0]["name"] and items[0]["bytes"] == size
    assert "learn-or-look-up comparisons" in COLLECTIONS["knowledge_bases"]


def test_a_saved_comparison_is_deleted_only_after_its_preview_and_not_while_one_runs(lab, monkeypatch):
    lab.app.state.learn_lookup_runs.recipe = TINY
    first = finish(lab, lab.client.post("/api/learn-lookup/runs").json())["run_id"]
    second = finish(lab, lab.client.post("/api/learn-lookup/runs").json())["run_id"]
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/learn-lookup-run").json()}
    assert set(rows) == {first, second} and rows[first]["bytes"] > 0
    assert rows[first]["name"].startswith("Learn-or-look-up comparison of ")
    preview = lab.client.get(f"/api/deletions/learn-lookup-run/{first}").json()
    assert [item["path"] for item in preview["items"]] == [f"knowledge_bases/learn_lookup/{first}.json"]
    monkeypatch.setattr(lab.app.state.learn_lookup_runs, "active", lambda: {"id": "x", "state": "running"})
    refused = lab.client.post(f"/api/deletions/learn-lookup-run/{first}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    monkeypatch.undo()
    preview = lab.client.get(f"/api/deletions/learn-lookup-run/{first}").json()
    assert lab.client.post(f"/api/deletions/learn-lookup-run/{first}", json={"token": preview["token"]}).status_code == 200
    assert lab.client.get(f"/api/learn-lookup/runs/{first}").status_code == 404
    assert lab.client.get(f"/api/learn-lookup/runs/{second}").status_code == 200
