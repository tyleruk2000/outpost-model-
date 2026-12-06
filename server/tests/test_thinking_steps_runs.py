"""The worked-steps exercise through the API: start, progress, stop, saved runs, Storage, deletion and reset.

Training is cut to a few updates on a dozen problems, so nothing here takes long."""

import time

import pytest

from modellab.thinking import steps, steps_runs


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(steps, "CHECKED", 6)
    monkeypatch.setattr(steps, "CHECKS", 2)
    monkeypatch.setattr(steps, "STEP_CHOICES", (8, 40))


def wait(lab, job_id):
    for _ in range(600):
        job = lab.client.get(f"/api/thinking/steps/jobs/{job_id}").json()
        if job["state"] not in ("running", "stopping"):
            return job
        time.sleep(0.02)
    raise AssertionError("the job did not finish")


def start(lab, seeds=1, updates=8):
    response = lab.client.post("/api/thinking/steps/runs", json={"seeds": seeds, "steps": updates})
    assert response.status_code == 202, response.text
    return wait(lab, response.json()["id"])


def test_the_overview_trains_nothing_and_shows_the_forms_the_split_and_the_recorded_result(lab, quick):
    body = lab.client.get("/api/thinking/steps").json()
    assert body["examples"]["steps"] == "47+38: 7+8=15, 4+3+1=8 so 85\n"
    assert body["held_pairs"] == 300 and body["checked"] == 6 and body["step_choices"] == [8, 40]
    assert body["runs"] == [] and body["active"] is None and body["settings"]["batch_size"] == 32
    assert not (lab.data_dir / "knowledge_bases" / steps_runs.FOLDER).exists()


def test_a_run_trains_each_form_for_each_seed_and_saves_one_verified_record(lab, quick):
    job = start(lab, seeds=2)
    assert job["state"] == "complete" and job["arms"] == 6 and len(job["done"]) == 6
    assert [(d["form"], d["seed"]) for d in job["done"]] == [(f, s) for s in (0, 1) for f in steps.FORMS]
    record = lab.client.get(f"/api/thinking/steps/runs/{job['run_id']}").json()
    assert record["steps"] == 8 and record["seeds"] == [0, 1] and len(record["arms"]) == 6
    assert all(arm["tokens_seen"] == 8 * 32 * 64 for arm in record["arms"])
    import torch
    assert record["threads"] == torch.get_num_threads()  # the same seed can differ with another thread count
    [row] = lab.client.get("/api/thinking/steps").json()["runs"]
    assert row["id"] == job["run_id"] and set(row["right"]) == set(steps.FORMS)
    # A changed record is refused, not shown.
    path = lab.data_dir / "knowledge_bases" / steps_runs.FOLDER / f"{job['run_id']}.json"
    path.write_bytes(path.read_bytes().replace(b'"steps":8', b'"steps":9'))
    assert lab.client.get(f"/api/thinking/steps/runs/{job['run_id']}").status_code == 409


def test_settings_outside_the_choices_are_refused_and_only_one_run_trains_at_a_time(lab, quick, monkeypatch):
    assert lab.client.post("/api/thinking/steps/runs", json={"seeds": 1, "steps": 9}).status_code == 422
    assert lab.client.post("/api/thinking/steps/runs", json={"seeds": 4, "steps": 8}).status_code == 422
    assert lab.client.post("/api/thinking/steps/runs", json={"seeds": 1, "steps": 8, "x": 1}).status_code == 422
    first = lab.client.post("/api/thinking/steps/runs", json={"seeds": 1, "steps": 40}).json()
    second = lab.client.post("/api/thinking/steps/runs", json={"seeds": 1, "steps": 40})
    assert second.status_code == 409 and second.json()["error"]["code"] == "steps_busy"
    stopped = lab.client.delete(f"/api/thinking/steps/jobs/{first['id']}").json()
    assert stopped["state"] in ("stopping", "stopped")
    assert wait(lab, first["id"])["state"] == "stopped"
    # A stopped run is not saved.
    assert lab.client.get("/api/thinking/steps").json()["runs"] == []


def test_progress_shows_the_form_seed_and_checks_so_far(lab, quick):
    job = lab.client.post("/api/thinking/steps/runs", json={"seeds": 1, "steps": 40}).json()
    seen = set()
    for _ in range(600):
        now = lab.client.get(f"/api/thinking/steps/jobs/{job['id']}").json()
        seen.add((now["form"], len(now["curve"]) > 0))
        if now["state"] != "running":
            break
        time.sleep(0.01)
    assert now["state"] == "complete" and {form for form, _ in seen} == set(steps.FORMS)


def test_saved_runs_are_counted_on_storage_deleted_through_the_preview_and_removed_by_a_reset(lab, quick):
    first, second = start(lab)["run_id"], start(lab)["run_id"]
    folder = lab.data_dir / "knowledge_bases" / steps_runs.FOLDER
    size = sum(p.stat().st_size for p in folder.iterdir())
    # Counted once: in the worked-steps catalogue under Other saved records, not again in
    # the knowledge-base evidence row of Stored items (which holds snapshots, searches and comparisons).
    assert [i for i in lab.client.get("/api/storage").json()["items"] if i["id"] == "knowledge_bases"] == []
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/thinking-steps-run").json()}
    assert set(rows) == {first, second} and rows[first]["name"].startswith("Worked-steps training, 1 seed of 8 updates")
    assert sum(row["bytes"] for row in rows.values()) == size > 0
    preview = lab.client.get(f"/api/deletions/thinking-steps-run/{first}").json()
    assert [i["path"] for i in preview["items"]] == [f"knowledge_bases/{steps_runs.FOLDER}/{first}.json"]
    assert lab.client.post(f"/api/deletions/thinking-steps-run/{first}", json={"token": preview["token"]}).status_code == 200
    assert lab.client.get(f"/api/thinking/steps/runs/{first}").status_code == 404
    assert lab.client.get(f"/api/thinking/steps/runs/{second}").status_code == 200
    reset = lab.client.get("/api/settings/reset-preview").json()
    assert any("worked-steps runs" in (e.get("label") or "") for e in reset["entries"]), reset["entries"]
    done = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": reset["token"]})
    assert done.status_code == 200, done.text
    assert lab.client.get(f"/api/thinking/steps/runs/{second}").status_code == 404


def test_nothing_is_deleted_while_a_run_trains(lab, quick, monkeypatch):
    saved = start(lab)["run_id"]
    preview = lab.client.get(f"/api/deletions/thinking-steps-run/{saved}").json()
    monkeypatch.setattr(lab.app.state.thinking_steps, "active", lambda: {"id": "x", "state": "running"})
    refused = lab.client.post(f"/api/deletions/thinking-steps-run/{saved}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"


def test_unknown_ids_are_not_found(lab):
    assert lab.client.get("/api/thinking/steps/runs/../x").status_code == 404
    assert lab.client.get(f"/api/thinking/steps/runs/{'a' * 32}").status_code == 404
    assert lab.client.get(f"/api/thinking/steps/jobs/{'a' * 32}").status_code == 404
