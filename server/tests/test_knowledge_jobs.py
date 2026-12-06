import shutil
import threading
import time

import pytest

from modellab.downloads.safefs import Folder

from test_knowledge_sources import DATASET_ID, preview, saved_dataset
from shared_deletion import delete_item


def request_for(snapshot):
    return {"dataset_id": DATASET_ID, "recipe": snapshot["recipe"], "expected_digest": snapshot["digest"],
            "confirm_private": snapshot["private"]}


def status(lab, work_id):
    response = lab.client.get(f"/api/knowledge/work/{work_id}")
    assert response.status_code == 200, response.text
    return response.json()


def finish(lab, work_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = status(lab, work_id)
        if job["state"] in ("complete", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    pytest.fail("Knowledge operation did not finish")


def start(lab, snapshot):
    response = lab.client.post("/api/knowledge/prepare", json=request_for(snapshot))
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_prepare_reopens_immutable_private_copy_and_storage_reset_include_it(lab):
    saved_dataset(lab.data_dir, "private test paragraph", "validation", legacy=True, private=True)
    snapshot = preview(lab, confirm_private=True).json()
    job = finish(lab, start(lab, snapshot))
    assert job["state"] == "complete", job
    snapshot_id = job["result_id"]
    assert delete_item(lab.client, "dataset", DATASET_ID).status_code == 200
    loaded = lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}")
    assert loaded.status_code == 200, loaded.text
    assert loaded.json() == snapshot
    catalogue = lab.client.get("/api/knowledge")
    assert "private test paragraph" not in catalogue.text
    assert catalogue.json()["snapshots"]["items"][0]["private"] is True
    storage = lab.client.get("/api/storage").json()["items"]
    assert any(i["type"] == "knowledge" and i["bytes"] > 0 for i in storage)
    plan = lab.client.get("/api/settings/reset-preview").json()
    assert any(e["path"] == "knowledge_bases" for e in plan["entries"])
    assert lab.client.post("/api/settings/reset", json={"token": plan["token"],
        "confirmation": plan["confirmation"]}).status_code == 200
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").status_code == 404
    assert lab.client.get(f"/api/knowledge/work/{job['id']}").status_code == 404


@pytest.mark.parametrize("change", ["replace", "delete"])
def test_prepare_revalidates_source_after_preview(lab, change):
    source = saved_dataset(lab.data_dir, "first version", "", legacy=True)
    snapshot = preview(lab).json()
    if change == "replace":
        (source / "train.txt").write_text("other version")
    else:
        shutil.rmtree(source)
    job = finish(lab, start(lab, snapshot))
    assert job["state"] == "failed"
    assert job["error"]["code"] in {"knowledge_preview_changed", "dataset_not_found"}
    assert lab.client.get("/api/knowledge").json()["snapshots"]["items"] == []


def test_atomic_publish_rename_failure_leaves_no_snapshot_or_stage(lab, monkeypatch):
    saved_dataset(lab.data_dir, "some prepared words", "", legacy=True)
    snapshot = preview(lab).json()
    rename = Folder.rename_exclusive

    def fail_publication(self, name, destination, target):
        if self.path.name == "snapshots":
            raise OSError("test disk refusal")
        return rename(self, name, destination, target)

    monkeypatch.setattr(Folder, "rename_exclusive", fail_publication)
    job = finish(lab, start(lab, snapshot))
    assert job["state"] == "failed"
    assert job["error"]["code"] == "knowledge_storage_unavailable"
    assert list((lab.data_dir / "knowledge_bases" / "snapshots").iterdir()) == []


def test_stop_wins_before_publication_and_shutdown_joins_worker(lab, monkeypatch):
    from modellab.knowledge import source

    saved_dataset(lab.data_dir, "some prepared words", "", legacy=True)
    snapshot = preview(lab).json()
    entered, release = threading.Event(), threading.Event()
    original = source.read_snapshot

    def delayed_read(*args, **kwargs):
        result = original(*args, **kwargs)
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(source, "read_snapshot", delayed_read)
    work_id = start(lab, snapshot)
    shutdown = threading.Thread(target=lab.app.state.knowledge.shutdown)
    try:
        assert entered.wait(10)
        assert lab.client.post("/api/knowledge/prepare", json=request_for(snapshot)).status_code == 409
        assert any(task["kind"] == "knowledge" for task in lab.client.get("/api/tasks").json()["tasks"])
        stop = lab.client.delete(f"/api/knowledge/work/{work_id}").json()
        assert stop["state"] == "stopping"
        plan = lab.client.get("/api/settings/reset-preview").json()
        response = lab.client.post("/api/settings/reset", json={"token": plan["token"],
            "confirmation": plan["confirmation"]})
        assert response.status_code == 409
        shutdown.start()
        assert shutdown.is_alive()
    finally:
        release.set()
        if shutdown.ident is not None:
            shutdown.join(10)
    assert not shutdown.is_alive()
    assert finish(lab, work_id)["state"] == "cancelled"
    assert lab.client.get("/api/knowledge").json()["snapshots"]["items"] == []


def test_strict_request_and_body_bound(lab):
    assert lab.client.post("/api/knowledge/preview", json={
        "dataset_id": DATASET_ID, "recipe": {"size": "48", "overlap": 8},
    }).status_code == 422
    assert lab.client.post("/api/knowledge/preview", content="x" * (64 * 1024 + 1)).status_code == 413


def test_completed_save_remains_complete_if_stop_arrives_later_and_exports_require_confirmation(lab):
    saved_dataset(lab.data_dir, "private source", "", legacy=True, private=True)
    snapshot = preview(lab, confirm_private=True).json()
    job = finish(lab, start(lab, snapshot))
    assert job["state"] == "complete"
    response = lab.client.delete(f"/api/knowledge/work/{job['id']}")
    assert response.json() == job
    url = f"/api/knowledge/snapshots/{snapshot['id']}/export"
    assert lab.client.post(url, json={}).status_code == 403
    exported = lab.client.post(url, json={"confirm_private": True})
    assert exported.status_code == 200, exported.text
    assert exported.json() == snapshot
    assert exported.headers["Cache-Control"] == "no-store"
    assert "attachment" in exported.headers["Content-Disposition"]


def test_damaged_catalogue_summary_does_not_publish_unrecognised_text(lab):
    import json

    saved_dataset(lab.data_dir, "copied private prose", "", legacy=True, private=True)
    snapshot = preview(lab, confirm_private=True).json()
    job = finish(lab, start(lab, snapshot))
    assert job["state"] == "complete"
    path = lab.data_dir / "knowledge_bases" / "snapshots" / snapshot["id"] / "summary.json"
    data = json.loads(path.read_text())
    data["snippet"] = "copied private prose"
    path.write_text(json.dumps(data))
    response = lab.client.get("/api/knowledge")
    assert response.status_code == 200, response.text
    assert "copied private prose" not in response.text
    assert response.json()["snapshots"]["items"] == [{"id": snapshot["id"], "unavailable": True}]


def test_cascade_uses_checked_evidence_and_refuses_damaged_reference_summary(lab):
    import json

    from modellab.knowledge.retrieval import search_snapshot
    from modellab.knowledge.retrieval_types import SearchInput, SearchReceipt

    saved_dataset(lab.data_dir, "Falcon has three servers", "", legacy=True)
    body = preview(lab).json()
    assert finish(lab, start(lab, body))["state"] == "complete"
    service = lab.app.state.knowledge
    service.store.register("searches", SearchReceipt)
    snapshot = service.store.load("snapshots", body["id"])
    options = SearchInput(snapshot_id=snapshot.id, question="Falcon", retrieval={"kind": "bm25"})
    receipt = search_snapshot(lab.data_dir, snapshot, options, lambda: None, lambda *_: None)
    service.store.save("searches", receipt)

    path = lab.data_dir / "knowledge_bases" / "searches" / receipt.id / "summary.json"
    original = path.read_bytes()
    summary = json.loads(original)
    summary["snapshot_id"] = "0" * 32
    path.write_text(json.dumps(summary))
    endpoint = f"/api/knowledge/snapshots/{snapshot.id}"
    assert lab.client.post(f"{endpoint}/delete", json={}).status_code == 409
    assert lab.client.get(endpoint).is_success
    assert lab.client.get(f"/api/knowledge/searches/{receipt.id}").is_success

    path.write_bytes(original)
    assert lab.client.get(f"{endpoint}/delete-preview").json()["dependants"] == [
        {"collection": "searches", "id": receipt.id},
    ]
    assert lab.client.post(f"{endpoint}/delete", json={}).status_code == 409
    assert lab.client.post(f"{endpoint}/delete", json={"cascade": [receipt.id]}).is_success
    assert lab.client.get(endpoint).status_code == 404
    assert lab.client.get(f"/api/knowledge/searches/{receipt.id}").status_code == 404


def test_interrupted_delete_never_leaves_a_partially_removed_visible_record(lab, monkeypatch):
    from modellab.knowledge.store import KnowledgeStore

    saved_dataset(lab.data_dir, "prepared source", "", legacy=True)
    snapshot = preview(lab).json()
    assert finish(lab, start(lab, snapshot))["state"] == "complete"
    remove = Folder.remove_folder

    def fail_cleanup(self, name):
        if name == snapshot["id"] or name.startswith(".deleting-"):
            with self.folder(name) as item:
                item.unlink("summary.json")
            raise OSError("test disk refusal while cleaning a staged delete")
        remove(self, name)

    endpoint = f"/api/knowledge/snapshots/{snapshot['id']}"
    with monkeypatch.context() as patch:
        patch.setattr(Folder, "remove_folder", fail_cleanup)
        assert lab.client.post(f"{endpoint}/delete", json={}).status_code == 409
    assert lab.client.get(endpoint).status_code == 404
    snapshots = lab.data_dir / "knowledge_bases" / "snapshots"
    assert len(list(snapshots.glob(".deleting-*"))) == 1
    KnowledgeStore(lab.data_dir).recover()
    assert list(snapshots.iterdir()) == []
