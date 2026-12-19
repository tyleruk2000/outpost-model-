"""Deleting knowledge-base evidence through the shared helper (kinds `knowledge-snapshot`,
`knowledge-search` and `knowledge-comparison`, modellab/deletion_evidence_kinds.py). The
feature's own `GET /api/knowledge/<collection>/<id>/delete-preview` and `POST .../delete`
were removed on 18 December 2026; every guarantee they gave is tested here through the
shared path: the exact cascade (what else goes with a snapshot or search) is listed in the
preview and bound by its token, and the store's own receipted removal does the deleting."""
import json
import time

from shared_deletion import delete_item
from test_knowledge_jobs import finish, start
from test_knowledge_sources import preview, saved_dataset

from modellab import deletion
from modellab.downloads.safefs import Folder

SNAPSHOTS = "/api/deletions/knowledge-snapshot"


def snapshot_with_search(lab, text="Falcon has three servers"):
    from modellab.knowledge.retrieval import search_snapshot
    from modellab.knowledge.retrieval_types import SearchInput, SearchReceipt

    saved_dataset(lab.data_dir, text, "", legacy=True)
    body = preview(lab).json()
    assert finish(lab, start(lab, body))["state"] == "complete"
    service = lab.app.state.knowledge
    # The job reports complete just before its thread ends; until then the lab is still working.
    for _ in range(500):
        if not service.busy():
            break
        time.sleep(0.01)
    assert not service.busy()
    try:
        service.store.register("searches", SearchReceipt)
    except ValueError:
        pass
    snapshot = service.store.load("snapshots", body["id"])

    def search(question="Falcon"):
        options = SearchInput(snapshot_id=snapshot.id, question=question, retrieval={"kind": "bm25"})
        receipt = search_snapshot(lab.data_dir, snapshot, options, lambda: None, lambda *_: None)
        service.store.save("searches", receipt)
        return receipt.id
    return snapshot.id, search


def test_a_snapshot_is_previewed_with_its_exact_cascade_and_deleted_with_it(lab):
    snapshot_id, search = snapshot_with_search(lab)
    search_id = search()
    preview_ = lab.client.get(f"{SNAPSHOTS}/{snapshot_id}").json()
    # What depends on the snapshot is listed first, in the store's own order (deletion_plan).
    assert [(item["kind"], item["id"], item["path"]) for item in preview_["items"]] == [
        ("search receipt", search_id, f"knowledge_bases/searches/{search_id}"),
        ("document snapshot", snapshot_id, f"knowledge_bases/snapshots/{snapshot_id}")]
    assert preview_["items"][0]["name"] == f"Search receipt {search_id[:8]}"
    assert preview_["blocked"] is False and preview_["used_by"] == [] and all(item["files"] == 2 for item in preview_["items"])
    plan = lab.app.state.knowledge.store.deletion_plan("snapshots", snapshot_id)
    assert [item["id"] for item in preview_["items"][:-1]] == [item for _, item in plan]
    # The preview changed nothing.
    assert lab.client.get(f"/api/knowledge/searches/{search_id}").is_success
    done = lab.client.post(f"{SNAPSHOTS}/{snapshot_id}", json={"token": preview_["token"]})
    assert done.status_code == 200, done.text
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").status_code == 404
    assert lab.client.get(f"/api/knowledge/searches/{search_id}").status_code == 404


def test_a_record_added_to_the_cascade_after_the_preview_makes_it_stale(lab):
    snapshot_id, search = snapshot_with_search(lab)
    first = search()
    preview_ = lab.client.get(f"{SNAPSHOTS}/{snapshot_id}").json()
    second = search("servers")
    stale = lab.client.post(f"{SNAPSHOTS}/{snapshot_id}", json={"token": preview_["token"]})
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "deletion_preview_stale"
    for collection, item in (("snapshots", snapshot_id), ("searches", first), ("searches", second)):
        assert lab.client.get(f"/api/knowledge/{collection}/{item}").is_success
    assert delete_item(lab.client, "knowledge-snapshot", snapshot_id).status_code == 200
    assert lab.client.get(f"/api/knowledge/searches/{second}").status_code == 404


def test_a_search_goes_alone_and_its_snapshot_stays(lab):
    snapshot_id, search = snapshot_with_search(lab)
    search_id = search()
    preview_ = lab.client.get(f"/api/deletions/knowledge-search/{search_id}").json()
    assert [item["id"] for item in preview_["items"]] == [search_id]
    assert lab.client.post(f"/api/deletions/knowledge-search/{search_id}", json={"token": preview_["token"]}).status_code == 200
    assert lab.client.get(f"/api/knowledge/searches/{search_id}").status_code == 404
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").is_success


def test_a_token_deletes_only_the_kind_and_record_it_was_issued_for(lab):
    snapshot_id, search = snapshot_with_search(lab)
    search_id = search()
    preview_ = lab.client.get(f"/api/deletions/knowledge-search/{search_id}").json()
    for url in (f"{SNAPSHOTS}/{snapshot_id}", f"/api/deletions/knowledge-comparison/{search_id}"):
        refused = lab.client.post(url, json={"token": preview_["token"]})
        assert refused.status_code in (404, 409), url
        assert refused.json()["error"]["code"] in ("deletion_preview_stale", "deletion_not_found"), url
    assert lab.client.get(f"/api/knowledge/searches/{search_id}").is_success
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").is_success


def test_a_damaged_reference_summary_refuses_the_preview_and_deletes_nothing(lab):
    snapshot_id, search = snapshot_with_search(lab)
    search_id = search()
    path = lab.data_dir / "knowledge_bases" / "searches" / search_id / "summary.json"
    original = path.read_bytes()
    summary = json.loads(original)
    summary["snapshot_id"] = "0" * 32
    path.write_text(json.dumps(summary))
    refused = lab.client.get(f"{SNAPSHOTS}/{snapshot_id}")
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "knowledge_storage_unavailable"
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").is_success
    path.write_bytes(original)
    assert delete_item(lab.client, "knowledge-snapshot", snapshot_id).status_code == 200


def test_an_unfinished_recovery_record_refuses_the_deletion(lab):
    snapshot_id, _ = snapshot_with_search(lab)
    preview_ = lab.client.get(f"{SNAPSHOTS}/{snapshot_id}").json()
    pending = lab.data_dir / "knowledge_bases" / "comparisons" / (".pending-" + "a" * 32)
    pending.mkdir(parents=True)
    for response in (lab.client.get(f"{SNAPSHOTS}/{snapshot_id}"), lab.client.post(f"{SNAPSHOTS}/{snapshot_id}", json={"token": preview_["token"]})):
        assert response.status_code == 409 and response.json()["error"]["code"] == "knowledge_recovery_pending"
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").is_success


def test_work_in_the_knowledge_lab_is_shown_and_refused(lab):
    snapshot_id, _ = snapshot_with_search(lab)
    service = lab.app.state.knowledge
    with service._lock:
        service._previewing = True
    try:
        preview_ = lab.client.get(f"{SNAPSHOTS}/{snapshot_id}").json()
        assert preview_["working"] == "The knowledge-base lab is working (preparing, searching or answering)"
        refused = lab.client.post(f"{SNAPSHOTS}/{snapshot_id}", json={"token": preview_["token"]})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    finally:
        with service._lock:
            service._previewing = False
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").is_success


def test_the_knowledge_lock_is_held_while_the_store_removes(lab, monkeypatch):
    """Nothing in the knowledge-base lab (a job, a preview, a search) can start between the
    deletion's check that it is idle and the store's removal: they all wait for its lock."""
    import threading

    snapshot_id, search = snapshot_with_search(lab)
    search()
    service = lab.app.state.knowledge
    real_delete = service.store.delete
    waited = {}

    def delete_while_work_starts(collection, identifier, cascade):
        other = threading.Thread(target=lambda: waited.update(busy=service.busy()))
        other.start()
        other.join(0.3)
        waited["blocked"] = other.is_alive()
        real_delete(collection, identifier, cascade)
        waited["thread"] = other

    monkeypatch.setattr(service.store, "delete", delete_while_work_starts)
    assert delete_item(lab.client, "knowledge-snapshot", snapshot_id).status_code == 200
    waited["thread"].join(5)
    assert waited["blocked"] is True and waited["busy"] is False


def test_the_store_refuses_a_cascade_other_than_the_previewed_one(lab):
    """The kind hands the store the previewed cascade, and the store checks it against its plan."""
    from modellab import deletion
    from modellab.errors import LabError

    snapshot_id, search = snapshot_with_search(lab)
    search_id = search()
    kind = deletion.KINDS["knowledge-snapshot"]
    items = kind.listing(lab.app.state, snapshot_id)
    try:
        kind.delete(lab.app.state, snapshot_id, items[1:])  # the search left out
    except LabError as error:
        assert error.code == "knowledge_cascade_confirmation"
    else:
        raise AssertionError("a cascade without the search was accepted")
    assert lab.client.get(f"/api/knowledge/searches/{search_id}").is_success
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").is_success


def test_an_interrupted_delete_never_leaves_a_partially_removed_visible_record(lab, monkeypatch):
    from modellab.knowledge.store import KnowledgeStore

    snapshot_id, _ = snapshot_with_search(lab)
    remove = Folder.remove_folder

    def fail_cleanup(self, name):
        if name.startswith(".deleting-"):
            with self.folder(name) as item:
                item.unlink("summary.json")
            raise OSError("test disk refusal while cleaning a staged delete")
        remove(self, name)

    preview_ = lab.client.get(f"{SNAPSHOTS}/{snapshot_id}").json()
    with monkeypatch.context() as patch:
        patch.setattr(Folder, "remove_folder", fail_cleanup)
        assert lab.client.post(f"{SNAPSHOTS}/{snapshot_id}", json={"token": preview_["token"]}).status_code == 409
    assert lab.client.get(f"/api/knowledge/snapshots/{snapshot_id}").status_code == 404
    snapshots = lab.data_dir / "knowledge_bases" / "snapshots"
    assert len(list(snapshots.glob(".deleting-*"))) == 1
    KnowledgeStore(lab.data_dir).recover()
    assert list(snapshots.iterdir()) == []


def test_storage_lists_each_record_once_at_the_size_the_knowledge_row_counts(lab):
    snapshot_id, search = snapshot_with_search(lab)
    search_id = search()
    rows = {kind: [(row["id"], row["bytes"]) for row in lab.client.get(f"/api/deletions/{kind}").json()]
            for kind in ("knowledge-snapshot", "knowledge-search", "knowledge-comparison")}
    assert [row[0] for row in rows["knowledge-snapshot"]] == [snapshot_id]
    assert [row[0] for row in rows["knowledge-search"]] == [search_id] and rows["knowledge-comparison"] == []
    knowledge = next(item for item in lab.client.get("/api/storage").json()["items"] if item["type"] == "knowledge")
    assert sum(size for listed in rows.values() for _, size in listed) == knowledge["bytes"]
    note = next(row for row in lab.client.get("/api/deletions/knowledge-snapshot").json())["note"]
    assert note == "Deleting it also deletes the 1 search receipt made from it."


def test_unknown_or_invalid_ids_are_not_found(lab):
    for url in (f"{SNAPSHOTS}/{'0' * 32}", f"{SNAPSHOTS}/ABC", "/api/deletions/knowledge-search/x"):
        response = lab.client.get(url)
        assert response.status_code == 404 and response.json()["error"]["code"] == "deletion_not_found", url


def test_the_features_own_deletion_routes_are_gone(lab):
    snapshot_id, _ = snapshot_with_search(lab)
    endpoint = f"/api/knowledge/snapshots/{snapshot_id}"
    assert lab.client.get(f"{endpoint}/delete-preview").status_code in (404, 405)
    assert lab.client.post(f"{endpoint}/delete", json={"cascade": []}).status_code in (404, 405)
    assert lab.client.get(endpoint).is_success


def test_the_store_finishes_its_own_cut_short_removals():
    from modellab import deletion_kinds  # noqa: F401  (registers the kinds)

    # The store's `.deleting-<hex>` names are finished by KnowledgeStore.recover at start-up,
    # never by the shared sweep, so these kinds name no staging folder.
    assert all(deletion.KINDS[name].staging == () and deletion.KINDS[name].delete is not None
               for name in ("knowledge-snapshot", "knowledge-search", "knowledge-comparison"))
