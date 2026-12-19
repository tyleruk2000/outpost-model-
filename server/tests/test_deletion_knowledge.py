"""Deleting knowledge-base evidence through the shared helper (kinds `knowledge-snapshot`,
`knowledge-search` and `knowledge-comparison`, modellab/deletion_evidence_kinds.py). The
feature's own `GET /api/knowledge/<collection>/<id>/delete-preview` and `POST .../delete`
were removed on 18 December 2026; every guarantee they gave is tested here through the
shared path: the exact cascade (what else goes with a snapshot or search) is listed in the
preview and bound by its token, and the store's own receipted removal does the deleting."""
import json
import re
import time
from pathlib import Path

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


# ---------------------------------------------------------------- what else names the evidence
# The owner decided on 19 December 2026 that deleting knowledge evidence checks what else in
# the lab still refers to it, and refuses while anything does. Searched that day: nothing
# outside `knowledge_bases/{snapshots,searches,comparisons}` keeps a reference that depends
# on the evidence (the list is in `deletion_evidence_kinds.py`). The one saved record that
# names a snapshot or search by id is course progress (`courses/<course>.json`, what a passed
# do-it `found`), which nothing reads back for these kinds, so it does not hold them back.
# These tests keep that true: new code that names the evidence fails the first, and a page
# that starts reading a course's found search or snapshot back fails the second.

_SERVER = Path(__file__).resolve().parents[1]
# Code outside modellab/knowledge/ that reads the knowledge store or names its evidence ids,
# and why none of it keeps a reference the deletion must respect.
_NAMES_EVIDENCE = {
    "app.py": "registers the store's collections at start-up",
    "courses/checks_assistant.py": "course checks; progress keeps what a check found, never read back for these kinds",
    "courses/routes.py": "course widgets read a snapshot or search for one request and save nothing",
    "deletion_evidence_kinds.py": "the deletion itself",
    "storage_routes.py": "counts the evidence's bytes for Storage",
}


def test_only_known_code_outside_the_knowledge_package_names_its_evidence():
    # The store, its id fields and the id type; not `knowledge.types` as such, whose digest
    # helpers the thinking and learn-or-look-up lessons use for their own records.
    pattern = re.compile(r"knowledge\.store\b|\bsnapshot_id\b|\bsearch_id\b|\bEvidenceId\b")
    package = _SERVER / "modellab"
    found = {path.relative_to(package).as_posix() for path in package.rglob("*.py")
             if not path.relative_to(package).as_posix().startswith("knowledge/")
             and pattern.search(path.read_text(encoding="utf-8"))}
    assert found == set(_NAMES_EVIDENCE), (
        "Code outside modellab/knowledge/ now names knowledge-base evidence (or no longer does). If it "
        "saves a snapshot, search or answer attempt id, deleting that evidence must name it in `used_by` "
        "and refuse (deletion_evidence_kinds.py); then list it here with the reason.")


def test_no_page_reads_a_courses_found_snapshot_or_search_back():
    web = _SERVER.parent / "web" / "src"
    kinds = set()
    for path in web.rglob("*.ts*"):
        if ".test." in path.name or path.name.endswith(".d.ts"):
            continue
        kinds.update(re.findall(r"found\??\.kind\s*===\s*[\"'](\w+)[\"']", path.read_text(encoding="utf-8")))
    assert "tokeniser" in kinds, "the pattern no longer finds how pages read a course's found record"
    assert not kinds & {"snapshot", "search"}, (
        "A page now reads a course's found knowledge evidence back from its progress; deleting that "
        "evidence must then name the course progress in `used_by` and refuse.")


def _word_search_lesson():
    from modellab.courses import manifest

    for course in manifest.courses():
        for lesson in course["lessons"]:
            if lesson["id"] == "word-search":
                return course["id"], lesson["id"]
    raise AssertionError("the course manifest has no word-search lesson")


def test_course_progress_that_names_a_snapshot_and_search_does_not_hold_them_back(lab):
    snapshot_id, search = snapshot_with_search(lab, "Each person needs water every day")
    search_id = search("How much water per person per day?")
    course, lesson = _word_search_lesson()
    for step in ("snapshot", "search"):
        done = lab.client.post(f"/api/courses/{course}/steps", json={"lesson": lesson, "step": step, "result": "done"})
        assert done.status_code == 200, done.text
    saved = lab.client.get("/api/courses/progress").json()["courses"][course]["steps"]
    assert saved[f"{lesson}/snapshot"]["found"] == {"kind": "snapshot", "id": snapshot_id}
    assert saved[f"{lesson}/search"]["found"] == {"kind": "search", "id": search_id}
    for kind, item in (("knowledge-search", search_id), ("knowledge-snapshot", snapshot_id)):
        listed = lab.client.get(f"/api/deletions/{kind}/{item}").json()
        assert listed["used_by"] == [] and listed["blocked"] is False
        assert delete_item(lab.client, kind, item).status_code == 200
    # The course keeps its passed steps.
    after = lab.client.get("/api/courses/progress").json()["courses"][course]["steps"]
    assert after[f"{lesson}/snapshot"]["done"] and after[f"{lesson}/search"]["done"]
