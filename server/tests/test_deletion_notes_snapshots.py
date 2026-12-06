"""Deleting one notes snapshot through the shared helper: only page text no other snapshot keeps goes."""
import hashlib

from test_datasets import post_sources, wait_built
from test_notes_snapshots import RACK, STATION, V1, V2, snapshot


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_a_snapshot_goes_with_only_the_page_text_no_other_snapshot_keeps(lab):
    first = snapshot(lab, V1).json()
    snapshot(lab, V2)
    cid = first["collection_id"]
    preview = lab.client.get(f"/api/deletions/notes-snapshot/{cid}-1").json()
    paths = [item["path"] for item in preview["items"]]
    only_in_one = sorted([_sha("# Station\n\nFalcon has 3 servers.\n"), _sha("Name,Status\nCheck generator,Done\nPaint mast,Open\n")])
    assert paths == [f"notes/{cid}/snapshots/1", *(f"notes/{cid}/blobs/{sha}" for sha in only_in_one)]
    assert preview["blocked"] is False and preview["items"][0]["name"] == "Snapshot 1 of “Station notes”"
    # The text snapshot 2 shares (the rack page, renamed; the loose note) is not listed.
    shared = [_sha("# Rack\n\nThe north rack holds the servers.\n"), _sha("No id in this name.")]
    assert not any(sha in path for path in paths for sha in shared)
    assert preview["bytes"] == sum(item["bytes"] for item in preview["items"])
    done = lab.client.post(f"/api/deletions/notes-snapshot/{cid}-1", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    folder = lab.data_dir / "notes" / cid
    assert not (folder / "snapshots" / "1").exists()
    assert all((folder / "blobs" / sha).is_file() for sha in shared)
    assert lab.client.get("/api/notes").json()["collections"][0]["snapshots"] == [2]
    # Snapshot 2 is whole: every page's text is still there to make uploads from.
    pages = [page["path"] for page in lab.client.get(f"/api/notes/{cid}/snapshots/2").json()["pages"] if page["text_sha256"]]
    assert lab.client.post(f"/api/notes/{cid}/snapshots/2/uploads", json={"paths": pages}).status_code == 200


def test_a_snapshot_a_dataset_was_made_from_is_refused_with_the_dataset_named(lab):
    first = snapshot(lab, V1).json()
    cid = first["collection_id"]
    (made,) = lab.client.post(f"/api/notes/{cid}/snapshots/1/uploads", json={"paths": [f"{STATION}.md"]}).json()["uploads"]
    built = wait_built(lab, post_sources(lab, [{"type": "upload", "id": made["id"]}]).json()["id"])
    assert built.status == "ready", built.error
    preview = lab.client.get(f"/api/deletions/notes-snapshot/{cid}-1").json()
    assert preview["blocked"] is True
    assert preview["used_by"] == [f"dataset “{built.name}” ({built.id}), made from this snapshot"]
    refused = lab.client.post(f"/api/deletions/notes-snapshot/{cid}-1", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_in_use"
    assert (lab.data_dir / "notes" / cid / "snapshots" / "1" / "snapshot.json").is_file()


def test_the_newest_snapshot_deleted_never_gives_its_number_to_a_later_import(lab):
    first = snapshot(lab, V1).json()
    cid = first["collection_id"]
    assert snapshot(lab, V2).json()["number"] == 2
    preview = lab.client.get(f"/api/deletions/notes-snapshot/{cid}-2").json()
    assert lab.client.post(f"/api/deletions/notes-snapshot/{cid}-2", json={"token": preview["token"]}).status_code == 200
    again = snapshot(lab, V2).json()
    assert again["number"] == 3 and again["previous"] == 1
    assert lab.client.get("/api/notes").json()["collections"][0]["snapshots"] == [1, 3]


def test_the_last_snapshot_goes_and_the_collection_is_kept_empty(lab):
    first = snapshot(lab, V1).json()
    cid = first["collection_id"]
    preview = lab.client.get(f"/api/deletions/notes-snapshot/{cid}-1").json()
    # Every page's text is listed: no other snapshot keeps any of it.
    assert len(preview["items"]) == 1 + 4
    assert lab.client.post(f"/api/deletions/notes-snapshot/{cid}-1", json={"token": preview["token"]}).status_code == 200
    (collection,) = lab.client.get("/api/notes").json()["collections"]
    assert collection["id"] == cid and collection["snapshots"] == []
    assert list((lab.data_dir / "notes" / cid / "blobs").iterdir()) == []
    assert snapshot(lab, V1).json()["number"] == 2


def test_an_id_that_is_not_a_snapshot_is_not_found(lab):
    first = snapshot(lab, V1).json()
    cid = first["collection_id"]
    for bad in (f"{cid}-2", f"{cid}-0", f"{cid}-x", "nothing", f"{'0' * 12}-1", f"{cid}-01", "..-1"):
        assert lab.client.get(f"/api/deletions/notes-snapshot/{bad}").status_code == 404, bad


def test_the_kind_names_the_folders_it_removes_from():
    from modellab import deletion, deletion_kinds  # noqa: F401

    assert deletion.KINDS["notes-snapshot"].staging == (("notes", "*", "snapshots"), ("notes", "*", "blobs"))


def test_a_removal_cut_short_inside_a_collection_is_finished_at_start_up_and_a_link_there_is_left(lab, tmp_path):
    first = snapshot(lab, V1).json()
    cid = first["collection_id"]
    staged = lab.data_dir / "notes" / cid / "snapshots" / (".deleting-confirmed-" + "a" * 32)
    staged.mkdir()
    (staged / "snapshot.json").write_text("{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (lab.data_dir / "notes" / ("b" * 12)).symlink_to(outside, target_is_directory=True)
    (outside / "snapshots").mkdir()
    (outside / "snapshots" / (".deleting-confirmed-" + "c" * 32)).mkdir()
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS
    from modellab.app import create_app

    # A preview changes nothing; the next start finishes it.
    assert "finished" not in lab.client.get(f"/api/deletions/notes-snapshot/{cid}-1").json()
    assert staged.is_dir()
    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS)) as restarted:
        assert restarted.get(f"/api/deletions/notes-snapshot/{cid}-1").status_code == 200
    assert not staged.exists()
    assert (outside / "snapshots" / (".deleting-confirmed-" + "c" * 32)).is_dir() and (outside / "keep.txt").is_file()


def test_snapshots_are_listed_for_storage_with_what_one_deletion_takes(lab):
    first = snapshot(lab, V1).json()
    snapshot(lab, V2)
    cid = first["collection_id"]
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/notes-snapshot").json()}
    assert set(rows) == {f"{cid}-1", f"{cid}-2"}
    assert rows[f"{cid}-1"]["name"] == "Snapshot 1 of “Station notes”" and rows[f"{cid}-1"]["used_by"] == []
    preview = lab.client.get(f"/api/deletions/notes-snapshot/{cid}-1").json()
    assert rows[f"{cid}-1"]["bytes"] == preview["bytes"]
