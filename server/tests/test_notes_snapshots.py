"""Personal notes from a Notion export, kept as numbered snapshots (ticket lab-djc.3).

All exports here are authored ZIPs shaped like Notion's "Markdown & CSV" export: page
files named "Title <32 hex id>.md", a page's children in a folder of the same name, a
database as a CSV, attachments beside them. No account, no network.
"""

import json
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from test_datasets import post_sources, upload, wait_built

STATION = "Station 0123456789abcdef0123456789abcdef"
RACK = f"{STATION}/Rack 11111111111111111111111111111111.md"


def export(entries) -> bytes:
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as archive:
        for name, text in entries:
            archive.writestr(name, text)
    return data.getvalue()


V1 = [
    (f"{STATION}.md", "# Station\n\nFalcon has 3 servers.\n"),
    (RACK, "# Rack\n\nThe north rack holds the servers.\n"),
    (f"{STATION}/Tasks 22222222222222222222222222222222.csv", "Name,Status\nCheck generator,Done\nPaint mast,Open\n"),
    (f"{STATION}/diagram.png", b"\x89PNG\r\n\x1a\nnot really"),
    ("Loose note.md", "No id in this name."),
]
V2 = [
    (f"{STATION}.md", "# Station\n\nFalcon has 5 servers.\n"),
    (f"{STATION}/Rack room 11111111111111111111111111111111.md", "# Rack\n\nThe north rack holds the servers.\n"),
    (f"{STATION}/Power 33333333333333333333333333333333.md", "# Power\n\nThe generator runs on diesel.\n"),
    ("Loose note.md", "No id in this name."),
]


def snapshot(lab, entries, collection="Station notes", name="export.zip"):
    made = upload(lab, name, export(entries))
    return lab.client.post("/api/notes/snapshots", json={"upload_id": made["id"], "collection": collection})


def test_first_import_is_snapshot_one_with_titles_ids_and_hierarchy(lab):
    answer = snapshot(lab, V1)
    assert answer.status_code == 201, answer.text
    body = answer.json()
    assert body["number"] == 1 and body["previous"] is None and body["changes"] is None
    pages = {page["path"]: page for page in body["pages"]}
    station = pages[f"{STATION}.md"]
    assert station["title"] == "Station" and station["notion_id"] == "0123456789abcdef0123456789abcdef"
    assert station["kind"] == "page" and station["parents"] == []
    assert pages[RACK]["parents"] == ["Station"] and pages[RACK]["title"] == "Rack"
    tasks = pages[f"{STATION}/Tasks 22222222222222222222222222222222.csv"]
    assert tasks["kind"] == "database" and tasks["rows"] == 2
    picture = pages[f"{STATION}/diagram.png"]
    assert picture["kind"] == "attachment" and picture["text_sha256"] is None and picture["reason"]
    loose = pages["Loose note.md"]
    assert loose["notion_id"] is None and loose["title"] == "Loose note"
    assert body["counts"] == {"page": 3, "database": 1, "attachment": 1, "unreadable": 0}


def test_reimport_makes_a_new_snapshot_and_says_what_changed(lab):
    first = snapshot(lab, V1).json()
    second = snapshot(lab, V2).json()
    assert second["number"] == 2 and second["previous"] == 1 and second["collection_id"] == first["collection_id"]
    changes = {(c["status"], c["title"]) for c in second["changes"]}
    assert changes == {("changed", "Station"), ("renamed", "Rack room"), ("added", "Power"),
                       ("removed", "Tasks"), ("removed", "diagram"), ("unchanged", "Loose note")}
    station = next(c for c in second["changes"] if c["title"] == "Station")
    assert {"op": "removed", "text": "Falcon has 3 servers."} in station["lines"]
    assert {"op": "added", "text": "Falcon has 5 servers."} in station["lines"]
    # The first snapshot is still exactly as it was.
    again = lab.client.get(f"/api/notes/{first['collection_id']}/snapshots/1").json()
    assert again["pages"] == first["pages"]


def test_identical_reimport_makes_no_new_snapshot(lab):
    first = snapshot(lab, V1).json()
    same = snapshot(lab, V1)
    assert same.status_code == 200
    assert same.json()["number"] == 1 and same.json()["unchanged"] is True
    listing = lab.client.get("/api/notes").json()
    assert [len(c["snapshots"]) for c in listing["collections"]] == [1]
    assert listing["collections"][0]["id"] == first["collection_id"]


def test_pages_from_a_snapshot_become_uploads_with_their_snapshot_named(lab):
    first = snapshot(lab, V1).json()
    snapshot(lab, V2)
    answer = lab.client.post(f"/api/notes/{first['collection_id']}/snapshots/1/uploads", json={"paths": [f"{STATION}.md"]})
    assert answer.status_code == 200, answer.text
    (made,) = answer.json()["uploads"]
    assert made["archive_name"] == "Station notes, snapshot 1"
    built = post_sources(lab, [{"type": "upload", "id": made["id"]}])
    finished = wait_built(lab, built.json()["id"])
    assert finished.status == "ready", finished.error
    assert "Falcon has 3 servers." in finished.preview  # snapshot 1, not the newer text
    assert finished.sources[0]["archive_name"] == "Station notes, snapshot 1"


def test_attachments_cannot_be_made_into_uploads(lab):
    first = snapshot(lab, V1).json()
    answer = lab.client.post(f"/api/notes/{first['collection_id']}/snapshots/1/uploads", json={"paths": [f"{STATION}/diagram.png"]})
    assert answer.status_code == 400


@pytest.mark.parametrize("entries", [
    [("../outside.md", "escape")],
    [("/absolute.md", "escape")],
])
def test_unsafe_names_are_refused_and_nothing_is_kept(lab, entries):
    answer = snapshot(lab, entries)
    assert answer.status_code == 400
    assert lab.client.get("/api/notes").json()["collections"] == []


def test_a_damaged_zip_is_refused(lab):
    made = upload(lab, "broken.zip", b"PK\x03\x04 not a zip")
    answer = lab.client.post("/api/notes/snapshots", json={"upload_id": made["id"], "collection": "Notes"})
    assert answer.status_code == 400
    assert lab.client.get("/api/notes").json()["collections"] == []


def test_a_page_that_is_not_utf8_is_listed_as_unreadable(lab):
    body = snapshot(lab, [("Bad 44444444444444444444444444444444.md", b"\xff\xfe\x00broken")]).json()
    (page,) = body["pages"]
    assert page["kind"] == "unreadable" and page["reason"]


def test_diff_between_any_two_snapshots(lab):
    first = snapshot(lab, V1).json()
    snapshot(lab, V2)
    answer = lab.client.get(f"/api/notes/{first['collection_id']}/diff", params={"older": 1, "newer": 2})
    assert answer.status_code == 200
    assert {c["status"] for c in answer.json()["changes"]} >= {"changed", "added", "removed", "renamed"}
    assert lab.client.get(f"/api/notes/{first['collection_id']}/diff", params={"older": 2, "newer": 9}).status_code == 404


def test_snapshot_files_are_written_once(lab):
    first = snapshot(lab, V1).json()
    folder = lab.data_dir / "notes" / first["collection_id"] / "snapshots" / "1"
    manifest = json.loads((folder / "snapshot.json").read_text())
    assert manifest["number"] == 1 and manifest["zip_sha256"]
    before = (folder / "snapshot.json").stat().st_mtime_ns
    snapshot(lab, V2)
    assert (folder / "snapshot.json").stat().st_mtime_ns == before


def test_the_same_export_in_another_order_makes_no_new_snapshot(lab):
    snapshot(lab, V1)
    same = snapshot(lab, list(reversed(V1)))
    assert same.status_code == 200 and same.json()["unchanged"] is True


def test_a_page_and_a_database_sharing_one_id_are_matched_separately(lab):
    shared = "44444444444444444444444444444444"
    older = [(f"Tasks {shared}.md", "# Tasks\n"), (f"Tasks {shared}.csv", "Name\nPaint mast\n")]
    newer = [(f"Tasks {shared}.md", "# Tasks\n"), (f"Tasks {shared}.csv", "Name\nPaint mast\nCheck generator\n")]
    snapshot(lab, older)
    changes = {(c["status"], c["path"]) for c in snapshot(lab, newer).json()["changes"]}
    assert changes == {("unchanged", f"Tasks {shared}.md"), ("changed", f"Tasks {shared}.csv")}
