"""Removing the lab's own folder from a storage location, after a preview.

A second temporary folder stands in for a NAS: no network drive is used here. The lab
writes only inside `.modellab-<id>` on the chosen parent; removing it must read and
touch nothing else, refuse while a saved item still uses it, and remove only what the
person previewed.
"""

import json
import os

from modellab import locations
from test_locations import add


def provision(lab, lid):
    with locations.owned_folder(lab.data_dir, lid, "tokens", "abc", create=True) as folder:
        folder.write("train-00000.bin", b"x" * 1000)
        folder.write("manifest.json", b"{}")


def test_preview_lists_only_the_labs_own_folder(lab, tmp_path):
    disk = tmp_path / "nas"
    lid = add(lab, disk)
    (disk / "family photos").mkdir()
    (disk / "family photos" / "a.jpg").write_bytes(b"y" * 50)
    answer = lab.client.get(f"/api/storage/locations/{lid}/owned")
    assert answer.status_code == 200 and answer.json()["exists"] is False
    provision(lab, lid)
    preview = lab.client.get(f"/api/storage/locations/{lid}/owned").json()
    assert preview["exists"] is True and preview["folder"] == str(disk / f".modellab-{lid}")
    assert preview["files"] == 2 and preview["bytes"] == 1002
    assert preview["collections"] == [{"name": "tokens", "files": 2, "bytes": 1002}]
    assert preview["users"] == []


def test_remove_after_preview_deletes_only_the_labs_folder(lab, tmp_path):
    disk = tmp_path / "nas"
    lid = add(lab, disk)
    (disk / "notes.txt").write_text("the owner's file")
    outside = tmp_path / "outside.txt"
    outside.write_text("not ours")
    provision(lab, lid)
    with locations.owned_folder(lab.data_dir, lid, "tokens", "abc") as folder:
        os.symlink(outside, folder.path / "link")  # a link inside must not be followed
    preview = lab.client.get(f"/api/storage/locations/{lid}/owned").json()
    answer = lab.client.post(f"/api/storage/locations/{lid}/owned/remove", json={"files": preview["files"], "bytes": preview["bytes"]})
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"removed": True, "files": preview["files"], "bytes": preview["bytes"]}
    assert sorted(path.name for path in disk.iterdir()) == ["notes.txt"]
    assert (disk / "notes.txt").read_text() == "the owner's file" and outside.read_text() == "not ours"
    # The location stays registered and can be written to again.
    assert lid in {row["id"] for row in lab.client.get("/api/storage/locations").json()["locations"]}
    provision(lab, lid)


def test_remove_refuses_when_the_folder_changed_since_the_preview(lab, tmp_path):
    disk = tmp_path / "nas"
    lid = add(lab, disk)
    provision(lab, lid)
    answer = lab.client.post(f"/api/storage/locations/{lid}/owned/remove", json={"files": 1, "bytes": 1000})
    assert answer.status_code == 409 and answer.json()["error"]["code"] == "location_changed"
    assert (disk / f".modellab-{lid}").is_dir()


def test_remove_refuses_while_a_run_uses_the_location_and_names_it(lab, tmp_path):
    disk = tmp_path / "nas"
    lid = add(lab, disk)
    provision(lab, lid)
    run = lab.data_dir / "runs" / "aaaaaaaaaaaa"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"id": "aaaaaaaaaaaa", "config": {"token_location_id": lid}}))
    preview = lab.client.get(f"/api/storage/locations/{lid}/owned").json()
    assert preview["users"] == ["Run aaaaaaaaaaaa"]
    answer = lab.client.post(f"/api/storage/locations/{lid}/owned/remove", json={"files": preview["files"], "bytes": preview["bytes"]})
    assert answer.status_code == 409 and answer.json()["error"]["code"] == "location_in_use"
    assert (disk / f".modellab-{lid}").is_dir()


def test_a_folder_without_the_labs_marker_is_never_removed(lab, tmp_path):
    disk = tmp_path / "nas"
    lid = add(lab, disk)
    provision(lab, lid)
    (disk / f".modellab-{lid}" / ".modellab-location.json").write_text('{"id": "' + "0" * 32 + '"}')
    answer = lab.client.get(f"/api/storage/locations/{lid}/owned")
    assert answer.status_code == 409
    assert lab.client.post(f"/api/storage/locations/{lid}/owned/remove", json={"files": 2, "bytes": 1002}).status_code == 409
    assert (disk / f".modellab-{lid}").is_dir()


def test_the_lab_data_folder_has_no_owned_folder_to_remove(lab):
    assert lab.client.get("/api/storage/locations/local/owned").status_code == 400


def test_a_link_in_place_of_the_labs_folder_is_refused_and_not_followed(lab, tmp_path):
    import shutil
    disk = tmp_path / "nas"
    lid = add(lab, disk)
    provision(lab, lid)
    owned = disk / f".modellab-{lid}"
    elsewhere = tmp_path / "elsewhere"
    shutil.copytree(owned, elsewhere)  # carries the lab's real mark
    (elsewhere / "precious.txt").write_text("keep")
    shutil.rmtree(owned)
    os.symlink(elsewhere, owned)
    answer = lab.client.get(f"/api/storage/locations/{lid}/owned")
    assert answer.status_code == 409 and answer.json()["error"]["code"] == "location_not_ours"
    assert lab.client.post(f"/api/storage/locations/{lid}/owned/remove", json={"files": 2, "bytes": 1002}).status_code == 409
    assert (elsewhere / "precious.txt").read_text() == "keep" and owned.is_symlink()
