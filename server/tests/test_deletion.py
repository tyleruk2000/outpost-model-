"""The shared preview-then-confirm deletion (modellab/deletion.py)."""
import os
from types import SimpleNamespace

import pytest

from modellab import deletion
from modellab.errors import LabError


@pytest.fixture
def notes(tmp_path):
    """A data folder with two saved 'notes' records and a file that is not the lab's."""
    data = tmp_path / "data"
    for name, text in (("a1", "first"), ("b2", "second")):
        (data / "notes" / name).mkdir(parents=True)
        (data / "notes" / name / "page.txt").write_text(text)
    outside = tmp_path / "outside.txt"
    outside.write_text("the owner's file")
    state = SimpleNamespace(data_dir=data, users={}, working=None)

    def listing(state, item_id):
        return [deletion.Item("note", item_id, f"Note {item_id}", ("notes", item_id),
                              used_by=tuple(state.users.get(item_id, ())))]

    deletion.register(deletion.Kind("test-notes", "note", listing,
                                    working=lambda state, item_id: state.working, staging=(("notes",),)))
    yield state, data, outside
    deletion.KINDS.pop("test-notes")


def test_the_preview_lists_sizes_and_changes_nothing(notes):
    state, data, _ = notes
    shown = deletion.preview(state, "test-notes", "a1")
    assert [(i["id"], i["path"], i["files"], i["bytes"]) for i in shown["items"]] == [("a1", "notes/a1", 1, 5)]
    assert shown["bytes"] == 5 and shown["blocked"] is False and shown["used_by"] == []
    assert shown["expires_in"] == deletion.TOKEN_SECONDS
    assert (data / "notes" / "a1" / "page.txt").read_text() == "first"


def test_confirming_removes_exactly_what_was_listed(notes):
    state, data, outside = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    done = deletion.confirm(state, "test-notes", "a1", token)
    assert done["files"] == 1 and done["bytes"] == 5 and [i["id"] for i in done["deleted"]] == ["a1"]
    assert not (data / "notes" / "a1").exists()
    assert (data / "notes" / "b2" / "page.txt").read_text() == "second"
    assert outside.read_text() == "the owner's file"
    assert [n for n in os.listdir(data / "notes")] == ["b2"]  # no hidden leftovers


def test_a_token_is_bound_to_its_record(notes):
    state, data, _ = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    with pytest.raises(LabError) as refused:
        deletion.confirm(state, "test-notes", "b2", token)
    assert refused.value.code == "deletion_preview_stale"
    assert (data / "notes" / "b2").exists()


def test_a_changed_record_is_refused_as_stale(notes):
    state, data, _ = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    (data / "notes" / "a1" / "late.txt").write_text("written after the preview")
    with pytest.raises(LabError) as refused:
        deletion.confirm(state, "test-notes", "a1", token)
    assert refused.value.code == "deletion_preview_stale" and refused.value.status == 409
    assert (data / "notes" / "a1" / "late.txt").exists()


def test_forged_and_expired_tokens_are_refused(notes, monkeypatch):
    state, data, _ = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    issued, mac = token.split(".")
    for forged in ("", "nonsense", f"{issued}.{'0' * 64}", f"{int(issued) + 1}.{mac}"):
        with pytest.raises(LabError):
            deletion.confirm(state, "test-notes", "a1", forged)
    now = deletion.time.time()
    monkeypatch.setattr(deletion.time, "time", lambda: now + deletion.TOKEN_SECONDS + 5)
    with pytest.raises(LabError) as refused:
        deletion.confirm(state, "test-notes", "a1", token)
    assert refused.value.code == "deletion_preview_stale"
    assert (data / "notes" / "a1").exists()


def test_evidence_a_saved_record_points_at_is_refused_with_the_reason(notes):
    state, data, _ = notes
    state.users["a1"] = ["run 0123456789ab"]
    shown = deletion.preview(state, "test-notes", "a1")
    assert shown["blocked"] is True and shown["items"][0]["used_by"] == ["run 0123456789ab"]
    with pytest.raises(LabError) as refused:
        deletion.confirm(state, "test-notes", "a1", shown["token"])
    assert refused.value.code == "deletion_in_use" and "run 0123456789ab" in refused.value.message
    assert (data / "notes" / "a1").exists()


def test_nothing_is_deleted_while_work_uses_the_record(notes):
    state, data, _ = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    state.working = "A search is reading it"
    with pytest.raises(LabError) as refused:
        deletion.confirm(state, "test-notes", "a1", token)
    assert refused.value.code == "deletion_busy" and refused.value.message == "A search is reading it, so this note cannot be deleted now."
    assert (data / "notes" / "a1").exists()


def test_a_link_in_the_records_place_is_never_followed(notes):
    state, data, outside = notes
    (data / "notes" / "c3").symlink_to(outside.parent)
    with pytest.raises(LabError) as refused:
        deletion.preview(state, "test-notes", "c3")
    assert refused.value.code == "deletion_not_ours"
    assert outside.read_text() == "the owner's file"


def test_a_link_inside_a_record_is_removed_as_a_link(notes):
    state, data, outside = notes
    (data / "notes" / "a1" / "elsewhere").symlink_to(outside)
    token = deletion.preview(state, "test-notes", "a1")["token"]
    deletion.confirm(state, "test-notes", "a1", token)
    assert not (data / "notes" / "a1").exists() and outside.read_text() == "the owner's file"


def test_a_linked_folder_on_the_way_is_refused(notes, tmp_path):
    state, data, _ = notes
    elsewhere = tmp_path / "elsewhere" / "notes" / "a1"
    elsewhere.mkdir(parents=True)
    (elsewhere / "page.txt").write_text("not the lab's")
    os.rename(data / "notes", tmp_path / "moved")
    (data / "notes").symlink_to(tmp_path / "elsewhere" / "notes")
    with pytest.raises(LabError) as refused:
        deletion.preview(state, "test-notes", "a1")
    assert refused.value.code == "deletion_not_ours"
    assert (elsewhere / "page.txt").exists()


def test_a_place_outside_the_data_folder_is_refused(notes):
    state, _, _ = notes
    for path in (("..", "outside.txt"), ("notes", ".."), ("notes/a1",), ()):
        with pytest.raises(LabError) as refused:
            deletion.measure(state.data_dir, deletion.Item("note", "x", "x", path))
        assert refused.value.code == "deletion_not_ours"


def test_an_unknown_record_is_not_found(notes):
    state, _, _ = notes
    with pytest.raises(LabError) as missing:
        deletion.preview(state, "test-notes", "zz")
    assert missing.value.status == 404
    with pytest.raises(LabError) as unknown:
        deletion.preview(state, "no-such-kind", "a1")
    assert unknown.value.code == "deletion_unknown_kind"


def test_the_routes_preview_and_confirm(lab, notes):
    _, data, _ = notes
    assert data == lab.data_dir  # both fixtures use the test's own data folder
    lab.app.state.users = {}
    lab.app.state.working = None
    shown = lab.client.get("/api/deletions/test-notes/a1").json()
    assert shown["bytes"] == 5
    assert lab.client.post("/api/deletions/test-notes/a1", json={}).status_code == 422
    assert lab.client.post("/api/deletions/test-notes/a1", json={"token": "x", "more": 1}).status_code == 422
    done = lab.client.post("/api/deletions/test-notes/a1", json={"token": shown["token"]})
    assert done.status_code == 200 and done.json()["bytes"] == 5
    assert not (lab.data_dir / "notes" / "a1").exists()


def test_a_removal_cut_short_is_finished_at_start_up_and_nothing_else_is_touched(notes, monkeypatch, tmp_path):
    """A confirmed deletion renames the record to `.deleting-confirmed-<32 hex>` before
    emptying it. If the lab stops between the two, the next start (or the next
    confirmation), under the same lock as every removal, empties exactly such names in the
    folders the kinds remove from: nothing anyone else named, nothing elsewhere, no link
    followed. A preview changes nothing."""
    state, data, outside = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    real = deletion.Folder.remove_folder

    def cut_short(folder, name):
        if name.startswith(".deleting-confirmed-"):
            raise KeyboardInterrupt  # the lab stopped after the rename
        return real(folder, name)

    monkeypatch.setattr(deletion.Folder, "remove_folder", cut_short)
    with pytest.raises(KeyboardInterrupt):
        deletion.confirm(state, "test-notes", "a1", token)
    monkeypatch.setattr(deletion.Folder, "remove_folder", real)
    staged = [name for name in os.listdir(data / "notes") if name.startswith(".")]
    assert len(staged) == 1 and deletion.STAGED.fullmatch(staged[0])
    # Look-alikes the helper did not make, a link with the helper's name, and the same
    # name in a folder no kind removes from all stay.
    (data / "notes" / (".deleting-" + "c" * 32)).mkdir()  # the knowledge store's pattern
    (data / "notes" / (".deleting-confirmed-" + "d" * 31)).mkdir()  # not exactly 32 hex
    os.symlink(outside, data / "notes" / (".deleting-confirmed-" + "e" * 32))
    (data / "elsewhere" / (".deleting-confirmed-" + "f" * 32)).mkdir(parents=True)
    before = sorted(os.listdir(data / "notes"))
    shown = deletion.preview(state, "test-notes", "b2")
    assert "finished" not in shown and sorted(os.listdir(data / "notes")) == before
    assert deletion.finish_interrupted(data) == [f"notes/{staged[0]}"]
    assert sorted(os.listdir(data / "notes")) == sorted([
        "b2", ".deleting-" + "c" * 32, ".deleting-confirmed-" + "d" * 31, ".deleting-confirmed-" + "e" * 32])
    assert outside.read_text() == "the owner's file"
    assert (data / "elsewhere" / (".deleting-confirmed-" + "f" * 32)).is_dir()
    assert deletion.finish_interrupted(data) == []


def test_a_confirmation_finishes_a_removal_cut_short_first_and_says_so(notes, monkeypatch):
    state, data, _ = notes
    token = deletion.preview(state, "test-notes", "a1")["token"]
    real = deletion.Folder.remove_folder

    def cut_short(folder, name):
        if name.startswith(".deleting-confirmed-"):
            raise KeyboardInterrupt
        return real(folder, name)

    monkeypatch.setattr(deletion.Folder, "remove_folder", cut_short)
    with pytest.raises(KeyboardInterrupt):
        deletion.confirm(state, "test-notes", "a1", token)
    monkeypatch.setattr(deletion.Folder, "remove_folder", real)
    staged, = [name for name in os.listdir(data / "notes") if name.startswith(".")]
    done = deletion.confirm(state, "test-notes", "b2", deletion.preview(state, "test-notes", "b2")["token"])
    assert done["finished"] == [f"notes/{staged}"]
    assert os.listdir(data / "notes") == []


def test_what_goes_outside_the_data_folder_is_shown_and_bound_by_the_token(notes):
    """A kind whose deletion also removes files outside the data folder (a run's archive
    copy, weights on a named location) says so in words; the token binds those words, and
    a deletion with nothing left inside the data folder but something outside still runs."""
    from dataclasses import replace

    state, data, _ = notes
    state.outside = ["Its saved steps in the archive folder"]
    removed = []
    deletion.register(replace(deletion.KINDS["test-notes"], name="test-outside",
                              elsewhere=lambda state, item_id: list(state.outside),
                              delete=lambda state, item_id, items: removed.append([i.id for i in items]) or {"note": "done"}))
    try:
        shown = deletion.preview(state, "test-outside", "a1")
        assert shown["elsewhere"] == ["Its saved steps in the archive folder"]
        state.outside = ["Its saved steps on the location “Disk”"]
        with pytest.raises(LabError) as refused:
            deletion.confirm(state, "test-outside", "a1", shown["token"])
        assert refused.value.code == "deletion_preview_stale"
        # Nothing inside the data folder, something outside: previewed and confirmed.
        shown = deletion.preview(state, "test-outside", "zz")
        assert shown["items"] == [] and shown["elsewhere"] == ["Its saved steps on the location “Disk”"]
        done = deletion.confirm(state, "test-outside", "zz", shown["token"])
        assert removed == [[]] and done["note"] == "done" and done["elsewhere"] == shown["elsewhere"]
        state.outside = []
        with pytest.raises(LabError) as missing:
            deletion.preview(state, "test-outside", "zz")
        assert missing.value.code == "deletion_not_found"
    finally:
        deletion.KINDS.pop("test-outside")
    assert deletion.preview(state, "test-notes", "a1")["elsewhere"] == []
