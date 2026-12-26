"""Storage through the HTTP API, with every file on the test's temporary disks."""

import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS, wait_for_tokeniser
from modellab.app import create_app
from modellab.datasets import builds
from modellab.training.runs import RunStore
from test_datasets import wait_built
from shared_deletion import delete_item


def upload(lab):
    response = lab.client.post("/api/uploads", files={"file": ("chapter.txt", b"A chapter of local text.")})
    assert response.status_code == 200
    return response.json()


def test_storage_lists_every_kind_and_counts_files_in_their_folders(lab):
    client = lab.client
    response = client.get("/api/storage")
    assert response.status_code == 200
    space = response.json()
    disk = shutil.disk_usage(lab.data_dir)
    assert space["data_dir"] == str(lab.data_dir)
    assert space["total_bytes"] == disk.total and 0 < space["free_bytes"] <= disk.total
    assert space["items"] == [] and space["archive"] is None and space["transfers"] == []

    uploaded = upload(lab)
    dataset = client.post("/api/datasets", json={"name": "Chapters"}).json()
    tokeniser = client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    run = RunStore(lab.data_dir).create("gpt", {"tokeniser_id": tokeniser["id"]})
    expected_ids = {"run": run.id, "dataset": dataset["id"], "upload": uploaded["id"], "tokeniser": tokeniser["id"]}

    items = client.get("/api/storage").json()["items"]
    assert {item["type"]: item["id"] for item in items} == expected_ids and len(items) == 4
    for item in items:
        directory = lab.data_dir / (item["type"] + "s") / item["id"]
        expected = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        assert item["bytes"] == expected
        assert item["archived"] is False and item["name"]
    names = {item["type"]: item["name"] for item in items}
    assert names["dataset"] == "Chapters" and names["upload"] == "chapter.txt"


def test_settings_keeps_internal_identity_and_recognises_a_disconnected_archive(lab, tmp_path):
    client = lab.client
    disk = tmp_path / "archive"
    disk.mkdir()
    response = client.put("/api/settings", json={"archive_dir": str(disk), "openai_api": True})
    assert response.status_code == 200
    assert response.json() == {"openai_api": True, "mcp_server": False, "archive_dir": str(disk)}
    marker = disk / ".modellab-archive.json"
    marker_data = json.loads(marker.read_text())
    saved = json.loads((lab.data_dir / "settings.json").read_text())
    assert saved["archive_id"] == marker_data["id"]
    assert client.get("/api/storage").json()["archive"]["connected"] is True
    # Changing the API switch leaves both the path and the expected id in place.
    assert client.put("/api/settings", json={"openai_api": False}).json()["archive_dir"] == str(disk)

    disk.rename(tmp_path / "unmounted")
    disk.mkdir()
    for contents in (None, '{"id": "another-disk"}'):
        if contents:
            marker.write_text(contents)
        with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS)) as restarted:
            assert restarted.get("/api/storage").json()["archive"] == {
                "path": str(disk), "connected": False, "free_bytes": None,
            }
        assert (marker.read_text() if marker.exists() else None) == contents
    assert client.put("/api/settings", json={"archive_dir": None}).status_code == 200
    assert client.get("/api/storage").json()["archive"] is None
    assert client.get("/api/settings").json() == {"openai_api": False, "mcp_server": False}


def test_archive_folder_must_exist_and_be_separate_from_the_data_folder(lab, tmp_path):
    inside = lab.data_dir / "inside"
    inside.mkdir()
    alias = tmp_path / "path-to-inside"
    alias.symlink_to(inside, target_is_directory=True)
    for path in (inside, tmp_path, lab.data_dir, alias, tmp_path / "missing"):
        response = lab.client.put("/api/settings", json={"archive_dir": str(path), "openai_api": True})
        assert response.status_code == 400, response.text
        assert response.json()["error"]["code"] == "bad_archive_dir"
        assert not (path / ".modellab-archive.json").exists()
    assert lab.client.get("/api/settings").json() == {"openai_api": False, "mcp_server": False}
    assert not (tmp_path / "missing").exists()


def test_deleting_a_tokeniser_checks_its_training_and_run_references(lab, monkeypatch):
    from modellab.tokenisers import fitting_input
    from modellab.tokenisers import store as tokenisers

    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    entered, release = threading.Event(), threading.Event()
    capture = fitting_input.capture

    def held_read(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return capture(*args, **kwargs)

    monkeypatch.setattr(tokenisers, "CHAR_IN_REQUEST_CHARS", 0)
    monkeypatch.setattr(fitting_input, "capture", held_read)
    try:
        making = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"})
        assert making.status_code == 200, making.text
        tokeniser = making.json()
        assert tokeniser["status"] == "training"
        assert entered.wait(10)
        response = delete_item(lab.client, "tokeniser", tokeniser["id"])
        assert response.status_code == 409 and response.json()["error"]["code"] == "deletion_busy"
        assert response.json()["error"]["message"].startswith("This tokeniser is still training")
    finally:
        release.set()

    wait_for_tokeniser(lab, tokeniser["id"])
    info_path = lab.data_dir / "tokenisers" / tokeniser["id"] / "info.json"
    runs = RunStore(lab.data_dir)
    run = runs.create("gpt", {"dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]})
    runs.set_status(run.id, "finished")
    response = delete_item(lab.client, "tokeniser", tokeniser["id"])
    assert response.status_code == 409 and response.json()["error"]["code"] == "deletion_in_use"
    assert f"run {run.id}" in response.json()["error"]["message"]
    assert delete_item(lab.client, "run", run.id).status_code == 200
    response = delete_item(lab.client, "tokeniser", tokeniser["id"])
    assert response.status_code == 200 and [item["id"] for item in response.json()["deleted"]] == [tokeniser["id"]]
    assert not info_path.parent.exists()
    assert delete_item(lab.client, "dataset", dataset['id']).status_code == 200


@pytest.mark.parametrize("background", [False, True])
def test_upload_in_use_stays_until_the_dataset_has_its_own_copy(lab, monkeypatch, background):
    uploaded = upload(lab)
    paused, resume = threading.Event(), threading.Event()
    gather = builds._gather

    def hold_before_copy(*args, **kwargs):
        paused.set()
        assert resume.wait(10)
        return gather(*args, **kwargs)

    monkeypatch.setattr(builds, "_gather", hold_before_copy)
    if background:
        monkeypatch.setattr(builds, "IN_REQUEST_BYTES", 1)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(
            lab.client.post, "/api/datasets",
            json={"name": "From upload", "sources": [{"type": "upload", "id": uploaded["id"]}]},
        )
        try:
            assert paused.wait(10)
            response = delete_item(lab.client, "upload", uploaded["id"])
            assert response.status_code == 409 and response.json()["error"]["code"] == "upload_in_use"
        finally:
            resume.set()
        dataset = pending.result(timeout=10).json()
    if background:
        assert wait_built(lab, dataset["id"]).status == "ready"
    else:
        assert dataset["status"] == "ready"
    removed = delete_item(lab.client, "upload", uploaded["id"])
    assert removed.status_code == 200 and [item["id"] for item in removed.json()["deleted"]] == [uploaded["id"]]
    assert not (lab.data_dir / "uploads" / uploaded["id"]).exists()
    assert (lab.data_dir / "datasets" / dataset["id"] / "sources" / "1-chapter.txt").read_bytes() == b"A chapter of local text."


def test_folder_named_in_damaged_settings_without_a_known_id_is_disconnected(lab, tmp_path):
    disk = tmp_path / "lost-identity"
    disk.mkdir()
    (lab.data_dir / "settings.json").write_text(json.dumps({"archive_dir": str(disk)}))
    assert lab.client.get("/api/storage").json()["archive"] == {
        "path": str(disk), "connected": False, "free_bytes": None,
    }
    assert not (disk / ".modellab-archive.json").exists()


@pytest.mark.parametrize("kind", ["tokeniser", "upload"])
@pytest.mark.parametrize("linked", ["root", "item"])
def test_storage_never_lists_or_deletes_through_a_linked_item_folder(lab, tmp_path, kind, linked):
    if kind == "upload":
        item_id = upload(lab)["id"]
    else:
        dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
        item_id = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()["id"]
    root = lab.data_dir / (kind + "s")
    path = root if linked == "root" else root / item_id
    elsewhere = tmp_path / "elsewhere"
    path.rename(elsewhere)
    path.symlink_to(elsewhere, target_is_directory=True)
    payload = {entry: entry.read_bytes() for entry in elsewhere.rglob("*") if entry.is_file()}
    assert payload
    assert all(item["id"] != item_id for item in lab.client.get("/api/storage").json()["items"])
    removal = delete_item(lab.client, kind, item_id)
    # The preview measures the item without following the link and refuses it, in words.
    assert (removal.status_code, removal.json()["error"]["code"]) == (409, "deletion_not_ours"), removal.text
    assert {entry: entry.read_bytes() for entry in payload} == payload and path.is_symlink()


def test_inventory_retains_last_transfer_and_identifies_bytes_on_a_disconnected_disk(lab, tmp_path):
    archive = tmp_path / "disk"
    archive.mkdir()
    assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {})
    store.set_status(run.id, "finished")
    directory = lab.data_dir / "runs" / run.id
    content = b"saved weights"
    (directory / "checkpoints" / "step_1.pt").write_bytes(content)
    settled = threading.Event()
    lab.app.state.bus.listen(lambda event: settled.set()
                             if event["type"] == "storage.progress" and event["status"] == "done" else None)
    response = lab.client.post(f"/api/runs/{run.id}/archive")
    assert response.status_code == 202 and response.json()["action"] == "archive"
    assert settled.wait(5)

    archive.rename(tmp_path / "disconnected")
    snapshot = lab.client.get("/api/storage").json()
    assert snapshot["archive"]["connected"] is False
    assert snapshot["transfers"] == [{
        "type": "storage.progress", "run_id": run.id, "action": "archive", "status": "done",
        "done": len(content), "total": len(content), "error": None,
    }]
    item, = snapshot["items"]
    assert item["archived"] is True and item["archived_bytes"] == len(content)
    local_bytes = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
    assert item["bytes"] == local_bytes + len(content)


@pytest.mark.parametrize("kind", ["upload", "tokeniser"])
def test_restart_preserves_foreign_staging_and_resumes_a_real_delete(lab, monkeypatch, kind):
    from modellab import staged_delete, storage_routes

    root = lab.data_dir / (kind + "s")
    if kind == "upload":
        item = upload(lab)
    else:
        dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
        item = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    foreign = root / ".deleting-0123456789ab"
    foreign.mkdir()
    (foreign / "notes").write_text("keep")
    # Even an empty destination belongs to whoever created it.
    staged = root / (".deleting-" + item["id"])
    staged.mkdir()
    inode = staged.stat().st_ino
    # Both go through the shared preview and confirmation, whose removal for these two
    # kinds is the receipted `staged_delete` (deletion_kinds.py).
    def remove():
        return delete_item(lab.client, kind, item["id"])

    response = remove()
    assert response.status_code == 409 and response.json()["error"]["code"] == "delete_failed"
    assert staged.stat().st_ino == inode and (root / item["id"]).is_dir()
    staged.rmdir()
    # Leave an actual HTTP deletion between its rename and its final cleanup.
    with monkeypatch.context() as hook:
        hook.setattr(staged_delete, "finish_delete", lambda _staged: None)
        assert remove().status_code == 200
    private, = [path for path in root.glob(".deleting-" + item["id"] + "-*") if path.is_dir()]
    staged = private / "item"
    assert staged.is_dir()
    # A partial removal can already have taken the original item's metadata.
    for file in staged.iterdir():
        if file.is_file():
            file.unlink()
    (staged / "link").symlink_to(foreign, target_is_directory=True)
    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS)) as restarted:
        assert restarted.get("/api/storage").status_code == 200
    assert not staged.exists() and (foreign / "notes").read_text() == "keep"


def test_damaged_archive_record_names_the_affected_run_and_keeps_neighbours(lab):
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {})
    store.set_status(run.id, "finished")
    journal = lab.data_dir / "runs" / run.id / "archive.json"
    journal.write_text("{")
    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS)) as restarted:
        damaged, = restarted.get("/api/storage").json()["items"]
        assert damaged["id"] == run.id and damaged["type"] == "run"
        assert damaged["bytes"] is None and damaged["archived"] is None
        assert damaged["error"]["code"] == "archive_files" and damaged["error"]["hint"]
        neighbour = store.create("gpt", {})
        assert {item["id"] for item in restarted.get("/api/storage").json()["items"]} == {run.id, neighbour.id}
        assert restarted.get(f"/api/runs/{neighbour.id}").status_code == 200
        for suffix in ("/archive", "/restore"):
            assert restarted.post(f"/api/runs/{run.id}" + suffix).json()["error"]["code"] == "archive_files"
        assert delete_item(restarted, "run", run.id).json()["error"]["code"] == "archive_files"
    assert journal.read_text() == "{"


@pytest.mark.parametrize("replaced", ["directory", "receipt", "unpublished rename"])
def test_restart_verifies_deletion_evidence_before_touching_files(lab, monkeypatch, replaced):
    from modellab import staged_delete

    item = upload(lab)
    item_id = item["id"]
    root = lab.data_dir / "uploads"
    with monkeypatch.context() as hook:
        hook.setattr(staged_delete, "finish_delete", lambda _staged: None)
        assert delete_item(lab.client, "upload", item_id).status_code == 200
    private, = [path for path in root.glob(".deleting-" + item_id + "-*") if path.is_dir()]
    staged = private / "item"
    receipt = private.with_suffix(".json")
    if replaced == "directory":
        staged.rename(root / "original-item")
        staged.mkdir()
        (staged / "personal").write_text("keep")
    elif replaced == "receipt":
        # A malformed file with a valid prefix is still a damaged receipt.
        receipt.write_bytes(receipt.read_bytes().ljust(600) + b"other content")
    else:
        staged.rename(root / item_id)
    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS)):
        pass
    if replaced == "directory":
        assert (staged / "personal").read_text() == "keep"
    elif replaced == "receipt":
        assert (staged / item["name"]).read_bytes() == b"A chapter of local text."
    else:
        assert (root / item_id / item["name"]).is_file() and not receipt.exists()


def test_staging_keeps_a_replacement_for_the_directory_that_was_approved(lab):
    from modellab.errors import LabError
    from modellab.staged_delete import stage_delete

    item = upload(lab)
    directory = lab.data_dir / "uploads" / item["id"]
    expected = directory.stat()
    directory.rename(directory.with_name("original"))
    directory.mkdir()
    with pytest.raises(LabError, match="directory has changed"):
        stage_delete(directory, expected=expected)
    assert directory.is_dir() and not list(directory.parent.glob(".deleting-*"))


def test_final_cleanup_keeps_the_directory_substituted_after_the_receipt_check(lab, monkeypatch):
    from modellab import staged_delete
    from modellab.errors import LabError

    item = upload(lab)
    root = lab.data_dir / "uploads"
    pending = staged_delete.stage_delete(root / item["id"])
    path = pending / "item"
    renamed = root / "original"
    real_receipt = staged_delete._receipt

    def swap_after_read(*args):
        identity = real_receipt(*args)
        path.rename(renamed)
        path.mkdir()
        (path / "personal").write_text("keep")
        return identity

    with monkeypatch.context() as hook:
        hook.setattr(staged_delete, "_receipt", swap_after_read)
        with pytest.raises(LabError):
            staged_delete.finish_delete(pending)
    assert (path / "personal").read_text() == "keep" and pending.with_suffix(".json").is_file()
    path.rename(root / "personal-folder")
    renamed.rename(path)
    assert staged_delete.recover_deletes(root) == [pending]
    assert (root / "personal-folder" / "personal").is_file()


@pytest.mark.parametrize("which", ["item", "staging"])
def test_renaming_an_open_directory_does_not_prove_its_removal(lab, monkeypatch, which):
    from modellab import staged_delete
    from modellab.errors import LabError

    item = upload(lab)
    root = lab.data_dir / "uploads"
    pending = staged_delete.stage_delete(root / item["id"])
    original = pending / "item" if which == "item" else pending
    moved = root / "moved"
    rmdir = staged_delete.Folder.rmdir

    def move_instead(parent, name):
        if parent.path / name == original:
            original.rename(moved)
        else:
            rmdir(parent, name)

    with monkeypatch.context() as hook:
        hook.setattr(staged_delete.Folder, "rmdir", move_instead)
        with pytest.raises(LabError):
            staged_delete.finish_delete(pending)
    assert moved.is_dir() and pending.with_suffix(".json").is_file()
    moved.rename(original)
    assert staged_delete.recover_deletes(root) == [pending]
    assert not pending.with_suffix(".json").exists()


def test_recovery_waits_for_the_receipt_and_rename_to_finish(lab, monkeypatch):
    from modellab import staged_delete

    item = upload(lab)
    root = lab.data_dir / "uploads"
    entered, release, recovering = threading.Event(), threading.Event(), threading.Event()
    real_rename = staged_delete.Folder.rename_into_private

    def pause_before_rename(folder, source, destination, target):
        if source == item["id"]:
            entered.set()
            assert release.wait(5)
        return real_rename(folder, source, destination, target)

    def recover():
        recovering.set()
        return staged_delete.recover_deletes(root)

    monkeypatch.setattr(staged_delete.Folder, "rename_into_private", pause_before_rename)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(staged_delete.stage_delete, root / item["id"])
        try:
            assert entered.wait(5)
            recovery = pool.submit(recover)
            assert recovering.wait(5)
            with pytest.raises(TimeoutError):
                recovery.result(timeout=0.15)
        finally:
            release.set()
        operation = pending.result(timeout=5)
        assert recovery.result(timeout=5) == [operation]
    # Recovery finished this particular operation before the HTTP handler resumed.
    staged_delete.finish_delete(operation)
    assert list(root.iterdir()) == []


def test_a_late_completion_cannot_consume_the_next_deletion_receipt(lab):
    from modellab import staged_delete

    item = upload(lab)
    directory = lab.data_dir / "uploads" / item["id"]
    first = staged_delete.stage_delete(directory)
    staged_delete.recover_deletes(directory.parent)
    directory.mkdir()
    (directory / "second").write_text("new")
    second = staged_delete.stage_delete(directory)
    staged_delete.finish_delete(first)
    assert (second / "item" / "second").read_text() == "new"
    staged_delete.finish_delete(second)


def test_local_deletion_does_not_need_exclusive_rename(lab, monkeypatch):
    import errno
    from modellab.downloads.safefs import Folder

    def unsupported(*args):
        raise OSError(errno.ENOTSUP, "Exclusive rename unavailable")

    item = upload(lab)
    monkeypatch.setattr(Folder, "rename_exclusive", unsupported)
    assert delete_item(lab.client, "upload", item["id"]).status_code == 200
    assert list((lab.data_dir / "uploads").iterdir()) == []


@pytest.mark.parametrize("missing", ["wrapper", "item"])
def test_missing_payload_without_empty_proof_keeps_its_receipt(lab, missing):
    from modellab import staged_delete

    item = upload(lab)
    root = lab.data_dir / "uploads"
    pending = staged_delete.stage_delete(root / item["id"])
    original = pending if missing == "wrapper" else pending / "item"
    original.rename(root / "aside")
    assert staged_delete.recover_deletes(root) == []
    assert pending.with_suffix(".json").exists()
    (root / "aside").rename(original)
    staged_delete.finish_delete(pending)
    assert list(root.iterdir()) == []


def test_recovery_completes_when_only_the_final_empty_proof_is_left(lab, monkeypatch):
    from modellab import staged_delete
    from modellab.errors import LabError

    item = upload(lab)
    root = lab.data_dir / "uploads"
    pending = staged_delete.stage_delete(root / item["id"])
    receipt = pending.with_suffix(".json")
    unlink = staged_delete.Folder.unlink

    def interrupt(folder, name):
        if name == receipt.name:
            raise OSError("interrupted before retiring receipt")
        unlink(folder, name)

    with monkeypatch.context() as hook:
        hook.setattr(staged_delete.Folder, "unlink", interrupt)
        with pytest.raises(LabError, match="interrupted before retiring receipt"):
            staged_delete.finish_delete(pending)
    assert not pending.exists() and receipt.exists()
    staged_delete.recover_deletes(root)
    assert list(root.iterdir()) == []


def test_datasets_tokenisers_ngram_models_and_uploads_are_deleted_only_through_the_shared_preview(lab):
    """The older direct DELETE routes, which skipped the preview, are gone: for datasets,
    tokenisers and n-gram models since 6 December 2026, for temporary uploads since security
    review 5. Each is sent to a record that exists, so a route still there would delete it."""
    from test_ngram_service import fit, inputs

    _, model_id = fit(lab, inputs(lab))
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait_for_tokeniser(lab, tokeniser["id"])
    uploaded = upload(lab)
    records = {f"/api/datasets/{dataset['id']}": lab.data_dir / "datasets" / dataset["id"],
               f"/api/tokenisers/{tokeniser['id']}": lab.data_dir / "tokenisers" / tokeniser["id"],
               f"/api/ngram/models/{model_id}": lab.data_dir / "ngram" / f"{model_id}.json",
               f"/api/uploads/{uploaded['id']}": lab.data_dir / "uploads" / uploaded["id"]}
    for path, kept in records.items():
        # No DELETE route: the catch-all for unknown API paths answers (app.add_web_app).
        response = lab.client.delete(path)
        assert (response.status_code, response.json()["error"]["code"]) == (404, "not_found"), (path, response.text)
        assert response.json()["error"]["message"] == f"There is nothing at DELETE {path}."
        assert kept.exists(), path
    assert lab.client.get(f"/api/tokenisers/{tokeniser['id']}").status_code == 200
    assert lab.client.get(f"/api/datasets/{dataset['id']}").status_code == 200
    assert lab.client.get(f"/api/ngram/models/{model_id}").status_code == 200
    assert delete_item(lab.client, "upload", uploaded["id"]).status_code == 200
    assert delete_item(lab.client, "ngram-model", model_id).status_code == 200
    assert delete_item(lab.client, "tokeniser", tokeniser["id"]).status_code == 200
    assert delete_item(lab.client, "dataset", dataset["id"]).status_code == 200
    assert lab.client.get(f"/api/datasets/{dataset['id']}").status_code == 404
    assert not any(path.exists() for path in records.values())


def _walk_bytes(root) -> int:
    """Every file under the data folder by its own size, links as themselves (lstat)."""
    import os

    total = 0
    for folder, folders, files in os.walk(root, followlinks=False):
        for name in files + [name for name in folders if os.path.islink(os.path.join(folder, name))]:
            total += os.lstat(os.path.join(folder, name)).st_size
    return total


def test_storage_says_the_chat_worker_folder_holds_a_copy_of_every_save(lab):
    # The chat training child writes each save in its own job folder and the lab copies
    # it into the run (tuning/chat_run.py, publish); a continued run and each comparison
    # arm get a copy of the save they start from. Nothing removes them (lab-w70). Storage
    # names them and their size; the screen says that only Delete lab data clears them.
    jobs = lab.data_dir / "chat-tuning-jobs"
    for place, size in ((("worker-a1", "output", "step-0.safetensors"), 400),
                        (("worker-a1", "output", "step-4.safetensors"), 400),
                        (("worker-a1", "supervisor.json"), 30),
                        (("worker-a1", "profile.sb"), 20),
                        (("worker-b2", "restore.safetensors"), 400),
                        (("worker-b2", "output", "step-8.safetensors"), 400),
                        (("worker-b2", "stderr.log"), 5),
                        (("tuned-d4", "restore.safetensors"), 400),
                        (("tuned-d4", "output", "progress.json"), 9),
                        (("probe-c3", "supervisor.json"), 30),
                        (("outside-sentinel",), 37)):
        path = jobs.joinpath(*place)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    (jobs / "worker-b2" / "output" / "linked.safetensors").symlink_to(jobs / "worker-a1" / "output" / "step-0.safetensors")
    row = next(row for row in lab.client.get("/api/storage").json()["rest"] if row["id"] == "chat-tuning-jobs")
    assert row["bytes"] == _walk_bytes(jobs)
    assert row["save_copies_bytes"] == 2000
    assert row["name"] == ("Chat training worker and device check records, with the workers' own copies of "
                           "the saves each chat training run and comparison wrote or started from")


def test_storage_gives_no_save_copy_figure_for_other_folders(lab):
    (lab.data_dir / "ngram").mkdir()
    (lab.data_dir / "ngram" / "model.json").write_bytes(b"x" * 10)
    row = next(row for row in lab.client.get("/api/storage").json()["rest"] if row["id"] == "ngram")
    assert "save_copies_bytes" not in row


from modellab.tuning.chat_lesson_contract import ASSET_REVISION  # noqa: E402

OWN_PREPARATION = "11111111-1111-4111-8111-111111111111"
OWN_RUN = "22222222-2222-4222-8222-222222222222"
OWN_EVALUATION = "33333333-3333-4333-8333-333333333333"


def test_storage_accounts_for_every_byte_in_the_data_folder_once(lab, tmp_path):
    """Security review 5 follow-ups P2-6: the total left out embedding corpora and n-gram
    models. Each kind is seeded here, and the items' sizes must add up to a walk of the
    data folder, so nothing is left out and nothing is counted twice."""
    from test_ngram_service import fit, inputs

    _, model_id = fit(lab, inputs(lab))
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait_for_tokeniser(lab, tokeniser["id"])
    upload(lab)
    run = RunStore(lab.data_dir).create("gpt", {})
    RunStore(lab.data_dir).set_status(run.id, "finished")
    (lab.data_dir / "runs" / run.id / "checkpoints" / "step_1.pt").write_bytes(b"w" * 1000)
    for place, size in ((("embedding_corpora", "bundles", "pair_" + "a" * 64 + ".jsonl"), 2000),
                        (("knowledge_bases", "practice", "b" * 32 + ".json"), 300),
                        (("knowledge_bases", "thinking_steps", "f" * 32 + ".json"), 310),
                        (("knowledge_bases", "learn_lookup", "a" * 32 + ".json"), 320),
                        (("agents", "runs", "c" * 12, "record.json"), 400),
                        (("notes", "d" * 12, "collection.json"), 50),
                        (("model_tree", "e" * 32, "tree.json"), 70),
                        (("downloads", "history.json"), 90),
                        (("minilm-exports", "older.bin"), 110),
                        (("chat-export", "f" * 12, "step-12", "gguf", "merged-f16.gguf"), 130),
                        (("courses", "how-a-language-model-writes.json"), 140),
                        # Model copies and the work made from them (deletion_model_kinds.py).
                        (("gpt2-assets", "asset_" + "a" * 32, "base", "model.safetensors"), 150),
                        (("gpt2-preparations", "b" * 32, "prepared.json"), 160),
                        (("chat-tuning-assets", ASSET_REVISION, "model.safetensors"), 170),
                        (("qwen-preparations", OWN_PREPARATION, "preparation.json"), 180),
                        (("qwen-prepare-archive", OWN_PREPARATION, "operation.json"), 190),
                        (("qwen-training-runs", OWN_RUN, "preparation.json"), 200),
                        (("qwen-train-archive", OWN_RUN, "qwen-worker-x", "output", "step-12.safetensors"), 210),
                        (("qwen-export", OWN_RUN, "step-12", "gguf", "merged-f16.gguf"), 220),
                        # A held-back comparison and an export step's job folder.
                        (("qwen-evaluations", OWN_EVALUATION, "preparation.json"), 230),
                        (("qwen-evaluate-archive", OWN_EVALUATION, "operation.json"), 240),
                        (("chat-export-jobs", "export-" + "c" * 32, "supervisor.json"), 250),
                        # A saved recorder capture (deleted one at a time since 18 December 2026).
                        (("captures", "session-1", "manifest.json"), 260),
                        # An Outpost case set and a comparison (deleted through the shared preview since 18 December 2026).
                        (("outpost_chat", "sets", "1" * 32 + ".json"), 270),
                        (("outpost_chat", "runs", "2" * 32, "record.json"), 280),
                        (("outpost_chat", "runs", "2" * 32, "1.response"), 290),
                        # Knowledge evidence (deleted through the shared preview since 18 December 2026).
                        (("knowledge_bases", "snapshots", "3" * 32, "evidence.json"), 300),
                        (("knowledge_bases", "snapshots", "3" * 32, "summary.json"), 30),
                        (("knowledge_bases", "searches", "4" * 32, "evidence.json"), 310),
                        (("knowledge_bases", "searches", "4" * 32, "summary.json"), 31),
                        (("knowledge_bases", "comparisons", "5" * 32, "evidence.json"), 320),
                        (("knowledge_bases", "comparisons", "5" * 32, "summary.json"), 32)):
        path = lab.data_dir.joinpath(*place)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
    (lab.data_dir / "runs" / "elsewhere").symlink_to(tmp_path, target_is_directory=True)
    storage = lab.client.get("/api/storage").json()
    items, rest = storage["items"], storage["rest"]
    assert all(item["bytes"] is not None for item in items + rest), storage
    # Stored items keep their own rows; `rest` is everything else, top-level entry by entry.
    assert sum(item["bytes"] for item in items + rest) == _walk_bytes(lab.data_dir)
    names = {row["id"]: row["name"] for row in rest}
    assert names["ngram"] == "Saved N-gram lab models and frozen tokenisers"
    assert names["embedding_corpora"] == "Embedding corpora, copied source text, questions and grades"
    assert names["runs"] == "Other files in the runs folder"
    assert names["chat-export"].startswith("Merged copies and GGUF files made from chat lesson steps")
    assert names["courses"].startswith("Course progress")
    # Course progress is listed once more only as a deletable row, at its own size.
    assert [(row["id"], row["bytes"]) for row in lab.client.get("/api/deletions/course-progress").json()] == [("how-a-language-model-writes", 140)]
    assert not {row["id"] for row in rest} & {"datasets", "tokenisers", "uploads", "agents"}
    # A learn-or-look-up comparison is listed once more only as a deletable row, at its own size.
    comparisons = lab.client.get("/api/deletions/learn-lookup-run").json()
    assert [(row["id"], row["bytes"]) for row in comparisons] == [("a" * 32, 320)]
    # Each model copy, preparation and own-example training run is listed once more only
    # as a deletable row: its whole size, job folder included, and never under two rows.
    rows = {kind: [(row["id"], row["bytes"]) for row in lab.client.get(f"/api/deletions/{kind}").json()]
            for kind in ("gpt2-copy", "gpt2-preparation", "qwen-copy", "qwen-preparation", "qwen-training-run",
                         "qwen-evaluation")}
    assert rows == {"gpt2-copy": [("asset_" + "a" * 32, 150)], "gpt2-preparation": [("b" * 32, 160)],
                    "qwen-copy": [(ASSET_REVISION, 170)], "qwen-preparation": [(OWN_PREPARATION, 370)],
                    "qwen-training-run": [(OWN_RUN, 410)], "qwen-evaluation": [(OWN_EVALUATION, 470)]}
    # An own-examples run's export is its own deletable row, like a chat lesson export.
    exports = lab.client.get("/api/deletions/qwen-export").json()
    assert [(row["id"], row["bytes"]) for row in exports] == [(f"{OWN_RUN}-step-12", 220)]
    assert sum(size for listed in rows.values() for _, size in listed) == sum(
        row["bytes"] for row in rest if row["id"] in {"gpt2-assets", "gpt2-preparations", "chat-tuning-assets", "qwen-preparations",
                                                       "qwen-prepare-archive", "qwen-training-runs", "qwen-train-archive",
                                                       "qwen-evaluations", "qwen-evaluate-archive"})
    assert "chat-export-jobs" in {row["id"] for row in rest}
    # A recorder capture is listed once more only as a deletable row, at its whole size.
    captures = lab.client.get("/api/deletions/recorder-session").json()
    assert [(row["id"], row["bytes"]) for row in captures] == [("session-1", 260)]
    assert {row["id"]: row["bytes"] for row in rest}["captures"] == 260
    # Outpost case sets and comparisons are one stored item, and each is listed once more
    # only as a deletable row: a set at its own file's size, each comparison as a row of its own.
    outpost = [(row["id"], row["bytes"]) for kind in ("outpost-chat-set", "outpost-chat-comparison")
               for row in lab.client.get(f"/api/deletions/{kind}").json()]
    assert outpost == [("1" * 32, 270), ("2" * 32, 570)]
    assert next(item["bytes"] for item in items if item["type"] == "outpost_chat") == 840
    # Knowledge snapshots, searches and answer attempts are counted in the "Knowledge-base
    # evidence" row, and each is listed once more only as a deletable row (one whose files
    # cannot be read too, so Storage reaches it), at its own folder's size.
    evidence = {kind: [(row["id"], row["bytes"]) for row in lab.client.get(f"/api/deletions/{kind}").json()]
                for kind in ("knowledge-snapshot", "knowledge-search", "knowledge-comparison")}
    assert evidence == {"knowledge-snapshot": [("3" * 32, 330)], "knowledge-search": [("4" * 32, 341)],
                        "knowledge-comparison": [("5" * 32, 352)]}
    assert next(item["bytes"] for item in items if item["type"] == "knowledge") == 330 + 341 + 352
    # A run is a stored item of its own, deleted through the same preview.
    assert lab.client.get(f"/api/deletions/run/{run.id}").json()["bytes"] == next(
        item["bytes"] for item in items if item["id"] == run.id)
