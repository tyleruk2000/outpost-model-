"""Named storage remains recoverable through interruption, disconnection and damaged records."""
import json
import os

import pytest

from modellab import locations
from modellab.errors import LabError
from modellab.settings import read_settings, update_settings
from modellab.training import placed_weights
from modellab.training.runs import RunStore
from test_locations import add, listings


@pytest.mark.parametrize("damage", [
    None, [], {"files": []}, {"files": {"checkpoints": {"../../something": [1, 2, 3, 4, 5]}, "snapshots": {}}},
    {"pending": []}, {"pending": {"op": "delete", "kind": "snapshots", "name": "step_1.pt", "version": [1]}},
    {"staging": {"kind": [], "temporary": "x", "identity": [1, 2]}}, {"owner": {}}, {"location_id": []}
])
def test_damaged_placed_weight_records_leave_other_runs_readable(lab, tmp_path, damage):
    from modellab.training.worker import mark_interrupted_runs
    disk = tmp_path / "weights"
    lid = add(lab, disk)
    store = RunStore(lab.data_dir)
    kept = store.create("gpt", {})
    broken = store.create("gpt", {"checkpoint_location_id": lid})
    index = lab.data_dir / "runs" / broken.id / "placed-weights.json"
    value = json.loads(index.read_text())
    index.write_text(json.dumps({**value, **damage} if isinstance(damage, dict) else damage))
    mark_interrupted_runs(store)
    assert kept.id in {row.id for row in store.list()}
    item = next(row for row in lab.client.get("/api/storage").json()["items"] if row["id"] == broken.id)
    assert item["error"]["code"] == "placed_weights_changed"
    with pytest.raises(LabError):
        store.delete(broken.id)
    assert index.exists()


def test_bad_registry_entry_does_not_hide_healthy_or_create_unsafe_locations(lab, tmp_path):
    lid = add(lab, tmp_path / "healthy")
    records = read_settings(lab.data_dir)["storage_locations"]
    records.update({"bogus": [], "f" * 32: {"id": "f" * 32, "name": {}, "path": [], "identity": [True, 1]}})
    update_settings(lab.data_dir, {"storage_locations": records})
    shown = listings(lab)
    assert shown[lid]["connected"]
    assert not shown["f" * 32]["connected"] and shown["f" * 32]["error"]
    other = tmp_path / "second"
    other.mkdir()
    assert lab.client.post("/api/storage/locations", json={"name":"Second", "path":str(other)}).status_code == 201


@pytest.mark.parametrize("status", ["building", "failed", "cancelled"])
@pytest.mark.parametrize("source", [{"type": "folder", "storage_mode": "copy"}, {"type": "url"}])
def test_unfinished_or_retryable_build_preserves_location(lab, tmp_path, status, source):
    lid = add(lab, tmp_path / "mounted")
    item = lab.data_dir / "datasets" / "123456789abc"
    item.mkdir(parents=True)
    (item / "info.json").write_text(json.dumps({"status": status, "sources": []}))
    key = "location_id" if source["type"] == "folder" else "download_location_id"
    (item / "request.json").write_text(json.dumps({"sources": [{**source, key: lid}]}))
    assert lab.client.delete("/api/storage/locations/" + lid).status_code == 409


def test_reserved_choice_cannot_be_forgotten_before_record_exists(lab, tmp_path):
    lid = add(lab, tmp_path / "disk")
    with locations.reserve_locations(lab.data_dir, lid):
        assert lab.client.delete("/api/storage/locations/" + lid).status_code == 409
    assert lab.client.delete("/api/storage/locations/" + lid).status_code == 200


def test_failed_registry_commit_after_marker_is_retryable(lab, tmp_path, monkeypatch):
    lid = add(lab, tmp_path / "disk")
    original = locations.update_settings
    def interrupted(data, changes):
        if changes["storage_locations"][lid].get("provisioned"):
            raise OSError("injected write failure")
        return original(data, changes)
    with monkeypatch.context() as patch:
        patch.setattr(locations, "update_settings", interrupted)
        with pytest.raises((OSError, LabError)):
            with locations.owned_folder(lab.data_dir, lid, "tokens", create=True):
                pass
    with locations.owned_folder(lab.data_dir, lid, "tokens", create=True) as target:
        assert not target.names()


def test_operator_can_restart_with_an_offline_root_and_use_another(lab, tmp_path):
    from fastapi.testclient import TestClient
    from conftest import TEST_HOSTS
    from modellab.app import create_app
    disk = tmp_path / "available"
    lid = add(lab, disk)
    missing = tmp_path / "unmounted"
    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS, allowed_storage_folders=[missing, disk])) as api:
        assert next(r for r in api.get("/api/storage/locations").json()["locations"] if r["id"] == lid)["connected"]


@pytest.mark.parametrize("queued", [False, True])
def test_verified_resume_precedes_rewind_and_detects_restored_mtime(lab, tmp_path, queued):
    from test_runs_api import sample_config, start, wait_for_status
    disk = tmp_path / "disk"
    lid = add(lab, disk)
    run = start(lab, sample_config(lab, steps=2, checkpoint_interval=2, checkpoint_location_id=lid))
    rid = run["id"]
    assert wait_for_status(lab.client, rid, "finished", "failed")["status"] == "finished"
    worker = lab.app.state.worker
    worker.store.append_metric(rid, {"type":"run.step", "step":3})
    worker.store.set_status(rid, "queued" if queued else "stopped")
    checkpoint = next(disk.rglob("step_2.pt"))
    before = checkpoint.stat()
    with checkpoint.open("r+b") as file:
        file.write(b"INVALID")
    os.utime(checkpoint, ns=(before.st_atime_ns, before.st_mtime_ns))
    if queued:
        worker._hand_over()
    else:
        result = lab.client.post(f"/api/runs/{rid}/continue", json={"step":2})
        assert result.status_code == 409
    assert any(row.get("step") == 3 for row in worker.store.read_metrics(rid))


def test_builtin_label_is_reserved(lab, tmp_path):
    disk = tmp_path / "extra"
    disk.mkdir()
    result = lab.client.post("/api/storage/locations", json={"name":"lab data FOLDER","path":str(disk)})
    assert result.status_code == 400


def test_one_step_cannot_reuse_a_local_or_external_session_after_unplug(lab, tmp_path):
    from test_runs_api import sample_config, start, wait_for_status
    disk = tmp_path / "tokens"
    lid = add(lab, disk)
    config = sample_config(lab, steps=1)
    pair = [start(lab, {**config, "token_location_id": where}) for where in ("local", lid)]
    for run in pair:
        assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    def inspect(run):
        return lab.client.post("/api/runs/" + run["id"] + "/one-step", json={"step": None, "steps": 1})
    assert inspect(pair[0]).status_code == 200
    elsewhere = tmp_path / "not-mounted"
    disk.rename(elsewhere)
    assert inspect(pair[1]).status_code == 409
    elsewhere.rename(disk)
    assert inspect(pair[1]).status_code == 200
    disk.rename(elsewhere)
    assert inspect(pair[1]).status_code == 409


def test_read_only_output_refusal_leaves_sources_untouched(lab, tmp_path, monkeypatch):
    from modellab.downloads.safefs import Folder
    disk = tmp_path / "public"
    lid = add(lab, disk)
    (disk / "chapter").write_bytes(b"keep")
    mkdir = Folder.mkdir
    def readonly(self, name):
        if self.path == disk:
            raise PermissionError("read only")
        return mkdir(self, name)
    monkeypatch.setattr(Folder, "mkdir", readonly)
    with pytest.raises(LabError) as blocked:
        with locations.owned_folder(lab.data_dir, lid, "tokens", create=True):
            pass
    assert blocked.value.code == "location_write_failed"
    assert list(disk.iterdir()) == [disk / "chapter"]


def test_low_space_message_names_checkpoint_destination(lab, tmp_path):
    lid = add(lab, tmp_path / "weights")
    worker = lab.app.state.worker
    run = worker.store.create("gpt", {"checkpoint_location_id": lid})
    worker._warn_low_disk(run.id, 50, 20)
    assert "Office NAS" in worker.store.get(run.id).warning["message"]
    assert "Office NAS" in worker._low_disk_error(run.id, None)["message"]


def test_ownership_intent_and_completion_each_reach_disk_in_order(lab, tmp_path, monkeypatch):
    from modellab.downloads.safefs import Folder
    disk = tmp_path / "ordered"
    lid = add(lab, disk)
    events = []
    sync, replace, mkdir = os.fsync, os.replace, Folder.mkdir
    root = lab.data_dir.stat()

    def syncing(fd):
        node = os.fstat(fd)
        if os.path.samestat(node, root):
            entry = read_settings(lab.data_dir)["storage_locations"][lid]
            events.append("final directory" if entry.get("provisioned") else "intent directory")
        elif any(os.path.samestat(node, candidate.stat()) for candidate in lab.data_dir.glob(".settings.json.*.tmp")):
            events.append("settings file")
        return sync(fd)

    def replacing(src, dst, *args, **kwargs):
        if dst == lab.data_dir / "settings.json":
            events.append("replace")
        return replace(src, dst, *args, **kwargs)

    def making(folder, name):
        if folder.path == disk:
            events.append("external output")
        return mkdir(folder, name)

    monkeypatch.setattr(os, "fsync", syncing)
    monkeypatch.setattr(os, "replace", replacing)
    monkeypatch.setattr(Folder, "mkdir", making)
    with locations.owned_folder(lab.data_dir, lid, "tokens", create=True):
        pass
    assert events == ["settings file", "replace", "intent directory", "external output",
                      "settings file", "replace", "final directory"]


def test_failed_directory_flush_blocks_even_a_retry_that_reads_the_published_intent(lab, tmp_path, monkeypatch):
    import errno
    disk = tmp_path / "sync-failure"
    lid = add(lab, disk)
    data_dir = lab.data_dir.stat()
    sync = os.fsync

    def failing(fd):
        if os.path.samestat(os.fstat(fd), data_dir):
            raise OSError(errno.EIO, "directory flush failed")
        return sync(fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", failing)
        for _ in range(2):
            with pytest.raises(LabError) as error:
                with locations.owned_folder(lab.data_dir, lid, "tokens", create=True):
                    pass
            assert error.value.code == "location_write_failed"
            assert not list(disk.iterdir())
    with locations.owned_folder(lab.data_dir, lid, "tokens", create=True) as folder:
        assert not folder.names()


def test_final_registry_flush_must_finish_before_the_first_payload_directory(lab, tmp_path, monkeypatch):
    import errno
    disk = tmp_path / "completion"
    lid = add(lab, disk)
    mounted = lab.data_dir.stat()
    sync = os.fsync

    def interrupted(fd):
        if (os.path.samestat(os.fstat(fd), mounted)
                and read_settings(lab.data_dir)["storage_locations"][lid].get("provisioned")):
            raise OSError(errno.EIO, "final directory flush failed")
        return sync(fd)
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", interrupted)
        for _ in range(2):
            with pytest.raises(LabError):
                with locations.owned_folder(lab.data_dir, lid, "tokens", create=True):
                    pass
            assert not (disk / (".modellab-" + lid) / "tokens").exists()
    with locations.owned_folder(lab.data_dir, lid, "tokens", create=True) as folder:
        assert not folder.names()
