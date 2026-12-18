"""Storage locations through the same API and descriptors used by training."""
from shared_deletion import delete_item
import threading
import time

import pytest

from modellab import locations
from modellab.errors import LabError


def add(lab, disk):
    disk.mkdir()
    response = lab.client.post("/api/storage/locations", json={"name": "Office NAS", "path": str(disk)})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def listings(lab):
    return {row["id"]: row for row in lab.client.get("/api/storage/locations").json()["locations"]}


def test_location_measures_only_its_temporary_file_and_forgets_without_deleting(lab, tmp_path, monkeypatch):
    disk = tmp_path / "files"
    lid = add(lab, disk)
    chapter = disk / "chapter.txt"
    chapter.write_text("Keep this chapter")
    before = set(disk.iterdir())
    assert listings(lab)[lid]["benchmark"] is None
    monkeypatch.setattr(locations, "BENCHMARK_BYTES", 128000)
    started = lab.client.post(f"/api/storage/locations/{lid}/benchmark")
    assert started.status_code == 202
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        row = listings(lab)[lid]
        if row["benchmark"] is not None:
            break
        time.sleep(.01)
    result = row["benchmark"]
    assert result["bytes"] == 128000 and result["measured_at"]
    assert min(result[key] for key in ("write_mb_s", "read_mb_s", "random_read_ms")) > 0
    assert row["total_bytes"] >= row["free_bytes"] > 0
    assert set(disk.iterdir()) == before
    assert lab.client.delete(f"/api/storage/locations/{lid}").status_code == 200
    assert lid not in listings(lab) and chapter.read_text() == "Keep this chapter"


def test_rename_or_replace_location_leaves_record_and_original_files_alone(lab, tmp_path):
    disk = tmp_path / "mounted"
    lid = add(lab, disk)
    with locations.owned_folder(lab.data_dir, lid, "tokens", "abc", create=True) as folder:
        folder.write("keep.bin", b"measured words")
    saved = tmp_path / "unmounted"
    disk.rename(saved)
    for replaced in (False, True):
        if replaced:
            disk.mkdir()
        assert listings(lab)[lid]["connected"] is False
        with pytest.raises(LabError, match="connect"):
            with locations.owned_folder(lab.data_dir, lid, "tokens", "abc", create=True):
                pass
    assert not list(disk.iterdir())
    disk.rmdir()
    saved.rename(disk)
    with locations.owned_folder(lab.data_dir, lid, "tokens", "abc") as folder:
        assert folder.read("keep.bin") == b"measured words"


def test_allowed_folder_policy_resolves_links_before_admission(lab, tmp_path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "elsewhere"
    allowed.mkdir()
    outside.mkdir()
    link = allowed / "alias"
    link.symlink_to(outside, target_is_directory=True)
    locations.configure_policy(lab.app, lab.data_dir, [allowed])
    response = lab.client.post("/api/storage/locations", json={"name": "Alias", "path": str(link)})
    assert response.status_code == 403
    assert not list(outside.iterdir())


def test_active_benchmark_blocks_reset_and_forgetting(lab, tmp_path, monkeypatch):
    disk = tmp_path / "disk"
    lid = add(lab, disk)
    arrived, release = threading.Event(), threading.Event()
    actual = locations.measure
    def held(*args, **kwargs):
        arrived.set()
        assert release.wait(5)
        return actual(*args, **kwargs)
    monkeypatch.setattr(locations, "measure", held)
    monkeypatch.setattr(locations, "BENCHMARK_BYTES", 16000)
    lab.client.post(f"/api/storage/locations/{lid}/benchmark")
    try:
        assert arrived.wait(2)
        token = lab.client.get("/api/settings/reset-preview").json()["token"]
        assert lab.client.post("/api/settings/reset", json={"token": token, "confirmation": "DELETE MODEL LAB DATA"}).status_code == 409
        assert lab.client.delete(f"/api/storage/locations/{lid}").status_code == 409
    finally:
        release.set()


def test_external_weights_train_resume_inspect_and_remain_listed_offline(lab, tmp_path, ctx_factory):
    from modellab.training.loop import train_gpt, read_checkpoint

    disk = tmp_path / "weights"
    lid = add(lab, disk)
    ctx, _ = ctx_factory(steps=5, checkpoint_interval=2, snapshot_interval=1,
                         checkpoint_location_id=lid, stop_after=3)
    train_gpt(ctx)
    store, rid = ctx.store, ctx.run.id
    run = store.get(rid)
    assert run.snapshots == [1] and run.checkpoints == [2, 3]
    assert not list((lab.data_dir / "runs" / rid).rglob("*.pt"))
    assert sorted(p.name for p in disk.rglob("*.pt")) == ["step_1.pt", "step_2.pt", "step_3.pt"]
    with store.open_step(run, 3) as saved, saved.for_kind() as filename:
        assert read_checkpoint(filename)["step"] == 3
    resumed, _ = ctx_factory(run=run, resume_step=3)
    train_gpt(resumed)
    disk.rename(tmp_path / "detached")
    offline = store.get(rid)
    assert offline.checkpoint_location_connected is False
    assert offline.checkpoints == [2, 3, 4, 5]
    assert offline in store.list()
    assert delete_item(lab.client, "run", rid).status_code == 409
    assert not disk.exists()
    (tmp_path / "detached").rename(disk)
    store.delete_snapshots(rid)
    assert store.get(rid).snapshots == []
    store.delete(rid)
    assert not list(disk.rglob("*.pt"))


def test_reset_keeps_external_weights_and_forgets_location(lab, tmp_path, ctx_factory):
    from modellab.training.loop import train_gpt

    disk = tmp_path / "backup"
    lid = add(lab, disk)
    ctx, _ = ctx_factory(steps=1, checkpoint_location_id=lid)
    train_gpt(ctx)
    [weights] = disk.rglob("*.pt")
    original = weights.read_bytes()
    ctx.store.set_status(ctx.run.id, "finished")
    token = lab.client.get("/api/settings/reset-preview").json()["token"]
    response = lab.client.post("/api/settings/reset", json={"token": token, "confirmation": "DELETE MODEL LAB DATA"})
    assert response.status_code == 200, response.text
    assert weights.read_bytes() == original and list(listings(lab)) == ["local"]


def test_registration_only_reads_source_and_active_placement_blocks_reset(lab, tmp_path, monkeypatch):
    from modellab.training import placed_weights
    from test_runs_api import sample_config, start, wait_for_status

    disk = tmp_path / "writable-destination"
    lid = add(lab, disk)
    assert not list(disk.iterdir())  # even the ownership marker is only made on the first output
    entered, release = threading.Event(), threading.Event()
    original_save = placed_weights.save

    def saving(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_save(*args, **kwargs)

    monkeypatch.setattr(placed_weights, "save", saving)
    run = start(lab, sample_config(lab, steps=1, checkpoint_location_id=lid))
    try:
        assert entered.wait(3)
        token = lab.client.get("/api/settings/reset-preview").json()["token"]
        reset = lab.client.post("/api/settings/reset", json={"token": token, "confirmation": "DELETE MODEL LAB DATA"})
        assert reset.status_code == 409 and reset.json()["error"]["code"] == "reset_busy"
    finally:
        release.set()
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    assert len(list(disk.rglob("*.pt"))) == 1


def test_changed_token_location_reported_on_run_without_checkpoint_disk(lab, tmp_path):
    from modellab.training.runs import RunStore
    disk = tmp_path / "token-disk"
    lid = add(lab, disk)
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"token_location_id": lid, "steps": 10})
    disk.rename(tmp_path / "absent")
    assert store.get(run.id).token_location_connected is False
    assert store.get(run.id).checkpoint_location_connected is None


def test_previous_location_is_confined_when_operator_adds_restrictions(lab, tmp_path):
    from modellab.app import create_app
    from fastapi.testclient import TestClient
    from conftest import TEST_HOSTS

    disk = tmp_path / "previously-allowed"
    lid = add(lab, disk)
    allowed = tmp_path / "restricted-root"
    allowed.mkdir()
    with TestClient(create_app(lab.data_dir, allowed_hosts=TEST_HOSTS, allowed_storage_folders=[allowed])) as client:
        rows = client.get("/api/storage/locations").json()["locations"]
        assert next(r for r in rows if r["id"] == lid)["connected"] is False
        assert client.post(f"/api/storage/locations/{lid}/benchmark").status_code == 403
        with pytest.raises(LabError) as blocked:
            with locations.owned_folder(lab.data_dir, lid, "tokens", "item", create=True):
                pass
        assert blocked.value.status == 403
    assert not list(disk.iterdir())


def test_interrupted_external_write_recovery_only_clears_its_recorded_file(lab, tmp_path, ctx_factory):
    import json
    from modellab.training import placed_weights
    disk = tmp_path / "disk"
    lid = add(lab, disk)
    ctx, _ = ctx_factory(checkpoint_location_id=lid)
    run = lab.data_dir / "runs" / ctx.run.id
    index = run / "placed-weights.json"
    record = json.loads(index.read_text())
    name = ".save-" + "a" * 32 + ".tmp"
    with placed_weights.root(run, record) as external, external.folder("checkpoints") as target:
        target.write(name, b"incomplete")
        untouched = ".save-" + "f" * 32 + ".tmp"
        target.write(untouched, b"unknown")
        info = target.lstat(name)
        record["staging"] = {"kind": "checkpoints", "temporary": name, "identity": [info.st_dev, info.st_ino]}
        index.write_text(json.dumps(record))
        assert ctx.store.get(ctx.run.id).checkpoints == []
        assert target.lstat(name) is None and target.read(untouched) == b"unknown"
    assert not json.loads(index.read_text()).get("staging")
