"""A dataset retry can reuse every completed download after an interrupted publication."""

import shutil

import pytest

from modellab.datasets import builds
from modellab.downloads import service as dl
from tests.test_downloads import Served, _server, api, made, site


def sources(site):
    for name in ("first.txt", "second.txt"):
        site.files[name] = Served(f"The text of {name}.".encode())
    return [{"type": "url", "url": site.url(name), "confirmed_bytes": "unknown"} for name in site.files]


def assert_retry(lab, service, dataset_id, site):
    entries = service.for_dataset(dataset_id)
    assert len(entries) == 2
    for entry in entries:
        name = entry["file_path"].split("/")[-1]
        assert entry["placed"] is None
        assert (lab.data_dir / entry["file_path"]).read_bytes() == site.files[name].data
    requests = list(site.requests)
    retried = lab.client.post(f"/api/datasets/{dataset_id}/retry")
    assert retried.status_code == 200, retried.json()
    result = made(lab, dataset_id)
    assert result.status == "ready", result.error
    assert site.requests == requests
    for entry in service.for_dataset(dataset_id):
        assert entry["placed"] == "moved"
        assert (lab.data_dir / entry["placed_at"]).is_file()


@pytest.mark.parametrize("failure", ["before_second_move", "after_second_rename", "after_second_record", "ready"])
def test_two_downloads_survive_a_failed_publication(api, site, monkeypatch, failure):
    lab, service, _ = api
    real_move, real_write = service.move_into, builds._write_json

    def move(download_id, target, completed):
        second = target.name.startswith("2-")
        if second and failure == "before_second_move":
            raise OSError("interrupted placement")
        real_move(download_id, target, completed)
        if second and failure == "after_second_record":
            raise OSError("interrupted placement")

    real_placed = service.placed

    def placed(download_id, where, how):
        if failure == "after_second_rename" and where.name.startswith("2-"):
            raise OSError("interrupted after rename")
        real_placed(download_id, where, how)

    def write(path, value, **options):
        if failure == "ready" and value.get("status") == "ready":
            raise OSError("interrupted ready write")
        real_write(path, value, **options)

    with monkeypatch.context() as patch:
        patch.setattr(service, "move_into", move)
        patch.setattr(service, "placed", placed)
        patch.setattr(builds, "_write_json", write)
        response = lab.client.post("/api/datasets", json={"name": "two", "sources": sources(site)})
        result = made(lab, response.json()["id"])
    assert result.status == "failed"
    assert_retry(lab, service, result.id, site)


@pytest.mark.parametrize("after_record", [True, False])
def test_restart_after_one_source_moved_restores_downloads(api, site, monkeypatch, tmp_path, after_record):
    lab, service, _ = api
    interrupted = tmp_path / "interrupted"
    real_placed = service.placed

    def snapshot(download_id, where, how):
        if after_record:
            real_placed(download_id, where, how)
        if where.name.startswith("1-"):
            shutil.copytree(lab.data_dir, interrupted)
        if not after_record:
            real_placed(download_id, where, how)

    monkeypatch.setattr(service, "placed", snapshot)
    response = lab.client.post("/api/datasets", json={"name": "snap", "sources": sources(site)})
    dataset_id = response.json()["id"]
    assert made(lab, dataset_id).status == "ready"
    from modellab.app import create_app
    from fastapi.testclient import TestClient
    from tests.conftest import TEST_HOSTS

    app = create_app(interrupted, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        from types import SimpleNamespace

        restarted = SimpleNamespace(data_dir=interrupted, client=client)
        assert made(restarted, dataset_id).error["code"] == "dataset_interrupted"
        assert_retry(restarted, app.state.downloads, dataset_id, site)


def test_rollback_preserves_a_download_if_its_old_name_was_reused(api, site, monkeypatch):
    lab, service, _ = api
    write = builds._write_json
    occupied = {}

    def fail_ready(path, value, **options):
        if value.get("status") == "ready":
            first, _ = service.for_dataset(value["id"])
            own = lab.data_dir / first["file_path"]
            own.parent.mkdir(exist_ok=True)
            own.write_bytes(b"Another file now lives here.")
            occupied["path"] = own
            raise OSError("interrupted ready write")
        write(path, value, **options)

    with monkeypatch.context() as patch:
        patch.setattr(builds, "_write_json", fail_ready)
        response = lab.client.post("/api/datasets", json={"name": "two", "sources": sources(site)})
        result = made(lab, response.json()["id"])
    assert result.status == "failed"
    assert occupied["path"].read_bytes() == b"Another file now lives here."
    kept = lab.data_dir / "datasets" / result.id / "sources" / "1-first.txt"
    assert kept.read_bytes() == site.files["first.txt"].data
    occupied["path"].unlink()
    requests = list(site.requests)
    assert lab.client.post(f"/api/datasets/{result.id}/retry").status_code == 200
    assert made(lab, result.id).status == "ready"
    assert site.requests == requests


@pytest.mark.parametrize("stage", ["shard", "output_directory", "datasets_directory", "download_record_directory"])
def test_flush_failure_keeps_both_downloads_retryable(api, site, monkeypatch, stage):
    import os
    from modellab.downloads.safefs import Folder

    lab, service, _ = api
    fsync, folder_sync = os.fsync, Folder.fsync
    datasets = lab.data_dir / "datasets"
    interrupted = False

    def fail_file(fd):
        nonlocal interrupted
        if stage == "shard" and not interrupted:
            node = os.fstat(fd)
            if any(path.stat().st_ino == node.st_ino for path in datasets.glob("*/data/*.parquet")):
                interrupted = True
                raise OSError("could not flush training records")
        fsync(fd)

    def fail_directory(folder, strict=False):
        nonlocal interrupted
        publishing = any(datasets.glob("*/.publishing-downloads.json"))
        if strict and not interrupted and (
            (stage == "output_directory" and folder.path.name == "data" and folder.path.parent.parent == datasets)
            or (stage == "datasets_directory" and folder.path == datasets)
            or (stage == "download_record_directory" and folder.path == lab.data_dir / "downloads" and publishing)
        ):
            interrupted = True
            raise OSError("could not flush directory")
        folder_sync(folder, strict)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_file)
        patch.setattr(Folder, "fsync", fail_directory)
        response = lab.client.post("/api/datasets", json={"name": "two", "sources": sources(site)})
        result = made(lab, response.json()["id"])
    assert interrupted and result.status == "failed"
    assert_retry(lab, service, result.id, site)


def test_source_that_changed_during_the_move_is_kept(api, site, monkeypatch):
    from modellab.downloads.safefs import Folder

    lab, service, _ = api
    rename = Folder.rename_exclusive

    def swap(self, name, dest, target):
        if dest.path.name == "sources" and target.startswith("1-"):
            # Simulate the entry changing after the pre-rename identity check.
            with self.open(name, "wb") as file:
                file.write(b"Unexpected replacement.")
        rename(self, name, dest, target)

    monkeypatch.setattr(Folder, "rename_exclusive", swap)
    response = lab.client.post("/api/datasets", json={"name": "two", "sources": sources(site)})
    result = made(lab, response.json()["id"])
    assert result.status == "failed"
    kept = lab.data_dir / "datasets" / result.id / "sources" / "1-first.txt"
    assert kept.read_bytes() == b"Unexpected replacement."
