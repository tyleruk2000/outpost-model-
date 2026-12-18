"""Moving the actual files used by Explore, training and deletion."""

import json
import threading

import pytest
from test_kinds import trained_run
from test_queue import gate, post as start_gated_run
from test_runs_api import record_events, sample_config, wait_for

from modellab import storage
from modellab.kinds import registry
from modellab.training import worker as worker_module
from modellab.training.runs import RunStore
from shared_deletion import delete_item


@pytest.fixture
def archive(lab, tmp_path):
    path = tmp_path / "archive"
    path.mkdir()
    response = lab.client.put("/api/settings", json={"archive_dir": str(path)})
    assert response.status_code == 200, response.json()
    return path


def transfer(lab, run_id, action):
    events = record_events(lab.app.state.bus)
    response = lab.client.post(f"/api/runs/{run_id}/{action}")
    assert response.status_code == 202, response.json()
    terminal = wait_for(lambda: next((event for event in events if event["type"] == "storage.progress"
                                      and event["status"] in {"done", "failed"}), None))
    assert terminal["status"] == "done", terminal


def step_files(folder):
    return {path.relative_to(folder): path.read_bytes() for group in ("checkpoints", "snapshots")
            for path in (folder / group).glob("*.pt")}


def inspect(lab, run_id, step):
    return lab.client.post("/api/inspect", json={"run_id": run_id, "ids": [1, 2], "step": step, "parts": ["odds"]})


def test_archive_and_restore_the_checkpoint_and_snapshot_opened_by_explore(lab, archive, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    local = lab.data_dir / "runs" / run.id
    remote = archive / "runs" / run.id
    files = step_files(local)
    assert len(files) == 2
    expected = {step: inspect(lab, run.id, step).json()["odds"] for step in [2, 4]}
    transfer(lab, run.id, "archive")
    assert step_files(remote) == files and step_files(local) == {}
    info = lab.client.get(f"/api/runs/{run.id}").json()
    assert info["archived"] and info["archive_connected"]
    assert info["archive_bytes"] == sum(map(len, files.values()))
    assert info["disk_bytes"] == info["archive_bytes"] + sum(p.stat().st_size for p in local.rglob("*") if p.is_file())
    assert (info["snapshots"], info["checkpoints"]) == ([2], [4])
    # Open both files from disk, independent of any model left in memory before the copy.
    registry.forget_adapters(run.id)
    assert {step: inspect(lab, run.id, step).json()["odds"] for step in [2, 4]} == expected
    timeline = lab.client.post(f"/api/runs/{run.id}/timeline/attention", json={"ids": [1, 2]})
    assert timeline.json()["steps"] == [2, 4], timeline.json()
    transfer(lab, run.id, "restore")
    assert step_files(local) == files and step_files(remote) == {}
    assert not lab.client.get(f"/api/runs/{run.id}").json()["archived"]
    registry.forget_adapters(run.id)
    assert inspect(lab, run.id, None).json()["odds"] == expected[4]


def test_an_offline_archive_is_listed_but_cannot_be_opened_or_deleted_even_with_a_warm_cache(lab, archive, ctx_factory):
    run = trained_run(lab, ctx_factory)
    api = f"/api/runs/{run.id}"
    local = lab.data_dir / "runs" / run.id
    remote = archive / "runs" / run.id
    transfer(lab, run.id, "archive")
    assert inspect(lab, run.id, 4).status_code == 200
    marker = archive / ".modellab-archive.json"
    original = marker.read_bytes()
    marker.write_text(json.dumps({"id": "0" * 32}))
    listed = lab.client.get("/api/runs").json()[0]
    assert listed["archived"] and listed["archive_connected"] is False and listed["checkpoints"] == [4]
    assert lab.client.get(api + "/metrics").json()["steps"]
    for response in [inspect(lab, run.id, 4), delete_item(lab.client, "run", run.id), lab.client.post(api + "/restore")]:
        assert response.json()["error"]["code"] == "archive_not_connected", response.json()
    assert remote.is_dir() and local.is_dir()
    marker.write_bytes(original)
    assert delete_item(lab.client, "run", run.id).status_code == 200
    assert not local.exists() and not remote.exists()


def test_archived_run_requires_restore_before_training_or_snapshot_deletion(lab, archive, ctx_factory):
    run = trained_run(lab, ctx_factory, snapshot_interval=2)
    store = RunStore(lab.data_dir)
    store.set_status(run.id, "stopped")
    api = f"/api/runs/{run.id}"
    transfer(lab, run.id, "archive")
    for response in [lab.client.post(api + "/continue"), lab.client.post(api + "/one-step", json={"step": 4}),
                     lab.client.post(api + "/one-step", json={})]:
        assert response.status_code == 409 and response.json()["error"]["code"] == "restore_required", response.json()
        assert "restore" in response.json()["error"]["hint"].lower()
    # The snapshot deletion's preview says why, and its confirmation is refused.
    preview = lab.client.get(f"/api/deletions/run-snapshots/{run.id}").json()
    assert preview["elsewhere"] == ["1 snapshot file in the archive folder"] and "restore" in preview["working"]
    response = delete_item(lab.client, "run-snapshots", run.id)
    assert response.status_code == 409 and response.json()["error"]["code"] == "deletion_busy", response.json()
    assert store.get(run.id).status == "stopped" and store.get(run.id).snapshots == [2]


def test_active_and_queued_runs_cannot_be_archived_or_restored(lab, archive, gate):
    first = start_gated_run(lab.client).json()
    second = start_gated_run(lab.client).json()
    for run, code in [(first, "run_in_progress"), (second, "run_queued")]:
        for action in ["archive", "restore"]:
            response = lab.client.post(f"/api/runs/{run['id']}/{action}")
            assert response.status_code == 409 and response.json()["error"]["code"] == code, response.json()
    lab.client.post(f"/api/runs/{second['id']}/stop")
    gate.open(first["id"])


@pytest.mark.parametrize("after_recording", [False, True])
def test_tokeniser_deleted_after_inputs_prepared_prevents_creating_a_run(lab, monkeypatch, after_recording):
    config = sample_config(lab)
    recorded = worker_module._recorded

    def delete_after_preparing(data_dir, new):
        saved = recorded(data_dir, new) if after_recording else None
        response = delete_item(lab.client, "tokeniser", config['tokeniser_id'])
        assert response.status_code == 200, response.json()
        return saved if after_recording else recorded(data_dir, new)

    monkeypatch.setattr(worker_module, "_recorded", delete_after_preparing)
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 404 and response.json()["error"]["code"] == "tokeniser_not_found", response.json()
    assert lab.client.get("/api/runs").json() == []


def test_file_archived_between_selecting_and_opening_its_path_is_still_readable(lab, archive, ctx_factory, monkeypatch):
    run = trained_run(lab, ctx_factory)
    kind = registry.get("gpt")
    read = kind.load
    opened = []

    def move_before_opening(run_info, path, data_dir, device):
        opened.append(path)
        if len(opened) == 1:
            transfer(lab, run.id, "archive")
        return read(run_info, path, data_dir, device)

    monkeypatch.setattr(kind, "load", move_before_opening)
    response = inspect(lab, run.id, 4)
    assert response.status_code == 200, response.json()
    assert len(opened) == 2 and opened[-1].name == "step_4.pt"


def test_a_transfer_reserves_the_run_before_returning_to_the_browser(lab, archive, ctx_factory, monkeypatch):
    run = trained_run(lab, ctx_factory, snapshot_interval=2)
    store = RunStore(lab.data_dir)
    store.set_status(run.id, "stopped")
    api = f"/api/runs/{run.id}"
    copying, resume = threading.Event(), threading.Event()
    copy = storage._copy

    def hold_copy(*args):
        copying.set()
        assert resume.wait(10)
        return copy(*args)

    monkeypatch.setattr(storage, "_copy", hold_copy)
    events = record_events(lab.app.state.bus)
    response = lab.client.post(api + "/archive")
    assert response.status_code == 202
    try:
        assert copying.wait(10)
        for response in [lab.client.post(api + "/continue"), lab.client.post(api + "/one-step", json={}),
                         delete_item(lab.client, "run-snapshots", run.id), delete_item(lab.client, "run", run.id),
                         lab.client.post(api + "/archive")]:
            assert response.status_code == 409 and response.json()["error"]["code"] == "storage_busy", response.json()
        assert inspect(lab, run.id, 4).status_code == 200
    finally:
        resume.set()
    wait_for(lambda: any(e["type"] == "storage.progress" and e["status"] == "done" for e in events))
    assert store.get(run.id).archived


def test_cleanup_and_deletion_do_not_follow_linked_run_folders(lab, tmp_path):
    external = RunStore(tmp_path / "other")
    run = external.create("gpt", {})
    external.set_status(run.id, "finished")
    outside = external.checkpoint_path(run.id, 2).with_suffix(".tmp")
    outside.write_bytes(b"other files")
    store = RunStore(lab.data_dir)
    store.root.mkdir(exist_ok=True)
    (store.root / run.id).symlink_to(external.root / run.id, target_is_directory=True)
    assert store.clear_temporary_files() == []
    assert delete_item(lab.client, "run-snapshots", run.id).status_code == 409
    # The shared preview refuses a linked run folder (deletion_not_ours) and leaves the link.
    refused = delete_item(lab.client, "run", run.id)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_not_ours"
    (store.root / run.id).unlink()
    store.root.rmdir()
    store.root.symlink_to(external.root, target_is_directory=True)
    assert store.clear_temporary_files() == []
    assert delete_item(lab.client, "run", run.id).status_code == 409
    assert outside.read_bytes() == b"other files" and (external.root / run.id / "config.json").exists()


def test_kind_opens_original_archived_file_after_volume_changes(lab, archive, ctx_factory, monkeypatch):
    run = trained_run(lab, ctx_factory)
    expected = inspect(lab, run.id, 4).json()["odds"]
    transfer(lab, run.id, "archive")
    registry.forget_adapters(run.id)
    kind = registry.get("gpt")
    load = kind.load

    def read_after_exchange(info, checkpoint, data_dir, device):
        old = archive.with_name("detached")
        archive.rename(old)
        (archive / "runs" / run.id / "checkpoints").mkdir(parents=True)
        file = archive / "runs" / run.id / "checkpoints" / "step_4.pt"
        file.write_bytes(bytes((old / file.relative_to(archive)).stat().st_size))
        assert checkpoint.name == "step_4.pt"
        return load(info, checkpoint, data_dir, device)

    monkeypatch.setattr(kind, "load", read_after_exchange)
    response = inspect(lab, run.id, 4)
    assert response.status_code == 200, response.json()
    assert response.json()["odds"] == expected


def test_registered_path_based_kind_reads_pinned_archived_weights(lab, archive, monkeypatch):
    import torch
    from test_kinds import DummyKind

    store = RunStore(lab.data_dir)
    kind = DummyKind()
    registry.register(kind)
    try:
        run = store.create(kind.id, {"steps": 3})
        table = torch.arange(26 * 4).reshape(26, 4)
        torch.save({"table": table}, store.checkpoint_path(run.id, 3))
        store.set_status(run.id, "finished")
        transfer(lab, run.id, "archive")
        load = kind.load
        def read_after_rename(info, path, data_dir, device):
            # A path-based plugin may canonicalise the path ahead of reading it.
            selected = path.resolve(strict=True)
            assert path.name == "step_3.pt"
            archive.rename(archive.with_name("unmounted"))
            return load(info, selected, data_dir, device)
        monkeypatch.setattr(kind, "load", read_after_rename)
        adapter = registry.load_adapter(lab.data_dir, run.id, 3)
        assert torch.equal(adapter.embedding_table(), table)
    finally:
        registry.unregister(kind.id)
