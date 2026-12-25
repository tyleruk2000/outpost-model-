"""Deleting a run, or only its snapshots, through the shared helper (kinds `run` and
`run-snapshots`, modellab/deletion_run_kinds.py). The older direct DELETE routes, which
skipped the preview, were removed on 18 December 2026."""
import pytest
from shared_deletion import delete_item
from test_kinds import trained_run
from test_queue import gate, post  # noqa: F401  (the gate fixture)

from modellab.kinds import registry
from modellab.kinds.registry import load_adapter
from modellab.training.runs import RunStore


def finished_run(lab, **config):
    store = RunStore(lab.data_dir)
    run = store.create("gpt", config)
    store.set_status(run.id, "finished")
    return run


def test_a_run_is_previewed_with_its_folder_and_deleted(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, snapshot_interval=2)
    other = trained_run(lab, ctx_factory)
    load_adapter(lab.data_dir, run.id, None)
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert [(item["path"], item["name"]) for item in preview["items"]] == [(f"runs/{run.id}", f"GPT run {run.id}")]
    assert preview["blocked"] is False and preview["elsewhere"] == [] and preview["used_by"] == []
    assert preview["bytes"] == lab.client.get(f"/api/runs/{run.id}").json()["disk_bytes"]
    # Reading the run and Storage between the preview and the confirmation changes nothing it binds.
    assert lab.client.get("/api/storage").status_code == 200
    done = lab.client.post(f"/api/deletions/run/{run.id}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert not (lab.data_dir / "runs" / run.id).exists()
    assert run.id not in [key[0] for key in registry._adapters]
    assert [listed["id"] for listed in lab.client.get("/api/runs").json()] == [other.id]
    assert lab.client.get(f"/api/deletions/run/{run.id}").json()["error"]["code"] == "deletion_not_found"


def test_the_direct_delete_routes_are_gone(lab):
    run = finished_run(lab)
    for path in (f"/api/runs/{run.id}", f"/api/runs/{run.id}/snapshots"):
        response = lab.client.delete(path)
        assert (response.status_code, response.json()["error"]["code"]) == (404, "not_found"), path
    assert (lab.data_dir / "runs" / run.id / "config.json").is_file()


def test_a_queued_run_is_shown_as_waiting_and_refused(lab, gate):  # noqa: F811
    post(lab.client, "active")
    queued = post(lab.client, "queued").json()
    preview = lab.client.get(f"/api/deletions/run/{queued['id']}").json()
    assert preview["blocked"] is True and preview["working"] == "This run is waiting in the queue to train"
    refused = lab.client.post(f"/api/deletions/run/{queued['id']}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert "queue" in refused.json()["error"]["message"]
    lab.client.post(f"/api/runs/{queued['id']}/stop")
    assert delete_item(lab.client, "run", queued["id"]).status_code == 200


def test_a_damaged_run_can_still_be_deleted(lab):
    run = finished_run(lab)
    (lab.data_dir / "runs" / run.id / "status.json").write_text("{")
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert preview["items"][0]["name"] == f"Run {run.id} (its record could not be read)"
    assert lab.client.post(f"/api/deletions/run/{run.id}", json={"token": preview["token"]}).status_code == 200
    assert not (lab.data_dir / "runs" / run.id).exists()


def test_weights_on_a_named_location_are_named_and_bound_by_the_token(lab, monkeypatch):
    from modellab import deletion_run_kinds

    run = finished_run(lab)
    where = {"words": "the named location “Disk A”"}
    monkeypatch.setattr(deletion_run_kinds, "_location", lambda run: where["words"])
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert preview["elsewhere"] == ["Its checkpoints and snapshots on the named location “Disk A”"]
    where["words"] = "the named location “Disk B”"
    stale = lab.client.post(f"/api/deletions/run/{run.id}", json={"token": preview["token"]})
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "deletion_preview_stale"
    assert (lab.data_dir / "runs" / run.id).is_dir()


def test_the_worker_checks_again_when_it_deletes(lab, monkeypatch):
    """A refusal only the worker's own removal knows (here, an unfinished earlier removal)
    still reaches the page with its own code."""
    from modellab.errors import LabError

    run = finished_run(lab)
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()

    def refuse(run_id):
        raise LabError("removal_pending", "An earlier removal of this run did not finish.", status=409)
    monkeypatch.setattr(lab.app.state.worker, "delete", refuse)
    refused = lab.client.post(f"/api/deletions/run/{run.id}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "removal_pending"
    assert (lab.data_dir / "runs" / run.id).is_dir()


# ---------------------------------------------------------------- snapshots


def test_snapshots_are_previewed_with_the_neuron_indexes_that_go_and_deleted(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=1)
    neurons = lab.data_dir / "runs" / run.id / "neurons"
    neurons.mkdir()
    for step in (2, 4):
        (neurons / f"step_{step}.pt").write_bytes(b"n" * 10)
    load_adapter(lab.data_dir, run.id, 2)
    preview = lab.client.get(f"/api/deletions/run-snapshots/{run.id}").json()
    assert [item["path"] for item in preview["items"]] == [f"runs/{run.id}/snapshots", f"runs/{run.id}/neurons/step_2.pt"]
    assert preview["items"][0]["name"] == f"Snapshots of run {run.id} (steps 1, 2 and 3)"
    snapshots = lab.data_dir / "runs" / run.id / "snapshots"
    assert preview["items"][0]["bytes"] == sum(path.stat().st_size for path in snapshots.iterdir())
    done = lab.client.post(f"/api/deletions/run-snapshots/{run.id}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    after = lab.client.get(f"/api/runs/{run.id}").json()
    assert (after["checkpoints"], after["snapshots"], after["steps_available"]) == ([4], [], [4])
    assert not snapshots.exists() and sorted(path.name for path in neurons.iterdir()) == ["step_4.pt"]
    assert not any(key[0] == run.id for key in registry._adapters)
    # Nothing is left to delete: the preview says so rather than offering an empty deletion.
    assert lab.client.get(f"/api/deletions/run-snapshots/{run.id}").status_code == 404


def test_snapshots_of_a_queued_or_archived_run_are_refused(lab, gate, monkeypatch):  # noqa: F811
    post(lab.client, "active")
    queued = post(lab.client, "queued").json()
    snapshots = lab.data_dir / "runs" / queued["id"] / "snapshots"
    snapshots.mkdir()
    (snapshots / "step_1.pt").write_bytes(b"s")
    preview = lab.client.get(f"/api/deletions/run-snapshots/{queued['id']}").json()
    assert preview["working"] == "This run is waiting in the queue to train"
    lab.client.post(f"/api/runs/{queued['id']}/stop")
    from modellab import deletion_run_kinds

    real = deletion_run_kinds._run

    def archived(state, run_id, noun, **kwargs):
        found = real(state, run_id, noun, **kwargs)
        found.archived = True
        return found
    monkeypatch.setattr(deletion_run_kinds, "_run", archived)
    preview = lab.client.get(f"/api/deletions/run-snapshots/{queued['id']}").json()
    assert preview["blocked"] is True and "archive" in preview["working"]
    refused = lab.client.post(f"/api/deletions/run-snapshots/{queued['id']}", json={"token": preview["token"]})
    assert refused.json()["error"]["code"] == "deletion_busy" and (snapshots / "step_1.pt").is_file()


# ---------------------------------------------------------------- races between the preview and the confirmation


def test_a_run_continued_after_its_preview_is_not_deleted(lab, gate):  # noqa: F811
    """Preview a stopped run, then carry it on (it queues behind a running one): the
    confirmation is refused and the run stays."""
    post(lab.client, "active")
    second = post(lab.client, "second").json()
    lab.client.post(f"/api/runs/{second['id']}/stop")
    preview = lab.client.get(f"/api/deletions/run/{second['id']}").json()
    assert preview["blocked"] is False, preview
    continued = lab.client.post(f"/api/runs/{second['id']}/continue")
    assert continued.status_code == 200, continued.text
    refused = lab.client.post(f"/api/deletions/run/{second['id']}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy", refused.json()
    assert (lab.data_dir / "runs" / second["id"]).is_dir()


def test_a_run_that_gained_a_saved_step_after_its_preview_is_stale(lab):
    run = finished_run(lab)
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    checkpoints = lab.data_dir / "runs" / run.id / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    (checkpoints / "step_9.pt").write_bytes(b"w")
    stale = lab.client.post(f"/api/deletions/run/{run.id}", json={"token": preview["token"]})
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "deletion_preview_stale"
    assert (checkpoints / "step_9.pt").is_file()


def test_a_token_deletes_only_the_run_and_kind_it_was_issued_for(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, snapshot_interval=2)
    other = trained_run(lab, ctx_factory, snapshot_interval=2)
    token = lab.client.get(f"/api/deletions/run-snapshots/{run.id}").json()["token"]
    for path in (f"/api/deletions/run/{run.id}", f"/api/deletions/run-snapshots/{other.id}", f"/api/deletions/run/{other.id}"):
        refused = lab.client.post(path, json={"token": token})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_preview_stale", path
    for kept in (run, other):
        assert (lab.data_dir / "runs" / kept.id / "snapshots").is_dir()


def test_a_damaged_run_still_names_its_weights_on_a_named_location(lab):
    """The removal (RunStore.delete) reads the run's config to find its placed weights even
    when its status cannot be read, so the preview must name them too."""
    import json

    run = finished_run(lab)
    config = lab.data_dir / "runs" / run.id / "config.json"
    stored = json.loads(config.read_text())
    stored["config"].update(checkpoint_location_id="disk-a", checkpoint_location_name="Disk A")
    config.write_text(json.dumps(stored))
    (lab.data_dir / "runs" / run.id / "status.json").write_text("{")
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert preview["items"][0]["name"] == f"Run {run.id} (its record could not be read)"
    assert preview["elsewhere"] == ["Its checkpoints and snapshots on the named location “Disk A”"]


def test_a_run_whose_config_cannot_be_read_says_what_it_may_hold_elsewhere(lab):
    run = finished_run(lab)
    (lab.data_dir / "runs" / run.id / "config.json").write_text("{")
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert preview["elsewhere"] == ["Any checkpoints and snapshots it kept on a named location (its record could not be read)"]


def test_snapshots_that_cannot_be_listed_say_why(lab, monkeypatch):
    """The snapshot preview passes on the run's own reason (here a pending weight
    operation on a named location), rather than saying its record could not be read."""
    from modellab.errors import LabError

    run = finished_run(lab)
    real = lab.app.state.worker.store.get

    def pending(run_id, *args, **kwargs):
        if run_id == run.id:
            raise LabError("placed_weights_pending", "A saved-weight operation is still pending for this run.", status=409)
        return real(run_id, *args, **kwargs)
    monkeypatch.setattr(lab.app.state.worker.store, "get", pending)
    response = lab.client.get(f"/api/deletions/run-snapshots/{run.id}")
    assert response.status_code == 409 and response.json()["error"]["code"] == "placed_weights_pending"


# ---------------------------------------------------------------- sizes outside the data folder (lab-826)


def test_an_archived_run_names_its_archive_copy_with_the_recorded_size(lab, tmp_path, ctx_factory):
    """From the review of 225503e1: the archive copy was named in words without a size. The
    archive record holds every file's size, and the deletion checks the copy against it first."""
    from test_storage_runs import transfer

    from modellab import storage
    from modellab.deletion_run_kinds import _size

    archive = tmp_path / "archive"
    archive.mkdir()
    assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    transfer(lab, run.id, "archive")
    record = storage.archive_record(lab.data_dir / "runs" / run.id)
    assert record.bytes == sum(path.stat().st_size for path in (archive / "runs" / run.id).rglob("*.pt"))
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert preview["elsewhere"] == [
        f"Its 1 checkpoint and 1 snapshot in the archive folder, {_size(record.bytes)} as recorded when it was archived"]
    assert delete_item(lab.client, "run", run.id).status_code == 200
    assert not list((archive / "runs").rglob("*.pt"))


def test_weights_on_a_named_location_are_named_with_their_recorded_size(lab, tmp_path, ctx_factory):
    from test_locations import add

    from modellab.deletion_run_kinds import _location, _size
    from modellab.training.loop import train_gpt

    disk = tmp_path / "weights"
    lid = add(lab, disk)
    ctx, _ = ctx_factory(steps=3, checkpoint_interval=2, snapshot_interval=1, checkpoint_location_id=lid)
    train_gpt(ctx)
    run = ctx.store.get(ctx.run.id)
    assert (run.checkpoints, run.snapshots) == ([2, 3], [1])
    where = _location(run)
    sizes = {path.name: path.stat().st_size for path in disk.rglob("*.pt")}
    assert sorted(sizes) == ["step_1.pt", "step_2.pt", "step_3.pt"]
    preview = lab.client.get(f"/api/deletions/run/{run.id}").json()
    assert preview["elsewhere"] == [
        f"Its 2 checkpoints and 1 snapshot on {where}, {_size(sum(sizes.values()))} as recorded when they were saved"]
    only = lab.client.get(f"/api/deletions/run-snapshots/{run.id}").json()
    assert only["elsewhere"] == [f"1 snapshot file on {where}, {_size(sizes['step_1.pt'])} as recorded when it was saved"]


@pytest.mark.parametrize("value,words", [
    (0, "0 bytes"), (1, "1 byte"), (999, "999 bytes"), (1_000, "1.0 kB"), (999_600, "1.0 MB"), (1_460, "1.5 kB"), (12_345, "12 kB"),
    (999_499, "999 kB"), (1_260_000, "1.3 MB"), (34_000_000, "34 MB"), (1_200_000_000, "1.2 GB"),
])
def test_sizes_read_as_the_page_writes_them(value, words):
    from modellab.deletion_run_kinds import _size

    assert _size(value) == words
