"""Snapshots (weights only, for exploring), what a run costs on disk, and deleting runs."""

from shared_deletion import delete_item
import os
from pathlib import Path

import pytest
import torch
from conftest import TINY_RUN_CONFIG
from test_kinds import trained_run

from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.gpt_kind import GPTKind
from modellab.kinds.registry import load_adapter
from modellab.training.runs import RunStore


def file_sizes(directory: Path) -> int:
    """The bytes of every file under `directory`, counted independently of the store."""
    return sum(
        os.path.getsize(Path(root) / name) for root, _, names in os.walk(directory) for name in names
    )


# Saving


def test_snapshots_are_saved_at_their_interval_but_not_where_a_checkpoint_is(ctx_factory):
    ctx, rows = ctx_factory(steps=12, checkpoint_interval=6, snapshot_interval=4)
    GPTKind().train(ctx)
    run = ctx.store.get(ctx.run.id)

    assert run.checkpoints == [6, 12]
    # Step 12 is the final checkpoint, so it has no snapshot as well.
    assert run.snapshots == [4, 8]
    assert run.steps_available == [4, 6, 8, 12]
    assert [row["step"] for row in rows if row["type"] == "run.snapshot"] == [4, 8]

    snapshot = torch.load(ctx.store.snapshot_path(run.id, 4), map_location="cpu", weights_only=True)
    assert set(snapshot) == {"model", "step", "config"}
    assert snapshot["step"] == 4
    assert snapshot["config"]["vocab_size"] == ctx.tokeniser.vocab_size
    assert snapshot["config"]["snapshot_interval"] == 4

    full = ctx.store.checkpoint_path(run.id, 6).stat().st_size
    assert ctx.store.snapshot_path(run.id, 4).stat().st_size < 0.4 * full


def test_a_run_without_a_snapshot_interval_saves_none(ctx_factory):
    ctx, _ = ctx_factory(steps=4, checkpoint_interval=2)
    # A run made before snapshots existed has no such setting at all.
    ctx.run.config.pop("snapshot_interval", None)
    GPTKind().train(ctx)
    run = ctx.store.get(ctx.run.id)
    assert (run.checkpoints, run.snapshots) == ([2, 4], [])
    assert not (ctx.store.root / run.id / "snapshots").exists()


def test_the_settings_offer_a_snapshot_interval():
    fields = {field["name"]: field for field in GPTKind().settings()["fields"]}
    field = fields["snapshot_interval"]
    assert (field["type"], field["default"], field["min"]) == ("int", 0, 0)
    assert "weights" in field["help"] and "third" in field["help"]
    GPTKind().validate({**TINY_RUN_CONFIG, "snapshot_interval": 5}, 10_000, 10_000)
    with pytest.raises(LabError) as caught:
        GPTKind().validate({**TINY_RUN_CONFIG, "snapshot_interval": -1}, 10_000, 10_000)
    assert caught.value.code == "bad_config" and "snapshot_interval" in caught.value.message
    # Left out, it means none (a config from before snapshots existed).
    config = {key: value for key, value in TINY_RUN_CONFIG.items() if key != "snapshot_interval"}
    GPTKind().validate(config, 10_000, 10_000)


def test_temporary_snapshot_files_are_cleared_at_start(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", TINY_RUN_CONFIG)
    store.snapshot_path(run.id, 4).parent.mkdir()
    left = store.snapshot_path(run.id, 4).with_name(".step_4.pt.tmp")
    left.write_bytes(b"half")
    assert store.clear_temporary_files() == [left]


# Exploring from a snapshot


def test_explore_loads_a_snapshot_and_the_latest_of_either(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=5, checkpoint_interval=2, snapshot_interval=3)
    store = RunStore(lab.data_dir)
    assert (store.get(run.id).checkpoints, store.get(run.id).snapshots) == ([2, 4, 5], [3])

    adapter = load_adapter(lab.data_dir, run.id, 3)
    ids = adapter.tokeniser.encode("To be")
    assert adapter.forward(ids, set())["logits"].shape == (len(ids), adapter.tokeniser.vocab_size)
    # The snapshot holds the same weights a full checkpoint at that step would have.
    saved = torch.load(store.snapshot_path(run.id, 3), map_location="cpu", weights_only=True)
    assert torch.equal(adapter.embedding_table(), saved["model"]["tok_emb.weight"])

    # With the later checkpoints gone, the latest step is the snapshot.
    for step in (4, 5):
        store.checkpoint_path(run.id, step).unlink()
    assert load_adapter(lab.data_dir, run.id, None) is adapter


def test_explore_routes_take_a_snapshot_step(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    response = lab.client.post("/api/inspect", json={"run_id": run.id, "step": 2, "text": "To be", "parts": ["odds"]})
    assert response.status_code == 200, response.json()
    assert lab.client.get(f"/api/runs/{run.id}/vocab-map", params={"step": 2}).status_code == 200
    response = lab.client.post("/api/inspect", json={"run_id": run.id, "step": 3, "text": "To be"})
    assert response.json()["error"]["code"] == "checkpoint_not_found"


# Carrying on needs a full checkpoint


def stopped_run(lab, ctx_factory, **config):
    """A tiny run trained to its end with snapshots, then marked stopped so it may carry on."""
    run = trained_run(lab, ctx_factory, **config)
    RunStore(lab.data_dir).set_status(run.id, "stopped")
    return run


def test_continue_from_a_snapshot_step_is_refused(lab, ctx_factory):
    run = stopped_run(lab, ctx_factory, steps=5, checkpoint_interval=2, snapshot_interval=3)

    response = lab.client.post(f"/api/runs/{run.id}/continue", json={"step": 3})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "needs_full_checkpoint"
    # An earlier full checkpoint is not where a run carries on from either.
    response = lab.client.post(f"/api/runs/{run.id}/continue", json={"step": 2})
    assert response.json()["error"]["code"] == "not_latest_checkpoint"
    response = lab.client.post(f"/api/runs/{run.id}/continue", json={"step": 7})
    assert (response.status_code, response.json()["error"]["code"]) == (404, "checkpoint_not_found")
    assert lab.app.state.worker.active_run_id is None
    assert RunStore(lab.data_dir).get(run.id).status == "stopped"


def test_continuing_drops_the_snapshots_after_the_resume_step(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", TINY_RUN_CONFIG)
    store.checkpoint_path(run.id, 4).write_bytes(b"x")
    store.snapshot_path(run.id, 2).parent.mkdir()
    for step in (2, 6, 8):
        store.snapshot_path(run.id, step).write_bytes(b"x")
    for step in (2, 4, 6, 8):
        store.append_metric(run.id, {"type": "run.snapshot", "step": step})

    store.rewind(run.id, 4)

    again = store.get(run.id)
    assert (again.checkpoints, again.snapshots, again.steps_available) == ([4], [2], [2, 4])
    assert [row["step"] for row in store.read_metrics(run.id)] == [2, 4]


# Disk


def test_disk_bytes_is_what_the_run_folder_holds(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=1)
    info = lab.client.get(f"/api/runs/{run.id}").json()
    assert info["disk_bytes"] == file_sizes(lab.data_dir / "runs" / run.id)
    assert info["snapshots"] == [1, 2, 3] and info["steps_available"] == [1, 2, 3, 4]
    assert lab.client.get("/api/runs").json()[0]["disk_bytes"] == info["disk_bytes"]


@pytest.mark.parametrize(
    ("steps", "checkpoint_interval", "snapshot_interval"),
    [(12, 6, 4), (10, 3, 0), (7, 100, 2), (20, 5, 5), (9, 4, 3), (1, 1, 1)],
)
def test_the_counts_of_saved_files_match_the_loop(steps, checkpoint_interval, snapshot_interval):
    from modellab.kinds.gpt_kind import checkpoint_count, snapshot_count

    checkpoints = [s for s in range(1, steps + 1) if s % checkpoint_interval == 0 or s == steps]
    snapshots = [
        s for s in range(1, steps + 1)
        if snapshot_interval and s % snapshot_interval == 0 and s not in checkpoints
    ]
    assert checkpoint_count(steps, checkpoint_interval) == len(checkpoints)
    assert snapshot_count(steps, checkpoint_interval, snapshot_interval) == len(snapshots)


def test_the_estimate_is_close_to_what_a_tiny_run_wrote(ctx_factory):
    config = {"steps": 12, "checkpoint_interval": 6, "snapshot_interval": 4}
    ctx, _ = ctx_factory(**config)
    GPTKind().train(ctx)
    run_dir = ctx.store.root / ctx.run.id

    estimate = GPTKind().disk_estimate({**TINY_RUN_CONFIG, **config}, ctx.tokeniser.vocab_size)

    assert set(estimate) == {"checkpoint_bytes", "snapshot_bytes", "checkpoints", "snapshots", "total_bytes"}
    assert (estimate["checkpoints"], estimate["snapshots"]) == (2, 2)
    checkpoints = file_sizes(run_dir / "checkpoints")
    snapshots = file_sizes(run_dir / "snapshots")
    assert estimate["checkpoint_bytes"] == pytest.approx(checkpoints, rel=0.1)
    assert estimate["snapshot_bytes"] == pytest.approx(snapshots, rel=0.1)
    assert estimate["total_bytes"] == estimate["checkpoint_bytes"] + estimate["snapshot_bytes"]
    assert estimate["total_bytes"] == pytest.approx(checkpoints + snapshots, rel=0.1)


def test_post_estimate_gives_parameters_device_and_disk(lab, ctx_factory):
    from modellab.tokenisers.store import read_ready_tokeniser

    run = trained_run(lab, ctx_factory)  # for a stored tokeniser
    config = {**TINY_RUN_CONFIG, "tokeniser_id": run.config["tokeniser_id"], "device": "auto", "snapshot_interval": 10}
    ready = read_ready_tokeniser(lab.data_dir, config["tokeniser_id"])
    vocab = ready.tokeniser.vocab_size

    response = lab.client.post("/api/kinds/gpt/estimate", json={"config": config})

    assert response.status_code == 200, response.json()
    body = response.json()
    assert body["parameters"] == GPTKind().parameter_count(config, vocab)
    assert body["device"] == "cpu"  # "auto" is the CPU for a model this small
    assert body["disk"] == GPTKind().disk_estimate(config, vocab, tokeniser_bytes=len(ready.raw))


def test_post_estimate_refuses_a_bad_config_and_an_unknown_kind(lab):
    response = lab.client.post("/api/kinds/gpt/estimate", json={"config": {**TINY_RUN_CONFIG, "n_head": 3}})
    assert (response.status_code, response.json()["error"]["code"]) == (400, "bad_config")
    response = lab.client.post("/api/kinds/nope/estimate", json={"config": {}})
    assert (response.status_code, response.json()["error"]["code"]) == (404, "kind_not_found")


def test_post_estimate_without_a_tokeniser_knows_no_sizes(lab):
    # A tokeniser that is not there yet: the form is still being filled in.
    response = lab.client.post("/api/kinds/gpt/estimate", json={"config": {**TINY_RUN_CONFIG, "device": "cpu"}})
    body = response.json()
    assert {key: body[key] for key in ("parameters", "device", "disk")} == {"parameters": None, "device": "cpu", "disk": None}
    assert body["memory"] is None
    assert body["data"]["mode"] == "random" and body["data"]["train_tokens"] is None and body["data"]["epochs"] is None


def test_a_kind_that_cannot_estimate_gets_nulls(lab):
    from test_kinds import DummyKind

    registry.register(DummyKind())
    try:
        response = lab.client.post("/api/kinds/dummy/estimate", json={"config": {"steps": 3, "device": "cpu"}})
    finally:
        registry.unregister("dummy")
    assert response.json() == {"parameters": None, "device": "cpu", "disk": None, "data": None, "memory": None,
                               "training_peak": None}


# Deleting


def test_deleting_a_run_removes_its_folder_and_its_adapter(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, snapshot_interval=2)
    other = trained_run(lab, ctx_factory)
    load_adapter(lab.data_dir, run.id, None)
    load_adapter(lab.data_dir, other.id, None)

    response = delete_item(lab.client, "run", run.id)

    assert response.status_code == 200, response.json()
    assert not (lab.data_dir / "runs" / run.id).exists()
    assert lab.client.get(f"/api/runs/{run.id}").status_code == 404
    assert [key[0] for key in registry._adapters] == [other.id]
    # Nothing else was touched.
    assert lab.client.get(f"/api/runs/{other.id}").status_code == 200
    assert [listed["id"] for listed in lab.client.get("/api/runs").json()] == [other.id]
    assert delete_item(lab.client, "run", run.id).status_code == 404


@pytest.mark.parametrize("run_id", ["0123456789ab", "%2e%2e", "ABCDEF012345", "runs"])
def test_deleting_an_unknown_run_is_not_found(lab, run_id):
    response = delete_item(lab.client, "run", run_id)
    # "%2e%2e" reaches no route at all; every other unknown id is not found by the preview.
    assert response.status_code == 404
    assert response.json()["error"]["code"] in ({"not_found", "deletion_not_found"} if run_id == "%2e%2e" else {"deletion_not_found"})
    assert lab.data_dir.is_dir()


def test_a_run_folder_that_is_a_link_is_refused_and_not_followed(lab, tmp_path):
    """Until 18 December 2026 the link itself was removed; the shared preview refuses any
    linked record (deletion_not_ours) and leaves both the link and what it points at."""
    outside = tmp_path / "elsewhere"
    run = RunStore(outside).create("gpt", TINY_RUN_CONFIG)
    RunStore(outside).set_status(run.id, "finished")  # not waiting in the queue
    target = outside / "runs" / run.id
    (lab.data_dir / "runs").mkdir(exist_ok=True)
    link = lab.data_dir / "runs" / run.id
    link.symlink_to(target, target_is_directory=True)
    assert lab.client.get(f"/api/runs/{run.id}").status_code == 200

    refused = delete_item(lab.client, "run", run.id)

    assert (refused.status_code, refused.json()["error"]["code"]) == (409, "deletion_not_ours")
    assert link.is_symlink()
    assert (target / "config.json").is_file() and (target / "checkpoints").is_dir()


def test_deleting_snapshots_keeps_the_checkpoints(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=1)
    before = lab.client.get(f"/api/runs/{run.id}").json()
    load_adapter(lab.data_dir, run.id, 2)

    response = delete_item(lab.client, "run-snapshots", run.id)

    assert response.status_code == 200, response.json()
    assert response.json()["bytes"] > 0
    after = lab.client.get(f"/api/runs/{run.id}").json()
    assert (after["checkpoints"], after["snapshots"], after["steps_available"]) == ([4], [], [4])
    assert after["disk_bytes"] < before["disk_bytes"]
    assert not (lab.data_dir / "runs" / run.id / "snapshots").exists()
    assert not any(key[0] == run.id for key in registry._adapters)
    # Nothing is left to delete: the preview says so rather than offering an empty deletion.
    assert delete_item(lab.client, "run-snapshots", run.id).json()["error"]["code"] == "deletion_not_found"


def test_a_failed_delete_leaves_no_run_listed_and_says_what_could_not_be_removed(lab, ctx_factory, monkeypatch):
    import shutil

    from modellab.training import runs as runs_module

    run = trained_run(lab, ctx_factory)
    real_rmtree = shutil.rmtree

    def broken_rmtree(path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(Path(path) / "checkpoints" / "step_4.pt"))

    monkeypatch.setattr(runs_module.shutil, "rmtree", broken_rmtree)
    response = delete_item(lab.client, "run", run.id)

    assert response.status_code == 500
    error = response.json()["error"]
    assert error["code"] == "delete_failed" and "step_4.pt" in error["message"] and run.id in error["message"]
    # Moved aside before removing, so the half-deleted run is not listed as a broken one.
    assert lab.client.get("/api/runs").json() == []
    assert lab.client.get(f"/api/runs/{run.id}").status_code == 404
    entries = list((lab.data_dir / "runs").iterdir())
    [private] = [entry for entry in entries if entry.is_dir()]
    assert private.name.startswith(f".deleting-{run.id}-")
    assert set(entries) == {private, private.with_suffix(".json")}
    assert (private / "item").is_dir()

    # The next start removes what was left.
    monkeypatch.setattr(runs_module.shutil, "rmtree", real_rmtree)
    RunStore(lab.data_dir).clear_temporary_files()
    assert list((lab.data_dir / "runs").iterdir()) == []


def test_a_run_read_without_measuring_skips_the_walk(lab, ctx_factory, monkeypatch):
    from modellab.training import runs as runs_module

    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=2, snapshot_interval=1)
    measured = RunStore(lab.data_dir).get(run.id)

    def no_walk(directory):
        raise AssertionError("the folder was walked")

    monkeypatch.setattr(runs_module, "_scan", no_walk)
    light = RunStore(lab.data_dir).get(run.id, measure=False)

    assert light.disk_bytes is None and measured.disk_bytes > 0
    assert (light.checkpoints, light.snapshots, light.steps_available) == (
        measured.checkpoints,
        measured.snapshots,
        measured.steps_available,
    )
    # Explore's loader needs only the steps.
    registry.forget_adapters(run.id)
    assert load_adapter(lab.data_dir, run.id, 1).describe()["kind"] == "gpt"


class Listing(list):
    """A finished directory listing, usable as `os.scandir`'s result is (also in a `with`)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_file_that_goes_while_the_run_is_measured_is_not_counted(tmp_path, monkeypatch):
    from modellab.training import runs as runs_module

    store = RunStore(tmp_path)
    run = store.create("gpt", TINY_RUN_CONFIG)
    store.checkpoint_path(run.id, 2).write_bytes(b"12345")
    passing = store.checkpoint_path(run.id, 4).with_name(".step_4.pt.tmp")
    passing.write_bytes(b"half")
    real_scandir = os.scandir

    def scandir(path):
        if Path(path) != passing.parent:
            return real_scandir(path)
        entries = list(real_scandir(path))
        # As a save renames its temporary file into place between listing and measuring.
        passing.unlink(missing_ok=True)
        return Listing(entries)

    monkeypatch.setattr(runs_module.os, "scandir", scandir)
    got = store.get(run.id)
    monkeypatch.undo()
    assert got.checkpoints == [2]
    assert got.disk_bytes == file_sizes(tmp_path / "runs" / run.id)


def test_a_checkpoint_removed_while_it_is_opened_is_not_found(lab, ctx_factory, monkeypatch):
    run = trained_run(lab, ctx_factory)
    kind = registry.get("gpt")
    real_load = kind.load

    def load_after_removal(run, checkpoint, data_dir, device):
        checkpoint.unlink()  # deleted between the listing and the load
        return real_load(run, checkpoint, data_dir, device)

    monkeypatch.setattr(kind, "load", load_after_removal)
    with pytest.raises(LabError) as caught:
        load_adapter(lab.data_dir, run.id, 4)
    assert (caught.value.code, caught.value.status) == ("checkpoint_not_found", 404)
    assert "4" in caught.value.message


def test_only_regular_saved_steps_and_links_to_them_are_listed(tmp_path):
    from modellab.training.loop import read_checkpoint

    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 9})
    folder = store.snapshot_path(run.id, 7).parent
    folder.mkdir()
    regular = tmp_path / "saved.pt"
    torch.save({"model": {}, "config": {}, "step": 3}, regular)
    (folder / "step_3.pt").symlink_to(regular)
    fifo = folder / "step_7.pt"
    os.mkfifo(fifo)
    (folder / "step_8.pt").symlink_to(fifo)
    for measure in (True, False):
        assert store.get(run.id, measure=measure).steps_available == [3]
    with store.open_step(run, 3) as step, step.for_kind() as path:
        assert read_checkpoint(path)["step"] == 3


def test_local_saved_step_refuses_a_nonregular_entry_before_yielding(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 9})
    path = store.snapshot_path(run.id, 7)
    path.parent.mkdir()
    os.mkfifo(path)
    with pytest.raises(LabError, match="regular file") as refused:
        with store.open_step(run, 7):
            pytest.fail("the non-regular step reached its consumer")
    assert refused.value.code == "checkpoint_unreadable"


def test_checkpoint_decoder_checks_the_open_descriptor_if_the_path_changes(tmp_path, monkeypatch):
    import errno
    import stat
    from modellab.training.loop import read_checkpoint

    path = tmp_path / "step_7.pt"
    path.write_bytes(b"previous checkpoint")
    real_open = os.open
    opened = []

    def replace_before_open(filename, flags, *args, **kwargs):
        if Path(filename) == path:
            assert flags & os.O_NONBLOCK, "a replaced entry must never block the opener"
            path.unlink()
            os.mkfifo(path)
            fd = real_open(filename, flags, *args, **kwargs)
            opened.append(fd)
            return fd
        return real_open(filename, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", replace_before_open)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("non-regular file reached the decoder"))
    with pytest.raises(LabError, match="regular file") as refused:
        read_checkpoint(path)
    assert refused.value.code == "checkpoint_unreadable" and stat.S_ISFIFO(path.stat().st_mode)
    with pytest.raises(OSError) as closed:
        os.fstat(opened[0])
    assert closed.value.errno == errno.EBADF


@pytest.mark.parametrize(("failure", "code"), [
    (PermissionError(), "checkpoint_access_denied"), (MemoryError(), "out_of_memory"), (OSError(), "checkpoint_read_failed"),
])
def test_local_step_target_stat_failure_keeps_its_cause(tmp_path, monkeypatch, failure, code):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 9})
    path = store.snapshot_path(run.id, 7)
    path.parent.mkdir()
    path.symlink_to(tmp_path / "target")
    file_stat = Path.stat

    def unavailable(file, *args, **kwargs):
        if file == path:
            raise failure
        return file_stat(file, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", unavailable)
    for measure in (True, False):
        with pytest.raises(LabError) as refused:
            store.get(run.id, measure=measure)
        assert refused.value.code == code
    with pytest.raises(LabError) as refused:
        with store.open_step(run, 7):
            pytest.fail("unavailable saved step reached its consumer")
    assert refused.value.code == code


def test_continuing_a_run_forgets_the_models_loaded_from_it(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, steps=4, checkpoint_interval=2)
    store = RunStore(lab.data_dir)
    store.set_status(run.id, "stopped")
    # A model from the step about to be trained again is held in memory.
    store.rewind(run.id, 2)
    store.checkpoint_path(run.id, 4).unlink()
    load_adapter(lab.data_dir, run.id, 2)
    assert any(key[0] == run.id for key in registry._adapters)

    response = lab.client.post(f"/api/runs/{run.id}/continue")

    assert response.status_code == 200, response.json()
    assert not any(key[0] == run.id for key in registry._adapters)
    from test_runs_api import wait_for_status

    assert wait_for_status(lab.client, run.id, "finished", "failed")["status"] == "finished"


def test_a_run_deleted_while_it_is_read_is_not_found(tmp_path, monkeypatch):
    from modellab.training import runs as runs_module

    store = RunStore(tmp_path)
    run = store.create("gpt", TINY_RUN_CONFIG)
    real_read = runs_module._read_json

    def read_after_delete(path):
        # The delete's move aside lands between finding the folder and reading it.
        if (tmp_path / "runs" / run.id).exists():
            os.rename(tmp_path / "runs" / run.id, tmp_path / "runs" / f".deleting-{run.id}")
        return real_read(path)

    monkeypatch.setattr(runs_module, "_read_json", read_after_delete)
    with pytest.raises(LabError) as caught:
        store.get(run.id)
    assert (caught.value.code, caught.value.status) == ("run_not_found", 404)


def test_snapshots_removed_while_they_are_listed_are_none(tmp_path, monkeypatch):
    store = RunStore(tmp_path)
    run = store.create("gpt", TINY_RUN_CONFIG)
    snapshots = tmp_path / "runs" / run.id / "snapshots"
    snapshots.mkdir()
    (snapshots / "step_2.pt").write_bytes(b"w")
    real_iterdir = Path.iterdir

    def iterdir(self):
        if self == snapshots:
            raise FileNotFoundError(2, "No such file or directory", str(self))
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert store.get(run.id, measure=False).snapshots == []


def test_verified_full_step_and_snapshot_use_saved_tokeniser_and_weights(lab):
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.kinds.gpt_kind import load_verified_gpt
    from modellab.training.loop import read_checkpoint

    config = sample_config(lab, steps=2, snapshot_interval=1)
    run_id = start(lab, config)["id"]
    wait_for_status(lab.client, run_id, "finished")
    store = RunStore(lab.data_dir)
    run = store.get(run_id)
    evidence = run.config["input_evidence"]
    tokeniser = lab.data_dir / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
    original = tokeniser.read_bytes()
    tokeniser.write_bytes(b"damaged")
    for step, path in [(1, store.snapshot_path(run_id, 1)), (2, store.checkpoint_path(run_id, 2))]:
        saved = read_checkpoint(path)
        assert saved["tokeniser_bytes"] == original and saved["input_evidence"] == evidence
        adapter = load_verified_gpt(store, run, step, expected_evidence=evidence, max_checkpoint_bytes=path.stat().st_size)
        assert torch.equal(adapter.embedding_table(), saved["model"]["tok_emb.weight"])
        assert adapter.tokeniser.encode("First") == load_adapter(lab.data_dir, run_id, step).tokeniser.encode("First")
        with pytest.raises(LabError):
            load_verified_gpt(store, run, step, expected_evidence=evidence, max_checkpoint_bytes=path.stat().st_size - 1)


@pytest.mark.parametrize("change", ["checkpoint", "tokeniser"])
def test_continue_refuses_changed_evidence_before_history_is_rewound(lab, change):
    from test_runs_api import sample_config, start, wait_for_status

    config = sample_config(lab, steps=2, snapshot_interval=1)
    run_id = start(lab, config)["id"]
    wait_for_status(lab.client, run_id, "finished")
    store = RunStore(lab.data_dir)
    store.set_status(run_id, "interrupted")
    store.append_metric(run_id, {"type": "run.step", "step": 3})
    later = store.snapshot_path(run_id, 3)
    later.write_bytes(b"keep")
    before = store.read_metrics(run_id)
    if change == "checkpoint":
        other = start(lab, config)["id"]
        wait_for_status(lab.client, other, "finished")
        path = store.checkpoint_path(run_id, 2)
        path.write_bytes(store.checkpoint_path(other, 2).read_bytes())
        from modellab.kinds.gpt_kind import load_verified_gpt
        run = store.get(run_id)
        with pytest.raises(LabError):
            load_verified_gpt(store, run, 2, expected_evidence=run.config["input_evidence"], max_checkpoint_bytes=path.stat().st_size)
    else:
        path = lab.data_dir / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
        path.write_bytes(path.read_bytes() + b"\n")

    response = lab.client.post(f"/api/runs/{run_id}/continue")
    assert response.status_code == 409, response.json()
    assert store.read_metrics(run_id) == before and later.read_bytes() == b"keep"


@pytest.mark.parametrize("legacy", [False, True])
def test_interrupted_chain_keeps_its_evidence_status_after_restart(tmp_path, legacy, monkeypatch):
    from conftest import running_lab
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.training.loop import read_checkpoint

    data = tmp_path / "data"
    with running_lab(data) as first:
        config = sample_config(first, steps=4, checkpoint_interval=2, snapshot_interval=1)
        run_id = start(first, config)["id"]
        wait_for_status(first.client, run_id, "finished")
    store = RunStore(data)
    step_two = store.checkpoint_path(run_id, 2)
    evidence = store.get(run_id).config["input_evidence"]
    if legacy:
        import json
        path = store.root / run_id / "config.json"
        record = json.loads(path.read_text())
        del record["config"]["input_evidence"]
        path.write_text(json.dumps(record))
        saved = read_checkpoint(step_two)
        for key in ("input_evidence", "tokeniser_bytes", "run_id"):
            del saved[key]
        del saved["config"]["input_evidence"]
        torch.save(saved, step_two)
    final_path = store.checkpoint_path(run_id, 4)
    uninterrupted = read_checkpoint(final_path)
    final_path.unlink()
    store.set_status(run_id, "running")
    from modellab.training import loop
    actual_restore, actual_rewind = loop._restore, RunStore.rewind
    events = []

    def restored(saved, model, optimiser, generator):
        step = actual_restore(saved, model, optimiser, generator)
        events.append(("restored", step))
        return step

    def rewind(store, rid, step):
        events.append(("rewind", step))
        return actual_rewind(store, rid, step)

    monkeypatch.setattr(loop, "_restore", restored)
    monkeypatch.setattr(RunStore, "rewind", rewind)
    with running_lab(data) as second:
        assert store.get(run_id).status == "interrupted"
        response = second.client.post(f"/api/runs/{run_id}/continue")
        assert response.status_code == 200, response.json()
        wait_for_status(second.client, run_id, "finished")
    assert events == [("restored", 2), ("rewind", 2)]
    resumed = read_checkpoint(final_path)
    assert torch.equal(resumed["batch_rng"], uninterrupted["batch_rng"])
    assert all(torch.equal(weight, uninterrupted["model"][key]) for key, weight in resumed["model"].items())
    for path in (store.snapshot_path(run_id, 3), final_path):
        saved = read_checkpoint(path)
        if legacy:
            assert "input_evidence" not in saved and "input_evidence" not in saved["config"]
            assert "tokeniser_bytes" not in saved
        else:
            assert saved["input_evidence"] == saved["config"]["input_evidence"] == evidence


@pytest.mark.parametrize("placement", ["placed", "archived"])
def test_verified_comparison_uses_the_selected_storage(lab, tmp_path, placement):
    from test_locations import add
    from test_runs_api import sample_config, start, wait_for_status
    from test_storage_runs import transfer
    from modellab.kinds.gpt_kind import load_verified_gpt

    config = sample_config(lab, steps=2, snapshot_interval=1)
    disk = tmp_path / "weights"
    if placement == "placed":
        config["checkpoint_location_id"] = add(lab, disk)
    else:
        disk.mkdir()
        assert lab.client.put("/api/settings", json={"archive_dir": str(disk)}).status_code == 200
    run_id = start(lab, config)["id"]
    wait_for_status(lab.client, run_id, "finished")
    if placement == "archived":
        transfer(lab, run_id, "archive")
    store = RunStore(lab.data_dir)
    run = store.get(run_id)
    for step in (1, 2):
        adapter = load_verified_gpt(store, run, step, expected_evidence=run.config["input_evidence"],
                                    max_checkpoint_bytes=10_000_000)
        assert not adapter.model.training and adapter.model.tok_emb.weight.device.type == "cpu"


def test_checkpoint_replaced_after_scan_refuses_rewind(lab, monkeypatch):
    from test_runs_api import sample_config, start, wait_for_status

    config = sample_config(lab, steps=2, snapshot_interval=1)
    rid, other = [start(lab, config)["id"] for _ in range(2)]
    for run_id in (rid, other):
        wait_for_status(lab.client, run_id, "finished")
    store = RunStore(lab.data_dir)
    store.set_status(rid, "interrupted")
    later = store.snapshot_path(rid, 3)
    later.write_bytes(b"keep")
    store.append_metric(rid, {"type": "run.step", "step": 3})
    rows = store.read_metrics(rid)
    worker = lab.app.state.worker
    actual = worker._rewind_verified

    def replace(*args):
        store.checkpoint_path(other, 2).replace(store.checkpoint_path(rid, 2))
        return actual(*args)

    monkeypatch.setattr(worker, "_rewind_verified", replace)
    response = lab.client.post(f"/api/runs/{rid}/continue")
    assert response.status_code == 409, response.json()
    assert store.read_metrics(rid) == rows and later.read_bytes() == b"keep"


def test_strict_comparison_checks_digest_and_causality_in_the_loaded_payload(lab):
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.kinds.gpt_kind import load_verified_gpt
    from modellab.training.loop import read_checkpoint

    rid = start(lab, sample_config(lab, steps=1))["id"]
    wait_for_status(lab.client, rid, "finished")
    store = RunStore(lab.data_dir)
    run = store.get(rid)
    path = store.checkpoint_path(rid, 1)
    saved = read_checkpoint(path)
    for key, changed, reason in (("tokeniser_bytes", saved["tokeniser_bytes"] + b" ", "input_evidence_mismatch"),
                                 ("config", {**saved["config"], "use_causal_mask": False}, "ability_unavailable")):
        torch.save({**saved, key: changed}, path)
        with pytest.raises(LabError) as exc:
            load_verified_gpt(store, run, 1, expected_evidence=run.config["input_evidence"], max_checkpoint_bytes=10_000_000)
        assert exc.value.code == reason


def test_strict_comparison_rejects_a_legacy_step_available_in_explore(lab, ctx_factory):
    from modellab.kinds.gpt_kind import load_verified_gpt

    old = trained_run(lab, ctx_factory, steps=2)
    store = RunStore(lab.data_dir)
    run = store.get(old.id)
    assert load_adapter(lab.data_dir, run.id, 2).tokeniser.vocab_size > 1
    with pytest.raises(LabError) as exc:
        load_verified_gpt(store, run, 2, expected_evidence=None, max_checkpoint_bytes=10_000_000)
    assert exc.value.code == "input_evidence_mismatch"


def test_strict_loader_requires_the_recorded_split_hashes_even_when_three_copies_agree(lab):
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.kinds.gpt_kind import load_verified_gpt
    from modellab.training.loop import read_checkpoint

    rid = start(lab, sample_config(lab, steps=1))["id"]
    wait_for_status(lab.client, rid, "finished")
    store = RunStore(lab.data_dir)
    run = store.get(rid)
    incomplete = dict(run.config["input_evidence"])
    del incomplete["splits"]
    run.config["input_evidence"] = incomplete
    path = store.checkpoint_path(rid, 1)
    saved = read_checkpoint(path)
    saved["input_evidence"] = saved["config"]["input_evidence"] = incomplete
    torch.save(saved, path)
    with pytest.raises(LabError, match="evidence"):
        load_verified_gpt(store, run, 1, expected_evidence=incomplete, max_checkpoint_bytes=path.stat().st_size)


def test_programmatic_verified_context_checks_its_actual_inputs_before_training(lab, ctx_factory):
    from test_runs_api import sample_config, start, wait_for_status

    rid = start(lab, sample_config(lab, steps=1))["id"]
    wait_for_status(lab.client, rid, "finished")
    store = RunStore(lab.data_dir)
    # The fixture supplies shorter, in-memory splits and another tokeniser.
    ctx, rows = ctx_factory(run=store.get(rid))
    with pytest.raises(LabError, match="training|tokeniser"):
        GPTKind().train(ctx)
    assert rows == []


@pytest.mark.parametrize("field", ["model", "optimiser", "batch_rng"])
def test_unrestorable_full_step_preserves_later_history(lab, field):
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.training.loop import read_checkpoint

    rid = start(lab, sample_config(lab, steps=2, snapshot_interval=1))["id"]
    wait_for_status(lab.client, rid, "finished")
    store = RunStore(lab.data_dir)
    store.set_status(rid, "interrupted")
    later = store.snapshot_path(rid, 3)
    later.write_bytes(b"keep")
    store.append_metric(rid, {"type": "run.step", "step": 3})
    before = store.read_metrics(rid)

    path = store.checkpoint_path(rid, 2)
    saved = read_checkpoint(path)
    if field == "batch_rng":
        saved[field] = torch.zeros(1, dtype=torch.uint8)
    elif field == "model":
        del saved[field]["tok_emb.weight"]
    else:
        saved[field]["param_groups"] = []
    torch.save(saved, path)
    response = lab.client.post(f"/api/runs/{rid}/continue")
    assert response.status_code == 409, response.json()
    assert response.json()["error"]["code"] == "checkpoint_unreadable"
    assert store.get(rid).status == "interrupted"
    assert store.read_metrics(rid) == before and later.read_bytes() == b"keep"


def test_reused_programmatic_context_measures_inputs_each_time(lab, ctx_factory):
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.training.worker import prepare_inputs

    config = sample_config(lab, steps=1)
    rid = start(lab, config)["id"]
    wait_for_status(lab.client, rid, "finished")
    store = RunStore(lab.data_dir)
    ctx, rows = ctx_factory(run=store.get(rid))
    inputs = prepare_inputs(lab.data_dir, config)
    ctx.tokeniser = inputs.tokeniser
    ctx.train_ids, ctx.val_ids = inputs.train_ids.tensor(), inputs.val_ids.tensor()
    inputs.close()
    GPTKind().train(ctx)
    path = store.checkpoint_path(rid, 1)
    first_save = path.read_bytes()
    rows.clear()
    ctx.train_ids.fill_(0)
    with pytest.raises(LabError, match="evidence"):
        GPTKind().train(ctx)
    assert rows == [] and path.read_bytes() == first_save
