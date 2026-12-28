"""Retire only an older exact full save when a newer one proves continuation."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from threading import Event

import pytest

from modellab import storage
from modellab.errors import LabError
from modellab.training import placed_weights
from modellab.training.retention import browser as retention_browser, continuation as retention_continuation, retire as retention_retire, sources as retention_sources
from modellab.training.retention.plan import LimitingPolicy, SaveIdentity
from modellab.training.loop import step_file_version
from modellab.training.retention.staging import Stage
from test_initial_checkpoint import small_config
from test_retention_preview import location, managed_root, running_lab  # noqa: F401
from test_runs_api import start, wait_for_status


@contextmanager
def stopped_with_older_full(root, tmp_path, monkeypatch, placement, device="cpu"):
    with running_lab(root) as lab:
        worker = lab.app.state.worker
        destination = location(lab, tmp_path / "weights") if placement == "named" else "local"
        config = small_config(lab, device=device, dropout=0.35, steps=6, checkpoint_location_id=destination)
        checkpoint_written, release = Event(), Event()
        report = worker._report

        def barrier(run_id, row):
            report(run_id, row)
            if (row["type"], row["step"]) == ("run.checkpoint", 4):
                checkpoint_written.set()
                assert release.wait(10)

        with monkeypatch.context() as pause:
            pause.setattr(worker, "_report", barrier)
            run_id = start(lab, config)["id"]
            try:
                assert checkpoint_written.wait(10)
                stopped = lab.client.post(f"/api/runs/{run_id}/stop")
                assert stopped.is_success, stopped.text
            finally:
                release.set()
            run = wait_for_status(lab.client, run_id, "stopped")
            assert run["step"] == 4 and run["checkpoints"] == [0, 2, 4]

        local = root / "runs" / run_id
        record = placed_weights.load(local)
        owner = local
        if record is not None:
            with placed_weights.root(local, record) as folder:
                owner = folder.path

        def source(format, step):
            file = owner / (format + "s") / f"step_{step}.pt"
            return SaveIdentity(run_id=run_id, format=format, step=step, version=step_file_version(file.stat()))

        yield lab, config, local, owner, source("checkpoint", 2), source("checkpoint", 4), source("snapshot", 3)


def approve_full(worker, local, source, keeper):
    policy = LimitingPolicy(version=1, mode="limit_bytes", limit_bytes=1, keep_initial=True, keep_final=True)
    raw = policy.model_dump_json().encode()
    (local / "checkpoint-retention.json").write_bytes(raw)
    return retention_retire.Approval(
        source=source, published=keeper, usable_full=keeper, policy_sha256=sha256(raw).hexdigest(),
        operation_generation=retention_sources.protected(worker.data_dir, source.run_id)[0],
        browser_generation=retention_browser.protected(worker.data_dir, source.run_id)[0],
    )


def retire_with_worker_guard(worker, approval, proof):
    host = worker._host

    def execute():
        with host.exclusive(), storage.transfer_lock, host.folder() as catalogue:
            return retention_retire._retire(host, catalogue, approval, proof=proof)

    return worker.storage_operation(approval.source.run_id, execute)


@pytest.mark.parametrize("placement", ["local", "named"])
def test_full_stage_refuses_missing_proof_and_recovers_only_with_current_proof(
        managed_root, tmp_path, monkeypatch, placement):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        old_path = owner / "checkpoints" / "step_2.pt"
        latest_path = owner / "checkpoints" / "step_4.pt"
        snap_path = owner / "snapshots" / "step_3.pt"
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            with pytest.raises(LabError):
                retire_with_worker_guard(worker, approval, None)
            with pytest.raises(LabError):
                retire_with_worker_guard(worker, approval, replace(proof, source=old))
            assert step_file_version(old_path.stat()) == old.version
            assert not retention_retire.pending(managed_root, old.run_id)

            def stop_before_unlink(*args, **kwargs):
                raise OSError("injected interruption")

            with monkeypatch.context() as interrupt:
                interrupt.setattr(Stage, "remove", stop_before_unlink)
                with pytest.raises(LabError) as refused:
                    retire_with_worker_guard(worker, approval, proof)
            assert refused.value.code == "retention_write_failed"
            assert not old_path.exists()
            stage, = owner.glob(".retire-*/weights")
            assert stage.stat().st_ino == old.version[1]
            assert retention_retire.pending(managed_root, old.run_id)

            for invalid in (None, replace(proof, expires=0)):
                with pytest.raises(LabError):
                    worker.storage_operation(old.run_id, lambda: retention_retire.recover(managed_root, proof=invalid))
                assert stage.stat().st_ino == old.version[1]
                assert retention_retire.pending(managed_root, old.run_id)
            assert worker.storage_operation(old.run_id, lambda: retention_retire.recover(managed_root, proof=proof))
            assert not stage.exists()
            assert not retention_retire.pending(managed_root, old.run_id)
            assert not old_path.exists()
            assert step_file_version(latest_path.stat()) == newest.version
            assert step_file_version(snap_path.stat()) == snap.version
