"""Verify an optional CPU continuation without using the parent's RNG or prepared writes."""
import io
import time
from contextlib import contextmanager
from threading import Event
from zipfile import ZipFile

import pytest
import torch

from modellab.errors import LabError
from modellab.kinds.gpt_kind import GPTKind
from modellab.training import worker
from modellab.training.retention import continuation as retention_continuation
from modellab.training.retention.plan import SaveIdentity
from modellab.training.loop import read_checkpoint, step_file_version
from test_initial_checkpoint import small_config
from test_retention_preview import managed_root, native, running_lab, tree  # noqa: F401
from test_runs_api import start, wait_for_status
from test_training_lesson import assert_tensors_equal, saved_weights


@contextmanager
def stopped_native(root, monkeypatch, **config_overrides):
    with running_lab(root) as lab:
        worker = lab.app.state.worker
        config = small_config(lab, dropout=0.35, steps=4, checkpoint_interval=2, **config_overrides)
        checkpoint_written, release = Event(), Event()
        report = worker._report

        def barrier(run_id, row):
            report(run_id, row)
            if (row["type"], row["step"]) == ("run.checkpoint", 2):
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
            assert run["step"] == 2 and run["checkpoints"] == [0, 2]
        file = worker.store.checkpoint_path(run_id, 2)
        source = SaveIdentity(run_id=run_id, format="checkpoint", step=2, version=step_file_version(file.stat()))
        yield lab, config, source, file


def test_bounded_child_proves_the_native_next_update_and_actual_continue_repeats(managed_root, monkeypatch):
    from modellab.training.retention import continuation as retention_continuation

    with stopped_native(managed_root, monkeypatch) as (lab, config, source, _):
        before = tree(managed_root)
        rng = torch.random.get_rng_state()
        with lab.app.state.worker._host.active():
            proof = retention_continuation.verify(managed_root, source)
            assert proof.source == source and proof.next_update == 3
            proof.check()
        assert tree(managed_root) == before
        assert torch.equal(torch.random.get_rng_state(), rng)

        control_id = start(lab, config)["id"]
        wait_for_status(lab.client, control_id, "finished")
        continued = lab.client.post(f"/api/runs/{source.run_id}/continue", json={"step": 2})
        assert continued.is_success, continued.text
        wait_for_status(lab.client, source.run_id, "finished")
        control, resumed = (saved_weights(lab, run_id, 4) for run_id in (control_id, source.run_id))
        assert_tensors_equal(control["model"], resumed["model"])
        assert torch.equal(control["batch_rng"], resumed["batch_rng"])
        assert torch.equal(control["cpu_rng"], resumed["cpu_rng"])
        expected, actual = (saved["optimiser"] for saved in (control, resumed))
        assert expected["param_groups"] == actual["param_groups"]
        assert expected["state"].keys() == actual["state"].keys()
        for key, row in expected["state"].items():
            assert_tensors_equal(row, actual["state"][key])


def test_proof_refuses_missing_current_preparation_without_reencoding(managed_root, monkeypatch):
    from modellab.training.retention import continuation as retention_continuation

    with stopped_native(managed_root, monkeypatch) as (lab, config, source, _):
        prepared = managed_root / "datasets" / config["dataset_id"] / "encoded" / config["tokeniser_id"]
        prepared.rename(prepared.with_name("detached"))
        before = tree(managed_root)
        with lab.app.state.worker._host.active(), pytest.raises(LabError):
            retention_continuation.verify(managed_root, source)
        assert tree(managed_root) == before


def test_corrupted_saved_optimizer_cannot_become_a_continuation_proof(managed_root, monkeypatch):
    from modellab.training.retention import continuation as retention_continuation

    with stopped_native(managed_root, monkeypatch) as (lab, _, source, path):
        payload = torch.load(path, weights_only=True, map_location="cpu")
        first = next(iter(payload["optimiser"]["state"].values()))
        first["exp_avg"] = first["exp_avg"].reshape(-1)[:1].clone()
        torch.save(payload, path)
        malformed = source.model_copy(update={"version": step_file_version(path.stat())})
        before = tree(managed_root)
        with lab.app.state.worker._host.active(), pytest.raises(LabError):
            retention_continuation.verify(managed_root, malformed)
        assert tree(managed_root) == before


def test_completed_full_state_makes_no_next_update_claim(managed_root):
    from modellab.training.retention import continuation as retention_continuation

    with running_lab(managed_root) as lab:
        run = native(lab)
        path = lab.app.state.worker.store.checkpoint_path(run, 3)
        version = step_file_version(path.stat())
        source = SaveIdentity(run_id=run, step=3, format="checkpoint", version=version)
        before = tree(managed_root)
        with lab.app.state.worker._host.active():
            result = retention_continuation.verify(managed_root, source)
            assert result.next_update is None
            result.check()
        assert tree(managed_root) == before


def test_child_result_refuses_a_newer_full_file_at_publication(managed_root, monkeypatch):
    from modellab.training.retention import continuation as retention_continuation

    with stopped_native(managed_root, monkeypatch) as (lab, _, source, path):
        child = retention_continuation._exchange

        def newer(*args, **options):
            result = child(*args, **options)
            path.with_name("step_3.pt").write_bytes(path.read_bytes())
            return result

        monkeypatch.setattr(retention_continuation, "_exchange", newer)
        with lab.app.state.worker._host.active(), pytest.raises(LabError):
            retention_continuation.verify(managed_root, source)
        assert path.is_file() and path.with_name("step_3.pt").is_file()


def test_child_timeout_preserves_native_files_and_releases_admission(managed_root, monkeypatch):
    from modellab.training.retention import continuation as retention_continuation

    with stopped_native(managed_root, monkeypatch) as (lab, _, source, _):
        child = retention_continuation._exchange
        before = tree(managed_root)

        def deadline(packet, archive, check_stop, seconds, **options):
            return child(packet, archive, check_stop, min(seconds, 0.01), **options)

        with lab.app.state.worker._host.active():
            with monkeypatch.context() as expired:
                expired.setattr(retention_continuation, "_exchange", deadline)
                with pytest.raises(LabError):
                    retention_continuation.verify(managed_root, source)
            proof = retention_continuation.verify(managed_root, source)
            proof.check()
        assert tree(managed_root) == before


def test_a_proof_on_a_busy_machine_is_not_refused_under_test(
        managed_root, monkeypatch, _continued_training_proofs_tolerate_a_busy_machine):
    """The lab allows a proof 20 seconds; the tests allow more (conftest.py). The proof's clock
    jumps 21 seconds once its deadline is set, as slow reading and checking on a busy machine
    would look to it: under the lab's own limit the proof is refused; under the tests' limit it
    completes. A fixed jump, not a faster clock, so the second half does not itself depend on load."""
    import conftest
    from modellab.training.retention import continuation as retention_continuation

    lab_limit = _continued_training_proofs_tolerate_a_busy_machine
    assert lab_limit == 20
    assert retention_continuation.TIMEOUT_SECONDS == conftest.PROOF_TIMEOUT_UNDER_TEST

    def a_busy_start():
        calls = 0

        def clock():
            nonlocal calls
            calls += 1
            return time.monotonic() + (0 if calls == 1 else 21)
        return clock

    with stopped_native(managed_root, monkeypatch) as (lab, _, source, _):
        with lab.app.state.worker._host.active():
            with monkeypatch.context() as patched:
                patched.setattr(retention_continuation, "TIMEOUT_SECONDS", lab_limit)
                patched.setattr(retention_continuation, "monotonic", a_busy_start())
                with pytest.raises(LabError):
                    retention_continuation.verify(managed_root, source)
            monkeypatch.setattr(retention_continuation, "monotonic", a_busy_start())
            retention_continuation.verify(managed_root, source)


def test_a_slow_child_start_is_not_counted_in_the_proof_time(
        managed_root, monkeypatch, _continued_training_proofs_tolerate_a_busy_machine):
    """Under the lab's own 20 seconds, the proof's clock jumps 21 seconds while the child starts
    (Python and PyTorch importing, slow on a loaded or cold machine): the proof still completes,
    because its time counts from when the child is ready (lab-l23)."""
    from modellab.training.retention import continuation as retention_continuation

    lab_limit = _continued_training_proofs_tolerate_a_busy_machine
    jumped = [0.0]
    child = retention_continuation._exchange

    def slow_start(*args, on_ready=None, **options):
        def ready():
            jumped[0] += 21
            on_ready()
        return child(*args, on_ready=ready, **options)

    with stopped_native(managed_root, monkeypatch) as (lab, _, source, _):
        with lab.app.state.worker._host.active():
            monkeypatch.setattr(retention_continuation, "TIMEOUT_SECONDS", lab_limit)
            monkeypatch.setattr(retention_continuation, "monotonic", lambda: time.monotonic() + jumped[0])
            monkeypatch.setattr(retention_continuation, "_exchange", slow_start)
            proof = retention_continuation.verify(managed_root, source)
            proof.check()
    assert jumped[0] == 21


def test_current_tokeniser_must_be_ready_like_native_continue(managed_root, monkeypatch):
    import json

    from modellab.training.retention import continuation as retention_continuation

    with stopped_native(managed_root, monkeypatch) as (lab, config, source, _):
        info = managed_root / "tokenisers" / config["tokeniser_id"] / "info.json"
        record = json.loads(info.read_bytes())
        record["status"] = "failed"
        info.write_text(json.dumps(record))
        before = tree(managed_root)
        with lab.app.state.worker._host.active(), pytest.raises(LabError):
            retention_continuation.verify(managed_root, source)
        assert tree(managed_root) == before


def test_proof_refuses_archive_native_continue_cannot_open(managed_root, monkeypatch):
    with stopped_native(managed_root, monkeypatch) as (lab, _, source, path):
        rewritten = io.BytesIO()
        with ZipFile(path) as saved, ZipFile(rewritten, "w") as target:
            for name in saved.namelist():
                new = b"x" if name.endswith("/.storage_alignment") else saved.read(name)
                target.writestr(name, new)
        path.write_bytes(rewritten.getvalue())
        changed = source.model_copy(update={"version": step_file_version(path.stat())})
        with pytest.raises(LabError, match="could not decode"):
            read_checkpoint(path, expected_version=changed.version)
        native = lab.client.post(f"/api/runs/{source.run_id}/continue", json={"step": 2})
        assert native.json()["error"]["code"] == "checkpoint_unreadable", native.text
        with lab.app.state.worker._host.active(), pytest.raises(LabError):
            retention_continuation.verify(managed_root, changed)


@pytest.mark.parametrize("after_proof", [False, True], ids=["before-proof", "recheck"])
def test_proof_refuses_when_native_auto_now_resolves_to_accelerator(managed_root, monkeypatch, after_proof):
    monkeypatch.setattr(worker, "pick_device", lambda force=None: "cpu")
    with stopped_native(managed_root, monkeypatch, n_layer=2, n_embd=224, n_head=4, device="auto") as (lab, config, source, path):
        saved = read_checkpoint(path)
        assert saved["training_rng"]["device"] == "cpu"
        parameters = GPTKind().parameter_count(config, saved["config"]["vocab_size"])
        assert worker.AUTO_CPU_BELOW <= parameters <= retention_continuation.MAX_PARAMETERS
        with lab.app.state.worker._host.active():
            proof = retention_continuation.verify(managed_root, source) if after_proof else None
            monkeypatch.setattr(worker, "pick_device", lambda force=None: "mps")
            assert worker.resolve_device(config, parameters) == "mps"
            with pytest.raises(LabError):
                if proof is None:
                    retention_continuation.verify(managed_root, source)
                else:
                    proof.check()
