"""Older full checkpoints become removable only through a deliberate, current continued-training check."""
import json

import pytest
import torch

from modellab import config as config_module
from modellab.errors import LabError
from modellab.kinds.gpt_kind import GPTKind
from modellab.training.retention import check as retention_check, continuation as retention_continuation, eligibility as retention_eligibility, retire as retention_retire
from modellab.training.runs import RunStore
from prerequisites import needs_mps
from test_retention_full import stopped_with_older_full
from test_retention_independent_review import fail_tokeniser
from test_retention_preview import LIMIT, managed_root, native, running_lab, tree  # noqa: F401
from test_runs_api import start, wait_for_status
from test_training_lesson import assert_tensors_equal, saved_weights


def post(lab, run_id, action, body):
    return lab.client.post(f"/api/runs/{run_id}/retention/{action}", json=body)


def removals(body):
    return {(row["format"], row["step"]) for row in body["entries"] if row["would_remove"]}


@pytest.fixture
def stopped(managed_root, tmp_path, monkeypatch):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        yield lab, config, owner, old.run_id


def test_without_a_check_every_full_checkpoint_is_kept(stopped):
    lab, _, owner, run_id = stopped
    body = post(lab, run_id, "propose", {"policy": LIMIT}).json()
    assert body["preview"]["continuation"] == "unverified"
    assert all(format == "snapshot" for format, _ in removals(body["preview"]))
    old = next(row for row in body["preview"]["entries"] if (row["format"], row["step"]) == ("checkpoint", 2))
    assert "continuation_unverified" in old["protected"]


def test_a_check_lets_the_older_full_go_and_continue_matches_the_control(stopped):
    lab, config, owner, run_id = stopped
    newest = (owner / "checkpoints" / "step_4.pt").read_bytes()
    checked = post(lab, run_id, "check", {})
    assert checked.status_code == 200, checked.text
    assert checked.json()["step"] == 4 and 0 < checked.json()["expires_in_seconds"] <= 60
    key = checked.json()["check"]
    shown = post(lab, run_id, "preview", {"policy": LIMIT, "check": key}).json()
    assert shown["continuation"] == "verified" and ("checkpoint", 2) in removals(shown)
    # The starting save is always kept, even by a policy asking to drop it (decided 18 December 2026).
    loose = post(lab, run_id, "preview", {"policy": {**LIMIT, "keep_initial": False}, "check": key}).json()
    assert removals(loose) == removals(shown) and ("checkpoint", 0) not in removals(shown)
    proposed = post(lab, run_id, "propose", {"policy": LIMIT, "check": key}).json()
    assert removals(proposed["preview"]) == removals(shown)
    applied = post(lab, run_id, "apply", {"token": proposed["token"]})
    assert applied.status_code == 200, applied.text
    assert applied.json()["stopped"] is None
    assert ("checkpoint", 2) in {(row["format"], row["step"]) for row in applied.json()["removed"]}
    assert not (owner / "checkpoints" / "step_2.pt").exists()
    assert (owner / "checkpoints" / "step_0.pt").is_file()
    assert (owner / "checkpoints" / "step_4.pt").read_bytes() == newest
    assert not retention_retire.pending(lab.data_dir, run_id)
    control_id = start(lab, config)["id"]
    wait_for_status(lab.client, control_id, "finished")
    resumed = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 4})
    assert resumed.is_success, resumed.text
    wait_for_status(lab.client, run_id, "finished")
    control, after = (saved_weights(lab, run, 6) for run in (control_id, run_id))
    assert_tensors_equal(control["model"], after["model"])
    assert torch.equal(control["batch_rng"], after["batch_rng"])


def test_a_proof_child_that_never_starts_says_so_and_keeps_every_full_checkpoint(stopped, monkeypatch):
    """lab-6id: a child that ended before it was ready is not a failed proof; nothing was checked."""
    import sys
    from modellab import child_exchange
    lab, _, owner, run_id = stopped
    monkeypatch.setattr(child_exchange, "module_program", lambda _module: [sys.executable, "-I", "-c", "raise SystemExit(3)"])
    response = post(lab, run_id, "check", {})
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "retention_continuation_not_started"
    assert error["message"] == retention_continuation.not_started().message
    assert error["hint"] == retention_continuation.not_started().hint
    body = post(lab, run_id, "propose", {"policy": LIMIT}).json()
    assert body["preview"]["continuation"] == "unverified"
    assert all(format == "snapshot" for format, _ in removals(body["preview"]))


@pytest.mark.parametrize("change", ["proof_expired", "inputs_changed"])
def test_a_proof_that_lapses_before_apply_removes_nothing(stopped, monkeypatch, change):
    lab, config, owner, run_id = stopped
    key = post(lab, run_id, "check", {}).json()["check"]
    token = post(lab, run_id, "propose", {"policy": LIMIT, "check": key}).json()["token"]
    if change == "proof_expired":
        later = retention_continuation.monotonic() + 1000
        monkeypatch.setattr(retention_continuation, "monotonic", lambda: later)
    else:
        fail_tokeniser(lab.data_dir, config)
    before = tree(owner)
    applied = post(lab, run_id, "apply", {"token": token})
    assert applied.status_code == 409 and applied.json()["error"]["code"] == "retention_confirmation_changed"
    assert tree(owner) == before
    assert not (lab.data_dir / "runs" / run_id / "checkpoint-retention.json").exists()


def test_an_expired_or_foreign_check_is_refused(stopped, monkeypatch):
    lab, _, owner, run_id = stopped
    key = post(lab, run_id, "check", {}).json()["check"]
    for check in ("x" * 32, None):
        if check is None:
            later = retention_check.monotonic() + 61
            monkeypatch.setattr(retention_check, "monotonic", lambda: later)
            check = key
        for action in ("preview", "propose"):
            response = post(lab, run_id, action, {"policy": LIMIT, "check": check})
            assert response.status_code == 409 and response.json()["error"]["code"] == "retention_check_expired"


def no_proof(*args, **kwargs):
    pytest.fail("An ineligible run reached the continued-training check.")


def test_a_finished_run_keeps_its_full_checkpoints(managed_root, monkeypatch):
    with running_lab(managed_root) as lab:
        run_id = native(lab)
        monkeypatch.setattr(retention_continuation, "verify", no_proof)
        response = post(lab, run_id, "check", {})
        assert response.status_code == 409 and response.json()["error"]["code"] == "retention_run_finished"


def test_an_accelerator_run_keeps_its_full_checkpoints(stopped, monkeypatch):
    lab, config, owner, run_id = stopped
    assert retention_check._device(lab.data_dir, config) == "cpu"
    monkeypatch.setattr(retention_continuation, "verify", no_proof)
    monkeypatch.setattr(retention_check, "_device", lambda data_dir, config: "mps")
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_needs_accelerator"


def test_a_newest_full_checkpoint_the_lab_did_not_record_is_refused_with_a_true_reason(stopped, monkeypatch):
    # A byte-identical copy put in its place (as in a copied data folder) is a new file the
    # lab has no record of writing. The run still has full checkpoints, so the refusal must
    # not say it has none.
    lab, _, owner, run_id = stopped
    newest = owner / "checkpoints" / "step_4.pt"
    data = newest.read_bytes()
    newest.unlink()
    newest.write_bytes(data)
    monkeypatch.setattr(retention_continuation, "verify", no_proof)
    before = tree(owner)
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_no_full_checkpoint"
    message = response.json()["error"]["message"]
    assert "has no full checkpoint" not in message and "no record" in message
    assert tree(owner) == before


def test_a_check_is_refused_when_not_enrolled(lab):
    run_id = native(lab)
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_not_enrolled"


def recorded(local, **fields):
    path = local / "status.json"
    status = json.loads(path.read_text())
    for name, value in fields.items():
        if value is None:
            status.pop(name, None)
        else:
            status[name] = value
    path.write_text(json.dumps(status))


@pytest.fixture
def stopped_local(managed_root, tmp_path, monkeypatch):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, config, local, owner, old, newest, snap):
        yield lab, local, old.run_id, newest


def test_a_genuine_cpu_run_records_the_cpu(stopped_local):
    lab, local, run_id, newest = stopped_local
    status = json.loads((local / "status.json").read_text())
    assert status["hardware_summary"]["device"] == "cpu" and status["hardware_device"] == "cpu"
    run = lab.app.state.worker.store.get(run_id, measure=False)
    assert retention_eligibility.trained_device_refusal(lab.app.state.worker.store, run) is None


def test_an_auto_run_that_trained_on_mps_is_refused_on_a_cpu_only_machine(stopped_local, monkeypatch):
    lab, local, run_id, newest = stopped_local
    summary = json.loads((local / "status.json").read_text())["hardware_summary"]
    recorded(local, hardware_summary={**summary, "device": "mps"}, hardware_device="mps")
    # Today this process can only use the CPU, and a 1.5M-parameter "auto" run resolves to it.
    monkeypatch.setattr(config_module, "available_devices", lambda: ["cpu"])
    monkeypatch.setattr(GPTKind, "parameter_count", lambda self, config, vocab=None: 1_500_000)
    real = retention_check._device
    monkeypatch.setattr(retention_check, "_device",
                        lambda data_dir, config: real(data_dir, {**config, "device": "auto", "dropout": 0.0}))
    assert retention_check._device(lab.data_dir, {}) == "cpu"
    monkeypatch.setattr(retention_continuation, "verify", no_proof)
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_needs_accelerator"


@pytest.mark.parametrize("missing", ["both", "summary_unknown"])
def test_a_run_with_no_recorded_training_device_is_refused(stopped_local, monkeypatch, missing):
    lab, local, run_id, newest = stopped_local
    if missing == "both":
        recorded(local, hardware_summary=None, hardware_device=None)
    else:
        summary = json.loads((local / "status.json").read_text())["hardware_summary"]
        recorded(local, hardware_summary={**summary, "device": "unknown"}, hardware_device=None)
    monkeypatch.setattr(retention_continuation, "verify", no_proof)
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_needs_accelerator"


def test_an_earlier_accelerator_segment_is_refused(stopped_local, monkeypatch):
    lab, local, run_id, newest = stopped_local
    # A sample from an earlier session that trained on MPS; the latest session was on the CPU.
    with open(local / "hardware.jsonl", "a") as file:
        file.write(json.dumps({"type": "run.hardware", "run_id": run_id, "step": 1, "session": "earlier",
                               "gpu": {"kind": "mps", "allocated_bytes": 1}}) + "\n")
    monkeypatch.setattr(retention_continuation, "verify", no_proof)
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_needs_accelerator"


def test_the_proof_itself_refuses_a_recorded_accelerator(stopped_local, monkeypatch):
    lab, local, run_id, newest = stopped_local
    real = RunStore.hardware_session
    monkeypatch.setattr(RunStore, "hardware_session", lambda self, run: (real(self, run)[0], "mps"))
    with lab.app.state.worker._host.active(), pytest.raises(LabError) as problem:
        retention_continuation.verify(lab.data_dir, newest)
    assert problem.value.code == "retention_continuation_unverified"


def test_a_recorded_accelerator_after_the_check_removes_nothing(stopped_local, monkeypatch):
    lab, local, run_id, newest = stopped_local
    owner = local
    key = post(lab, run_id, "check", {}).json()["check"]
    token = post(lab, run_id, "propose", {"policy": LIMIT, "check": key}).json()["token"]
    real = RunStore.hardware_session
    monkeypatch.setattr(RunStore, "hardware_session", lambda self, run: (real(self, run)[0], "mps"))
    before = tree(owner)
    applied = post(lab, run_id, "apply", {"token": token})
    assert applied.status_code == 409 and applied.json()["error"]["code"] == "retention_confirmation_changed"
    assert tree(owner) == before


@needs_mps
def test_a_run_trained_on_mps_keeps_every_full_checkpoint_and_a_cpu_run_is_checked_and_thinned(
        managed_root, tmp_path, monkeypatch):
    """D5 with a real accelerator: two tiny runs trained through the lab, one on MPS and one on the
    CPU, each stopped at step 4 with checkpoints 0, 2 and 4. The MPS run's check is refused, so a
    limit removes only its snapshots; the CPU run's check passes and its older full checkpoint goes."""
    def checkpoints(owner):
        return {path.name: path.read_bytes() for path in (owner / "checkpoints").iterdir()}

    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local", device="mps") as (
            lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
        assert lab.client.get(f"/api/runs/{run_id}").json()["hardware_summary"]["device"] == "mps"
        kept = checkpoints(owner)
        refused = post(lab, run_id, "check", {})
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "retention_needs_accelerator"
        proposed = post(lab, run_id, "propose", {"policy": LIMIT}).json()
        confirmed = removals(proposed["preview"])
        assert confirmed and all(format == "snapshot" for format, _ in confirmed)
        applied = post(lab, run_id, "apply", {"token": proposed["token"]})
        assert applied.status_code == 200 and applied.json()["stopped"] is None, applied.text
        assert {(row["format"], row["step"]) for row in applied.json()["removed"]} == confirmed
        assert checkpoints(owner) == kept

    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local", device="cpu") as (
            lab, config, local, owner, old, newest, snap):
        run_id = old.run_id
        assert lab.client.get(f"/api/runs/{run_id}").json()["hardware_summary"]["device"] == "cpu"
        checked = post(lab, run_id, "check", {})
        assert checked.status_code == 200, checked.text
        proposed = post(lab, run_id, "propose", {"policy": LIMIT, "check": checked.json()["check"]}).json()
        assert ("checkpoint", 2) in removals(proposed["preview"])
        applied = post(lab, run_id, "apply", {"token": proposed["token"]})
        assert applied.status_code == 200 and applied.json()["stopped"] is None, applied.text
        assert sorted(checkpoints(owner)) == ["step_0.pt", "step_4.pt"]
