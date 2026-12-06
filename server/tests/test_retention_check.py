"""Older full checkpoints become removable only through a deliberate, current continued-training check."""
import pytest
import torch

from modellab.training import retention_check, retention_continue, retention_retire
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
    # "Keep starting save" now changes the plan: off, step 0 goes too.
    loose = post(lab, run_id, "preview", {"policy": {**LIMIT, "keep_initial": False}, "check": key}).json()
    assert ("checkpoint", 0) in removals(loose) and ("checkpoint", 0) not in removals(shown)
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


@pytest.mark.parametrize("change", ["proof_expired", "inputs_changed"])
def test_a_proof_that_lapses_before_apply_removes_nothing(stopped, monkeypatch, change):
    lab, config, owner, run_id = stopped
    key = post(lab, run_id, "check", {}).json()["check"]
    token = post(lab, run_id, "propose", {"policy": LIMIT, "check": key}).json()["token"]
    if change == "proof_expired":
        later = retention_continue.monotonic() + 1000
        monkeypatch.setattr(retention_continue, "monotonic", lambda: later)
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
        monkeypatch.setattr(retention_continue, "verify", no_proof)
        response = post(lab, run_id, "check", {})
        assert response.status_code == 409 and response.json()["error"]["code"] == "retention_run_finished"


def test_an_accelerator_run_keeps_its_full_checkpoints(stopped, monkeypatch):
    lab, config, owner, run_id = stopped
    assert retention_check._device(lab.data_dir, config) == "cpu"
    monkeypatch.setattr(retention_continue, "verify", no_proof)
    monkeypatch.setattr(retention_check, "_device", lambda data_dir, config: "mps")
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_needs_accelerator"


def test_a_check_is_refused_when_not_enrolled(lab):
    run_id = native(lab)
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_not_enrolled"
