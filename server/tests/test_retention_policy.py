"""Write a run's retention policy only under a confirmed claim, atomically, and refuse ineligible runs."""
import errno
import hashlib
import os

import pytest

from conftest import running_lab
from modellab import storage
from modellab.errors import LabError
from modellab.training.retention import confirmation as retention_confirmation, eligibility as retention_eligibility, policy as retention_policy
from modellab.training.retention.plan import KeepAllPolicy, LimitingPolicy, read_policy
from test_retention_confirmation import active_run
from test_retention_preview import LIMIT, managed_root, native, tree  # noqa: F401

POLICY = LimitingPolicy.model_validate(LIMIT)
KEEP_ALL = KeepAllPolicy(version=1, mode="keep_all")


def write_under_claim(root, run_id, policy, expected="observed"):
    _, token = retention_confirmation.propose(root, run_id, policy)
    with retention_confirmation.claim(root, run_id, token) as confirmed:
        from modellab.catalogue import owner as catalogue_owner
        host = catalogue_owner.current(root)
        with host.folder("runs", run_id) as local:
            digest = confirmed.observed.policy_sha256 if expected == "observed" else expected
            return confirmed, retention_policy.write(local, policy, digest)


def test_round_trip_under_a_claim_records_exactly_the_confirmed_policy(managed_root):
    with active_run(managed_root) as run_id:
        policy_file = managed_root / "runs" / run_id / "checkpoint-retention.json"
        before = {name: value for name, value in tree(managed_root).items() if "checkpoint-retention.json" not in name}
        confirmed, digest = write_under_claim(managed_root, run_id, POLICY)
        assert read_policy(policy_file.read_bytes()) == POLICY
        assert digest == hashlib.sha256(policy_file.read_bytes()).hexdigest()
        after = {name: value for name, value in tree(managed_root).items() if "checkpoint-retention.json" not in name}
        # Writing a policy removes nothing and leaves no temporary file.
        assert after == before
        assert not list(policy_file.parent.glob(".checkpoint-retention.json.*"))
        # Keep all turns it off, again only through a claim; nothing is removed.
        confirmed, _ = write_under_claim(managed_root, run_id, KEEP_ALL)
        assert confirmed.removals == ()
        assert read_policy(policy_file.read_bytes()) == KEEP_ALL
        after = {name: value for name, value in tree(managed_root).items() if "checkpoint-retention.json" not in name}
        assert after == before


def test_no_write_without_a_held_claim_for_that_run(managed_root):
    from modellab.catalogue import owner as catalogue_owner

    with active_run(managed_root) as run_id:
        before = tree(managed_root)
        host = catalogue_owner.current(managed_root)
        with host.folder("runs", run_id) as local, pytest.raises(LabError) as problem:
            retention_policy.write(local, POLICY, None)
        assert problem.value.code == "retention_policy_unclaimed"
        assert tree(managed_root) == before


def test_a_policy_changed_since_the_preview_is_never_overwritten(managed_root):
    with active_run(managed_root) as run_id:
        policy_file = managed_root / "runs" / run_id / "checkpoint-retention.json"
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with retention_confirmation.claim(managed_root, run_id, token) as confirmed:
            from modellab.catalogue import owner as catalogue_owner
            # Another writer records a policy after the claim's own check.
            policy_file.write_bytes(b'{"version":1,"mode":"keep_all"}')
            before = tree(managed_root)
            with catalogue_owner.current(managed_root).folder("runs", run_id) as local, pytest.raises(LabError) as problem:
                retention_policy.write(local, confirmed.policy, confirmed.observed.policy_sha256)
            assert problem.value.code == "retention_policy_changed"
            assert tree(managed_root) == before


def test_a_full_disk_leaves_the_earlier_policy_and_no_temporary_file(managed_root, monkeypatch):
    with active_run(managed_root) as run_id:
        policy_file = managed_root / "runs" / run_id / "checkpoint-retention.json"
        write_under_claim(managed_root, run_id, KEEP_ALL)
        before = tree(managed_root)
        real_fsync = os.fsync

        def full(descriptor):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(os, "fsync", full)
        with pytest.raises(LabError) as problem:
            write_under_claim(managed_root, run_id, POLICY)
        monkeypatch.setattr(os, "fsync", real_fsync)
        assert problem.value.code == "retention_policy_write_failed"
        assert read_policy(policy_file.read_bytes()) == KEEP_ALL
        assert tree(managed_root) == before


def test_a_moving_run_is_refused_with_its_reason(managed_root, monkeypatch):
    with active_run(managed_root) as run_id:
        local = managed_root / "runs" / run_id
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        with retention_confirmation.claim(managed_root, run_id, token) as confirmed:
            from modellab.catalogue import owner as catalogue_owner
            monkeypatch.setattr(storage, "_live", {local})
            before = tree(managed_root)
            with catalogue_owner.current(managed_root).folder("runs", run_id) as opened, pytest.raises(LabError) as problem:
                retention_policy.write(opened, confirmed.policy, confirmed.observed.policy_sha256)
            assert problem.value.code == "retention_run_moving"
            assert tree(managed_root) == before


@pytest.mark.parametrize("raw", [b'{"version":1,"mode":"limit_bytes","limit_bytes":true}',
                                 b'{"version":1,"mode":"keep_all","mode":"limit_bytes"}', b"not json"])
def test_a_malformed_or_repeated_field_policy_is_reported_and_never_offers_removal(managed_root, raw):
    with active_run(managed_root) as run_id:
        (managed_root / "runs" / run_id / "checkpoint-retention.json").write_bytes(raw)
        before = tree(managed_root)
        view, token = retention_confirmation.propose(managed_root, run_id, KEEP_ALL)
        assert view.policy_status == "suspended"
        assert not any(entry.would_remove for entry in view.entries)
        with pytest.raises(LabError) as problem:
            retention_confirmation.propose(managed_root, run_id, POLICY)
        assert problem.value.code == "retention_confirmation_unavailable"
        assert tree(managed_root) == before


def test_an_earlier_limit_and_a_new_keep_all_confirm_no_removal(managed_root):
    with active_run(managed_root) as run_id:
        write_under_claim(managed_root, run_id, POLICY)
        view, token = retention_confirmation.propose(managed_root, run_id, KEEP_ALL)
        assert view.recorded_policy == POLICY and view.plan_state == "keep_all"
        assert not any(entry.would_remove for entry in view.entries)
        with retention_confirmation.claim(managed_root, run_id, token) as confirmed:
            assert confirmed.removals == ()


def test_starting_a_lab_writes_no_policy(managed_root):
    with running_lab(managed_root) as lab:
        run_id = native(lab)
    before = tree(managed_root)
    with running_lab(managed_root):
        pass
    after = tree(managed_root)
    assert not (managed_root / "runs" / run_id / "checkpoint-retention.json").exists()
    assert {name for name in after if "retention" in name} == {name for name in before if "retention" in name}


GPT = {"id": "a" * 12, "kind": "gpt", "config": {}}


@pytest.mark.parametrize(("stored", "archive", "placed", "live", "expected"), [
    (GPT, None, None, False, None),
    ({**GPT, "kind": "gpt2_lora"}, None, None, False, "retention_unsupported_kind"),
    ({**GPT, "config": None}, None, None, False, "retention_unsupported_kind"),
    ({**GPT, "config": {"tiny_laboratory": {}}}, None, None, False, "retention_tiny_laboratory"),
    (GPT, {"archived": True, "action": None}, None, False, "retention_run_archived"),
    (GPT, {"archived": False, "action": "archive"}, None, False, "retention_run_moving"),
    (GPT, None, {"pending": {"step": 1}}, False, "retention_run_moving"),
    (GPT, None, {"pending": None, "staging": "x"}, False, "retention_run_moving"),
    (GPT, None, None, True, "retention_run_moving"),
])
def test_each_policy_refusal_has_its_own_code(stored, archive, placed, live, expected):
    assert retention_eligibility.policy_refusal(stored, archive, placed, live) == expected
    if expected:
        error = retention_eligibility.refused(expected)
        assert error.code == expected and error.status == 409 and error.message and error.hint


def test_a_training_lesson_is_refused(monkeypatch):
    monkeypatch.setattr(retention_eligibility, "is_training_lesson", lambda config: True)
    assert retention_eligibility.policy_refusal(GPT, None, None, False) == "retention_training_lesson"


@pytest.mark.parametrize(("status", "device", "expected"), [
    ("stopped", "cpu", None),
    ("failed", "cpu", None),
    ("finished", "cpu", "retention_run_finished"),
    ("running", "cpu", "retention_run_active"),
    ("paused", "cpu", "retention_run_active"),
    ("queued", "cpu", "retention_run_active"),
    ("stopped", "mps", "retention_needs_accelerator"),
    ("stopped", "cuda", "retention_needs_accelerator"),
    ("stopped", None, "retention_needs_accelerator"),
])
def test_each_full_checkpoint_refusal_has_its_own_code(status, device, expected):
    assert retention_eligibility.full_refusal(status, device) == expected
