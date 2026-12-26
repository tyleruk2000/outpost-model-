"""Verify short-lived confirmation against the physical disclosed retained set."""
from contextlib import contextmanager

import pytest

from modellab.errors import LabError
from modellab.training.retention import sources as retention_sources
from modellab.training.retention.plan import LimitingPolicy
from modellab.training.retention.publication import registered_local
from test_retention_preview import LIMIT, managed_root, native, running_lab, tree  # noqa: F401

POLICY = LimitingPolicy.model_validate(LIMIT)


@contextmanager
def active_run(root):
    with running_lab(root) as lab:
        run_id = native(lab)
        worker = lab.app.state.worker
        with worker._host.active(), worker._changed:
            yield run_id


def test_single_use_current_confirmation_only_discloses_the_exact_versions(managed_root):
    from modellab.training.retention import confirmation as retention_confirmation

    with active_run(managed_root) as run_id:
        before = tree(managed_root)
        view, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        expected = {row.step for row in view.entries if row.would_remove}
        assert expected == {1, 2}
        assert tree(managed_root) == before
        with retention_confirmation.claim(managed_root, run_id, token) as choice:
            assert choice.policy == POLICY
            assert {source.step for source in choice.removals} == expected
            assert all(source.format == "snapshot" and source.version for source in choice.removals)
        assert tree(managed_root) == before
        with pytest.raises(LabError) as problem:
            with retention_confirmation.claim(managed_root, run_id, token):
                pytest.fail("A consumed preview was accepted again")
        assert problem.value.code == "retention_confirmation_changed"


@pytest.mark.parametrize("change", ["config", "snapshot", "protection", "policy"])
def test_confirmation_refuses_changes_without_authorising_a_broader_set(managed_root, change):
    from modellab.training.retention import confirmation as retention_confirmation

    with active_run(managed_root) as run_id:
        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        folder = managed_root / "runs" / run_id
        if change == "config":
            item = folder / "config.json"
            item.write_bytes(item.read_bytes() + b"\n")
        elif change == "snapshot":
            item = folder / "snapshots" / "step_2.pt"
            item.rename(item.with_name("new-name.pt"))
        elif change == "policy":
            (folder / "checkpoint-retention.json").write_bytes(b'{"version":1,"mode":"keep_all"}')
        else:
            source = registered_local(folder, "snapshot", 2)
            with retention_sources.protect(managed_root, [source]):
                pass
        before = tree(managed_root)
        with pytest.raises(LabError) as problem:
            with retention_confirmation.claim(managed_root, run_id, token):
                pytest.fail("The old preview permitted a changed selection")
        assert problem.value.code == "retention_confirmation_changed"
        assert tree(managed_root) == before


def test_capacity_and_expiry_do_not_grant_old_tokens(managed_root, monkeypatch):
    from modellab.training.retention import confirmation as retention_confirmation

    with active_run(managed_root) as run_id:
        now = 25
        monkeypatch.setattr(retention_confirmation, "monotonic", lambda: now)
        tokens = [retention_confirmation.propose(managed_root, run_id, POLICY)[1] for _ in range(32)]
        assert len(set(tokens)) == 32
        with pytest.raises(LabError) as problem:
            retention_confirmation.propose(managed_root, run_id, POLICY)
        assert problem.value.code == "retention_confirmation_capacity"
        now += 60
        with pytest.raises(LabError):
            with retention_confirmation.claim(managed_root, run_id, tokens[0]):
                pytest.fail("Expired confirmation was accepted")
        _, replacement = retention_confirmation.propose(managed_root, run_id, POLICY)
        assert replacement not in tokens


def test_a_busy_attempt_consumes_its_token_and_a_wrong_run_attempt_does_not(managed_root):
    from modellab.catalogue import admission as catalogue_admission
    from modellab.training.retention import confirmation as retention_confirmation

    with active_run(managed_root) as run_id:
        before = tree(managed_root)
        _, busy = retention_confirmation.propose(managed_root, run_id, POLICY)
        _, wrong = retention_confirmation.propose(managed_root, run_id, POLICY)
        _, untouched = retention_confirmation.propose(managed_root, run_id, POLICY)
        with catalogue_admission.reader(managed_root), pytest.raises(LabError) as problem:
            with retention_confirmation.claim(managed_root, run_id, busy):
                pytest.fail("An independent reader must hold retirement back")
        assert problem.value.code == "retention_busy"
        with pytest.raises(LabError):
            with retention_confirmation.claim(managed_root, "f" * 12, wrong):
                pytest.fail("Confirmation targeted a different run")
        with pytest.raises(LabError, match="changed or expired"):
            with retention_confirmation.claim(managed_root, run_id, busy):
                pytest.fail("A failed confirmation attempt was replayable")
        # A token sent for another run is refused without being used up (review of steps 2 to 6).
        with retention_confirmation.claim(managed_root, run_id, wrong) as actual:
            assert actual.policy == POLICY
        with pytest.raises(LabError, match="changed or expired"):
            with retention_confirmation.claim(managed_root, run_id, wrong):
                pytest.fail("A token was used twice")
        with retention_confirmation.claim(managed_root, run_id, untouched) as actual:
            assert actual.policy == POLICY and actual.removals
        assert tree(managed_root) == before
