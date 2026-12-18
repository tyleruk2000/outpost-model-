"""Plan step 10: which full checkpoints may ever be removed.

The planner protects the latest full checkpoint always and the final save when
"Keep final" is on. A proof of a final save (nothing left to train, so no next
update) never authorises an older removal, and "Keep starting save" off lets step
0 go only once a keeper has been verified.
"""
from dataclasses import replace

import pytest

from modellab.errors import LabError
from modellab.training import retention_check, retention_confirmation, retention_continue, retention_retire
from modellab.training.checkpoint_retention import LimitingPolicy, plan_retention
from test_checkpoint_retention_plan import dispositions, inventory, policy, pruned, save
from test_retention_check import post, removals, stopped  # noqa: F401
from test_retention_preview import LIMIT, managed_root  # noqa: F401


@pytest.mark.parametrize("keep_final", [True, False])
def test_the_final_full_checkpoint_is_kept_whatever_keep_final_says(keep_final):
    initial, older, final = save(0, 30), save(2, 30), save(4, 40)
    stored = inventory(initial, older, final, usable_full=final.source, finished_step=4)
    plan = plan_retention(stored, policy(1, keep_final=keep_final))
    reasons = dispositions(plan)[final.source].reasons
    # The final save is also the latest full checkpoint, which is always kept.
    assert "latest_full" in reasons and ("final" in reasons) is keep_final
    assert final.source not in pruned(plan)


def test_without_a_verified_keeper_no_full_checkpoint_is_offered_even_with_both_choices_off():
    initial, older, latest = save(0, 30), save(2, 30), save(4, 40)
    plan = plan_retention(inventory(initial, older, latest), policy(1, keep_initial=False, keep_final=False))
    assert pruned(plan) == ()
    assert all("continuation_unverified" in row.reasons for row in plan.entries)


def test_keep_starting_save_off_lets_step_zero_go_only_with_a_verified_keeper():
    initial, latest = save(0, 30), save(4, 40)
    loose = policy(1, keep_initial=False)
    assert pruned(plan_retention(inventory(initial, latest), loose)) == ()
    assert pruned(plan_retention(inventory(initial, latest, usable_full=latest.source), loose)) == (initial.source,)
    kept = plan_retention(inventory(initial, latest, usable_full=latest.source), policy(1))
    assert pruned(kept) == () and "initial" in dispositions(kept)[initial.source].reasons


def final_proof(proof):
    """The same proof as if its checkpoint were the last save: nothing left to train."""
    final = replace(proof, next_update=None)
    retention_continue._issued.add(final)
    return final


def test_a_check_that_proves_a_final_save_is_refused_and_holds_nothing(stopped, monkeypatch):
    lab, _, owner, run_id = stopped
    real = retention_continue.verify
    monkeypatch.setattr(retention_continue, "verify", lambda *args, **kwargs: final_proof(real(*args, **kwargs)))
    response = post(lab, run_id, "check", {})
    assert response.status_code == 409 and response.json()["error"]["code"] == "retention_run_finished"
    host = lab.app.state.worker._host
    assert not retention_check._checks.get(host)


def test_a_final_proof_never_authorises_an_older_removal(stopped):
    lab, _, owner, run_id = stopped
    key = post(lab, run_id, "check", {}).json()["check"]
    with lab.app.state.worker._host.active():
        held = retention_check.held(lab.data_dir, run_id, key)
        assert held.next_update == held.source.step + 1
        final = final_proof(held)
        # A proposal refuses it ...
        with pytest.raises(LabError) as problem:
            retention_confirmation.propose(lab.data_dir, run_id, LimitingPolicy.model_validate(LIMIT), final)
        assert problem.value.code == "retention_confirmation_changed"
        # ... and so does the removal itself, before touching anything; the genuine proof passes.
        approval = type("Approval", (), {"usable_full": held.source})()
        with pytest.raises(LabError):
            retention_retire._check_full_proof(approval, final)
        retention_retire._check_full_proof(approval, held)


def test_keep_starting_save_off_through_the_routes_needs_the_check(stopped):
    lab, _, owner, run_id = stopped
    loose = {**LIMIT, "keep_initial": False}
    unchecked = post(lab, run_id, "preview", {"policy": loose}).json()
    assert ("checkpoint", 0) not in removals(unchecked)
    key = post(lab, run_id, "check", {}).json()["check"]
    checked = post(lab, run_id, "preview", {"policy": loose, "check": key}).json()
    assert ("checkpoint", 0) in removals(checked) and ("checkpoint", 4) not in removals(checked)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "Found in the final integration review (18 December 2026), left for the owner: with Keep the starting save "
    "off and a passed check, the plan and the question offer step 0, but retention_retire.Approval refuses any "
    "step 0, so apply removes the rest and stops at step 0 with retention_changed. Either Approval accepts step 0 "
    "or the planner always keeps it and the choice goes; loosening a removal guard is the owner's call."))
def test_keep_starting_save_off_and_confirmed_removes_step_zero_or_never_offers_it(stopped):
    # Whatever the preview offers and the question names must be what apply can do: a
    # confirmed list that apply always refuses part of misleads the person.
    lab, _, owner, run_id = stopped
    loose = {**LIMIT, "keep_initial": False}
    key = post(lab, run_id, "check", {}).json()["check"]
    proposed = post(lab, run_id, "propose", {"policy": loose, "check": key}).json()
    offered = removals(proposed["preview"])
    applied = post(lab, run_id, "apply", {"token": proposed["token"]})
    assert applied.status_code == 200, applied.text
    body = applied.json()
    assert body["stopped"] is None, body
    assert {(row["format"], row["step"]) for row in body["removed"]} == offered
