"""Plan step 10: which full checkpoints may ever be removed.

The planner protects the latest full checkpoint always and the final save when
"Keep final" is on. A proof of a final save (nothing left to train, so no next
update) never authorises an older removal. The starting save (step 0) is always
kept (decided 18 December 2026): `retention_retire.Approval` refuses any step 0,
so the planner never offers it, whatever a recorded policy's `keep_initial` says.
"""
from dataclasses import replace
from itertools import combinations, product

import pytest

from modellab.errors import LabError
from modellab.training.retention import check as retention_check, confirmation as retention_confirmation, continuation as retention_continuation, retire as retention_retire
from modellab.training.retention.plan import LimitingPolicy, plan_retention, read_policy
from modellab.training.retention.preview import newest_save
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


@pytest.mark.parametrize("format", ["checkpoint", "snapshot"])
def test_the_starting_save_is_kept_even_when_a_policy_asks_to_drop_it(format):
    initial, latest = save(0, 30, format=format), save(4, 40)
    for keep_initial in (True, False):
        plan = plan_retention(inventory(initial, latest, usable_full=latest.source), policy(1, keep_initial=keep_initial))
        assert pruned(plan) == ()
        assert "initial" in dispositions(plan)[initial.source].reasons


def test_a_policy_file_asking_to_drop_the_starting_save_still_loads_and_keeps_it():
    # Written by an earlier version of the lab, or by hand.
    recorded = read_policy(b'{"version":1,"mode":"limit_bytes","limit_bytes":1,"keep_initial":false,"keep_final":false}')
    assert recorded.keep_initial is False
    initial, older, latest = save(0, 30), save(2, 30), save(4, 40)
    plan = plan_retention(inventory(initial, older, latest, usable_full=latest.source), recorded)
    assert pruned(plan) == (older.source,)
    assert dispositions(plan)[initial.source].reasons == ("initial",)


def final_proof(proof):
    """The same proof as if its checkpoint were the last save: nothing left to train."""
    final = replace(proof, next_update=None)
    retention_continuation._issued.add(final)
    return final


def test_a_check_that_proves_a_final_save_is_refused_and_holds_nothing(stopped, monkeypatch):
    lab, _, owner, run_id = stopped
    real = retention_continuation.verify
    monkeypatch.setattr(retention_continuation, "verify", lambda *args, **kwargs: final_proof(real(*args, **kwargs)))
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


def test_keep_starting_save_off_through_the_routes_keeps_step_zero_with_or_without_the_check(stopped):
    lab, _, owner, run_id = stopped
    loose = {**LIMIT, "keep_initial": False}
    unchecked = post(lab, run_id, "preview", {"policy": loose}).json()
    assert ("checkpoint", 0) not in removals(unchecked)
    key = post(lab, run_id, "check", {}).json()["check"]
    checked = post(lab, run_id, "preview", {"policy": loose, "check": key}).json()
    assert ("checkpoint", 2) in removals(checked)
    assert ("checkpoint", 0) not in removals(checked) and ("checkpoint", 4) not in removals(checked)
    initial = next(row for row in checked["entries"] if (row["format"], row["step"]) == ("checkpoint", 0))
    assert "initial" in initial["protected"]


def test_a_policy_asking_to_drop_the_starting_save_removes_the_rest_and_never_touches_step_zero(stopped):
    # Whatever the question names must be what apply removes: a confirmed list that
    # apply always refuses part of would mislead the person.
    lab, _, owner, run_id = stopped
    starting = (owner / "checkpoints" / "step_0.pt").read_bytes()
    loose = {**LIMIT, "keep_initial": False}
    key = post(lab, run_id, "check", {}).json()["check"]
    proposed = post(lab, run_id, "propose", {"policy": loose, "check": key}).json()
    offered = removals(proposed["preview"])
    assert ("checkpoint", 0) not in offered and ("checkpoint", 2) in offered
    applied = post(lab, run_id, "apply", {"token": proposed["token"]})
    assert applied.status_code == 200, applied.text
    body = applied.json()
    assert body["stopped"] is None and body["not_removed"] == [], body
    assert {(row["format"], row["step"]) for row in body["removed"]} == offered
    assert (owner / "checkpoints" / "step_0.pt").read_bytes() == starting


@pytest.mark.parametrize("checked", [True, False], ids=["checked", "unchecked"])
@pytest.mark.parametrize("keep_initial,keep_final", list(product((True, False), repeat=2)))
def test_the_confirmation_lists_exactly_what_apply_removes(stopped, keep_initial, keep_final, checked):
    lab, _, owner, run_id = stopped
    shape = {**LIMIT, "keep_initial": keep_initial, "keep_final": keep_final}
    body = {"policy": shape}
    if checked:
        body["check"] = post(lab, run_id, "check", {}).json()["check"]
    proposed = post(lab, run_id, "propose", body).json()
    offered = removals(proposed["preview"])
    assert offered and ("checkpoint", 0) not in offered
    applied = post(lab, run_id, "apply", {"token": proposed["token"]})
    assert applied.status_code == 200, applied.text
    assert applied.json()["stopped"] is None, applied.json()
    assert {(row["format"], row["step"]) for row in applied.json()["removed"]} == offered
    assert (owner / "checkpoints" / "step_0.pt").is_file()


# Every listed removal must pass the retire step's own static checks.
_POOL = (
    save(0, 30), save(0, 9, format="snapshot"), save(1, 8, format="snapshot"), save(2, 30), save(2, 31, inode=92),
    save(3, 9, format="snapshot"), save(4, 40), save(4, 9, format="snapshot"),
    save(5, 9, format="snapshot", ownership="unregistered", availability="unverifiable"), save(6, 50),
)
_POLICIES = (read_policy(None), *(policy(limit, keep_initial=initial, keep_final=final)
                                  for limit, initial, final in product((1, 45, 100, 10**6), (True, False), (True, False))))


def _shapes():
    for size in range(1, 6):
        for saves in combinations(_POOL, size):
            fulls = [item.source for item in saves if item.source.format == "checkpoint"]
            newest = newest_save(saves)
            for keeper in (None, *fulls):
                for finished in {None, max(item.source.step for item in saves) or None}:
                    # The preview and apply always name the newest save as the publication
                    # (`retention_preview.newest_save`); apply refuses an inventory without one.
                    for published in {newest, *(item.source for item in saves[:1])}:
                        yield inventory(*saves, usable_full=keeper, finished_step=finished, published=published)


def test_every_removal_the_planner_lists_passes_the_retire_steps_static_checks():
    seen = offered = 0
    for stored in _shapes():
        for rule in _POLICIES:
            plan = plan_retention(stored, rule)
            seen += 1
            for source in pruned(plan):
                offered += 1
                assert source.step > 0
                retention_retire.Approval(
                    source=source, published=stored.published, policy_sha256="0" * 64,
                    operation_generation=0, browser_generation=0,
                    usable_full=stored.usable_full if source.format == "checkpoint" else None)
    assert seen > 10_000 and offered > 1_000
