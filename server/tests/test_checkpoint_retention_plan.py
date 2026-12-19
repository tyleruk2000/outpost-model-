"""Pure checkpoint decisions from exact file facts and the recorded CPU fixture sizes."""
from itertools import permutations

import pytest
from pydantic import ValidationError

from modellab.training.checkpoint_retention import (
    Inventory, LimitingPolicy, Save, SaveIdentity, plan_retention, read_policy,
)

RUN = "3b80dccd7a94"


def save(step, size, *, format="checkpoint", inode=None, ownership="registered",
         availability="readable", byte_source="measured"):
    version = (1, step + 1 if inode is None else inode, size, 10, 20) if byte_source == "measured" else None
    return Save(source=SaveIdentity(run_id=RUN, format=format, step=step, version=version),
                bytes=size, byte_source=byte_source, ownership=ownership, availability=availability)


def inventory(*saves, **values):
    return Inventory(run_id=RUN, saves=saves, **values)


def policy(limit, *, keep_initial=True, keep_final=True):
    return LimitingPolicy(version=1, mode="limit_bytes", limit_bytes=limit, keep_initial=keep_initial, keep_final=keep_final)


def dispositions(plan):
    return {row.save.source: row for row in plan.entries}


def pruned(plan):
    return tuple(row.save.source for row in plan.entries if row.remove)


def test_absent_policy_keeps_every_save_without_a_byte_target():
    full, snapshot = save(12, 199_264), save(2, 66_355, format="snapshot")
    plan = plan_retention(inventory(full, snapshot, usable_full=full.source), read_policy(None))
    assert plan.state == "keep_all"
    assert plan.held.exact_bytes == plan.retained.exact_bytes == 265_619
    assert plan.removable.exact_bytes == 0
    assert pruned(plan) == ()
    assert read_policy(b'{"version":1,"mode":"keep_all"}').mode == "keep_all"


def test_valid_sidecar_preserves_explicit_limit_and_protections():
    raw = b'{"version":1,"mode":"limit_bytes","limit_bytes":42,"keep_initial":false,"keep_final":true}'
    assert read_policy(raw) == policy(42, keep_initial=False, keep_final=True)


@pytest.mark.parametrize("raw", [
    b'{"version":1,"mode":"limit_bytes","limit_bytes":0,"keep_initial":true,"keep_final":true}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":-1,"keep_initial":true,"keep_final":true}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":true,"keep_initial":true,"keep_final":true}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":42,"keep_initial":true}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":"13","keep_initial":true,"keep_final":true}',
    b'{"version":true,"mode":"keep_all"}',
    b'{"version":2,"mode":"keep_all"}',
    b'{"version":1,"mode":"keep_all","limit_bytes":1}',
    b'{"mode":"keep_all"}',
    b'{"version":1,"mode":"unknown"}',
    b'null',
])
def test_policy_requires_a_version_and_a_positive_explicit_opt_in(raw):
    with pytest.raises(ValidationError):
        read_policy(raw)


@pytest.mark.parametrize("raw", [
    b'{"version":1,"mode":"keep_all","mode":"limit_bytes","limit_bytes":1,"keep_initial":true,"keep_final":true}',
    b'{"version":1,"mode":"limit_bytes","mode":"keep_all"}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":500000,"limit_bytes":1,"keep_initial":true,"keep_final":true}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":1,"keep_initial":true,"keep_initial":false,"keep_final":true}',
    b'{"version":1,"mode":"limit_bytes","limit_bytes":1,"keep_initial":true,"keep_final":true,"keep_final":false}',
    b'{"version":1,"version":1,"mode":"keep_all"}',
], ids=["enable-limit", "disable-limit", "budget", "initial", "final", "version"])
def test_policy_rejects_every_repeated_field(raw):
    with pytest.raises(ValueError, match="repeated field"):
        read_policy(raw)


def test_present_malformed_policy_is_invalid_instead_of_defaulting():
    with pytest.raises(ValueError):
        read_policy(b"")
    assert read_policy(None).mode == "keep_all"


def test_native_file_sizes_zero_remaining_and_exact_fit():
    initial = save(0, 77_549)
    snapshot = save(2, 66_355, format="snapshot")
    final = save(3, 199_264)
    stored = inventory(initial, snapshot, final, usable_full=final.source, finished_step=3)
    for limit in (276_813, 280_000):
        plan = plan_retention(stored, policy(limit))
        assert plan.state == "within_limit"
        assert plan.held.exact_bytes == 343_168
        assert plan.retained.exact_bytes == plan.protected.exact_bytes == 276_813
        assert plan.removable.exact_bytes == 66_355
        assert pruned(plan) == (snapshot.source,)
        assert dispositions(plan)[initial.source].reasons == ("initial",)
        assert dispositions(plan)[final.source].reasons == ("latest_full", "usable_full", "final")
    assert pruned(plan_retention(stored, policy(343_168))) == ()


def test_keep_required_even_when_they_exceed_the_limit_and_accumulate_reasons():
    full = save(3, 199_264)
    snapshot = save(2, 66_355, format="snapshot")
    expendable = save(1, 65_000, format="snapshot")
    stored = inventory(full, snapshot, expendable, published=snapshot.source, usable_full=full.source,
                       operations=(snapshot.source,), browser_selections=(full.source, snapshot.source))
    plan = plan_retention(stored, policy(100_000))
    assert plan.state == "protected_excess"
    assert plan.protected_excess_bytes == 165_619
    assert plan.retained.exact_bytes == 265_619
    assert pruned(plan) == (expendable.source,)
    assert dispositions(plan)[snapshot.source].reasons == ("published", "operation", "browser")
    # The publication is older than the verified keeper, which retirement refuses, so the
    # keeper verifies nothing here (`retention_retire.Approval`).
    assert dispositions(plan)[full.source].reasons == ("latest_full", "usable_full", "continuation_unverified", "browser")


def test_prefers_descending_step_full_before_snapshot_and_then_exact_version():
    latest = save(12, 100)
    first_exact_version = save(9, 30, inode=91)
    same_step_other_version = save(9, 30, inode=92)
    same_step_snapshot = save(9, 10, format="snapshot")
    newer_large = save(11, 80, format="snapshot")
    old_small = save(4, 5, format="snapshot")
    saves = (latest, first_exact_version, same_step_other_version, same_step_snapshot, newer_large, old_small)
    for ordering in permutations(saves):
        plan = plan_retention(inventory(*ordering, usable_full=latest.source), policy(145))
        assert pruned(plan) == (newer_large.source, same_step_other_version.source)
        assert plan.retained.exact_bytes == 145


def test_legacy_positive_step_and_unfinished_schedule_do_not_invent_initial_or_final():
    older = save(2, 30)
    latest = save(3, 40)
    stored = inventory(older, latest, usable_full=latest.source)
    plan = plan_retention(stored, policy(40))
    assert pruned(plan) == (older.source,)
    assert dispositions(plan)[latest.source].reasons == ("latest_full", "usable_full")


def test_damaged_newest_full_keeps_all_full_files_even_with_a_verified_older_one():
    newest = save(6, 70, availability="unverifiable")
    latest_usable = save(4, 60)
    older = save(2, 60)
    snapshot = save(5, 15, format="snapshot")
    stored = inventory(older, latest_usable, newest, snapshot, usable_full=latest_usable.source)
    plan = plan_retention(stored, policy(10))
    assert pruned(plan) == (snapshot.source,)
    assert "continuation_unverified" in dispositions(plan)[older.source].reasons
    assert "usable_full" in dispositions(plan)[latest_usable.source].reasons
    assert "unverifiable" in dispositions(plan)[newest.source].reasons
    assert plan.protected_excess_bytes == 180


def test_stale_ref_does_not_protect_a_different_file_at_the_same_step():
    full = save(12, 100)
    old = save(2, 60, format="snapshot", inode=31)
    current = save(2, 60, format="snapshot", inode=32)
    plan = plan_retention(inventory(full, current, usable_full=full.source, browser_selections=(old.source,)), policy(100))
    assert pruned(plan) == (current.source,)


def test_unregistered_or_unverifiable_file_is_kept_even_if_its_measured_length_is_known():
    latest = save(12, 100)
    legacy = save(2, 70, format="snapshot", ownership="unregistered", availability="unverifiable")
    current = save(3, 60, format="snapshot")
    plan = plan_retention(inventory(latest, legacy, current, usable_full=latest.source), policy(100))
    assert pruned(plan) == (current.source,)
    assert plan.held.exact_bytes == 230
    assert plan.eligible.exact_bytes == 160
    assert plan.protected.exact_bytes == 170
    assert dispositions(plan)[legacy.source].reasons == ("unregistered", "unverifiable")


def test_partial_inventory_keeps_measured_recorded_and_unknown_bytes_distinct():
    latest = save(12, 100)
    snapshot = save(10, 60, format="snapshot")
    offline = save(6, 50, format="snapshot", availability="offline", byte_source="recorded")
    unknown = save(4, None, format="snapshot", availability="unresolved", byte_source="unknown")
    plan = plan_retention(inventory(latest, snapshot, offline, unknown, usable_full=latest.source), policy(10))
    assert pruned(plan) == ()
    assert plan.state == "measurement_unavailable"
    assert plan.held.measured_bytes == 160
    assert plan.held.recorded_bytes == 50
    assert plan.held.unknown_files == 1
    assert plan.held.exact_bytes is None
    assert plan.protected_excess_bytes is None
    assert "inventory_unmeasured" in dispositions(plan)[snapshot.source].reasons


def test_offline_placement_has_only_recorded_and_unknown_lengths():
    latest = save(6, 100, availability="offline", byte_source="recorded")
    snapshot = save(3, None, format="snapshot", availability="offline", byte_source="unknown")
    plan = plan_retention(inventory(latest, snapshot, placement="offline"), policy(1))
    assert pruned(plan) == ()
    assert plan.state == "measurement_unavailable"
    assert plan.held.measured_bytes == 0
    assert plan.held.recorded_bytes == 100
    assert plan.held.unknown_files == 1
    assert plan.held.exact_bytes is plan.retained.exact_bytes is plan.protected.exact_bytes is None
    assert plan.protected_excess_bytes is None


def test_disconnected_save_cannot_report_current_measured_length():
    with pytest.raises(ValidationError, match="offline save"):
        save(6, 100, availability="offline")


def test_offline_placement_cannot_report_current_measured_length():
    with pytest.raises(ValidationError, match="offline placement"):
        inventory(save(6, 100), placement="offline")


@pytest.mark.parametrize("state", ["archived", "moving", "unresolved"])
def test_non_writable_placement_proposes_no_deletion(state):
    latest, snapshot = save(6, 100), save(3, 30, format="snapshot")
    plan = plan_retention(inventory(latest, snapshot, placement=state, usable_full=latest.source), policy(100))
    assert pruned(plan) == ()
    assert plan.placement == state
    assert plan.state == "protected_excess"
    assert "placement_unsettled" in dispositions(plan)[snapshot.source].reasons


def test_publication_not_in_inventory_blocks_cleanup():
    latest, snapshot = save(6, 100), save(3, 30, format="snapshot")
    unpublished = save(7, 99)
    plan = plan_retention(inventory(latest, snapshot, published=unpublished.source, usable_full=latest.source), policy(100))
    assert pruned(plan) == ()
    assert "publication_unsettled" in dispositions(plan)[snapshot.source].reasons


def test_rejects_inconsistent_measured_files_and_multi_run_or_duplicate_inventory():
    source = save(7, 100)
    with pytest.raises(ValidationError):
        Save(source=source.source, bytes=10, byte_source="measured", ownership="registered", availability="readable")
    with pytest.raises(ValidationError):
        inventory(source, source)
    with pytest.raises(ValidationError):
        Inventory(run_id="f" * 12, saves=(source,))
