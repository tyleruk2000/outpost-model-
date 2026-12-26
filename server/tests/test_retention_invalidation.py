"""After a confirmed removal: stale references are revoked, cached models forgotten, and the browser told.

Plan step 8. Everything here happens after the storage critical section (the
transfer lock is free), and asking for the removed file afterwards returns
unavailable rather than another save.
"""
from threading import Thread

import pytest

from modellab import storage
from modellab.catalogue import owner as catalogue_owner
from modellab.chat.inspector import revision
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.training.retention import apply as retention_apply, browser as retention_browser, confirmation as retention_confirmation
from modellab.training.retention.publication import registered_local
from modellab.training.runs import RunStore
from test_retention_apply import POLICY, finished_run
from test_retention_preview import managed_root  # noqa: F401


def removed_snapshots(event):
    return {(item["format"], item["step"]) for item in event["removed"]}


def test_a_removal_forgets_cached_models_and_announces_after_the_critical_section(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        registry.load_adapter(managed_root, run_id, 2, format="snapshot")
        assert any(key[0] == run_id for key in registry._adapters)
        seen = []

        def hook(forgotten):
            seen.append(("forget", forgotten, storage.transfer_lock._is_owned()))

        worker.bus.listen(lambda event: seen.append((event["type"], event, storage.transfer_lock._is_owned())))
        registry.on_forget(hook)
        try:
            _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
            outcome = retention_apply.apply(worker, run_id, token)
        finally:
            registry._forget_hooks.remove(hook)
        assert len(outcome.removed) == 2
        assert not any(key[0] == run_id for key in registry._adapters)
        assert ("forget", run_id, False) in seen
        event, = [item for kind, item, _ in seen if kind == "run.checkpoint_removed"]
        assert event["run_id"] == run_id and removed_snapshots(event) == {("snapshot", 1), ("snapshot", 2)}
        # Published after the critical section, and after the caches were dropped.
        assert all(not held for kind, _, held in seen if kind in {"forget", "run.checkpoint_removed"})
        kinds = [kind for kind, *_ in seen]
        assert kinds.index("forget") < kinds.index("run.checkpoint_removed")


def test_every_reader_that_keeps_saved_state_forgets_it_with_the_adapters():
    # The debugger, projection, token-frequency and neuron readers each register a hook,
    # so `forget_adapters` (called after every committed removal) drops what they hold.
    from modellab.inspect import model_debugger_host, model_projections_host, model_token_frequency_host, neurons

    hooks = registry._forget_hooks
    for module, name in [(model_debugger_host, "_forget_run"), (model_projections_host, "_forget_run"),
                         (model_token_frequency_host, "_forget_run"), (neurons, "_forget_run_failures")]:
        assert getattr(module, name) in hooks


def test_nothing_removed_announces_nothing(managed_root, tmp_path):
    from modellab.training.retention.plan import KeepAllPolicy

    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        events = []
        worker.bus.listen(events.append)
        _, token = retention_confirmation.propose(managed_root, run_id, KeepAllPolicy(version=1, mode="keep_all"))
        retention_apply.apply(worker, run_id, token)
        assert not [event for event in events if event["type"] == "run.checkpoint_removed"]


def recorded_revision(root, run_id, step):
    """The revision a Chat reply records for this snapshot, read as its own finished operation."""
    found = {}

    def read():
        store = RunStore(root)
        found["revision"] = revision(registry.read_step(store, store.get(run_id, measure=False), step, "cpu",
                                                        format="snapshot"))

    thread = Thread(target=read)
    catalogue_owner.start_thread(thread)
    thread.join()
    return found["revision"]


def test_the_removed_step_is_unavailable_and_never_falls_back_to_another_save(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        recorded = recorded_revision(managed_root, run_id, 2)
        receipt = {"run_id": run_id, "step": 2, "format": "snapshot", "revision": recorded, "ids": [1]}
        assert lab.client.post("/api/chat/check-point", json=receipt).status_code == 200
        assert lab.client.post("/api/inspect", json={"run_id": run_id, "step": 2, "text": "To be"}).status_code == 200
        view, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        assert {(row.format, row.step) for row in view.entries if row.would_remove} == {("snapshot", 1), ("snapshot", 2)}
        outcome = retention_apply.apply(worker, run_id, token)
        assert outcome.stopped is None, outcome.stopped
        assert not (owner / "snapshots" / "step_2.pt").exists()
        # A recorded Chat reply at the removed step is refused, not answered from step 3.
        stale = lab.client.post("/api/chat/check-point", json=receipt)
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "chat_checkpoint_changed"
        # The model readers say the step is gone.
        inspect = lab.client.post("/api/inspect", json={"run_id": run_id, "step": 2, "text": "To be"})
        assert inspect.json()["error"]["code"] == "checkpoint_not_found"
        with pytest.raises(LabError) as problem:
            registry.load_adapter(managed_root, run_id, 2)
        assert problem.value.code == "checkpoint_not_found"
        # The kept steps still open.
        assert registry.load_adapter(managed_root, run_id, 3).describe()["kind"] == "gpt"


def test_a_browser_receipt_for_a_removed_file_is_revoked_and_others_are_kept(managed_root, tmp_path):
    with finished_run(managed_root, tmp_path) as (lab, worker, run_id, local, owner):
        def receipt(format, step, tab):
            source = registered_local(local, format, step)
            verified = retention_browser.VerifiedSource(source, "a" * 64, False, lambda: None)
            return retention_browser.issue(managed_root, tab, verified)["receipt"]

        _, token = retention_confirmation.propose(managed_root, run_id, POLICY)
        gone = receipt("snapshot", 2, "g" * 32)
        kept = receipt("checkpoint", 3, "k" * 32)
        retention_apply.apply(worker, run_id, token)
        with pytest.raises(LabError) as problem:
            retention_browser.acquire(managed_root, "g" * 32, [gone], False)
        assert problem.value.code == "checkpoint_protection_unavailable"
        assert retention_browser.acquire(managed_root, "k" * 32, [kept], False)["lease"]
