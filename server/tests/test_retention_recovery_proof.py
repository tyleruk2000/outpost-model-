"""Recovery may renew its own continuation proof without accepting foreign readers.

A renewed proof registers the kept full checkpoint while it reads it, which moves
the operation generation. Recovery must recognise exactly those registrations as
its own and still refuse when any other reader appears.
"""
from contextlib import contextmanager
from dataclasses import replace
from threading import Event, Thread

import pytest

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.training.retention import continuation as retention_continuation, retire as retention_retire, sources as retention_sources
from modellab.training.loop import step_file_version
from modellab.training.retention.staging import Stage
from test_retention_full import approve_full, retire_with_worker_guard, stopped_with_older_full
from test_retention_preview import managed_root  # noqa: F401


def interrupt_before_unlink(monkeypatch, worker, approval, proof):
    """Leave an exact sealed stage and a pending intent, as a crash would."""
    def stop_before_unlink(*args, **kwargs):
        raise OSError("injected interruption")

    with monkeypatch.context() as interrupt:
        interrupt.setattr(Stage, "remove", stop_before_unlink)
        with pytest.raises(LabError) as refused:
            retire_with_worker_guard(worker, approval, proof)
    assert refused.value.code == "retention_write_failed"


def assert_preserved(root, owner, old, newest, snap):
    stage, = owner.glob(".retire-*/weights")
    assert stage.stat().st_ino == old.version[1]
    assert retention_retire.pending(root, old.run_id)
    assert step_file_version((owner / "checkpoints/step_4.pt").stat()) == newest.version
    assert step_file_version((owner / "snapshots/step_3.pt").stat()) == snap.version


def assert_settled(root, owner, old, newest, snap):
    assert not list(owner.glob(".retire-*"))
    assert not retention_retire.pending(root, old.run_id)
    assert not (owner / "checkpoints/step_2.pt").exists()
    assert step_file_version((owner / "checkpoints/step_4.pt").stat()) == newest.version
    assert step_file_version((owner / "snapshots/step_3.pt").stat()) == snap.version


def foreign_read(root, source):
    """An ordinary in-process reader of the same Host that starts and finishes on another thread."""
    def read():
        with retention_sources.protect(root, (source,)):
            pass

    thread = Thread(target=read)
    catalogue_owner.start_thread(thread)
    thread.join(10)
    assert not thread.is_alive()


@pytest.mark.parametrize("placement", ["local", "named"])
def test_same_host_recovers_with_a_renewed_proof(managed_root, tmp_path, monkeypatch, placement):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            interrupt_before_unlink(monkeypatch, worker, approval, proof)
            renewed = retention_continuation.verify(managed_root, newest)
            assert retention_sources.protected(managed_root, old.run_id)[0] > approval.operation_generation
            assert worker.storage_operation(old.run_id, lambda: retention_retire.recover(managed_root, proof=renewed))
            assert_settled(managed_root, owner, old, newest, snap)


@pytest.mark.parametrize("placement", ["local", "named"])
def test_fresh_host_recovers_with_its_own_proof(managed_root, tmp_path, monkeypatch, placement):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            interrupt_before_unlink(monkeypatch, worker, approval, proof)
    host = catalogue_owner.elect(managed_root)
    try:
        with host.active():
            assert_preserved(managed_root, owner, old, newest, snap)
            assert retention_sources.protected(managed_root, old.run_id) == (0, frozenset())
            renewed = retention_continuation.verify(managed_root, newest)
            assert retention_sources.protected(managed_root, old.run_id)[0] > 0
            assert retention_retire.recover(managed_root, proof=renewed)
            assert_settled(managed_root, owner, old, newest, snap)
    finally:
        host.close()


@pytest.mark.parametrize("when", ["during_proof", "before_recovery", "same_thread_at_unlink"])
@pytest.mark.parametrize("fresh", [False, True], ids=["same_host", "fresh_host"])
def test_foreign_reader_during_recovery_still_refuses(managed_root, tmp_path, monkeypatch, fresh, when):
    placement = "local"
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, placement) as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            interrupt_before_unlink(monkeypatch, worker, approval, proof)
            if not fresh:
                attempt(managed_root, monkeypatch, newest, snap, when,
                        lambda recover: worker.storage_operation(old.run_id, recover))
                assert_preserved(managed_root, owner, old, newest, snap)
    if fresh:
        host = catalogue_owner.elect(managed_root)
        try:
            with host.active():
                attempt(managed_root, monkeypatch, newest, snap, when, lambda recover: recover())
                assert_preserved(managed_root, owner, old, newest, snap)
        finally:
            host.close()


def attempt(root, monkeypatch, newest, snap, when, run):
    """Renew the proof, let one foreign reader in at the chosen point, and expect refusal."""
    with monkeypatch.context() as patch:
        if when == "during_proof":
            exchange = retention_continuation._exchange

            def exchange_with_reader(*args, **kwargs):
                foreign_read(root, snap)
                return exchange(*args, **kwargs)

            patch.setattr(retention_continuation, "_exchange", exchange_with_reader)
        renewed = retention_continuation.verify(root, newest)
    if when == "before_recovery":
        foreign_read(root, snap)
    with monkeypatch.context() as patch:
        if when == "same_thread_at_unlink":
            # Recovery holds the transfer lock, so another thread's reader waits
            # until it ends. A registration on the recovering thread itself,
            # outside the proof's own read, must still count as foreign.
            remove, check_owner = Stage.remove, retention_retire._check_source_owner
            state = {"unlinking": False, "read": False}

            def marked_remove(self, *args, **kwargs):
                state["unlinking"] = True
                return remove(self, *args, **kwargs)

            def owner_then_reader(*args, **kwargs):
                result = check_owner(*args, **kwargs)
                if state["unlinking"] and not state["read"]:
                    state["read"] = True
                    with retention_sources.protect(root, (snap,)):
                        pass
                return result

            patch.setattr(Stage, "remove", marked_remove)
            patch.setattr(retention_retire, "_check_source_owner", owner_then_reader)
        with pytest.raises(LabError) as refused:
            run(lambda: retention_retire.recover(root, proof=renewed))
        assert refused.value.code == "retention_changed"
        if when == "same_thread_at_unlink":
            assert state["read"], "the foreign reader must arrive at the final unlink boundary"


def test_recording_attributes_only_the_scoped_threads_own_changes(managed_root):
    from modellab.training.retention.plan import SaveIdentity

    def saved(step):
        return SaveIdentity(run_id="a" * 12, format="checkpoint", step=step, version=(1, step, 1, 1, 1))

    host = catalogue_owner.elect(managed_root)
    try:
        with host.active():
            with retention_sources.recording(managed_root) as own:
                with retention_sources.protect(managed_root, (saved(1),)):
                    foreign_read(managed_root, saved(2))
            with retention_sources.protect(managed_root, (saved(3),)):
                pass
            recorded = own()
            assert recorded.host is host
            # Own open and release made 1 and 4; the other thread made 2 and 3;
            # the later use on the same thread, outside the scope, made 5 and 6.
            assert recorded.values == frozenset({1, 4})
            assert retention_sources.protected(managed_root, "a" * 12)[0] == 6
    finally:
        host.close()


# Follow-up to the independent review of af1e11d. Recovery may need to renew its
# proof more than once (an earlier renewed proof expired, or its recovery raised
# retention_write_failed and was retried later). Every renewed proof moves the
# generation, so a later proof must be able to account for the steps that this
# Host's earlier verification reads of the same keeper produced.


def held_reader(root, source):
    """A foreign reader on another thread that registers now and releases on demand."""
    registered, release, done = Event(), Event(), Event()

    def read():
        with retention_sources.protect(root, (source,)):
            registered.set()
            assert release.wait(30)
        done.set()

    thread = Thread(target=read)
    catalogue_owner.start_thread(thread)
    assert registered.wait(10)

    def finish():
        release.set()
        thread.join(10)
        assert done.is_set()
    return finish


def verify_with(root, newest, monkeypatch, during):
    """Renew the proof, running `during` inside its own recorded read."""
    with monkeypatch.context() as patch:
        exchange = retention_continuation._exchange

        def hooked(*args, **kwargs):
            during()
            return exchange(*args, **kwargs)
        patch.setattr(retention_continuation, "_exchange", hooked)
        return retention_continuation.verify(root, newest)


def refused(call):
    with pytest.raises(LabError) as error:
        call()
    assert error.value.code in {"retention_changed", "retention_continuation_unverified"}, error.value.code


@contextmanager
def interrupted(managed_root, tmp_path, monkeypatch, fresh):
    """Leave a pending full retirement, then yield a recovery runner on the same or a fresh Host."""
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            proof = retention_continuation.verify(managed_root, newest)
            approval = approve_full(worker, local, old, newest)
            interrupt_before_unlink(monkeypatch, worker, approval, proof)
            if not fresh:
                yield (worker._host, approval, lambda recover: worker.storage_operation(old.run_id, recover),
                       owner, old, newest, snap)
                return
    host = catalogue_owner.elect(managed_root)
    try:
        with host.active():
            assert_preserved(managed_root, owner, old, newest, snap)
            yield host, approval, lambda recover: recover(), owner, old, newest, snap
    finally:
        host.close()


@pytest.mark.parametrize("fresh", [False, True], ids=["same_host", "fresh_host"])
def test_a_second_renewed_proof_covers_the_earlier_renewal(managed_root, tmp_path, monkeypatch, fresh):
    with interrupted(managed_root, tmp_path, monkeypatch, fresh) as (host, approval, run, owner, old, newest, snap):
        verify_with(managed_root, newest, monkeypatch, lambda: None)  # expired or interrupted attempt
        second = retention_continuation.verify(managed_root, newest)
        assert run(lambda: retention_retire.recover(managed_root, proof=second))
        assert_settled(managed_root, owner, old, newest, snap)


@pytest.mark.parametrize("fresh", [False, True], ids=["same_host", "fresh_host"])
def test_a_reader_spanning_the_proof_start_still_refuses(managed_root, tmp_path, monkeypatch, fresh):
    """A foreign reader that registers before the proof and releases inside it."""
    with interrupted(managed_root, tmp_path, monkeypatch, fresh) as (host, approval, run, owner, old, newest, snap):
        finish = held_reader(managed_root, newest)
        renewed = verify_with(managed_root, newest, monkeypatch, finish)
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=renewed)))
        assert_preserved(managed_root, owner, old, newest, snap)
        # A later clean renewal still cannot account for that foreign step.
        later = retention_continuation.verify(managed_root, newest)
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=later)))
        assert_preserved(managed_root, owner, old, newest, snap)


@pytest.mark.parametrize("fresh", [False, True], ids=["same_host", "fresh_host"])
def test_a_keeper_reader_live_through_recovery(managed_root, tmp_path, monkeypatch, fresh):
    """Current behaviour, not a regression.

    A foreign reader of the KEEPER opens inside the proof's own read, so its
    registration moves no generation (the keeper is already held), and it is
    still live when recovery runs. On the same Host recovery settles: the file
    being retired is the older full, not the keeper being read, and the code
    before af1e11d equally accepted a reader of the keeper that started before
    the approval. On a fresh Host any live use is refused.
    """
    with interrupted(managed_root, tmp_path, monkeypatch, fresh) as (host, approval, run, owner, old, newest, snap):
        box = {}
        renewed = verify_with(managed_root, newest, monkeypatch,
                              lambda: box.setdefault("finish", held_reader(managed_root, newest)))
        try:
            if fresh:
                refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=renewed)))
            else:
                assert run(lambda: retention_retire.recover(managed_root, proof=renewed))
        finally:
            box["finish"]()
        if fresh:
            assert_preserved(managed_root, owner, old, newest, snap)
        else:
            assert_settled(managed_root, owner, old, newest, snap)


def test_a_forged_proof_is_refused(managed_root, tmp_path, monkeypatch):
    with interrupted(managed_root, tmp_path, monkeypatch, False) as (host, approval, run, owner, old, newest, snap):
        renewed = retention_continuation.verify(managed_root, newest)
        held_reader(managed_root, snap)()
        forged = replace(renewed, own_generations=retention_sources.OwnGenerations(host, frozenset(range(10_000))))
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=forged)))
        assert_preserved(managed_root, owner, old, newest, snap)
        # Rewriting an issued proof's record in place gains nothing either:
        # the allowance comes from the Host's own ledger, not from the proof.
        object.__setattr__(renewed, "own_generations",
                           retention_sources.OwnGenerations(host, frozenset(range(10_000))))
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=renewed)))
        assert_preserved(managed_root, owner, old, newest, snap)


def test_a_proof_of_another_keeper_does_not_cover_this_one(managed_root, tmp_path, monkeypatch):
    with interrupted(managed_root, tmp_path, monkeypatch, False) as (host, approval, run, owner, old, newest, snap):
        other = newest.model_copy(update={"run_id": "b" * 12})
        remember = retention_continuation._remember
        with monkeypatch.context() as patch:
            # Record the first renewal's read as if it were of another run's keeper.
            patch.setattr(retention_continuation, "_remember", lambda h, source, values: remember(h, other, values))
            first = retention_continuation.verify(managed_root, newest)
        assert first.own_generations.values <= retention_continuation.own_ledger(host, other)
        assert not first.own_generations.values & retention_continuation.own_ledger(host, newest)
        second = retention_continuation.verify(managed_root, newest)
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=second)))
        assert_preserved(managed_root, owner, old, newest, snap)


def test_the_ledger_refuses_once_its_bound_is_exceeded(managed_root, tmp_path, monkeypatch):
    with interrupted(managed_root, tmp_path, monkeypatch, False) as (host, approval, run, owner, old, newest, snap):
        monkeypatch.setattr(retention_continuation, "_MAX_OWN_LEDGER", len(retention_continuation.own_ledger(host, newest)) + 2)
        retention_continuation.verify(managed_root, newest)
        assert retention_continuation.own_ledger(host, newest) is not None
        second = retention_continuation.verify(managed_root, newest)
        assert retention_continuation.own_ledger(host, newest) is None
        assert retention_retire._own_generations(host, approval, second) == frozenset()
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=second)))
        assert_preserved(managed_root, owner, old, newest, snap)


def test_the_ledger_bounds_its_keepers(managed_root):
    from modellab.training.retention.plan import SaveIdentity

    def keeper(index):
        return SaveIdentity(run_id=f"{index:012x}", format="checkpoint", step=4, version=(1, index, 1, 1, 1))

    host = catalogue_owner.elect(managed_root)
    try:
        for index in range(retention_continuation._MAX_LEDGER_KEEPERS):
            retention_continuation._remember(host, keeper(index), frozenset({index + 1}))
        late = keeper(retention_continuation._MAX_LEDGER_KEEPERS)
        retention_continuation._remember(host, late, frozenset({999}))
        assert retention_continuation.own_ledger(host, late) is None
        assert retention_continuation.own_ledger(host, keeper(0)) == frozenset({1})
    finally:
        host.close()


def test_an_expired_proof_gets_no_allowance_from_the_ledger(managed_root, tmp_path, monkeypatch):
    with interrupted(managed_root, tmp_path, monkeypatch, False) as (host, approval, run, owner, old, newest, snap):
        retention_continuation.verify(managed_root, newest)
        second = retention_continuation.verify(managed_root, newest)
        ledger = retention_continuation.own_ledger(host, newest)
        assert second.own_generations.values <= ledger
        assert retention_retire._own_generations(host, approval, second) == ledger
        expired = second.expires
        monkeypatch.setattr(retention_retire, "monotonic", lambda: expired)
        monkeypatch.setattr(retention_continuation, "monotonic", lambda: expired)
        assert retention_retire._own_generations(host, approval, second) == frozenset()
        refused(lambda: run(lambda: retention_retire.recover(managed_root, proof=second)))
        assert_preserved(managed_root, owner, old, newest, snap)


def test_first_apply_accepts_a_proof_verified_after_the_approval(managed_root, tmp_path, monkeypatch):
    """Deliberate: the allowance also covers the first apply, and only for the proof's own read."""
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            approval = approve_full(worker, local, old, newest)
            proof = retention_continuation.verify(managed_root, newest)
            assert retention_sources.protected(managed_root, old.run_id)[0] > approval.operation_generation
            retire_with_worker_guard(worker, approval, proof)
            assert not (owner / "checkpoints/step_2.pt").exists()
            assert step_file_version((owner / "checkpoints/step_4.pt").stat()) == newest.version


def test_first_apply_still_refuses_a_foreign_reader_after_the_approval(managed_root, tmp_path, monkeypatch):
    with stopped_with_older_full(managed_root, tmp_path, monkeypatch, "local") as (lab, _, local, owner, old, newest, snap):
        worker = lab.app.state.worker
        with worker._host.active():
            approval = approve_full(worker, local, old, newest)
            proof = retention_continuation.verify(managed_root, newest)
            foreign_read(managed_root, snap)
            refused(lambda: retire_with_worker_guard(worker, approval, proof))
            assert (owner / "checkpoints/step_2.pt").exists()
