"""One shared model slot, with explicit custody before auxiliary release."""
import threading

import pytest

from modellab.events import EventBus
from modellab.errors import LabError
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.training.worker import TrainInputs
from modellab.kinds import registry
from test_kinds import DummyKind


@pytest.fixture
def worker(tmp_path):
    return TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))


def test_exact_lease_is_revoked_after_confirmed_release(worker):
    with worker.auxiliary_operation('operation', lambda: False) as lease:
        assert worker.work_status() == (None, 0, True)
        assert worker.verifies_auxiliary_lease(lease)
        assert not worker.verifies_auxiliary_lease(object())
        lease.assert_active()
        lease.confirm_teardown()
    assert worker.work_status() == (None, 0, False)
    assert not worker.verifies_auxiliary_lease(lease)
    with pytest.raises(RuntimeError):
        lease.assert_active()


@pytest.mark.parametrize('owner', ['running', 'starting', 'queued'])
def test_existing_heavy_owner_excludes_auxiliary(worker, owner):
    if owner == 'running':
        worker._run_id = 'active'
    elif owner == 'starting':
        worker._starting = 'starting'
    else:
        worker.store.create('gpt', {'steps': 1})
    with pytest.raises(LabError):
        with worker.auxiliary_operation('operation', lambda: False):
            pytest.fail('Competing work acquired the slot')


def test_scan_owns_reset_lifetime_but_not_model_slot(worker):
    with worker.auxiliary_job(operation_id='scan', kind='scan', check_stop=lambda: None) as scan:
        assert worker.work_status()[2]
        assert not worker.verifies_auxiliary_lease(scan)
        with worker.auxiliary_operation('model', lambda: False) as model:
            assert worker.verifies_auxiliary_lease(model)
            model.confirm_teardown()
        assert worker.work_status()[2]
        scan.confirm_teardown()
    assert not worker.work_status()[2]


def test_unknown_custody_retains_strong_owner_until_confirmed(worker, monkeypatch):
    handed = []
    monkeypatch.setattr(worker, '_hand_over_in_background', lambda: handed.append(True))
    settled = threading.Event()
    owner = object()
    with pytest.raises(RuntimeError, match='custody'):
        with worker.auxiliary_operation('operation', lambda: False) as lease:
            lease.register_owner(owner, settled.is_set)
            with pytest.raises(RuntimeError, match='custody'):
                lease.confirm_teardown()
    assert worker.work_status()[2]
    assert handed == []
    settled.set()
    lease.confirm_teardown()
    lease.release()
    lease.release()
    assert not worker.work_status()[2]
    assert handed == [True]


def test_watchdog_assertion_never_waits_for_worker_condition(worker):
    with worker.auxiliary_operation('operation', lambda: False) as lease:
        done = threading.Event()
        errors = []
        def inspect():
            try:
                lease.assert_active()
                assert worker.verifies_auxiliary_lease(lease)
            except BaseException as error:
                errors.append(error)
            finally:
                done.set()
        with worker._changed:
            thread = threading.Thread(target=inspect)
            thread.start()
            assert done.wait(1), 'Native watchdog waited for the training condition'
        thread.join(1)
        assert errors == []
        lease.confirm_teardown()


def test_cancelled_acquisition_never_claims_slot(worker):
    with pytest.raises(InterruptedError):
        with worker.auxiliary_operation('operation', lambda: True):
            pytest.fail('Cancelled acquisition entered')
    assert not worker.work_status()[2]


def test_prior_child_guard_runs_before_auxiliary_work(worker):
    (worker.data_dir / 'chat-tuning-jobs' / 'worker-unsettled').mkdir(parents=True)
    with pytest.raises(LabError, match='verified record'):
        with worker.auxiliary_operation('operation', lambda: False):
            pytest.fail('Unresolved prior child was bypassed')
    assert not worker.work_status()[2]


@pytest.mark.parametrize('stop', [False, True])
def test_direct_start_reserves_slot_before_checkpoint_preparation(worker, monkeypatch, stop):
    kind = DummyKind()
    registry.register(kind)
    run = worker.store.create(kind.id, {'steps': 1})
    worker.store.set_status(run.id, 'stopped')
    entered, release = threading.Event(), threading.Event()
    failures, launched = [], []
    def prepare(*args):
        entered.set()
        assert release.wait(2)
        return None
    monkeypatch.setattr(worker, '_prepare_continuation', prepare)
    monkeypatch.setattr(worker, '_launch', lambda *args, **kwargs: launched.append(True))
    def start():
        try:
            worker.start(run.id, inputs=TrainInputs(None, None, None))
        except BaseException as error:
            failures.append(error)
    thread = threading.Thread(target=start)
    thread.start()
    try:
        assert entered.wait(2)
        with pytest.raises(LabError):
            with worker.auxiliary_operation('competing', lambda: False) as lease:
                lease.confirm_teardown()
        if stop:
            worker.stop(run.id)
            assert worker.work_status()[2], 'Stop must retain the loading owner'
        with worker._changed, pytest.raises(LabError) as deletion:
            worker.check_can_delete(run.id)
        assert deletion.value.code == 'run_in_progress'
    finally:
        release.set()
        thread.join(3)
        registry.unregister(kind.id)
    assert not thread.is_alive()
    assert failures == []
    assert launched == ([] if stop else [True])
    assert worker._starting is None


def test_shutdown_revokes_but_retains_unsettled_auxiliary(worker):
    manager = worker.auxiliary_operation('operation', lambda: False)
    lease = manager.__enter__()
    with pytest.raises(RuntimeError, match='auxiliary'):
        worker.shutdown(timeout=0.01)
    assert worker.work_status()[2]
    assert lease.cancelled.is_set()
    assert not worker.verifies_auxiliary_lease(lease)
    lease.confirm_teardown()
    manager.__exit__(None, None, None)
    assert not worker.work_status()[2]


def test_auxiliary_blocks_queue_claim_then_releases_to_fifo_once(worker, monkeypatch):
    handovers = []
    monkeypatch.setattr(worker, '_hand_over_in_background', lambda: handovers.append(True))
    with worker.auxiliary_operation('operation', lambda: False) as lease:
        first = worker.store.create('gpt', {'steps': 1})
        second = worker.store.create('gpt', {'steps': 2})
        assert worker._claim_next() is None
        assert worker.work_status() == (None, 2, True)
        lease.confirm_teardown()
    assert handovers == [True]
    claim = worker._claim_next()
    assert claim[0] == first.id
    with worker._changed:
        worker._release_claim()
    worker.store.set_status(first.id, 'stopped')
    assert worker._claim_next()[0] == second.id
    with worker._changed:
        worker._release_claim()


def test_foreign_fabricated_and_old_leases_never_release_current_owner(worker, tmp_path):
    from modellab.training.auxiliary import AuxiliaryLease
    other_root = tmp_path / 'other'
    other_root.mkdir()
    other = TrainingWorker(other_root, EventBus(), RunStore(other_root))
    with worker.auxiliary_operation('old', lambda: False) as old:
        assert not other.verifies_auxiliary_lease(old)
        assert not worker.verifies_auxiliary_lease(AuxiliaryLease(worker, 'old', heavy=True))
        old.confirm_teardown()
    with worker.auxiliary_operation('new', lambda: False) as current:
        old.release()
        assert worker.verifies_auxiliary_lease(current)
        current.confirm_teardown()


def test_settlement_predicate_runs_outside_training_condition(worker):
    with worker.auxiliary_operation('operation', lambda: False) as lease:
        def settled():
            done = threading.Event()
            def inspect():
                worker.work_status()
                done.set()
            thread = threading.Thread(target=inspect)
            thread.start()
            result = done.wait(1)
            thread.join(1)
            return result
        lease.register_owner(object(), settled)
        lease.confirm_teardown()


def test_closed_worker_refuses_direct_start_before_preparation(worker, monkeypatch):
    worker.shutdown(timeout=0)
    monkeypatch.setattr(worker, '_startable', lambda *args: pytest.fail('Closing worker admitted a run'))
    with pytest.raises(LabError):
        worker.start('unknown')


@pytest.mark.parametrize('kind', ['scan', 'admit'])
def test_reset_refuses_owned_auxiliary_without_relying_on_thread_names(lab, kind):
    worker = lab.client.app.state.worker
    with worker.auxiliary_job(operation_id='held', kind=kind, check_stop=lambda: None) as lease:
        try:
            preview = lab.client.get('/api/settings/reset-preview').json()
            result = lab.client.post('/api/settings/reset', json={
                'token': preview['token'], 'confirmation': 'DELETE MODEL LAB DATA',
            })
            assert result.status_code == 409, result.text
        finally:
            lease.confirm_teardown()


def test_import_is_nonheavy_but_owns_reset_and_writer_teardown(worker):
    import_scope=worker.auxiliary_job(operation_id='import-one',kind='import',check_stop=lambda:None)
    lease=import_scope.__enter__();settled=threading.Event();owner=object()
    lease.register_owner(owner,settled.is_set)
    assert worker.work_status()[2] and not worker._busy() and not lease.heavy
    with worker.auxiliary_operation('training-progress',lambda:False) as heavy:
        heavy.confirm_teardown()
    with pytest.raises(RuntimeError):import_scope.__exit__(None,None,None)
    assert worker.work_status()[2] and lease._owners[0][0] is owner
    settled.set();lease.confirm_teardown();lease.release()
    assert not worker.work_status()[2]


def test_shutdown_revokes_import_but_retains_unsettled_writer(worker):
    context=worker.auxiliary_job(operation_id='import-shutdown',kind='import',check_stop=lambda:None)
    lease=context.__enter__();settled=threading.Event()
    lease.register_owner(object(),settled.is_set)
    with pytest.raises(RuntimeError,match='custody'):
        worker.shutdown(timeout=0)
    with pytest.raises(RuntimeError):lease.assert_active()
    assert worker.work_status()[2]
    settled.set();lease.confirm_teardown();context.__exit__(None,None,None)
    assert not worker.work_status()[2]
