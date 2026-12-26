"""Own-Qwen preparation job service (Patch A) on a real TrainingWorker.

Real pending tickets, heavy prepare leases, examples readers and job threads on
temporary folders. Bodies only exercise no-launch custody: nothing is spawned.
"""
from uuid import uuid4

import pytest

from modellab.catalogue import owner as catalogue_owner
from modellab.events import EventBus
from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_jobs
from modellab.fine_tuning.qwen_contracts import ImportRequest, canonical
from modellab.fine_tuning.qwen_data import ExamplesService
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning.chat_ownership import assert_jobs_settled
from test_qwen_examples_constructor_binding import source_rows

IDENTITY = {k: 'a' * 64 for k in qwen_jobs.IDENTITY}


@pytest.fixture
def examples(tmp_path):
    worker = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    s = ExamplesService(worker)
    s.info = s.import_bytes(b'\n'.join(canonical(r) for r in source_rows()),
        ImportRequest(display_name='Authored', reviewed=True, confirm_private=True, operation_id=str(uuid4())))
    yield s
    try:
        worker.shutdown(timeout=0.01)
    except RuntimeError:
        assert getattr(s, 'expected_unsettled', False)


def no_launch_body(job, composite):
    child = composite.begin_child('prepare-train')
    child.finish_without_launch()
    return 'failed', None


def jobs(examples, body=no_launch_body, **kwargs):
    return qwen_jobs.PreparationJobs(examples.worker, examples, identity=IDENTITY, body=body,
                                     retry_seconds=0.02, **kwargs)


def submit(service, examples, operation_id=None):
    return service.submit(examples_id=examples.info.examples_id, examples_revision=examples.info.revision,
                          confirm_private=True, operation_id=operation_id or str(uuid4()))


def idle(examples):
    worker = examples.worker
    assert not worker._pending_custody and worker._auxiliary is None and not worker._auxiliary_scans
    assert not worker.work_status()[2]
    assert_jobs_settled(examples.data_dir)


def test_known_no_launch_failure_settles_every_scope(examples):
    service = jobs(examples)
    job = submit(service, examples)
    assert job.done.wait(10)
    assert job.status()['state'] == 'failed' and not job.retained
    # Settled, so moved out of the guard's walk into the archive.
    path = examples.data_dir / 'qwen-prepare-archive' / job.operation_id
    assert {p.name for p in path.iterdir()} >= {'queued.json', 'admission-closed.json', 'composite-terminal.json',
                                                 'prepare-train-terminal.json'}
    assert service.registry.get(job.operation_id) is None
    idle(examples)
    service.close(timeout=1)


def test_ticket_and_job_entry_exist_before_persistence_and_dispatch(examples, monkeypatch):
    service = jobs(examples); seen = []
    original = admission.publish_operation
    def publish(data_dir, operation):
        assert operation['operation_id'] in examples.worker._pending_custody
        assert service.jobs[operation['operation_id']].ticket.generation == operation['generation']
        seen.append('publish')
        return original(data_dir, operation)
    started = catalogue_owner.start_thread
    def start(thread, *, host):
        operation_id = next(iter(service.jobs))
        assert (examples.data_dir / 'qwen-prepare-work' / operation_id / 'queued.json').is_file()
        seen.append('start')
        return started(thread, host=host)
    monkeypatch.setattr(admission, 'publish_operation', publish)
    monkeypatch.setattr(qwen_jobs.catalogue_owner, 'start_thread', start)
    job = submit(service, examples)
    assert job.done.wait(10) and seen == ['publish', 'start']
    idle(examples)


def test_thread_start_failure_retires_the_ticket_and_leaves_a_permitted_queued_record(examples, monkeypatch):
    service = jobs(examples)
    def refuse(thread, *, host):
        raise RuntimeError('host refused')
    monkeypatch.setattr(qwen_jobs.catalogue_owner, 'start_thread', refuse)
    operation_id = str(uuid4())
    with pytest.raises(RuntimeError):
        submit(service, examples, operation_id)
    job = service.jobs[operation_id]
    assert job.done.is_set() and job.status()['state'] == 'failed'
    path = examples.data_dir / 'qwen-prepare-work' / operation_id
    assert {p.name for p in path.iterdir()} == {'operation.json', 'queued.json'}
    idle(examples)


def test_guard_refusal_means_the_lease_never_yields(examples):
    (examples.data_dir / 'qwen-prepare-work').mkdir(mode=0o700)
    # Staging debris that is not provably ownerless (an unexpected folder in
    # it) survives reconciliation, so the guard still refuses.
    (examples.data_dir / 'qwen-prepare-work' / ('.staging-' + 'a' * 32) / 'unexpected').mkdir(mode=0o700, parents=True)
    service = jobs(examples)
    job = submit(service, examples)
    assert job.done.wait(10) and job.status()['state'] == 'failed'
    path = examples.data_dir / 'qwen-prepare-work' / job.operation_id
    assert {p.name for p in path.iterdir()} == {'operation.json', 'queued.json'}
    assert not examples.worker._pending_custody and examples.worker._auxiliary is None


def test_failure_after_admission_closes_publishes_the_real_zero_owner_receipt(examples, monkeypatch):
    service = jobs(examples)
    def refuse(*args):
        raise ValueError('refused before registration')
    monkeypatch.setattr(qwen_jobs, 'create_owner', refuse)
    job = submit(service, examples)
    assert job.done.wait(10) and job.status()['state'] == 'failed'
    path = examples.data_dir / 'qwen-prepare-archive' / job.operation_id
    assert {p.name for p in path.iterdir()} == {'operation.json', 'queued.json', 'admission-closed.json',
                                                 'no-composite-terminal.json'}
    idle(examples)


def test_body_failure_and_unjustified_completion_both_settle_as_failed(examples):
    def raising(job, composite):
        raise RuntimeError('body failed')
    def claims_completion(job, composite):
        no_launch_body(job, composite)
        return 'completed', 'b' * 64
    # The status also carries the failure's code (a message that is not a code is
    # reported as unexplained); an unjustified completion raised nothing.
    for body, code in ((raising, 'unexplained'), (claims_completion, None)):
        service = jobs(examples, body)
        job = submit(service, examples)
        assert job.done.wait(10)
        assert job.status() == dict(operation_id=job.operation_id, job_id=job.job_id, state='failed',
                                    outcome='failed', preparation_revision=None, failure_code=code)
        idle(examples)
        service.close(timeout=1)


def test_cancellation_before_the_lease_is_stopped(examples):
    service = jobs(examples)
    import modellab.fine_tuning.qwen_jobs as module
    original = module.catalogue_owner
    class Host:
        @staticmethod
        def start_thread(thread, *, host):
            for job in service.jobs.values():
                job.cancel()
            return original.start_thread(thread, host=host)
    module.catalogue_owner = Host
    try:
        job = submit(service, examples)
    finally:
        module.catalogue_owner = original
    assert job.done.wait(10) and job.status()['state'] == 'stopped'
    idle(examples)


def test_unsettled_child_keeps_the_lease_ticket_and_thread(examples):
    examples.expected_unsettled = True
    def launch_marker_without_process(job, composite):
        child = composite.begin_child('prepare-train')
        child.mark_launch_attempted('a'*64,'b'*64,False)
        return 'failed', None
    service = jobs(examples, launch_marker_without_process)
    job = submit(service, examples)
    for _ in range(500):
        if job.status()['state'] == 'retained':
            break
        job.done.wait(0.01)
    assert job.status()['state'] == 'retained' and not job.done.is_set() and job.thread.is_alive()
    worker = examples.worker
    assert job.operation_id in worker._pending_custody and worker._auxiliary is not None
    assert worker.work_status()[2]
    with pytest.raises(RuntimeError):
        service.close(timeout=0.05)
    assert job.thread.is_alive()


def wait_retained(job):
    for _ in range(500):
        if job.status()['state'] == 'retained':
            break
        job.done.wait(0.01)
    assert job.status()['state'] == 'retained' and job.retained
    assert not job.done.is_set() and job.thread.is_alive()


def assert_everything_held(examples, service, job):
    worker = examples.worker
    assert job.operation_id in worker._pending_custody and worker._auxiliary is not None
    assert worker.work_status()[2]
    assert job.operation_id in qwen_jobs.live_operations()
    with pytest.raises(RuntimeError):
        service.close(timeout=0.05)


def test_unconfirmed_owner_creation_keeps_everything(examples, monkeypatch):
    """Review S2: create_owner raising CleanupUnconfirmed retains the job."""
    examples.expected_unsettled = True
    from modellab.fine_tuning.qwen_custody import CleanupUnconfirmed
    def unconfirmed(binding, registry, clock):
        raise CleanupUnconfirmed(None)
    monkeypatch.setattr(qwen_jobs, 'create_owner', unconfirmed)
    service = jobs(examples)
    job = submit(service, examples)
    wait_retained(job)
    assert_everything_held(examples, service, job)


def test_registration_failure_after_the_owner_registered_settles(examples, monkeypatch):
    """Review S2: the composite registered, then its constructor failed."""
    from modellab.fine_tuning import qwen_custody
    def refuse(path):
        raise PermissionError('examples folder refused')
    # FinalAuthority opens the examples folder after the owner is registered.
    monkeypatch.setattr(qwen_custody, 'HeldDirectory', refuse)
    service = jobs(examples)
    job = submit(service, examples)
    assert job.done.wait(10) and not job.retained
    assert job.status()['state'] == 'failed'
    path = examples.data_dir / 'qwen-prepare-archive' / job.operation_id
    assert {p.name for p in path.iterdir()} == {'operation.json', 'queued.json', 'admission-closed.json',
                                                 'registration-failure.json'}
    assert service.registry.get(job.operation_id) is None
    idle(examples)


def test_completion_refused_before_the_terminal_retries_as_failed(examples):
    """Review S2: a refused completed join writes the failed terminal instead."""
    import json
    def claims_completion(job, composite):
        no_launch_body(job, composite)
        return 'completed', 'b' * 64
    service = jobs(examples, claims_completion)
    job = submit(service, examples)
    assert job.done.wait(10) and job.status()['state'] == 'failed'
    path = examples.data_dir / 'qwen-prepare-archive' / job.operation_id
    terminal = json.loads((path / 'composite-terminal.json').read_bytes())
    assert terminal['outcome'] == 'failed' and terminal['preparation_revision'] is None
    idle(examples)


@pytest.mark.parametrize('step', ['retire', 'teardown'])
def test_failed_retire_or_teardown_after_the_terminal_keeps_everything(examples, monkeypatch, step):
    """Review S2: the terminal is durable but release cannot be confirmed."""
    examples.expected_unsettled = True
    if step == 'retire':
        def refuse(admitted):
            raise OSError('close outcome unknown')
        monkeypatch.setattr(admission, 'retire_admission', refuse)
    else:
        from modellab.training.auxiliary import AuxiliaryLease
        real = AuxiliaryLease.confirm_teardown
        def refuse(self):
            if self.operation_id in service.jobs:
                raise RuntimeError('not confirmed')
            return real(self)
        monkeypatch.setattr(AuxiliaryLease, 'confirm_teardown', refuse)
    service = jobs(examples)
    job = submit(service, examples)
    wait_retained(job)
    assert_everything_held(examples, service, job)


def test_body_returning_without_confirmed_teardown_keeps_everything(examples, monkeypatch):
    """Review S2: the backstop when the lease was never confirmed."""
    examples.expected_unsettled = True
    monkeypatch.setattr(qwen_jobs.PreparationJobs, '_with_lease', lambda self, job, owned, lease: None)
    service = jobs(examples)
    job = submit(service, examples)
    wait_retained(job)
    assert_everything_held(examples, service, job)


def test_failed_settlement_without_a_composite_keeps_everything(examples, monkeypatch):
    """Review S2: the zero-owner receipt could not be written."""
    examples.expected_unsettled = True
    def refuse_close(binding):
        raise ValueError('admission refused')
    calls = []
    def refuse_receipt(binding, witness):
        calls.append(witness)
        raise OSError('receipt outcome unknown')
    monkeypatch.setattr(admission, 'close_admission', refuse_close)
    monkeypatch.setattr(admission, 'publish_no_composite', refuse_receipt)
    service = jobs(examples)
    job = submit(service, examples)
    wait_retained(job)
    # The failure under test happened: the receipt write was reached once,
    # with the scheduler's real sealed witness, and then refused.
    assert len(calls) == 1 and calls[0] is not None
    assert job.binding is not None and job.composite is None and job.admission is None
    # Still held a while later: lease, ticket, live entry, reader, thread.
    job.done.wait(0.2)
    assert job.status()['state'] == 'retained' and job.thread.is_alive() and not job.done.is_set()
    assert_everything_held(examples, service, job)
    assert job.stack._exit_callbacks, 'the examples reader stays open'
    # Nothing claimed it settled: no receipt, and it stays where the guard looks.
    path = examples.data_dir / 'qwen-prepare-work' / job.operation_id
    assert path.is_dir() and not (path / 'no-composite-terminal.json').exists()
    assert not (examples.data_dir / 'qwen-prepare-archive' / job.operation_id).exists()
    # The retained job keeps the folder lock too.
    with pytest.raises(qwen_jobs.PreparationFolderBusy):
        jobs(examples)


def test_lease_release_failure_keeps_the_ticket_reader_and_thread(examples, monkeypatch):
    """Review S2 defect: an exception from the lease's exit used to fall through
    to ticket.finish() and close the reader and set done anyway."""
    examples.expected_unsettled = True
    from modellab.training.auxiliary import AuxiliaryLease
    real = AuxiliaryLease.release
    def refuse(self):
        if self.operation_id in service.jobs:
            raise RuntimeError('release outcome unknown')
        return real(self)
    monkeypatch.setattr(AuxiliaryLease, 'release', refuse)
    service = jobs(examples)
    job = submit(service, examples)
    wait_retained(job)
    assert job.stack._exit_callbacks, 'the examples reader stays open'
    assert job.operation_id in examples.worker._pending_custody


def test_a_failed_body_keeps_only_its_code_never_its_message(examples):
    def refused(job, composite):
        raise RuntimeError('insufficient_parent_memory')

    def wordy(job, composite):
        raise ValueError('Row says: my private answer')
    for body, code in ((refused, 'insufficient_parent_memory'), (wordy, 'unexplained')):
        service = jobs(examples, body=body)
        try:
            job = submit(service, examples)
            assert job.done.wait(30)
            assert job.status()['state'] == 'failed' and job.status()['failure_code'] == code
        finally:
            service.close()


def test_a_busy_training_slot_fails_with_its_code(examples, monkeypatch):
    # Taking the shared slot refuses at once when another job holds it; the
    # page must be able to say so (the LabError's code, never a message).
    from modellab.errors import LabError

    def busy(**kwargs):
        raise LabError('training_busy', 'The shared training slot is busy or closing.')
    monkeypatch.setattr(examples.worker, 'auxiliary_job', busy)
    service = jobs(examples)
    try:
        job = submit(service, examples)
        assert job.done.wait(30)
        assert job.status()['state'] == 'failed' and job.status()['failure_code'] == 'training_busy'
    finally:
        service.close()
