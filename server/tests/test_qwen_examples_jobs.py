"""Own-Qwen preparation job service (Patch A) on a real TrainingWorker.

Real pending tickets, heavy prepare leases, examples readers and job threads on
temporary folders. Bodies only exercise no-launch custody: nothing is spawned.
"""
from uuid import uuid4

import pytest

from modellab import retention_host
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
    started = retention_host.start_thread
    def start(thread, *, host):
        operation_id = next(iter(service.jobs))
        assert (examples.data_dir / 'qwen-prepare-work' / operation_id / 'queued.json').is_file()
        seen.append('start')
        return started(thread, host=host)
    monkeypatch.setattr(admission, 'publish_operation', publish)
    monkeypatch.setattr(qwen_jobs.retention_host, 'start_thread', start)
    job = submit(service, examples)
    assert job.done.wait(10) and seen == ['publish', 'start']
    idle(examples)


def test_thread_start_failure_retires_the_ticket_and_leaves_a_permitted_queued_record(examples, monkeypatch):
    service = jobs(examples)
    def refuse(thread, *, host):
        raise RuntimeError('host refused')
    monkeypatch.setattr(qwen_jobs.retention_host, 'start_thread', refuse)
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
    (examples.data_dir / 'qwen-prepare-work' / ('.staging-' + 'a' * 32)).mkdir(mode=0o700)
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
    for body in (raising, claims_completion):
        service = jobs(examples, body)
        job = submit(service, examples)
        assert job.done.wait(10)
        assert job.status() == dict(operation_id=job.operation_id, job_id=job.job_id, state='failed',
                                    outcome='failed', preparation_revision=None)
        idle(examples)


def test_cancellation_before_the_lease_is_stopped(examples):
    service = jobs(examples)
    import modellab.fine_tuning.qwen_jobs as module
    original = module.retention_host
    class Host:
        @staticmethod
        def start_thread(thread, *, host):
            for job in service.jobs.values():
                job.cancel()
            return original.start_thread(thread, host=host)
    module.retention_host = Host
    try:
        job = submit(service, examples)
    finally:
        module.retention_host = original
    assert job.done.wait(10) and job.status()['state'] == 'stopped'
    idle(examples)


def test_unsettled_child_keeps_the_lease_ticket_and_thread(examples):
    examples.expected_unsettled = True
    def launch_marker_without_process(job, composite):
        child = composite.begin_child('prepare-train')
        child.mark_launch_attempted('a'*64,'b'*64)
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
