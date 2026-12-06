"""Crash debris that provably never had an owner is reconciled (review S3).

Each shape is made exactly as a crash at that step would leave it, on a real
TrainingWorker with real tickets and leases in a temporary folder. Nothing is
launched. Anything else stays refused.
"""
import json
import os
from uuid import uuid4

import pytest

from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_archive as archive
from modellab.tuning.chat_ownership import assert_jobs_settled
from test_qwen_examples_admission import service, queued, leased, refused  # noqa: F401
from test_qwen_examples_jobs import jobs, submit, idle


def reconcile(service):
    return archive.reconcile(service.worker)


def test_unpublished_staging_folder_is_removed(service):
    root = service.data_dir / 'qwen-prepare-work'
    with queued(service):
        pass
    staging = root / ('.staging-' + 'a' * 32)
    staging.mkdir(mode=0o700)
    for name in ('operation.json', '.ledger-' + 'b' * 32):
        (staging / name).write_bytes(b'{}')
        (staging / name).chmod(0o400)
    refused(service.data_dir)
    assert reconcile(service) == [('.staging-' + 'a' * 32, 'removed_staging')]
    assert not staging.exists()
    assert_jobs_settled(service.data_dir)


def test_a_staging_folder_being_written_is_left_alone(service, monkeypatch):
    root = service.data_dir / 'qwen-prepare-work'
    with queued(service):
        pass
    name = '.staging-' + 'a' * 32
    (root / name).mkdir(mode=0o700)
    monkeypatch.setattr(admission, '_STAGING', {name})
    assert reconcile(service) == []
    assert (root / name).is_dir()


@pytest.mark.parametrize('extra', ['directory', 'unknown-file', 'link'])
def test_staging_folder_with_anything_else_stays_refused(service, extra):
    root = service.data_dir / 'qwen-prepare-work'
    with queued(service):
        pass
    staging = root / ('.staging-' + 'a' * 32)
    staging.mkdir(mode=0o700)
    if extra == 'directory':
        (staging / 'sub').mkdir(mode=0o700)
    elif extra == 'unknown-file':
        (staging / 'notes').write_bytes(b'x')
    else:
        (staging / 'operation.json').symlink_to('/etc/hosts')
    assert reconcile(service) == []
    assert staging.exists()
    refused(service.data_dir)


def test_temporary_record_beside_a_queued_operation_is_removed(service):
    with queued(service) as (owned, ticket, op, path):
        temporary = path / ('.ledger-' + 'c' * 32)
        temporary.write_bytes(b'{"partial"')
        temporary.chmod(0o400)
        refused(service.data_dir)
        assert reconcile(service) == [(op['operation_id'], 'removed_temporary')]
        assert {p.name for p in path.iterdir()} == {'operation.json', 'queued.json'}
        assert_jobs_settled(service.data_dir)


def test_closed_admission_without_a_claim_is_recorded_as_reconciled(service):
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            # A crash here: the composite claim never became durable.
            (path / ('.ledger-' + 'd' * 32)).write_bytes(b'{"version":1')
            admission.retire_admission(record)
        refused(service.data_dir)
        assert reconcile(service) == [(op['operation_id'], 'removed_temporary'),
                                      (op['operation_id'], 'reconciled_without_composite')]
        names = {p.name for p in path.iterdir()}
        assert names == {'operation.json', 'queued.json', 'admission-closed.json',
                         'reconciled-without-composite.json'}
        value = json.loads((path / 'reconciled-without-composite.json').read_bytes())
        assert value['composite_registered'] is False and value['kind'] == 'qwen_examples_prepare_reconciled'
        assert_jobs_settled(service.data_dir)
        assert archive.archive_operation(service.data_dir, op['operation_id']) == 'reconciled'


def test_a_durable_claim_is_never_reconciled(service):
    from modellab.fine_tuning.qwen_ledger_io import LedgerFiles
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            with LedgerFiles(path, op) as store:
                store.write('composite.json', {'claimed': True})
            (path / ('.ledger-' + 'e' * 32)).write_bytes(b'{}')
            admission.retire_admission(record)
        assert reconcile(service) == []
        assert (path / ('.ledger-' + 'e' * 32)).exists()
        refused(service.data_dir)


def test_nothing_is_reconciled_while_a_heavy_lease_is_held(service):
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            assert reconcile(service) is None
            admission.retire_admission(record)
        assert reconcile(service) == [(op['operation_id'], 'reconciled_without_composite')]


def test_a_fabricated_reconciled_record_refuses(service):
    from modellab.fine_tuning.qwen_ledger_io import LedgerFiles
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            admission.retire_admission(record)
        with LedgerFiles(path, op) as store:
            queued_value = store.read('queued.json')
            closed = store.read('admission-closed.json')
            value = admission.reconciled_record(op, queued_value, closed)
            store.write('reconciled-without-composite.json', {**value, 'composite_registered': True})
        refused(service.data_dir)


def test_job_service_reconciles_before_admitting(tmp_path):
    from modellab.events import EventBus
    from modellab.fine_tuning.qwen_contracts import ImportRequest, canonical
    from modellab.fine_tuning.qwen_data import ExamplesService
    from modellab.training.runs import RunStore
    from modellab.training.worker import TrainingWorker
    from test_qwen_examples_constructor_binding import source_rows
    worker = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    examples = ExamplesService(worker)
    examples.info = examples.import_bytes(b'\n'.join(canonical(r) for r in source_rows()),
        ImportRequest(display_name='Authored', reviewed=True, confirm_private=True, operation_id=str(uuid4())))
    root = tmp_path / 'qwen-prepare-work'
    root.mkdir(mode=0o700)
    (root / ('.staging-' + 'f' * 32)).mkdir(mode=0o700)
    service = jobs(examples)
    job = submit(service, examples)
    assert job.done.wait(10) and job.status()['state'] == 'failed' and not job.retained
    assert (tmp_path / 'qwen-prepare-archive' / job.operation_id / 'composite-terminal.json').is_file()
    idle(examples)
    service.close(timeout=1)
    worker.shutdown(timeout=0.01)
