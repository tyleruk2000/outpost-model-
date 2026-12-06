"""Own-Qwen admission records and the shared prior-job guard (Patch B).

Real TrainingWorker, ExamplesService, pending tickets and heavy prepare leases on
temporary folders. No process is launched and no model file is opened.
"""
from contextlib import contextmanager
import json
import os
import threading
from uuid import uuid4

import pytest

from modellab.errors import LabError
from modellab.events import EventBus
from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_constructor as contracts
from modellab.fine_tuning.qwen_contracts import ImportRequest, canonical, digest
from modellab.fine_tuning.qwen_data import ExamplesService
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning.chat_ownership import assert_jobs_settled
from test_qwen_examples_constructor_binding import source_rows
from test_qwen_examples_constructor_contract import request, operation as pure_operation


@pytest.fixture
def service(tmp_path):
    worker = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    s = ExamplesService(worker)
    yield s
    try:
        worker.shutdown(timeout=0.01)
    except RuntimeError:
        assert getattr(s, 'expected_unsettled', False)


def refused(data_dir):
    with pytest.raises(LabError) as caught:
        assert_jobs_settled(data_dir)
    assert caught.value.code == 'chat_ownership_unresolved'


@contextmanager
def queued(service):
    """A published operation with its live pending ticket, as the job service makes it."""
    info = service.import_bytes(b'\n'.join(canonical(r) for r in source_rows()),
        ImportRequest(display_name='Authored', reviewed=True, confirm_private=True, operation_id=str(uuid4())))
    operation_id = str(uuid4()); reader_id = str(uuid4())
    with service.read(info.examples_id, info.revision, confirm_private=True, operation_id=reader_id) as owned:
        req = request()
        req.update(operation_id=operation_id, reader_operation_id=reader_id, examples_id=info.examples_id,
                   examples_revision=info.revision, permission_revision=info.permission_revision)
        req['inputs'] = contracts.input_bindings(owned, operation_id)
        revision = contracts.request_revision(req)
        ticket = service.worker.pending_job_custody(operation_id=operation_id, kind='prepare',
                                                    job_id=req['job_id'], request_digest=revision)
        op = {**req, 'request_revision': revision, 'generation': ticket.generation}
        try:
            path = admission.publish_operation(service.data_dir, op)
            yield owned, ticket, op, path
        finally:
            ticket.seal_no_native()
            if ticket._lease is None or ticket._lease.finished.is_set():
                ticket.finish()


@contextmanager
def leased(service, owned, op):
    with service.worker.auxiliary_job(operation_id=op['operation_id'], kind='prepare', check_stop=lambda: None) as lease:
        binding = contracts.OperationBinding(lease, owned, op)
        yield binding
        lease.confirm_teardown()


def test_record_validators_are_exact_and_refuse_aliases():
    op = pure_operation()
    q = admission.queued_record(op)
    assert admission.validate_queued(json.loads(canonical(q)), op) == q
    for key, value in [('version', True), ('generation', 'd' * 32), ('issuer', 'other'), ('extra', 1)]:
        with pytest.raises(ValueError):
            admission.validate_queued({**q, key: value}, op)
    closed = admission.closed_record(op, q)
    admission.validate_closed(closed, op, q)
    with pytest.raises(ValueError):
        admission.validate_closed({**closed, 'queued_sha256': 'f' * 64}, op, q)
    witness = admission.witness_shape(op)
    record = admission.no_composite_record(op, q, closed, witness)
    admission.validate_no_composite(record, op, q, closed)
    for change in [dict(ever_registered=1), dict(generation='e' * 32), dict(registration_closed=1),
                   dict(issuer='modellab-qwen-prepare-admission-v1'), dict(record_identity_sha256='f' * 64)]:
        with pytest.raises(ValueError):
            admission.validate_no_composite({**record, 'witness': {**witness, **change}}, op, q, closed)


def test_queued_operation_is_the_only_no_owner_state_and_admits_the_heavy_lease(service):
    with queued(service) as (owned, ticket, op, path):
        assert {p.name for p in path.iterdir()} == {'operation.json', 'queued.json'}
        assert not [p for p in path.parent.iterdir() if p.name.startswith('.')]
        assert_jobs_settled(service.data_dir)
        # The shared guard runs before the heavy lease yields; queued passes.
        with leased(service, owned, op) as binding:
            assert binding.ticket is ticket


@pytest.mark.parametrize('debris', ['file', 'directory', 'staging', 'non-uuid'])
def test_unknown_entries_refuse(service, debris):
    with queued(service) as (owned, ticket, op, path):
        if debris == 'file':
            (path / 'outside-sentinel').write_bytes(b'x')
        elif debris == 'directory':
            (path / ('qwen-worker-' + 'a' * 32)).mkdir(mode=0o700)
        elif debris == 'staging':
            (path.parent / ('.staging-' + 'a' * 32)).mkdir(mode=0o700)
        else:
            (path.parent / 'notes').mkdir(mode=0o700)
        refused(service.data_dir)


def test_closed_admission_without_owner_receipt_blocks_every_heavy_lease(service):
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            assert (path / 'admission-closed.json').is_file()
            refused(service.data_dir)
            admission.retire_admission(record)
        refused(service.data_dir)
        # Another heavy job is refused by the same guard before its lease yields.
        other = str(uuid4())
        with pytest.raises(LabError):
            with service.worker.auxiliary_job(operation_id=other, kind='prepare', check_stop=lambda: None):
                pass
        service.expected_unsettled = False


def test_real_sealed_witness_settles_a_closed_admission_without_composite(service):
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            admission.retire_admission(record)
            witness = ticket.seal_no_native()
            receipt = admission.publish_no_composite(binding, witness)
            assert receipt['witness']['generation'] == ticket.generation
        assert_jobs_settled(service.data_dir)
        assert admission.inspect_operation(path, _budget()) == 'settled_without_composite'


def test_witness_cannot_be_issued_after_a_composite_registration(service):
    from modellab.fine_tuning.qwen_custody import create_owner, OwnerRegistry, PreparationClock
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            composite = create_owner(binding, OwnerRegistry(), PreparationClock())
            assert ticket.seal_no_native() is None
            refused(service.data_dir)  # claim without terminal
            composite.finish('failed')
            admission.retire_admission(record)
        assert_jobs_settled(service.data_dir)
        assert admission.inspect_operation(path, _budget()) == 'composite'


def test_fabricated_zero_owner_receipt_refuses(service):
    from modellab.fine_tuning.qwen_ledger_io import LedgerFiles
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            admission.retire_admission(record)
            with LedgerFiles(path, op) as store:
                q = store.read('queued.json'); c = store.read('admission-closed.json')
                fake = admission.no_composite_record(op, q, c, admission.witness_shape(op))
                fake['witness'] = {**fake['witness'], 'generation': 'f' * 32}
                store.write('no-composite-terminal.json', fake)
            refused(service.data_dir)


def test_zero_owner_receipt_cannot_coexist_with_a_claim(service):
    from modellab.fine_tuning.qwen_custody import create_owner, OwnerRegistry, PreparationClock
    from modellab.fine_tuning.qwen_ledger_io import LedgerFiles
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            composite = create_owner(binding, OwnerRegistry(), PreparationClock())
            composite.finish('failed')
            admission.retire_admission(record)
            with LedgerFiles(path, op) as store:
                q = store.read('queued.json'); c = store.read('admission-closed.json')
                store.write('no-composite-terminal.json',
                            admission.no_composite_record(op, q, c, admission.witness_shape(op)))
        refused(service.data_dir)


def test_operation_bytes_and_links_are_checked(service):
    with queued(service) as (owned, ticket, op, path):
        os.chmod(path / 'queued.json', 0o600)
        refused(service.data_dir)
        os.chmod(path / 'queued.json', 0o400)
        assert_jobs_settled(service.data_dir)
        os.link(path / 'queued.json', path.parent / 'second-link')
        refused(service.data_dir)


def test_symlinked_operation_or_root_refuses(service, tmp_path):
    with queued(service) as (owned, ticket, op, path):
        moved = tmp_path / 'elsewhere'
        os.rename(path, moved)
        os.symlink(moved, path, target_is_directory=True)
        refused(service.data_dir)


def test_guard_budget_is_shared_with_other_layouts(service, monkeypatch):
    from modellab.tuning import chat_ownership
    with queued(service) as (owned, ticket, op, path):
        assert_jobs_settled(service.data_dir)
        jobs = service.data_dir / 'chat-tuning-jobs'
        jobs.mkdir()
        (jobs / 'outside-sentinel').write_bytes(b'x')
        # Two entries in the operation directory plus the root entry and the
        # chat-tuning sentinel: a budget of three entries is exceeded only by
        # the sum across layouts.
        monkeypatch.setattr(chat_ownership, 'MAX_ENTRIES', 3)
        refused(service.data_dir)
        monkeypatch.setattr(chat_ownership, 'MAX_ENTRIES', 4)
        assert_jobs_settled(service.data_dir)


def test_composite_cannot_be_claimed_before_the_admission_closes(service):
    from modellab.fine_tuning.qwen_custody import create_owner, OwnerRegistry, PreparationClock, CleanupUnconfirmed
    service.expected_unsettled = True
    with pytest.raises(RuntimeError):
        with queued(service) as (owned, ticket, op, path):
            with leased(service, owned, op) as binding:
                # The registered owner stays retained: its claim was refused and
                # no registration-failure record fits a queued-only inventory.
                with pytest.raises(CleanupUnconfirmed):
                    create_owner(binding, OwnerRegistry(), PreparationClock())
    # Nothing beyond the queued records was written, so the durable state is
    # still queued; the retained live lease keeps the worker busy instead.
    assert service.worker.work_status()[2]


def test_admission_hook_refuses_without_registration(service):
    from modellab.fine_tuning.qwen_custody import create_owner, OwnerRegistry, PreparationClock
    from modellab.fine_tuning import qwen_process as p
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            admission.retire_admission(record)
            composite = create_owner(binding, OwnerRegistry(), PreparationClock())
            child = composite.begin_child('prepare-train')
            native = p.NativeOwner.__new__(p.NativeOwner)
            child.retain_native(native)
            native.child = child
            # No admission registered: refused, however complete the objects are.
            with pytest.raises(ValueError):
                admission.check_registered_preparation(binding, composite, native)
            native.constructing = False; native.closed = True; native.cleanup_failed = False
            native.backend = None; native.files = None; native.execution = None
            child.finish_without_launch(); composite.finish('failed')


def test_admission_hook_needs_the_registered_job_thread(service):
    from modellab.fine_tuning.qwen_custody import create_owner, OwnerRegistry, PreparationClock
    from modellab.fine_tuning import qwen_process as p
    with queued(service) as (owned, ticket, op, path):
        with leased(service, owned, op) as binding:
            record = admission.close_admission(binding)
            composite = create_owner(binding, OwnerRegistry(), PreparationClock())
            child = composite.begin_child('prepare-train')
            native = p.NativeOwner.__new__(p.NativeOwner)
            child.retain_native(native)
            native.child = child
            admission.check_registered_preparation(binding, composite, native)
            errors = []
            def elsewhere():
                try:
                    admission.check_registered_preparation(binding, composite, native)
                except ValueError as error:
                    errors.append(error)
            thread = threading.Thread(target=elsewhere); thread.start(); thread.join()
            assert len(errors) == 1
            native.constructing = False; native.closed = True; native.cleanup_failed = False
            native.backend = None; native.files = None; native.execution = None
            child.finish_without_launch(); composite.finish('failed')
            admission.retire_admission(record)
            with pytest.raises(ValueError):
                admission.check_registered_preparation(binding, composite, native)
        assert_jobs_settled(service.data_dir)


def _budget():
    from modellab.tuning.chat_ownership import _Budget
    return _Budget()
