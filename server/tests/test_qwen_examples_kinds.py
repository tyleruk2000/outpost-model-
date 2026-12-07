"""Own-Qwen operation kinds beyond preparation: training and held-back evaluation.

The locked launch contract, constructor ledger, admission records, scheduler
tickets and the shared prior-job guard admit the new kinds with their own roles
and work folders. Preparation records keep their exact earlier shapes. No
process is launched and no model file is opened.
"""
import copy
import json
import os
from uuid import uuid4

import pytest

from modellab.errors import LabError
from modellab.events import EventBus
from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_constructor as contracts
from modellab.fine_tuning.qwen_contracts import digest
from modellab.fine_tuning.qwen_launch import LaunchDescription
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning.chat_ownership import assert_jobs_settled
import test_qwen_examples_constructor_contract as base

D = 'a' * 64


def request(kind):
    roles = list(contracts.KINDS[kind]['roles'])
    req = base.request()
    req.update(kind=kind, expected_roles=roles,
               inputs={role: dict(input_sha256=D, input_receipt_sha256=D) for role in roles})
    return req


def operation(kind):
    req = request(kind)
    return {**req, 'request_revision': digest(req), 'generation': base.GEN}


def claim(op):
    return dict(base.claim(op), kind=op['kind'], expected_roles=list(op['expected_roles']),
                inputs=copy.deepcopy(op['inputs']))


def complete(kind):
    op = operation(kind); cl = claim(op); records = {'composite.json': cl}; children = {}; roles = []
    for ordinal, role in enumerate(contracts.KINDS[kind]['roles']):
        added, child, supervisor = base.complete_one(op, cl, role, ordinal)
        plan = base.launch_plan(op, added[f'{role}-binding.json'], role)
        plan.update(reads_weights=True, weights_verified=True)
        added[f'{role}-launch.json'].update(plan_revision=digest(plan), weights_verified=True)
        supervisor.update(kind=kind, plan_revision=digest(plan))
        added[f'{role}-terminal.json']['supervisor_sha256'] = digest(supervisor)
        records.update(added)
        children[child['name']] = dict(identity=child, supervisor=supervisor, plan=plan)
        roles.append(dict(role=role, outcome='settled', terminal_sha256=digest(added[f'{role}-terminal.json'])))
    records['composite-terminal.json'] = base.terminal(op, cl, roles, 'completed')
    return op, records, children


def test_kind_table_names_roles_folders_and_tickets():
    assert contracts.KINDS['qwen_examples_prepare'] == dict(
        roles=('prepare-train', 'prepare-heldout'), root='qwen-prepare-work', ticket='prepare')
    assert contracts.KINDS['qwen_examples_train'] == dict(roles=('train',), root='qwen-train-work', ticket='train')
    assert contracts.KINDS['qwen_examples_evaluate'] == dict(
        roles=('evaluate-base', 'evaluate-tuned'), root='qwen-evaluate-work', ticket='compare')
    # Preparation's constants are unchanged.
    assert contracts.KIND == 'qwen_examples_prepare' and contracts.ROLES == ('prepare-train', 'prepare-heldout')


@pytest.mark.parametrize('kind', ['qwen_examples_train', 'qwen_examples_evaluate'])
def test_new_kinds_validate_with_their_own_roles_only(kind):
    op = operation(kind)
    assert contracts.validate_operation(op) == op
    for roles in (list(contracts.ROLES), [], ['train', 'evaluate-base']):
        bad = request(kind); bad['expected_roles'] = roles
        bad['inputs'] = {r: dict(input_sha256=D, input_receipt_sha256=D) for r in roles}
        with pytest.raises(ValueError):
            contracts.validate_request(bad)
    with pytest.raises(ValueError):
        contracts.validate_request({**request(kind), 'kind': 'qwen_examples_export'})


@pytest.mark.parametrize('kind', ['qwen_examples_train', 'qwen_examples_evaluate'])
def test_complete_ledgers_of_new_kinds_validate(kind):
    op, records, children = complete(kind)
    result = contracts.validate_ledger(op, records, children)
    assert result['outcome'] == 'completed'
    assert result['roles_settled'] == len(contracts.KINDS[kind]['roles'])


def test_training_ledger_refuses_a_plan_that_did_not_verify_the_weights():
    op, records, children = complete('qwen_examples_train')
    name = next(iter(children))
    children[name]['plan'].update(reads_weights=True, weights_verified=False)
    with pytest.raises(ValueError):
        contracts.validate_ledger(op, records, children)


def test_a_supervisor_receipt_of_another_kind_refuses():
    op, records, children = complete('qwen_examples_train')
    name = next(iter(children))
    children[name]['supervisor']['kind'] = 'qwen_examples_prepare'
    with pytest.raises(ValueError):
        contracts.validate_ledger(op, records, children)


def test_launch_roles_beyond_preparation_must_read_verified_weights():
    op = operation('qwen_examples_train'); cl = claim(op)
    added, _, _ = base.complete_one(op, cl, 'train', 0)
    plan = base.launch_plan(op, added['train-binding.json'], 'train')
    for role in ('train', 'evaluate-base', 'evaluate-tuned'):
        with pytest.raises(ValueError):
            LaunchDescription.from_record({**plan, 'role': role})
        LaunchDescription.from_record({**plan, 'role': role, 'reads_weights': True, 'weights_verified': True})
    for role in ('export', 'prepare', 'evaluate'):
        with pytest.raises(ValueError):
            LaunchDescription.from_record({**plan, 'role': role, 'reads_weights': True, 'weights_verified': True})
    LaunchDescription.from_record({**plan, 'role': 'prepare-train'})


def test_admission_records_are_named_by_kind_and_preparation_keeps_its_names():
    prep = base.operation()
    assert admission.queued_record(prep)['kind'] == 'qwen_examples_prepare_queued'
    assert admission.witness_shape(prep)['kind'] == 'prepare'
    train = operation('qwen_examples_train')
    q = admission.queued_record(train)
    assert q['kind'] == 'qwen_examples_train_queued'
    closed = admission.closed_record(train, q)
    assert closed['kind'] == 'qwen_examples_train_admission_closed'
    assert admission.witness_shape(train)['kind'] == 'train'
    assert admission.witness_shape(operation('qwen_examples_evaluate'))['kind'] == 'compare'
    with pytest.raises(ValueError):
        admission.validate_queued(admission.queued_record(prep), train)
    assert admission.root_name(train) == 'qwen-train-work'
    assert admission.ROOTS == ('qwen-prepare-work', 'qwen-train-work', 'qwen-evaluate-work')


@pytest.fixture
def worker(tmp_path):
    w = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    yield w
    w.shutdown(timeout=0.01)


def refused(data_dir):
    with pytest.raises(LabError) as caught:
        assert_jobs_settled(data_dir)
    assert caught.value.code == 'chat_ownership_unresolved'


def published(worker, kind):
    req = request(kind); req['operation_id'] = str(uuid4()); req['reader_operation_id'] = str(uuid4())
    revision = contracts.request_revision(req)
    ticket = worker.pending_job_custody(operation_id=req['operation_id'], kind=contracts.KINDS[kind]['ticket'],
                                        job_id=req['job_id'], request_digest=revision)
    op = {**req, 'request_revision': revision, 'generation': ticket.generation}
    return ticket, op, admission.publish_operation(worker.data_dir, op)


@pytest.mark.parametrize('kind', ['qwen_examples_train', 'qwen_examples_evaluate'])
def test_guard_walks_the_new_work_folders(worker, kind):
    ticket, op, path = published(worker, kind)
    try:
        assert path.parent.name == contracts.KINDS[kind]['root']
        assert_jobs_settled(worker.data_dir)
        # A closed admission with no owner receipt can hide a child: refuse.
        with admission._work_root(worker.data_dir, op) as root:
            from modellab.fine_tuning.qwen_ledger_io import LedgerFiles
            with LedgerFiles(root.path / op['operation_id'], op) as store:
                store.write(admission.CLOSED, admission.closed_record(op, store.read(admission.QUEUED)))
        refused(worker.data_dir)
    finally:
        ticket.seal_no_native(); ticket.finish()


def test_an_operation_in_another_kinds_folder_refuses(worker):
    ticket, op, path = published(worker, 'qwen_examples_train')
    try:
        target = path.parent.parent / 'qwen-evaluate-work'
        target.mkdir(mode=0o700)
        os.rename(path, target / path.name)
        refused(worker.data_dir)
    finally:
        ticket.seal_no_native(); ticket.finish()


def test_scheduler_admits_training_and_export_kinds(worker):
    op_id = str(uuid4())
    ticket = worker.pending_job_custody(operation_id=op_id, kind='train', job_id='job_' + 'd' * 32,
                                        request_digest=D)
    try:
        with worker.auxiliary_job(operation_id=op_id, kind='train', check_stop=lambda: None) as lease:
            assert lease.heavy is True and ticket.matches_lease(lease)
            lease.confirm_teardown()
    finally:
        ticket.seal_no_native(); ticket.finish()
    with worker.auxiliary_job(operation_id=str(uuid4()), kind='export', check_stop=lambda: None) as lease:
        assert lease.heavy is True
        lease.confirm_teardown()
    with pytest.raises(ValueError):
        with worker.auxiliary_job(operation_id=str(uuid4()), kind='evaluate', check_stop=lambda: None):
            pass


def _export_job(data_dir, name, receipt):
    folder = data_dir / 'chat-export-jobs' / name
    folder.mkdir(parents=True)
    if receipt is not None:
        (folder / 'supervisor.json').write_text(json.dumps(receipt))
    return folder


def test_guard_counts_export_jobs(tmp_path):
    _export_job(tmp_path, 'export-' + 'a' * 32, dict(child_exit_confirmed=True, return_code=0))
    assert_jobs_settled(tmp_path)
    _export_job(tmp_path, 'export-' + 'b' * 32, None)
    refused(tmp_path)


@pytest.mark.parametrize('receipt', [dict(child_exit_confirmed=False, return_code=None), dict(return_code=0)])
def test_export_job_without_confirmed_exit_refuses(tmp_path, receipt):
    _export_job(tmp_path, 'export-' + 'c' * 32, receipt)
    refused(tmp_path)


def test_unexpected_export_entry_refuses(tmp_path):
    _export_job(tmp_path, 'notes', dict(child_exit_confirmed=True, return_code=0))
    refused(tmp_path)
