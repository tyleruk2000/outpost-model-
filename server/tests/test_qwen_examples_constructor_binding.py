"""Concrete scheduler/reader binding, without constructing a native worker."""
import importlib
import json
from uuid import uuid4
import pytest
from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.fine_tuning.qwen_contracts import ImportRequest,canonical,digest
from modellab.fine_tuning.qwen_data import ExamplesService
from test_qwen_examples_constructor_contract import request


def api():
    module=importlib.import_module('modellab.fine_tuning.qwen_constructor')
    if not hasattr(module,'OperationBinding'):pytest.fail('concrete binding missing')
    return module


def source_rows():
    return [dict(id=f'case-{i}',family=f'family-{i}',split=split,system='Use the passage.',
                 passages=[dict(marker='1',text=f'Passage number {i}.')],question=f'Question {i}?',reference=f'Answer {i}.')
            for i,split in enumerate(('train','validation','final'))]


@pytest.fixture
def service(tmp_path):
    worker=TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path));service=ExamplesService(worker)
    yield service
    worker.shutdown()


def test_binding_uses_actual_distinct_reader_and_pending_generation(service):
    m=api();raw=b'\n'.join(canonical(r) for r in source_rows())
    info=service.import_bytes(raw,ImportRequest(display_name='Authored',reviewed=True,confirm_private=True,operation_id=str(uuid4())))
    operation_id=str(uuid4());reader_id=str(uuid4())
    with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=reader_id) as owned:
        req=request();req.update(operation_id=operation_id,reader_operation_id=reader_id,examples_id=info.examples_id,
                                 examples_revision=info.revision,permission_revision=info.permission_revision)
        req['inputs']=m.input_bindings(owned,operation_id)
        ticket=service.worker.pending_job_custody(operation_id=operation_id,kind='prepare',job_id=req['job_id'],request_digest=digest(req))
        op={**req,'request_revision':digest(req),'generation':ticket.generation}
        try:
            with service.worker.auxiliary_job(operation_id=operation_id,kind='prepare',check_stop=lambda:None) as lease:
                binding=m.OperationBinding(lease,owned,op)
                binding.recheck()
                assert binding.operation_revision==digest(op)
                for bad in ({**op,'generation':'f'*32},{**op,'effective_private':False}):
                    with pytest.raises(ValueError):m.OperationBinding(lease,owned,bad)
                service.revoke(info.examples_id)
                with pytest.raises(PermissionError):binding.recheck()
                lease.confirm_teardown()
        finally:
            ticket.seal_no_native();ticket.finish()


def test_structural_dictionary_cannot_substitute_a_real_lease(service):
    m=api()
    with pytest.raises((TypeError,ValueError)):m.OperationBinding({},None,{})


def test_final_scope_callback_revocation_cannot_pass_binding(service,monkeypatch):
    m=api();raw=b'\n'.join(canonical(r) for r in source_rows())
    info=service.import_bytes(raw,ImportRequest(display_name='Authored',reviewed=True,confirm_private=True,operation_id=str(uuid4())))
    operation_id=str(uuid4());reader_id=str(uuid4())
    with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=reader_id) as owned:
        req=request();req.update(operation_id=operation_id,reader_operation_id=reader_id,examples_id=info.examples_id,
                                 examples_revision=info.revision,permission_revision=info.permission_revision)
        req['inputs']=m.input_bindings(owned,operation_id)
        ticket=service.worker.pending_job_custody(operation_id=operation_id,kind='prepare',job_id=req['job_id'],request_digest=digest(req))
        op={**req,'request_revision':digest(req),'generation':ticket.generation}
        try:
            with service.worker.auxiliary_job(operation_id=operation_id,kind='prepare',check_stop=lambda:None) as lease:
                try:
                    binding=m.OperationBinding(lease,owned,op)
                    phase={'inputs_done':False,'armed':False}
                    original_inputs=m.input_bindings;original_recheck=owned.recheck
                    def inputs(*args,**kwargs):
                        result=original_inputs(*args,**kwargs);phase['inputs_done']=True;return result
                    def recheck():
                        original_recheck()
                        if phase['inputs_done']:phase['armed']=True
                    def stop():
                        if phase['armed']:
                            phase['armed']=False;service.revoke(info.examples_id)
                    monkeypatch.setattr(m,'input_bindings',inputs)
                    monkeypatch.setattr(owned,'recheck',recheck)
                    monkeypatch.setattr(owned.access.scope,'stop',stop)
                    with pytest.raises(PermissionError):binding.recheck()
                finally:lease.confirm_teardown()
        finally:ticket.seal_no_native();ticket.finish()
