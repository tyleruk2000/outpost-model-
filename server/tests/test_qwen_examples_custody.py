"""Concrete registered custody and durable no-launch paths; no native process."""
import importlib
from contextlib import contextmanager
from uuid import uuid4
import pytest
from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.fine_tuning.qwen_data import ExamplesService
from modellab.fine_tuning.qwen_contracts import ImportRequest,canonical,digest
from modellab.fine_tuning import qwen_constructor as contracts
from test_qwen_examples_constructor_binding import source_rows
from test_qwen_examples_constructor_contract import request


def api():
    try:return importlib.import_module('modellab.fine_tuning.qwen_custody')
    except ModuleNotFoundError:pytest.fail('actual composite custody missing')


@pytest.fixture
def service(tmp_path):
    worker=TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path));s=ExamplesService(worker)
    yield s
    try:worker.shutdown(timeout=0.01)
    except RuntimeError:
        assert getattr(s,'expected_unsettled',False)
        assert worker.work_status()[2]


@contextmanager
def bound(service):
    m=api();clock=m.PreparationClock()
    info=service.import_bytes(b'\n'.join(canonical(r) for r in source_rows()),
        ImportRequest(display_name='Authored',reviewed=True,confirm_private=True,operation_id=str(uuid4())))
    operation_id=str(uuid4());reader_id=str(uuid4())
    with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=reader_id) as owned:
        req=request();req.update(operation_id=operation_id,reader_operation_id=reader_id,examples_id=info.examples_id,
                                 examples_revision=info.revision,permission_revision=info.permission_revision)
        req['inputs']=contracts.input_bindings(owned,operation_id)
        ticket=service.worker.pending_job_custody(operation_id=operation_id,kind='prepare',job_id=req['job_id'],request_digest=digest(req))
        op={**req,'request_revision':digest(req),'generation':ticket.generation}
        # The job service's own order: queued records published with the
        # ticket, then the admission closed under the heavy lease.
        from modellab.fine_tuning import qwen_admission
        root=qwen_admission.publish_operation(service.data_dir,op)
        primary=None
        try:
            with service.worker.auxiliary_job(operation_id=operation_id,kind='prepare',check_stop=lambda:None) as lease:
                try:
                    binding=contracts.OperationBinding(lease,owned,op)
                    admitted=qwen_admission.close_admission(binding)
                    try:yield binding,root,clock
                    finally:qwen_admission.retire_admission(admitted)
                    lease.confirm_teardown()
                except BaseException as error:
                    primary=error
                    raise
        except BaseException:
            # An expected unconfirmed-lease cleanup error must never mask a
            # failed assertion from the actual test body.
            if primary is not None:raise primary
            raise
        finally:
            ticket.seal_no_native()
            if ticket._lease is not None and ticket._lease.finished.is_set():ticket.finish()


def test_owner_is_registered_and_strongly_retained_before_constructor(service,monkeypatch):
    m=api();registry=m.OwnerRegistry();original=m.CompositeOwner.__init__
    def inspect(self,binding,registry,clock):
        assert registry.get(binding.operation['operation_id']) is self
        assert any(owner is self for owner,_ in binding.lease._owners)
        assert not self.settled()
        original(self,binding,registry,clock)
    monkeypatch.setattr(m.CompositeOwner,'__init__',inspect)
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        assert not owner.settled()
        owner.finish('failed')
        assert owner.settled() and registry.get(binding.operation['operation_id']) is owner
        from modellab.fine_tuning.qwen_ledger_io import read_ledger
        assert read_ledger(root,binding.operation)['roles_settled']==0
        registry.retire(owner)


def test_known_failure_before_claim_writes_registration_failure(service,monkeypatch):
    m=api();registry=m.OwnerRegistry()
    from modellab.fine_tuning.qwen_ledger_io import LedgerFiles,read_ledger
    original=LedgerFiles.write
    def fail_claim(self,name,value,**kwargs):
        if name=='composite.json':raise OSError('injected before claim')
        return original(self,name,value,**kwargs)
    monkeypatch.setattr(LedgerFiles,'write',fail_claim)
    with bound(service) as (binding,root,clock):
        with pytest.raises(OSError):m.create_owner(binding,registry,clock)
        owner=registry.get(binding.operation['operation_id'])
        assert owner.settled()
        assert read_ledger(root,binding.operation)['outcome']=='failed'
        assert (root/'registration-failure.json').is_file()


def test_no_launch_child_terminal_is_durable_and_second_role_cannot_follow_failure(service):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        with pytest.raises(ValueError):owner.begin_child('prepare-heldout')
        child=owner.begin_child('prepare-train')
        assert owner.children[0] is child and child.folder is not None
        with pytest.raises(ValueError):owner.begin_child('prepare-heldout')
        child.finish_without_launch()
        assert child.settled() and (root/'prepare-train-terminal.json').is_file()
        with pytest.raises(ValueError):owner.begin_child('prepare-heldout')
        owner.finish('failed');assert owner.settled()


def test_launch_marker_without_returned_process_never_proves_teardown(service,monkeypatch):
    m=api();registry=m.OwnerRegistry();service.expected_unsettled=True
    owner=None
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            owner=m.create_owner(binding,registry,clock);child=owner.begin_child('prepare-train')
            import os,stat
            events=[];original_fsync=os.fsync
            def sync(fd):
                events.append('file' if stat.S_ISREG(os.fstat(fd).st_mode) else 'directory')
                return original_fsync(fd)
            with monkeypatch.context() as patch:
                patch.setattr(os,'fsync',sync)
                child.mark_launch_attempted('a'*64,'b'*64,False)
            assert events==['file','directory']
            assert (root/'prepare-train-launch.json').is_file()
            with pytest.raises(RuntimeError):child.finish_without_launch()
            with pytest.raises(RuntimeError):owner.finish('failed')
            assert not owner.settled() and owner.children[0] is child
    # Test-only closure of known metadata handles. No child was actually spawned;
    # owner remains unconfirmed and must not release the real lease.
    if owner is not None:
        for child in owner.children:
            child.store.close()
            if child.folder is not None:child.folder.close()
        owner.store.close();owner.authority.close()


def test_final_authority_survives_reader_close_and_still_detects_revocation(service):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        binding.examples.close();binding.reader_scope.close()
        owner.authority.recheck()
        service.revoke(binding.operation['examples_id'])
        with pytest.raises(PermissionError):owner.authority.recheck()
        owner.finish('stopped');assert owner.settled()


def test_deadline_is_shared_and_never_reset_by_child_admission(service,monkeypatch):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        monkeypatch.setattr(m.time,'monotonic',lambda:clock.deadline+0.1)
        with pytest.raises(TimeoutError):owner.begin_child('prepare-train')
        owner.finish('stopped');assert owner.settled()


def test_failed_binding_publication_cannot_reach_launch_or_terminal(service,monkeypatch):
    m=api();registry=m.OwnerRegistry();service.expected_unsettled=True;owner=None
    from modellab.fine_tuning.qwen_ledger_io import LedgerFiles
    original=LedgerFiles.write
    def fail(self,name,value,**kwargs):
        if name=='prepare-train-binding.json':raise OSError('binding not published')
        return original(self,name,value,**kwargs)
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            owner=m.create_owner(binding,registry,clock)
            with monkeypatch.context() as patch:
                patch.setattr(LedgerFiles,'write',fail)
                with pytest.raises(OSError):owner.begin_child('prepare-train')
            child=owner.children[0]
            with pytest.raises((ValueError,RuntimeError)):child.mark_launch_attempted('a'*64,'b'*64,False)
            with pytest.raises(RuntimeError):child.finish_without_launch()
            assert not child.settled()
    if owner is not None:
        for child in owner.children:
            child.store.close()
            if child.folder is not None:child.folder.close()
        owner.store.close();owner.authority.close()


def test_ever_retained_native_owner_cannot_be_erased_to_claim_no_launch(service):
    m=api();registry=m.OwnerRegistry();service.expected_unsettled=True;owner=None
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            owner=m.create_owner(binding,registry,clock);child=owner.begin_child('prepare-train')
            sentinel=object();child.retain_native(sentinel);child.native=None
            with pytest.raises(RuntimeError):child.finish_without_launch()
            assert sentinel in child.native_owners and not child.settled()
    if owner is not None:
        for child in owner.children:
            child.store.close()
            if child.folder is not None:child.folder.close()
        owner.store.close();owner.authority.close()


def test_file_constructor_failure_keeps_actual_object_until_confirmed_close(service):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock);child=owner.begin_child('prepare-train')
        with pytest.raises(FileNotFoundError):child.prepare_files()
        assert len(child.files)==1 and child.files[0].closed
        child.finish_without_launch();owner.finish('failed')
        assert owner.settled()


def test_final_authority_callback_revocation_is_checked_before_success(service):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        owner.authority.stop=lambda:service.revoke(binding.operation['examples_id'])
        with pytest.raises(PermissionError):owner.authority.recheck()
        owner.finish('stopped');assert owner.settled()


def test_composite_cannot_settle_or_retry_after_uncertain_final_authority_close(service,monkeypatch):
    import os
    m=api();registry=m.OwnerRegistry();service.expected_unsettled=True;owner=None;target=None
    original=os.close
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            owner=m.create_owner(binding,registry,clock);target=owner.authority.pins['permission.json'][0]
            def uncertain(fd):
                original(fd)
                if fd==target:raise OSError('unknown final close')
            with monkeypatch.context() as patch:
                patch.setattr(os,'close',uncertain)
                with pytest.raises(OSError):owner.finish('failed')
            replacement=os.open(root/'operation.json',os.O_RDONLY)
            if replacement!=target:os.dup2(replacement,target);original(replacement)
            with pytest.raises(RuntimeError):owner.finish('failed')
            os.fstat(target);assert not owner.settled() and registry.get(binding.operation['operation_id']) is owner
    if target is not None:original(target)
    if owner is not None:owner.store.close()
