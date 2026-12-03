"""Run no-child evidence requires the actual scheduler generation's sealed ledger."""
import json
import threading
from contextlib import ExitStack
from types import SimpleNamespace
from uuid import uuid4
import pytest
from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.training.gpt2_ownership import Gpt2RunLease
from modellab.fine_tuning.gpt2_training import Gpt2Training
from modellab.errors import LabError
from modellab.tuning.chat_ownership import assert_jobs_settled

@pytest.fixture
def owned(tmp_path):
    worker=TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path))
    token=object();worker._starting='a'*12;worker._starting_token=token
    lease=Gpt2RunLease.claim(worker,'a'*12,token)
    run=Gpt2Training.__new__(Gpt2Training);lease.execution=run
    run.lease=lease;run.service=SimpleNamespace(data_dir=tmp_path);run.run=SimpleNamespace(id='a'*12)
    run.identity={'lineage_revision':'b'*64};run.operation_id=str(uuid4())
    run._stack=ExitStack();run._worker=None;run._closed=False
    run._open_operation();run._phase('running')
    return worker,lease,run

def test_preconstructor_failure_seals_publishes_then_allows_guard(owned):
    worker,lease,run=owned
    with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)
    run.close()
    receipt=json.loads((run.operation_path/'no-native-owner.json').read_text())
    assert receipt['record_kind']=='run' and receipt['ever_registered']==0
    assert json.loads((run.operation_path/'run.json').read_text())['phase']=='interrupted'
    assert_jobs_settled(worker.data_dir)
    with pytest.raises(RuntimeError):lease.register_owner(object(),lambda:True)
    lease.release()

def test_registered_constructor_even_before_popen_never_gets_receipt(owned):
    worker,lease,run=owned;lease.register_owner(object(),lambda:True)
    run.close()
    assert not (run.operation_path/'no-native-owner.json').exists()
    with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)

def test_zero_owner_receipt_failure_retains_generation_and_inputs(owned,monkeypatch):
    from modellab.fine_tuning import gpt2_run_no_native as proof
    worker,lease,run=owned;closed=[];run._stack.callback(lambda:closed.append(True))
    original=proof.publish_no_native_run
    monkeypatch.setattr(proof,'publish_no_native_run',lambda *a,**k:(_ for _ in ()).throw(OSError('disk')))
    with pytest.raises(OSError):run.close()
    assert worker._gpt2_lease is lease and not run._closed and not closed
    with pytest.raises(RuntimeError):lease.release()
    monkeypatch.setattr(proof,'publish_no_native_run',original);run.close();assert closed

def test_seal_and_registration_are_atomic(owned):
    _,lease,run=owned;gate=threading.Barrier(2);registered=[]
    def register():
        gate.wait()
        try:lease.register_owner(object(),lambda:True);registered.append(True)
        except RuntimeError:pass
    thread=threading.Thread(target=register);thread.start();gate.wait()
    witness=lease.seal_no_native();thread.join(2)
    assert not thread.is_alive() and bool(registered)!=(witness is not None)
    run.close()

@pytest.mark.parametrize('field,value',[('run_id','c'*12),('lineage_revision','c'*64),('operation_id','00000000-0000-4000-8000-000000000001')])
def test_receipt_does_not_authorise_other_run_identity(owned,field,value):
    worker,_,run=owned;run.close();path=run.operation_path/'run.json'
    record=json.loads(path.read_text());record[field]=value;path.unlink();path.write_text(json.dumps(record))
    with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)

def test_receipt_cannot_hide_any_child_even_terminal(owned):
    worker,_,run=owned;run.close()
    child=run.operation_path/('gpt2-worker-'+uuid4().hex);child.mkdir()
    (child/'supervisor.json').write_text(json.dumps({'child_exit_confirmed':True,'return_code':0}))
    with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)

def test_harmless_child_constructor_failure_never_becomes_zero_owner(owned):
    import subprocess,sys
    from modellab.fine_tuning.gpt2_assets import construct_owned
    worker,lease,run=owned;children=[]
    class Broken:
        def __init__(self,*,lease):
            self.job=run.operation_path/('gpt2-worker-'+uuid4().hex);self.job.mkdir()
            self.process=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read()'],stdin=subprocess.PIPE)
            children.append(self)
            raise ValueError('constructor failed after child')
        def abort(self):
            self.process.communicate(timeout=5)
    try:
        with pytest.raises(ValueError):construct_owned(Broken,lease=lease)
        assert children[0].process.returncode==0
        run.close()
        assert lease._ever_registered==1 and not (run.operation_path/'no-native-owner.json').exists()
        with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)
    finally:
        for child in children:
            if child.process.poll() is None:child.process.kill();child.process.wait()

def test_revocation_does_not_remove_zero_owner_cleanup_authority(owned):
    worker,lease,run=owned;lease.revoke();run.close();assert_jobs_settled(worker.data_dir);lease.release()

def test_witness_is_invalid_after_release(owned):
    _,lease,run=owned;run.close();witness=lease.seal_no_native();lease.release()
    with pytest.raises(ValueError):witness.record(run._record('interrupted'))

def test_fake_scheduler_cannot_issue_durable_run_witness(owned):
    _,lease,run=owned
    lease.worker=SimpleNamespace(_gpt2_lease=lease,_starting=run.run.id,_starting_token=lease.generation)
    with pytest.raises(ValueError):run.close()
    assert not (run.operation_path/'no-native-owner.json').exists()

@pytest.mark.parametrize('change',[{'ever_registered':True},{'record_kind':'job'},{'registration_closed':False}, {'extra':1}])
def test_guard_refuses_malformed_run_proof(owned,change):
    worker,_,run=owned;run.close();path=run.operation_path/'no-native-owner.json'
    value=json.loads(path.read_text());value.update(change);path.unlink();path.write_text(json.dumps(value))
    with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)

def test_guard_refuses_run_proof_hardlink(owned):
    import os
    worker,_,run=owned;run.close();os.link(run.operation_path/'no-native-owner.json',worker.data_dir/'other')
    with pytest.raises(LabError):assert_jobs_settled(worker.data_dir)

def test_mutated_execution_identity_cannot_rebind_zero_owner_receipt(owned):
    _,_,run=owned;run.identity['lineage_revision']='c'*64
    with pytest.raises(ValueError):run.close()
    assert not (run.operation_path/'no-native-owner.json').exists()

def test_publisher_refuses_relocated_copy_of_operation(owned,tmp_path):
    import shutil
    from modellab.fine_tuning.gpt2_run_no_native import publish_no_native_run
    _,lease,run=owned;run._phase('interrupted');witness=lease.seal_no_native()
    other=tmp_path/'other';shutil.copytree(run.operation_path,other)
    with pytest.raises(ValueError):publish_no_native_run(other,run._record('interrupted'),witness)

def test_original_worker_cleanup_retains_custody_until_receipt_is_durable(owned,monkeypatch):
    from modellab.fine_tuning import gpt2_run_no_native as proof
    worker,lease,run=owned;entered=threading.Event();release=threading.Event();closed=[]
    run._stack.callback(lambda:closed.append(True));original=proof.publish_no_native_run
    def blocked(*args):
        entered.set()
        if not release.is_set():raise OSError('retry durable proof')
        return original(*args)
    monkeypatch.setattr(proof,'publish_no_native_run',blocked)
    thread=threading.Thread(target=worker._finish_gpt2_custody,args=(run.run.id,));thread.start()
    try:
        assert entered.wait(2) and thread.is_alive() and not closed
        assert worker._gpt2_lease is lease and worker.work_status()[2]
        release.set();thread.join(3)
        assert not thread.is_alive() and closed and worker._gpt2_lease is None
        assert_jobs_settled(worker.data_dir)
    finally:
        release.set();thread.join(3)

def test_run_receipt_write_fault_retry_is_immutable_and_durable(owned,monkeypatch):
    import os
    from modellab.fine_tuning import gpt2_run_no_native as proof
    worker,_,run=owned;original=proof.os.fsync;failed=[]
    def fsync(fd):
        import stat
        if stat.S_ISDIR(os.fstat(fd).st_mode) and (run.operation_path/'no-native-owner.json').exists() and not failed:
            failed.append(True);raise OSError('directory flush failed')
        return original(fd)
    monkeypatch.setattr(proof.os,'fsync',fsync)
    with pytest.raises(OSError):run.close()
    first=(run.operation_path/'no-native-owner.json').read_bytes()
    run.close();assert (run.operation_path/'no-native-owner.json').read_bytes()==first
    assert_jobs_settled(worker.data_dir)

def test_guard_pins_run_receipt_until_all_entries_have_been_checked(owned,monkeypatch):
    from modellab.tuning import chat_ownership as guard
    worker,_,run=owned;run.close();path=run.operation_path/'no-native-owner.json'
    original=guard._entries
    def entries(folder,budget):
        values=list(original(folder,budget))
        if 'no-native-owner.json' not in values:return values
        def each():
            yield 'no-native-owner.json'
            path.chmod(0o600);path.write_text('{}')
            for item in values:
                if item!='no-native-owner.json':yield item
        return each()
    monkeypatch.setattr(guard,'_entries',entries)
    with pytest.raises(LabError):guard.assert_jobs_settled(worker.data_dir)
