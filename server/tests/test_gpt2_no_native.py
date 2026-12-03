"""Affirmative zero-owner custody, never inferred from absent child files."""
import threading
from uuid import uuid4
import pytest
from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker

@pytest.fixture
def worker(tmp_path):return TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path))

def issue(worker):
    return worker.pending_job_custody(operation_id=str(uuid4()),kind='prepare',job_id='job_'+uuid4().hex,request_digest='a'*64)

def test_pending_is_reset_busy_but_not_a_model_slot(worker):
    ticket=issue(worker)
    assert worker.work_status()[2] and not worker._busy()
    with worker.auxiliary_operation('another-operation',lambda:False) as lease:lease.confirm_teardown()
    witness=ticket.seal_no_native()
    assert witness is not None
    ticket.finish()
    assert not worker.work_status()[2]

def test_pending_seal_prevents_late_acquisition(worker):
    ticket=issue(worker);ticket.seal_no_native()
    with pytest.raises(RuntimeError):
        with worker.auxiliary_job(operation_id=ticket.operation_id,kind='prepare',check_stop=lambda:None):pass
    ticket.finish()

def test_exact_lease_uses_pending_ledger_and_zero_owner_witness(worker):
    ticket=issue(worker)
    with worker.auxiliary_job(operation_id=ticket.operation_id,kind='prepare',check_stop=lambda:None) as lease:
        assert lease.custody is ticket
        assert ticket.seal_no_native() is not None
        with pytest.raises(RuntimeError):lease.register_owner(object(),lambda:True)
        lease.confirm_teardown()
    ticket.finish();assert not worker.work_status()[2]

def test_even_settled_constructor_owner_forbids_no_native_receipt(worker):
    ticket=issue(worker)
    with worker.auxiliary_job(operation_id=ticket.operation_id,kind='prepare',check_stop=lambda:None) as lease:
        lease.register_owner(object(),lambda:True)
        assert ticket.seal_no_native() is None
        assert ticket.ever_registered==1
        lease.confirm_teardown()
    ticket.finish()

def test_register_and_seal_cannot_both_succeed(worker):
    ticket=issue(worker);gate=threading.Barrier(2);registered=[];sealed=[];errors=[]
    with worker.auxiliary_job(operation_id=ticket.operation_id,kind='prepare',check_stop=lambda:None) as lease:
        def add():
            gate.wait()
            try:lease.register_owner(object(),lambda:True);registered.append(True)
            except RuntimeError:errors.append(True)
        thread=threading.Thread(target=add);thread.start();gate.wait();sealed.append(ticket.seal_no_native());thread.join(2)
        assert not thread.is_alive() and bool(registered)!=(sealed[0] is not None)
        lease.confirm_teardown()
    ticket.finish()

def test_shutdown_retains_pending_until_sealed_and_finished(worker):
    ticket=issue(worker)
    with pytest.raises(RuntimeError,match='custody'):worker.shutdown(timeout=.01)
    assert worker.work_status()[2]
    assert ticket.seal_no_native() is not None
    ticket.finish();worker.shutdown(timeout=.1)

def test_duplicate_pending_identity_refuses_and_finish_requires_seal(worker):
    ticket=issue(worker)
    with pytest.raises(RuntimeError):ticket.finish()
    with pytest.raises((ValueError,RuntimeError)):
        worker.pending_job_custody(operation_id=ticket.operation_id,kind='prepare',job_id=ticket.job_id,request_digest='a'*64)
    ticket.seal_no_native();ticket.finish()

from contextlib import contextmanager
import json
from modellab.fine_tuning import gpt2_contracts as c
from modellab.fine_tuning.gpt2_jobs import JobService
from modellab.tuning.chat_ownership import assert_jobs_settled
from test_gpt2_jobs import preparation_provider,service,wait


def configured(worker,tmp_path,*,start_thread=None,lease_factory=None):
    assets,_,_,_=service(tmp_path);worker.data_dir=assets.data_dir;worker.store=RunStore(assets.data_dir);provider=preparation_provider()
    def refuse(*args,**kwargs):raise ValueError('prevalidation refused')
    provider.execute=refuse
    jobs=JobService(assets,preparations=provider,lease_factory=lease_factory or worker.auxiliary_job,
                    custody_factory=worker.pending_job_custody,start_thread=start_thread)
    req=c.PrepareRequest.model_validate(c.contract_examples()['PrepareRequest'])
    return jobs,req


def test_prevalidation_failure_has_affirmative_receipt_and_unblocks_guard(worker,tmp_path):
    jobs,req=configured(worker,tmp_path)
    try:
        result=wait(jobs,jobs.submit('prepare',req).job_id)
        jobs.close()
        assert result.status=='failed'
        root=jobs.assets.data_dir/'gpt2-work'/req.operation_id
        receipt=json.loads((root/'no-native-owner.json').read_text())
        assert receipt['ever_registered']==0 and receipt['registration_closed'] is True
        assert not worker.work_status()[2]
        assert_jobs_settled(jobs.assets.data_dir)
    finally:jobs.close()


def test_cancel_before_thread_runs_uses_issued_pending_ledger(worker,tmp_path):
    threads=[];jobs,req=configured(worker,tmp_path,start_thread=threads.append)
    try:
        result=jobs.submit('prepare',req);assert worker.work_status()[2]
        jobs.stop(result.job_id);threads[0].start();threads[0].join(3)
        assert jobs.get(result.job_id).status=='cancelled'
        assert_jobs_settled(jobs.assets.data_dir);assert not worker.work_status()[2]
    finally:jobs.close()


def test_thread_registration_failure_is_certified_without_lease(worker,tmp_path):
    def refuse(thread):raise RuntimeError('host stopped')
    jobs,req=configured(worker,tmp_path,start_thread=refuse)
    try:
        with pytest.raises(RuntimeError,match='host stopped'):jobs.submit('prepare',req)
        assert_jobs_settled(jobs.assets.data_dir);assert not worker.work_status()[2]
    finally:jobs.close()


def test_lease_acquisition_failure_keeps_ledger_proof(worker,tmp_path):
    @contextmanager
    def refused(**kwargs):
        raise RuntimeError('busy before lease')
        yield
    jobs,req=configured(worker,tmp_path,lease_factory=refused)
    try:
        assert wait(jobs,jobs.submit('prepare',req).job_id).status=='failed'
        jobs.close();assert_jobs_settled(jobs.assets.data_dir);assert not worker.work_status()[2]
    finally:jobs.close()


def test_unissued_factory_cannot_authorise_receipt(worker,tmp_path):
    from modellab.fine_tuning.gpt2_no_native import publish_no_native
    with pytest.raises(ValueError):publish_no_native(tmp_path,{},object())


@pytest.mark.parametrize('change',['digest','bool_count','extra','generation','outcome','nonterminal'])
def test_guard_refuses_invalid_affirmative_receipt(worker,tmp_path,change):
    jobs,req=configured(worker,tmp_path)
    try:
        wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        root=jobs.assets.data_dir/'gpt2-work'/req.operation_id;path=root/'no-native-owner.json';record=json.loads(path.read_text())
        if change=='digest':record['record_identity_sha256']='f'*64
        elif change=='bool_count':record['ever_registered']=False
        elif change=='extra':record['extra']=True
        elif change=='generation':record['generation']='..'
        elif change=='outcome':record['outcome']='probably_no_child'
        else:
            value=json.loads((root/'job.json').read_text());value['info']['status']='running';(root/'job.json').unlink();(root/'job.json').write_text(json.dumps(value))
        path.unlink();path.write_text(json.dumps(record))
        with pytest.raises(Exception,match='managed model job'):assert_jobs_settled(jobs.assets.data_dir)
    finally:jobs.close()

def test_receipt_is_durable_before_model_slot_handover(worker,tmp_path,monkeypatch):
    jobs,req=configured(worker,tmp_path);seen=[]
    def handover():
        assert_jobs_settled(jobs.assets.data_dir);seen.append(True)
    monkeypatch.setattr(worker,'_hand_over_in_background',handover)
    try:
        wait(jobs,jobs.submit('prepare',req).job_id);jobs.close();assert seen
    finally:jobs.close()


def test_receipt_failure_retains_pending_and_model_slot(worker,tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_no_native as receipts
    jobs,req=configured(worker,tmp_path);original=receipts.publish_no_native
    monkeypatch.setattr(receipts,'publish_no_native',lambda *a:(_ for _ in ()).throw(OSError('disk failed')))
    info=jobs.submit('prepare',req);job=jobs._jobs[info.job_id];job.thread.join(3)
    try:
        assert job.info.status=='interrupted' and worker.work_status()[2] and worker._auxiliary is not None
        with pytest.raises(RuntimeError):jobs.close()
        with pytest.raises(Exception):assert_jobs_settled(jobs.assets.data_dir)
    finally:
        monkeypatch.setattr(receipts,'publish_no_native',original)
        jobs._finish_custody(job,job.pending_custody._lease,job.lease_context);jobs.close()


@pytest.mark.parametrize('mode',['symlink','hardlink','oversize','null','child'])
def test_guard_never_uses_unsafe_or_contradictory_receipt(worker,tmp_path,mode):
    import os
    jobs,req=configured(worker,tmp_path)
    try:
        wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        root=jobs.assets.data_dir/'gpt2-work'/req.operation_id;path=root/'no-native-owner.json'
        if mode=='symlink':
            saved=root/'copy';path.rename(saved);path.symlink_to(saved)
        elif mode=='hardlink':os.link(path,tmp_path/'receipt-link')
        elif mode in ('oversize','null'):
            path.unlink();path.write_bytes(b'x'*4097 if mode=='oversize' else b'null')
        else:(root/('gpt2-worker-'+'f'*32)).mkdir()
        with pytest.raises(Exception):assert_jobs_settled(jobs.assets.data_dir)
    finally:jobs.close()


def test_guard_retains_receipt_identity_through_whole_operation(worker,tmp_path,monkeypatch):
    from modellab.tuning import chat_ownership as guard
    jobs,req=configured(worker,tmp_path)
    try:
        wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        path=jobs.assets.data_dir/'gpt2-work'/req.operation_id/'no-native-owner.json'
        path.chmod(0o600)
        original=guard._entries
        def entries(fd,budget):
            for name in original(fd,budget):
                yield name
                if name=='no-native-owner.json':
                    data=path.read_bytes();path.write_bytes(data)
        monkeypatch.setattr(guard,'_entries',entries)
        with pytest.raises(Exception):guard.assert_jobs_settled(jobs.assets.data_dir)
    finally:jobs.close()

def test_transient_initial_record_failure_still_seals_before_return(worker,tmp_path,monkeypatch):
    jobs,req=configured(worker,tmp_path);save=jobs._save;calls=[]
    def fail_once(job):
        calls.append(True)
        if len(calls)==1:raise OSError('initial record fault')
        return save(job)
    monkeypatch.setattr(jobs,'_save',fail_once)
    try:
        with pytest.raises(OSError,match='initial record'):jobs.submit('prepare',req)
        assert_jobs_settled(jobs.assets.data_dir)
        assert not worker.work_status()[2]
    finally:jobs.close()


def test_pending_issuance_requires_actual_training_worker():
    from types import SimpleNamespace
    from modellab.training.custody import issue
    fake=SimpleNamespace(_changed=threading.Condition(),_closing=False,_pending_custody={},_auxiliary_scans={},_auxiliary=None)
    with pytest.raises(ValueError):issue(fake,operation_id=str(uuid4()),kind='prepare',job_id='job_'+uuid4().hex,request_digest='a'*64)


def test_restart_uses_durable_receipt_never_issues_new_witness(worker,tmp_path):
    jobs,req=configured(worker,tmp_path)
    wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
    def forbidden(**kwargs):pytest.fail('Restart issued a new custody witness')
    restored=JobService(jobs.assets,lease_factory=worker.auxiliary_job,preparations=jobs.preparations,custody_factory=forbidden,
        ownership_reconciled=lambda _:assert_jobs_settled(jobs.assets.data_dir) is None)
    try:assert_jobs_settled(jobs.assets.data_dir)
    finally:restored.close()


def test_actual_child_cannot_be_hidden_by_no_owner_receipt(worker,tmp_path):
    import subprocess,sys
    from test_gpt2_ownership import native
    from types import SimpleNamespace
    from modellab.errors import LabError
    jobs,req=configured(worker,tmp_path);child=None
    try:
        wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        root=jobs.assets.data_dir/'gpt2-work'/req.operation_id
        owned=native(root)
        child=subprocess.Popen([sys.executable,'-c','import sys;sys.stdin.buffer.read(1)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        assert child.poll() is None
        with pytest.raises(LabError):assert_jobs_settled(jobs.assets.data_dir)
        for kind in ('gpt','embedding','minilm','chat_tuning'):
            with pytest.raises(LabError):worker._prepare_continuation(SimpleNamespace(kind=kind),1,None,'cpu')
        child.communicate(b'1',timeout=5);assert child.returncode==0
        (owned/'supervisor.json').write_text(json.dumps({'child_exit_confirmed':True,'return_code':0}))
        # Even a terminal child contradicts affirmative zero-owner evidence.
        with pytest.raises(LabError):assert_jobs_settled(jobs.assets.data_dir)
    finally:
        if child is not None and child.poll() is None:child.kill();child.communicate(timeout=5)
        jobs.close()

def test_pending_custody_blocks_actual_reset_without_a_thread(lab):
    worker=lab.client.app.state.worker;ticket=issue(worker)
    try:
        preview=lab.client.get('/api/settings/reset-preview').json()
        response=lab.client.post('/api/settings/reset',json={'token':preview['token'],'confirmation':'DELETE MODEL LAB DATA'})
        assert response.status_code==409,response.text
    finally:ticket.seal_no_native();ticket.finish()


def test_witness_cannot_be_rebound_or_used_after_finish(worker):
    ticket=issue(worker);witness=ticket.seal_no_native()
    args=dict(operation_id=ticket.operation_id,kind=ticket.kind,job_id=ticket.job_id,request_digest=ticket.request_digest)
    with pytest.raises(ValueError):witness.record(**{**args,'request_digest':'f'*64})
    ticket.finish()
    with pytest.raises(RuntimeError):witness.record(**args)


def test_retry_after_link_fault_fsyncs_receipt_before_release(worker,tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_no_native as receipts
    import os,stat
    jobs,req=configured(worker,tmp_path);link=receipts.os.link;sync=receipts.os.fsync;seen=[]
    def after_link(*args,**kwargs):
        link(*args,**kwargs);raise OSError('after exclusive link')
    monkeypatch.setattr(receipts.os,'link',after_link)
    info=jobs.submit('prepare',req);job=jobs._jobs[info.job_id];job.thread.join(3)
    assert job.info.status=='interrupted' and worker.work_status()[2]
    monkeypatch.setattr(receipts.os,'link',link)
    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):seen.append(True)
        return sync(fd)
    monkeypatch.setattr(receipts.os,'fsync',fsync)
    try:
        jobs._finish_custody(job,job.pending_custody._lease,job.lease_context)
        assert seen,'Idempotent proof retry skipped directory durability'
    finally:jobs.close()

def test_constructor_registered_before_popen_cannot_receive_no_owner_receipt(worker,tmp_path):
    from modellab.fine_tuning.gpt2_assets import construct_owned
    jobs,req=configured(worker,tmp_path)
    class EarlyFailure:
        def __init__(self,*args,**kwargs):raise ValueError('before Popen')
    def execute(request,*,lease,check_stop):construct_owned(EarlyFailure,lease=lease)
    jobs.preparations.execute=execute
    try:
        result=wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        job=jobs._jobs[result.job_id]
        assert job.pending_custody.ever_registered==1
        assert not (jobs.assets.data_dir/'gpt2-work'/req.operation_id/'no-native-owner.json').exists()
        with pytest.raises(Exception):assert_jobs_settled(jobs.assets.data_dir)
        assert not worker.work_status()[2]
    finally:jobs.close()


def test_receipt_never_overwrites_a_different_generation(worker,tmp_path):
    from modellab.fine_tuning.gpt2_no_native import job_identity,publish_no_native
    jobs,req=configured(worker,tmp_path)
    try:
        result=wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        job=jobs._jobs[result.job_id];record=jobs._record(job)
        path=jobs.assets.data_dir/'gpt2-work'/req.operation_id/'no-native-owner.json';before=path.read_bytes()
        ticket=worker.pending_job_custody(operation_id=req.operation_id,kind='prepare',job_id=result.job_id,request_digest=job_identity(record))
        try:
            with pytest.raises(ValueError,match='Conflicting'):publish_no_native(jobs.assets.data_dir,record,ticket.seal_no_native())
            assert path.read_bytes()==before
        finally:ticket.finish()
    finally:jobs.close()

@pytest.mark.parametrize("mode",["foreign","duck_typed"])
def test_foreign_scheduler_lease_cannot_certify_pending_operation(worker,tmp_path,mode):
    foreign=TrainingWorker(tmp_path/'foreign',EventBus(),RunStore(tmp_path/'foreign'));foreign.data_dir.mkdir(parents=True,exist_ok=True)
    @contextmanager
    def fake(**kwargs):
        from types import SimpleNamespace
        yield SimpleNamespace(custody=worker._pending_custody[kwargs['operation_id']],assert_active=lambda:None,confirm_teardown=lambda:None)
    jobs,req=configured(worker,tmp_path,lease_factory=foreign.auxiliary_job if mode=='foreign' else fake)
    called=[]
    jobs.preparations.execute=lambda *a,**k:called.append(True)
    try:
        result=wait(jobs,jobs.submit('prepare',req).job_id);jobs.close()
        assert result.status=='failed' and not called
        assert not (jobs.assets.data_dir/'gpt2-work'/req.operation_id/'no-native-owner.json').exists()
        with pytest.raises(Exception):assert_jobs_settled(jobs.assets.data_dir)
    finally:jobs.close();foreign.shutdown(.1)

def test_pending_shutdown_still_revokes_existing_run_generation(worker):
    from modellab.training.gpt2_ownership import Gpt2RunLease
    ticket=issue(worker);token=object()
    with worker._changed:
        worker._starting='a'*12;worker._starting_token=token
        lease=Gpt2RunLease.claim(worker,'a'*12,token)
    try:
        with pytest.raises(RuntimeError):worker.shutdown(.01)
        assert lease.revoked.is_set(),'Pending custody skipped existing run shutdown'
    finally:
        ticket.seal_no_native();ticket.finish();lease.confirm_teardown();lease.release()
        worker._starting=worker._starting_token=None
