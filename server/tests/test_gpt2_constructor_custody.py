"""Registered constructors keep custody until durable per-owner terminal proof."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import pytest

from modellab.events import EventBus
from modellab.training.worker import TrainingWorker
from modellab.training.runs import RunStore
from modellab.fine_tuning import gpt2_assets as assets, gpt2_contracts as c
from modellab.fine_tuning.gpt2_runtime import CheckedRuntime


@contextmanager
def owned(tmp_path, worker_type, kind='admit'):
    from modellab.fine_tuning.gpt2_no_native import job_identity
    data=tmp_path/'data';data.mkdir();worker=TrainingWorker(data,EventBus(),RunStore(data))
    op=str(uuid4());job=c.JobInfo(job_id='job_'+uuid4().hex,operation_id=op,kind=kind,status='queued',result=None,error=None)
    req=(c.AdmissionRequest(source_id='local',scan_id='scan_one',expected_source_revision='a'*64,operation_id=op) if kind=='admit' else c.CompareRequest.model_validate({**c.contract_examples()['CompareRequest'],'operation_id':op}))
    record={'info':job.model_dump(),'request':req.model_dump(),'source_id':'local','effective_private':False}
    path=data/'gpt2-work'/op;path.mkdir(parents=True);(path/'job.json').write_text(json.dumps(record))
    ticket=worker.pending_job_custody(operation_id=op,kind=kind,job_id=job.job_id,request_digest=job_identity(record))
    ctx=worker.auxiliary_job(operation_id=op,kind=kind,check_stop=lambda:None);lease=ctx.__enter__()
    record['info']['status']='running';(path/'job.json').write_text(json.dumps(record))
    runtime=object.__new__(CheckedRuntime);runtime.ProductWorker=worker_type;runtime._lease=lease
    runtime._identity={k:'a'*64 for k in ('source_revision','policy_revision','guard_revision','runtime_revision')}
    runtime.recheck=lambda:None
    try:yield worker,lease,ticket,path,runtime,record
    finally:
        # Unresolved tests deliberately inspect refusal; remove only disposable
        # scheduler bookkeeping after their barriers/process cleanup completes.
        for owner,_ in lease._owners:
            state=getattr(owner,'_constructor_custody',None)
            if state is not None:state.close_handles()
        worker._auxiliary=None;lease.finished.set();ticket.finished.set();worker._pending_custody.clear()
        worker.shutdown(1)


class BeforeDirectory:
    def __init__(self,*args,**kwargs):raise ValueError('before directory')


def test_registered_constructor_before_directory_has_distinct_durable_proof(tmp_path):
    from modellab.tuning.chat_ownership import assert_jobs_settled
    with owned(tmp_path,BeforeDirectory) as (_,lease,ticket,path,runtime,record):
        with pytest.raises(ValueError,match='before directory'):
            assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        assert ticket.ever_registered==1
        assert ticket.seal_no_native() is None
        lease.confirm_teardown()
        claims=list(path.glob('constructor-*.json'));assert len(claims)==2
        terminal=json.loads(next(path.glob('*-terminal.json')).read_text())
        assert terminal['outcome']=='registered_without_launch' and terminal['child'] is None
        assert not list(path.glob('gpt2-worker-*')) and not (path/'no-native-owner.json').exists()
        assert_jobs_settled(path.parents[1])


def test_terminal_fsync_barrier_keeps_registered_callback_false(tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_constructor as module
    with owned(tmp_path,BeforeDirectory) as (_,lease,_,path,runtime,_):
        original=module.write_metadata
        def writing(folder,name,value):
            if name.endswith('-terminal.json'):
                assert lease._owners[0][1]() is False
                with pytest.raises(RuntimeError):lease.confirm_teardown()
            return original(folder,name,value)
        monkeypatch.setattr(module,'write_metadata',writing)
        with pytest.raises(ValueError,match='before directory'):
            assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        assert lease._owners[0][1]() is True


def test_attempted_launch_without_handle_retains_owner(tmp_path):
    class Unknown:
        def __init__(self,*args,**kwargs):
            self._constructor_custody.mark_launch_attempted()
            raise OSError('ambiguous Popen')
    with owned(tmp_path,Unknown) as (_,lease,ticket,path,runtime,_):
        with pytest.raises(assets.CleanupUnconfirmed):
            assets.construct_owned(Unknown,runtime_authority=runtime,job_parent=path,lease=lease)
        assert ticket.ever_registered==1 and not list(path.glob('*-terminal.json'))
        with pytest.raises(RuntimeError):lease.confirm_teardown()


def supervisor():
    import sys
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'examples/standard_tools'))
    try:
        from gpt2_product import supervision
        return supervision
    finally:sys.path.pop(0)


def test_after_directory_failure_binds_exact_child_without_forged_exit(tmp_path):
    from modellab.tuning.chat_ownership import assert_jobs_settled
    module=supervisor()
    class AfterDirectory:
        def __init__(self,*args,**kwargs):
            self._job_anchor=module.JobDirectory(kwargs['job_parent'],constructor_state=self._constructor_custody)
            self.job=self._job_anchor.path
            self._job_anchor.write('supervisor.json',json.dumps({'child_exit_confirmed':False,'return_code':None,'source_revision':'a'*64}).encode())
            raise ValueError('after directory')
    with owned(tmp_path,AfterDirectory) as (_,lease,_,path,runtime,_):
        with pytest.raises(ValueError,match='after directory'):
            assets.construct_owned(AfterDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        terminal=json.loads(next(path.glob('*-terminal.json')).read_text())
        assert terminal['child']['name']==next(path.glob('gpt2-worker-*')).name
        lease.confirm_teardown();assert_jobs_settled(path.parents[1])


def test_claim_write_failure_never_turns_into_durable_settlement(tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_constructor as module
    with owned(tmp_path,BeforeDirectory) as (_,lease,_,path,runtime,_):
        original=module.write_metadata
        def failed(folder,name,value):
            original(folder,name,value)
            raise OSError('claim fsync failure')
        monkeypatch.setattr(module,'write_metadata',failed)
        with pytest.raises(assets.CleanupUnconfirmed):
            assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        monkeypatch.setattr(module,'write_metadata',original)
        with pytest.raises(assets.CleanupUnconfirmed):assets.cleanup_owned(lease._owners[0][0])
        assert not list(path.glob('*-terminal.json'))


@pytest.mark.parametrize('damage',['missing_terminal','wrong_source','wrong_owner','wrong_request','zero_owner','foreign_child'])
def test_incomplete_or_contradictory_ledger_refuses(tmp_path,damage):
    from modellab.tuning.chat_ownership import assert_jobs_settled
    from modellab.errors import LabError
    with owned(tmp_path,BeforeDirectory) as (_,lease,_,path,runtime,_):
        with pytest.raises(ValueError):assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        terminal=next(path.glob('*-terminal.json'));claim=next(p for p in path.glob('constructor-*.json') if p!=terminal)
        if damage=='missing_terminal':terminal.unlink()
        elif damage in ('wrong_source','wrong_owner','wrong_request'):
            value=json.loads(claim.read_text())
            if damage=='wrong_source':value['execution']['source_revision']='b'*64
            elif damage=='wrong_owner':value['owner_id']='b'*32
            else:value['record_identity_sha256']='b'*64
            claim.chmod(0o600);claim.write_text(json.dumps(value))
        elif damage=='zero_owner':(path/'no-native-owner.json').write_text('{}')
        else:
            child=path/('gpt2-worker-'+'d'*32);child.mkdir()
            (child/'supervisor.json').write_text('{"child_exit_confirmed":true,"return_code":0}')
        with pytest.raises(LabError):assert_jobs_settled(path.parents[1])


def test_actual_harmless_child_requires_terminal_and_missing_second_owner_refuses(tmp_path):
    import subprocess,sys
    from modellab.tuning.chat_ownership import assert_jobs_settled
    from modellab.errors import LabError
    module=supervisor()
    class Child:
        def __init__(self,*args,**kwargs):
            self._job_anchor=module.JobDirectory(kwargs['job_parent'],constructor_state=self._constructor_custody)
            self.job=self._job_anchor.path
            self._constructor_custody.mark_launch_attempted()
            self.process=subprocess.Popen([sys.executable,'-c','pass'])
        def close(self):
            self.process.wait(5)
            self._job_anchor.write('supervisor.json',json.dumps({'child_exit_confirmed':True,'return_code':self.process.returncode,'source_revision':'a'*64}).encode())
    with owned(tmp_path,Child,'compare') as (_,lease,_,path,runtime,_):
        child=assets.construct_owned(Child,runtime_authority=runtime,job_parent=path,lease=lease)
        try:
            child.close()
            with pytest.raises(RuntimeError):lease.confirm_teardown()
            with pytest.raises(LabError):assert_jobs_settled(path.parents[1])
            assets.cleanup_owned(child);lease.confirm_teardown();assert_jobs_settled(path.parents[1])
            runtime.ProductWorker=BeforeDirectory
            with pytest.raises(ValueError):assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
            assert_jobs_settled(path.parents[1])
            terminals=list(path.glob('*-terminal.json'));terminals[-1].unlink()
            with pytest.raises(LabError):assert_jobs_settled(path.parents[1])
        finally:
            if child.process.poll() is None:child.process.kill();child.process.wait(5)


@contextmanager
def run_owned(tmp_path,worker_type):
    from modellab.training.gpt2_ownership import Gpt2RunLease
    data=tmp_path/'data';data.mkdir();worker=TrainingWorker(data,EventBus(),RunStore(data))
    generation=object();worker._starting='a'*12;worker._starting_token=generation
    lease=Gpt2RunLease.claim(worker,'a'*12,generation)
    from test_gpt2_training import config
    run_config=config();lineage=run_config['gpt2_product'];identity=lineage['identity']
    identity.update({k:'a'*64 for k in ('source_revision','policy_revision','guard_revision','runtime_revision')})
    identity.pop('lineage_revision');identity['lineage_revision']=assets.digest(lineage)
    op=str(uuid4());record=dict(version=1,kind='train',run_id='a'*12,lineage_revision=identity['lineage_revision'],operation_id=op,phase='queued')
    from modellab.fine_tuning.gpt2_training import Gpt2Training
    execution=object.__new__(Gpt2Training);execution.run=SimpleNamespace(config=run_config,id='a'*12)
    execution.identity=identity;execution.lease=lease
    lease.execution=execution;lease.bind_operation(execution,record)
    path=data/'gpt2-work'/op;path.mkdir(parents=True);(path/'run.json').write_text(json.dumps(record))
    runtime=object.__new__(CheckedRuntime);runtime.ProductWorker=worker_type;runtime._lease=lease
    runtime._identity={k:'a'*64 for k in ('source_revision','policy_revision','guard_revision','runtime_revision')};runtime.recheck=lambda:None
    try:yield worker,lease,path,runtime,record
    finally:
        for owner,_ in lease.owners:
            state=getattr(owner,'_constructor_custody',None)
            if state is not None:state.close_handles()
        worker._gpt2_lease=None;worker._starting=worker._starting_token=None;worker.shutdown(1)


def test_run_callback_retains_finally_to_fsync_barrier_and_all_41_owners(tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_constructor as module
    from modellab.tuning.chat_ownership import assert_jobs_settled
    with run_owned(tmp_path,BeforeDirectory) as (_,lease,path,runtime,_):
        original=module.write_metadata
        def writing(folder,name,value):
            if name.endswith('-terminal.json'):
                assert lease.owners[-1][1]() is False
                with pytest.raises(RuntimeError):lease.confirm_teardown()
            return original(folder,name,value)
        monkeypatch.setattr(module,'write_metadata',writing)
        for _ in range(41):
            with pytest.raises(ValueError,match='before directory'):
                assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        lease.confirm_teardown();assert_jobs_settled(path.parents[1])
        assert lease._ever_registered==41 and len(list(path.glob('*-terminal.json')))==41
        with pytest.raises(ValueError,match='registration'):
            assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        assert lease.seal_no_native() is None


@pytest.mark.parametrize('kind,limit',[('admit',1),('compare',2)])
def test_auxiliary_registered_owner_limit_is_per_attempt(tmp_path,kind,limit):
    with owned(tmp_path,BeforeDirectory,kind) as (_,lease,ticket,path,runtime,_):
        for _ in range(limit):
            with pytest.raises(ValueError,match='before directory'):
                assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        with pytest.raises(ValueError,match='registration'):
            assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        assert ticket.ever_registered==limit


def test_terminal_write_failure_keeps_callback_false_until_durable_retry(tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_constructor as module
    with owned(tmp_path,BeforeDirectory) as (_,lease,_,path,runtime,_):
        original=module.write_metadata
        def failed(folder,name,value):
            original(folder,name,value)
            if name.endswith('-terminal.json'):raise OSError('terminal fsync failure')
        monkeypatch.setattr(module,'write_metadata',failed)
        with pytest.raises(assets.CleanupUnconfirmed):
            assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        assert lease._owners[0][1]() is False
        monkeypatch.setattr(module,'write_metadata',original)
        assets.cleanup_owned(lease._owners[0][0]);lease.confirm_teardown()


def configure_harmless_supervisor(tmp_path,monkeypatch,module):
    import fcntl,os,sys
    # OPTIONAL_PYTHON is the optional examples interpreter inside this checkout, which
    # may not exist here. These tests never run it (Popen is replaced below), so the
    # running interpreter stands in for it, as the platform, hardware, memory and disk
    # facts below stand in for the Mac's.
    monkeypatch.setattr(module,'OPTIONAL_PYTHON',Path(sys.executable))
    monkeypatch.setattr(module.platform,'system',lambda:module.POLICY['platform']['system'])
    monkeypatch.setattr(module.platform,'machine',lambda:module.POLICY['platform']['machine'])
    monkeypatch.setattr(module.platform,'mac_ver',lambda:(module.POLICY['platform']['mac_version'],'',''))
    monkeypatch.setattr(module.subprocess,'check_output',lambda *a,**k:module.POLICY['platform']['hardware'])
    monkeypatch.setattr(module.psutil,'virtual_memory',lambda:SimpleNamespace(available=16*1024**3))
    monkeypatch.setattr(module.shutil,'disk_usage',lambda path:SimpleNamespace(free=16*1024**3))
    monkeypatch.setattr(module,'checked_sources',lambda:'a'*64)
    def slot(self):
        self.lock_fd=os.open(tmp_path/'private-test-lock',os.O_CREAT|os.O_RDWR,0o600)
        fcntl.flock(self.lock_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    monkeypatch.setattr(module.ProductWorker,'_acquire_model_slot',slot)
    monkeypatch.setattr(module.subprocess,'Popen',lambda *a,**k:pytest.fail('Native launch not authorised by test'))


@pytest.mark.parametrize('where',['before_directory','copy'])
def test_real_supervisor_constructor_failures_publish_registered_not_launched(tmp_path,monkeypatch,where):
    from modellab.tuning.chat_ownership import assert_jobs_settled
    module=supervisor();configure_harmless_supervisor(tmp_path,monkeypatch,module)
    if where=='before_directory':monkeypatch.setattr(module.psutil,'virtual_memory',lambda:SimpleNamespace(available=0))
    class Receipt:
        records=[]
        def copy_to(self,path,check):raise ValueError('copy refused')
    with owned(tmp_path,module.ProductWorker) as (_,lease,_,path,runtime,_):
        with pytest.raises(ValueError,match='memory|copy refused'):
            assets.construct_owned(module.ProductWorker,Receipt(),runtime_authority=runtime,job_parent=path,lease=lease,check_stop=lambda:None)
        lease.confirm_teardown();assert_jobs_settled(path.parents[1])
        terminal=json.loads(next(path.glob('*-terminal.json')).read_text())
        assert terminal['outcome']=='registered_without_launch'
        assert (terminal['child'] is None)==(where=='before_directory')
        if where=='copy':
            receipt=json.loads(next(path.glob('gpt2-worker-*/supervisor.json')).read_text())
            assert receipt['child_exit_confirmed'] is False and receipt['return_code'] is None


def test_actual_source_mutation_at_final_launch_boundary_is_not_attempted(tmp_path,monkeypatch):
    import hashlib
    from modellab.tuning.chat_ownership import assert_jobs_settled
    module=supervisor();real_checked=module.checked_sources
    configure_harmless_supervisor(tmp_path,monkeypatch,module)
    installation=tmp_path/'installation';source=installation/'checked.py';source.parent.mkdir();source.write_text('original checked source')
    manifest=installation/'runtime/gpt2_product/source-hashes.json';manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({'checked.py':hashlib.sha256(source.read_bytes()).hexdigest()}))
    monkeypatch.setattr(module,'ROOT',installation);monkeypatch.setattr(module,'SOURCE_FILES',('checked.py',))
    monkeypatch.setattr(module,'checked_sources',real_checked)
    original=module.ProductWorker._capture_staged_inputs
    def swap(self):
        original(self);source.write_text('changed checked source')
    monkeypatch.setattr(module.ProductWorker,'_capture_staged_inputs',swap)
    class Receipt:
        records=[]
        def copy_to(self,path,check):check()
    with owned(tmp_path,module.ProductWorker) as (_,lease,_,path,runtime,_):
        runtime._identity['source_revision']=real_checked()
        with pytest.raises(ValueError,match='source changed'):
            assets.construct_owned(module.ProductWorker,Receipt(),runtime_authority=runtime,job_parent=path,lease=lease,check_stop=lambda:None)
        lease.confirm_teardown();assert_jobs_settled(path.parents[1])
        terminal=json.loads(next(path.glob('*-terminal.json')).read_text())
        assert terminal['launch_attempted'] is False


def test_identical_claim_replacement_retains_owner(tmp_path):
    class ReplaceClaim:
        def __init__(self,*args,**kwargs):
            path=kwargs['job_parent']/self._constructor_custody._name()
            raw=path.read_bytes();path.unlink();path.write_bytes(raw)
            raise ValueError('claim replaced')
    with owned(tmp_path,ReplaceClaim) as (_,lease,_,path,runtime,_):
        with pytest.raises(assets.CleanupUnconfirmed):
            assets.construct_owned(ReplaceClaim,runtime_authority=runtime,job_parent=path,lease=lease)
        assert not list(path.glob('*-terminal.json'))


def test_malformed_existing_supervisor_is_not_treated_as_missing(tmp_path):
    from modellab.tuning.chat_ownership import assert_jobs_settled
    from modellab.errors import LabError
    module=supervisor()
    class Child:
        def __init__(self,*args,**kwargs):
            self._job_anchor=module.JobDirectory(kwargs['job_parent'],constructor_state=self._constructor_custody)
            self._job_anchor.write('supervisor.json',b'null')
            raise ValueError('failed')
    with owned(tmp_path,Child) as (_,lease,_,path,runtime,_):
        with pytest.raises(assets.CleanupUnconfirmed):assets.construct_owned(Child,runtime_authority=runtime,job_parent=path,lease=lease)
        with pytest.raises(LabError):assert_jobs_settled(path.parents[1])


def test_dead_watchdog_is_actually_joined_before_terminal_flag(tmp_path):
    import threading
    joined=[]
    class DeadWatchdog:
        def __init__(self,*args,**kwargs):
            thread=threading.Thread(target=lambda:None);thread.start()
            while thread.is_alive():threading.Event().wait(.001)
            original=thread.join
            def join(*args,**kwargs):
                assert self._constructor_custody.settled() is False
                original(*args,**kwargs);joined.append(True)
            thread.join=join;self._watchdog_thread=thread
            raise ValueError('constructor failed after watchdog')
    with owned(tmp_path,DeadWatchdog) as (_,lease,_,path,runtime,_):
        with pytest.raises(ValueError):assets.construct_owned(DeadWatchdog,runtime_authority=runtime,job_parent=path,lease=lease)
        assert joined
        lease.confirm_teardown()


def test_real_popen_throw_after_harmless_child_launch_is_never_absence(tmp_path,monkeypatch):
    import subprocess,sys,fcntl,os
    from modellab.errors import LabError
    from modellab.tuning.chat_ownership import assert_jobs_settled
    module=supervisor();real_popen=subprocess.Popen
    configure_harmless_supervisor(tmp_path,monkeypatch,module)
    retained=[]
    def ambiguous(*args,**kwargs):
        child=real_popen([sys.executable,'-c','import time;time.sleep(30)'],pass_fds=kwargs['pass_fds'])
        retained.append(child)
        raise OSError('lost Popen return handle')
    monkeypatch.setattr(module.subprocess,'Popen',ambiguous)
    class Receipt:
        records=[]
        def copy_to(self,path,check):check()
    with owned(tmp_path,module.ProductWorker) as (_,lease,ticket,path,runtime,_):
        try:
            with pytest.raises(assets.CleanupUnconfirmed):
                assets.construct_owned(module.ProductWorker,Receipt(),runtime_authority=runtime,job_parent=path,lease=lease,check_stop=lambda:None)
            assert retained and retained[0].poll() is None
            fd=os.open(tmp_path/'private-test-lock',os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            finally:os.close(fd)
            assert ticket.ever_registered==1 and not list(path.glob('*-terminal.json'))
            with pytest.raises(RuntimeError):lease.confirm_teardown()
            with pytest.raises(LabError):assert_jobs_settled(path.parents[1])
        finally:
            for child in retained:
                if child.poll() is None:child.terminate()
                child.wait(5)
        with pytest.raises(assets.CleanupUnconfirmed):assets.cleanup_owned(lease._owners[0][0])


@pytest.mark.parametrize('field,value',[('samples',[{}]),('checkpoint_observations',[{}]),('rss_sample_count',1),('rss_sample_count',True),('peak_sampled_child_rss_bytes',-1),('observed_child_cpu_seconds',.1),('observed_child_cpu_seconds',float('inf'))])
def test_no_launch_receipt_refuses_execution_diagnostics(tmp_path,field,value):
    module=supervisor()
    class Contradiction:
        def __init__(self,*args,**kwargs):
            self._job_anchor=module.JobDirectory(kwargs['job_parent'],constructor_state=self._constructor_custody)
            receipt={'child_exit_confirmed':False,'return_code':None,'source_revision':'a'*64,field:value}
            self._job_anchor.write('supervisor.json',json.dumps(receipt).encode())
            raise ValueError('constructor refused')
    with owned(tmp_path,Contradiction) as (_,lease,_,path,runtime,_):
        with pytest.raises(assets.CleanupUnconfirmed):
            assets.construct_owned(Contradiction,runtime_authority=runtime,job_parent=path,lease=lease)
        assert not list(path.glob('*-terminal.json'))


def test_run_execution_claim_must_match_immutable_lineage_even_if_rehashed(tmp_path):
    from modellab.errors import LabError
    from modellab.tuning.chat_ownership import assert_jobs_settled
    with run_owned(tmp_path,BeforeDirectory) as (_,lease,path,runtime,_):
        with pytest.raises(ValueError):assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
        terminal_path=next(path.glob('*-terminal.json'));claim_path=next(p for p in path.glob('constructor-*.json') if p!=terminal_path)
        claim=json.loads(claim_path.read_text());terminal=json.loads(terminal_path.read_text())
        claim['execution']['source_revision']='c'*64;terminal['claim_sha256']=assets.digest(claim)
        claim_path.chmod(0o600);terminal_path.chmod(0o600)
        claim_path.write_text(json.dumps(claim));terminal_path.write_text(json.dumps(terminal))
        with pytest.raises(LabError):assert_jobs_settled(path.parents[1])


def test_revoked_generation_cannot_publish_constructor_settlement(tmp_path):
    class Rebind:
        def __init__(self,*args,**kwargs):
            kwargs['lease'].worker._auxiliary=None
            raise ValueError('generation changed')
    with owned(tmp_path,Rebind) as (_,lease,_,path,runtime,_):
        with pytest.raises(assets.CleanupUnconfirmed):
            assets.construct_owned(Rebind,runtime_authority=runtime,job_parent=path,lease=lease)
        assert not list(path.glob('*-terminal.json'))


def test_registered_owner_metadata_counts_in_whole_attempt_temporary_bytes(tmp_path):
    from modellab.fine_tuning.gpt2_attempt_storage import AttemptStorage
    with run_owned(tmp_path,BeforeDirectory) as (worker,lease,path,runtime,_):
        run=worker.store.root/lease.run_id/'gpt2';run.mkdir(parents=True)
        with AttemptStorage(lease,path,run) as budget:
            before=budget.check()
            with pytest.raises(ValueError):assets.construct_owned(BeforeDirectory,runtime_authority=runtime,job_parent=path,lease=lease)
            after=budget.check();extra=sum(p.stat().st_size for p in path.glob('constructor-*.json'))
            assert after['job_bytes']-before['job_bytes']==extra
            assert after['temporary_bytes']-before['temporary_bytes']==extra


def test_repinning_during_cleanup_retry_does_not_leak_descriptors(tmp_path):
    import os
    class Retry:
        def __init__(self,*args,**kwargs):
            state=self._constructor_custody
            before=len(os.listdir('/dev/fd'))
            for _ in range(5):state._pin(state._name())
            assert len(os.listdir('/dev/fd'))==before
            raise ValueError('constructor refused')
    with owned(tmp_path,Retry) as (_,lease,_,path,runtime,_):
        with pytest.raises(ValueError):assets.construct_owned(Retry,runtime_authority=runtime,job_parent=path,lease=lease)
