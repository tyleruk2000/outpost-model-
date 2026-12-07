"""Real parent queue/publication with synthetic numerical replies and harmless children.

This is structural custody evidence, never a model, guarded-runtime or approval proof.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from test_gpt2_training import admitted_service  # noqa: F401
from modellab.fine_tuning import gpt2_checkpoint as cp


def saved_bytes(identity,step):
    numerical='5'*64
    manifest=dict(base=identity['base_digest'],preparation=numerical,runtime=cp.frozen_runtime(),recipe=cp.RECIPE_JSON,
        execution=cp.EXECUTION,seed=identity['seed'],learning_rate=identity['learning_rate'],step=step,samples_seen=step*4)
    header={'__metadata__':{'manifest':json.dumps(manifest),'product':json.dumps({'version':1,'identity':identity,'numerical_preparation_revision':numerical})}}
    tensors=[('adapter/'+n,s,'F32') for n,s in cp.adapter_shapes({'n_layer':1,'n_embd':8}).items()]
    tensors += [('rng/cpu',(5056,),'U8'),('rng/sampler',(5056,),'U8')]
    if step:
        for name,shape in cp.adapter_shapes({'n_layer':1,'n_embd':8}).items():
            tensors.append(('optim/'+name+'/step',(),'F32'))
            tensors.extend(('optim/'+name+'/'+part,shape,'F32') for part in ('exp_avg','exp_avg_sq'))
    payload=bytearray()
    import math
    for name,shape,dtype in tensors:
        size=math.prod(shape)*(4 if dtype=='F32' else 1);start=len(payload)
        payload.extend(struct.pack('<f',float(step)) if name.endswith('/step') else b'\0'*size)
        header[name]={'shape':list(shape),'dtype':dtype,'data_offsets':[start,len(payload)]}
    raw=json.dumps(header,separators=(',',':')).encode()
    return struct.pack('<Q',len(raw))+raw+payload,numerical


from modellab.fine_tuning.gpt2_assets import construct_owned as _registered_constructor


def structural_constructor(monkeypatch,target,runtimes):
    """Adapt explicit numerical doubles; never claim durable runtime attestation.

    Keep the real pre-init owner registration and cleanup implementation. The
    separate constructor-custody suite tests concrete runtime/lease records.
    """
    def construct(worker_type,*args,runtime_authority,**kwargs):
        assert any(runtime_authority is runtime for runtime in runtimes)
        assert worker_type is runtime_authority.ProductWorker
        return _registered_constructor(worker_type,*args,**kwargs)
    monkeypatch.setattr(target,'construct_owned',construct)


@pytest.fixture
def structural_runtime(admitted_service,monkeypatch):
    from modellab.fine_tuning import gpt2_runtime,gpt2_assets
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    runtimes=[]
    structural_constructor(monkeypatch,gpt2_assets,runtimes)
    service,prep,_,_=admitted_service
    original_metadata=service.assets._asset_metadata
    policy,policy_sha=cp.installed_policy()
    original_asset,_=original_metadata(None)
    asset=original_asset.model_copy(update={'runtime_revision':cp.digest(policy['runtime'])})
    service.assets._asset_metadata=lambda _: (asset,{'execution':{'worker_source_revision':'d'*64,'policy_revision':policy_sha}})
    # Asset in preparation is its immutable historical view; the current trusted
    # test facade supplies the current execution identity to the parent service.
    workers=[];budgets=[];events=[]
    class Input:
        @classmethod
        def capture(cls,path,limit):
            data=Path(path).read_bytes();assert len(data)<=limit
            return SimpleNamespace(record=lambda name:dict(name=name,length=len(data),sha256=hashlib.sha256(data).hexdigest()))
    class Budget:
        def __init__(self,session_id,started_monotonic,deadline_monotonic):
            self.session_id=session_id;self.started_monotonic=started_monotonic;self.deadline_monotonic=deadline_monotonic
        def check(self):
            if time.monotonic()>self.deadline_monotonic:raise TimeoutError('Session expired')
        def as_dict(self):return vars(self).copy()
    class Native:
        def __init__(self,receipt,*,job_parent,lease,check_stop,operation,inputs,session_budget,attempt_storage=None,within_running_attempt=False):
            assert type(within_running_attempt) is bool and (operation['mode']=='train' or not within_running_attempt)
            if operation['mode']=='train':
                assert attempt_storage.lease is lease
                attempt_storage.check()
            else:assert attempt_storage is None
            self.process=None;self.lock_fd=None;self.closed=False;self.stop_reason=None
            self.operation=operation;self.session_budget=session_budget;self.source_revision='d'*64;self.profile_revision='e'*64
            self.probe={'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}}
            self.job=Path(job_parent)/('gpt2-worker-'+uuid4().hex);self.job.mkdir();(self.job/'output').mkdir()
            self.creation_time=time.time()
            self.process=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read()'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            self.step=operation['restore_step'] or 0;self.identity=operation['training'];workers.append(self);budgets.append(session_budget)
        def command(self,name,payload):
            events.append(name)
            if name=='inspect':return {}
            if name in {'open','restore'}:
                return dict(step=self.step,base_digest=self.identity['base_digest'],goal=self.identity['goal'],
                    product_preparation_revision=self.identity['product_preparation_revision'],numerical_preparation_revision='5'*64,available=False,
                    checkpoint_budget=cp.checkpoint_budget({'n_layer':1,'n_embd':8},self.identity['goal']),device='cpu',dtype='float32',cpu_threads=1)
            if name=='update':self.step+=1;return {'step':self.step,'loss':1.25}
            if name=='save':
                raw,numerical=saved_bytes(self.identity,self.step);(self.job/'output'/payload['name']).write_bytes(raw)
                return dict(name=payload['name'],length=len(raw),sha256=hashlib.sha256(raw).hexdigest(),step=self.step,
                    base_digest=self.identity['base_digest'],product_preparation_revision=self.identity['product_preparation_revision'],
                    numerical_preparation_revision=numerical,available=False,operation_cpu_seconds=.01,operation_wall_seconds=.02)
            raise AssertionError(name)
        def close(self):
            if self.closed:return
            self.process.communicate(timeout=5);self.closed=True
            (self.job/'supervisor.json').write_text(json.dumps(dict(child_exit_confirmed=True,return_code=self.process.returncode,
                stop_reason=None,source_revision=self.source_revision,profile_revision=self.profile_revision,session_budget=self.session_budget.as_dict())))
        def abort(self):
            if self.process is not None and self.process.poll() is None:self.process.kill();self.process.communicate(timeout=5)
    def checked(executor,asset,lease,**kwargs):
        run=service.worker.store.get(lease.run_id,measure=False)
        identity=run.config['gpt2_product']['identity']
        runtime=SimpleNamespace(ProductWorker=Native,InputFile=Input,SessionBudget=Budget,
            execution_identity={k:identity[k] for k in ('source_revision','runtime_revision','policy_revision','guard_revision')},recheck=lambda:lease.assert_active())
        runtimes.append(runtime)
        return runtime
    service.assets.executor=object()
    monkeypatch.setattr(gpt2_runtime,'checked_runtime',checked)
    # The test harness explicitly launches the queue; no optional worker is used.
    request=StartRequest(preparation_id=prep.preparation_id,preparation_revision=prep.revision,operation_id=str(uuid4()),steps=2)
    run=service.start(request)
    service.worker._run_id=None
    yield service,run,workers,budgets,events
    for native in workers:
        native.abort()
    service.worker._run_id=None


def test_fresh_segments_publish_zero_and_each_update_under_one_budget(structural_runtime):
    service,run,workers,budgets,events=structural_runtime
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(10)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='finished',result.error
    assert result.checkpoints==[0,1,2]
    assert len(workers)==3 and all(w.process.poll()==0 for w in workers)
    assert all(b is budgets[0] for b in budgets)
    assert events==['inspect','open','save','inspect','restore','update','save','inspect','restore','update','save']
    assert not service.worker.work_status()[2]


def test_stop_commits_boundary_and_continue_restores_before_rewind(structural_runtime,monkeypatch):
    from modellab.fine_tuning import gpt2_publication as publication
    from modellab.fine_tuning.gpt2_contracts import ContinueRequest
    service,run,workers,budgets,events=structural_runtime
    publish=publication.publish_checkpoint
    def stop_at_one(*args,**kwargs):
        saved=publish(*args,**kwargs)
        if saved.step==1:service.worker.stop(run.id)
        return saved
    monkeypatch.setattr(publication,'publish_checkpoint',stop_at_one)
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(10)
    stopped=service.worker.store.get(run.id,measure=False)
    assert stopped.status=='stopped' and stopped.checkpoints==[0,1]
    first_budget=budgets[0];prior=len(workers);rewinds=[]
    rewind=service.worker.store.rewind
    def checked_rewind(*args,**kwargs):
        assert len(workers)==prior+1 and workers[-1].process.poll()==0
        assert events[-2:]==['inspect','restore']
        rewinds.append(True);return rewind(*args,**kwargs)
    monkeypatch.setattr(service.worker.store,'rewind',checked_rewind)
    request=ContinueRequest(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4()))
    service.continue_run(run.id,request)
    if service.worker._thread:service.worker._thread.join(10)
    finished=service.worker.store.get(run.id,measure=False)
    assert finished.status=='finished',finished.error
    assert finished.checkpoints==[0,1,2] and rewinds==[True]
    assert len(workers)==4 and all(w.process.poll()==0 for w in workers)
    assert budgets[prior] is budgets[prior+1] and budgets[prior] is not first_budget
    from modellab.fine_tuning.gpt2_training import Gpt2RunService
    restarted=Gpt2RunService(service.data_dir,service.assets,service.worker)
    assert restarted.continue_run(run.id,request).status=='finished'
    assert len(workers)==4 and restarted._grants=={}
    assert not service.worker.work_status()[2]


def test_closed_child_with_live_watchdog_retains_run_and_blocks_publication(structural_runtime,monkeypatch):
    import threading
    from modellab.fine_tuning import gpt2_runtime
    service,run,workers,budgets,events=structural_runtime
    release=threading.Event();entered=threading.Event()
    checked=gpt2_runtime.checked_runtime
    def with_watchdog(*args,**kwargs):
        runtime=checked(*args,**kwargs)
        native=runtime.ProductWorker
        class WithWatchdog(native):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self._watchdog_thread=threading.Thread(target=lambda:(entered.set(),release.wait(10)))
                self._watchdog_thread.start()
        runtime.ProductWorker=WithWatchdog
        return runtime
    monkeypatch.setattr(gpt2_runtime,'checked_runtime',with_watchdog)
    service.worker._hand_over_safely()
    try:
        assert entered.wait(5)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            result=service.worker.store.get(run.id,measure=False)
            if result.status=='interrupted':break
            time.sleep(.01)
        assert result.status=='interrupted' and result.error['code']=='cleanup_unconfirmed'
        assert workers[0].closed and workers[0].process.poll()==0
        assert service.worker._run_id==run.id and service.worker._gpt2_lease is not None
        assert service.worker.work_status()[2] and result.checkpoints==[]
        with pytest.raises(RuntimeError):service.worker._gpt2_lease.confirm_teardown()
    finally:
        release.set()
        for worker in workers:worker._watchdog_thread.join(5)
        service.worker._thread.join(5)
    assert service.worker._gpt2_lease is None and not service.worker.work_status()[2]


def test_constructor_failure_reaps_owned_child_and_redacts_public_error(structural_runtime,monkeypatch):
    from modellab.fine_tuning import gpt2_runtime
    from modellab.tuning.chat_ownership import assert_jobs_settled
    service,run,workers,budgets,events=structural_runtime
    checked=gpt2_runtime.checked_runtime
    def failing(*args,**kwargs):
        runtime=checked(*args,**kwargs);native=runtime.ProductWorker
        class Failed(native):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                raise RuntimeError('/private/sensitive/source failed constructor')
        runtime.ProductWorker=Failed
        return runtime
    monkeypatch.setattr(gpt2_runtime,'checked_runtime',failing)
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(10)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed' and result.checkpoints==[]
    assert len(workers)==1 and workers[0].process.poll() is not None
    assert not service.worker.work_status()[2] and service.worker._gpt2_lease is None
    assert '/private/sensitive' not in json.dumps(result.error)
    # Missing terminal receipt never becomes safe merely because parent reaped.
    with pytest.raises(Exception):assert_jobs_settled(service.data_dir)


@pytest.mark.parametrize('fault',['budget','nonfinite_loss'])
def test_native_result_mismatch_never_publishes_faulty_step(structural_runtime,monkeypatch,fault):
    from modellab.fine_tuning import gpt2_runtime
    service,run,workers,budgets,events=structural_runtime
    checked=gpt2_runtime.checked_runtime
    def corrupt(*args,**kwargs):
        runtime=checked(*args,**kwargs);native=runtime.ProductWorker
        class Corrupt(native):
            def command(self,name,payload):
                result=super().command(name,payload)
                if fault=='budget' and name=='open':result['checkpoint_budget']['checkpoint_bytes']+=1
                if fault=='nonfinite_loss' and name=='update':result['loss']=float('nan')
                return result
        runtime.ProductWorker=Corrupt;return runtime
    monkeypatch.setattr(gpt2_runtime,'checked_runtime',corrupt)
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(10)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed'
    assert result.checkpoints==([] if fault=='budget' else [0])
    assert all(w.process.poll() is not None for w in workers)


def test_pause_keeps_attempt_deadline_and_last_commit(structural_runtime,monkeypatch):
    from modellab.fine_tuning import gpt2_publication as publication
    service,run,workers,budgets,events=structural_runtime
    publish=publication.publish_checkpoint
    def expire_at_boundary(*args,**kwargs):
        saved=publish(*args,**kwargs)
        service.worker.pause(run.id)
        budgets[0].deadline_monotonic=time.monotonic()-1
        return saved
    monkeypatch.setattr(publication,'publish_checkpoint',expire_at_boundary)
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(5)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed' and result.checkpoints==[0]
    assert len(workers)==1 and workers[0].process.poll()==0
    assert not service.worker.work_status()[2]


def test_passive_run_metadata_never_opens_saved_weight_bytes(structural_runtime,monkeypatch):
    service,run,workers,budgets,events=structural_runtime
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(5)
    reads=[]
    def deny(*args,**kwargs):
        reads.append(True);raise ValueError('No saved weight bytes during metadata read')
    monkeypatch.setattr(cp.CheckpointFile,'__init__',deny)
    result=service.worker.store.get(run.id,measure=False)
    assert reads==[]
    assert result.checkpoints==[0,1,2] and not result.checkpoint_operation_pending


@pytest.mark.parametrize('guard',[None,{'outside_read_refused':True,'outside_write_refused':True,'network_refused':False},
    {'outside_read_refused':True,'outside_write_refused':True,'network_refused':1},{'outside_read_refused':True,'outside_write_refused':True}])
def test_training_segment_refuses_a_child_whose_sandbox_check_was_not_confirmed(structural_runtime,monkeypatch,guard):
    """Like admission, preparation and comparison children, a training segment's child
    must report all three sandbox refusals before the parent sends it any command."""
    from modellab.fine_tuning import gpt2_runtime
    service,run,workers,budgets,events=structural_runtime
    checked=gpt2_runtime.checked_runtime
    def unguarded(*args,**kwargs):
        runtime=checked(*args,**kwargs);native=runtime.ProductWorker
        class Unguarded(native):
            def __init__(self,*a,**k):
                super().__init__(*a,**k);self.probe={} if guard is None else {'guard':guard}
        runtime.ProductWorker=Unguarded;return runtime
    monkeypatch.setattr(gpt2_runtime,'checked_runtime',unguarded)
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(10)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed' and result.checkpoints==[]
    assert events==[]
    assert all(w.process.poll() is not None for w in workers)
