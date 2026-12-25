"""Checked comparison provider tests use no optional model interpreter."""
import hashlib
import json
import struct
from uuid import uuid4

import pytest
from test_gpt2_training import admitted_service  # noqa: F401


def selected_run(admitted_service):
    from modellab.fine_tuning.gpt2_contracts import StartRequest,CompareRequest
    runs,prep,_,_=admitted_service
    run=runs.start(StartRequest(preparation_id=prep.preparation_id,preparation_revision=prep.revision,operation_id=str(uuid4())))
    request=CompareRequest(run_id=run.id,zero_revision='a'*64,step=1,expected_revision='b'*64,prompt='hello',operation_id=str(uuid4()))
    return runs,run,request


def test_metadata_checks_current_privacy_before_any_owned_bytes(admitted_service,monkeypatch):
    from modellab.fine_tuning.gpt2_comparison import ComparisonJobs
    runs,run,request=selected_run(admitted_service)
    reads=[]
    monkeypatch.setattr(runs,'open_owned',lambda *a,**k:reads.append(True))
    jobs=ComparisonJobs(runs,lease_verifier=lambda _:False)
    source,private=jobs.metadata(request)
    assert source and not private and not reads
    runs.assets.private=True
    with pytest.raises(PermissionError):jobs.metadata(request)
    assert reads==[]
    assert jobs.metadata(request.model_copy(update={'confirm_private':True}))[1]


def test_empty_prompt_refuses_metadata_before_content(admitted_service):
    from modellab.fine_tuning.gpt2_comparison import ComparisonJobs
    runs,_,request=selected_run(admitted_service)
    with pytest.raises(ValueError):ComparisonJobs(runs,lease_verifier=lambda _:True).metadata(request.model_copy(update={'prompt':''}))


@pytest.mark.parametrize('values',[(float('nan'),0.),(-.1,1.1),(.1,.2)])
def test_probability_vector_rejects_nonfinite_negative_or_wrong_mass(values):
    from modellab.fine_tuning.gpt2_comparison import probability_values
    raw=struct.pack('<2f',*values)
    with pytest.raises(ValueError):probability_values(raw,2)


def test_probability_vector_preserves_measured_values():
    from modellab.fine_tuning.gpt2_comparison import probability_values
    raw=struct.pack('<2f',.25,.75)
    assert probability_values(raw,2)==(.25,.75)


from test_gpt2_segments import structural_runtime  # noqa: E402,F401


@pytest.fixture
def comparison_runtime(structural_runtime,monkeypatch,request):
    lease_case=getattr(request,'param','compare')
    import test_gpt2_segments as segments
    from types import SimpleNamespace
    from modellab.fine_tuning import gpt2_comparison as comparison,gpt2_runtime,gpt2_publication
    from modellab.fine_tuning.gpt2_contracts import CompareRequest
    from modellab.fine_tuning.gpt2_preparation import digest
    runs,run,training_workers,budgets,events=structural_runtime
    body=json.loads((runs.worker.store.root/run.id/'gpt2/preparation.json').read_text());product=body['preparation']
    identity=run.config['gpt2_product']['identity']
    numerical=digest(dict(base=identity['base_digest'],documents=product['train']+product['validation'],exclusions=product['excluded'],windows=product['windows'],scope=product['base_training_scope'],split_seed=42))
    saved_bytes=segments.saved_bytes
    def actual_identity_bytes(identity,step):
        raw,_=saved_bytes(identity,step);size=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+size])
        manifest=json.loads(header['__metadata__']['manifest']);manifest['preparation']=numerical
        model=json.loads(header['__metadata__']['product']);model['numerical_preparation_revision']=numerical
        header['__metadata__']={'manifest':json.dumps(manifest),'product':json.dumps(model)}
        encoded=json.dumps(header,separators=(',',':')).encode()
        return struct.pack('<Q',len(encoded))+encoded+raw[8+size:],numerical
    monkeypatch.setattr(segments,'saved_bytes',actual_identity_bytes)
    training_runtime=gpt2_runtime.checked_runtime(runs.assets.executor,None,SimpleNamespace(run_id=run.id,assert_active=lambda:None))
    training_command=training_runtime.ProductWorker.command
    def actual_numerical(self,name,payload):
        result=training_command(self,name,payload)
        if name in {'open','restore'}:result['numerical_preparation_revision']=numerical
        return result
    monkeypatch.setattr(training_runtime.ProductWorker,'command',actual_numerical)
    runs.worker._hand_over_safely();runs.worker._thread.join(5)
    run=runs.worker.store.get(run.id,measure=False);assert run.status=='finished',run.error
    saved=gpt2_publication.committed_steps(runs.worker.store,run)
    request=CompareRequest(run_id=run.id,zero_revision=saved[0].revision,step=2,expected_revision=saved[2].revision,prompt='hello',operation_id=str(uuid4()))
    parent=runs.data_dir/'gpt2-work'/request.operation_id
    owned=runs.data_dir/'owned-config.json';owned.write_text('{"n_layer":1,"n_embd":8,"vocab_size":16}')
    closed=[];operations=[];fault=[None]
    from modellab.fine_tuning.gpt2_no_native import job_identity
    kind='prepare' if lease_case=='prepare' else 'compare'
    job_id='job_'+uuid4().hex
    record=dict(info=dict(job_id=job_id,kind=kind,operation_id=request.operation_id),request=request.model_dump(mode='json'),
        source_id=runs.assets._asset_metadata(identity['asset_id'])[0].source_id,effective_private=False)
    ticket=(None if lease_case=='missing' else runs.worker.pending_job_custody(operation_id=request.operation_id,kind=kind,
        job_id=job_id,request_digest=job_identity(record)))
    context=runs.worker.auxiliary_job(operation_id=request.operation_id,kind=kind,check_stop=lambda:None)
    lease=context.__enter__()
    # Job dispatch/queued record and its guard are root-owned integration. This
    # provider regression uses the actual pending ticket + exact heavy lease;
    # it creates its output parent only after the existing predecessor guard.
    parent.mkdir()
    assert lease.custody is ticket and not hasattr(lease,'kind')
    if ticket is not None:assert ticket.matches_lease(lease)
    owners=lease._owners
    native_runtime=training_runtime  # Numerical test doubles only; comparison ownership is real above.
    Native=native_runtime.ProductWorker
    class CompareNative(Native):
        def __init__(self,*args,**kwargs):
            assert all(owner.closed and owner.process.poll()==0 for owner in closed)
            super().__init__(*args,**kwargs);self.probe={'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}}
            self._failure=None;operations.append(self.operation)
            if fault[0]=='guard_boolean_alias':self.probe['guard']['network_refused']=1
            if fault[0]=='profile':self.profile_revision=None
        def command(self,name,payload):
            if name=='inspect':return {'base_digest':identity['base_digest'],'shape_class':'development'}
            assert name=='compare'
            if fault[0]=='second_failure' and self.step:raise RuntimeError('Second observation refused')
            values=[.1]*8+[.025]*8
            if self.step and fault[0]!='token_text':values.reverse()
            raw=struct.pack('<16f',*values);(self.job/'output/probabilities.f32').write_bytes(raw)
            ids=[1,2]
            expected=self.operation['observation']['prompt_ids']
            assert expected is None if len(operations)==1 else expected==ids
            result={key:identity[key] for key in ('run_id','lineage_revision','preparation_revision','product_preparation_revision','source_revision','runtime_revision','guard_revision','policy_revision')}
            heldout=digest(dict(version=1,windows=[w for w in product['windows'] if w['split']=='validation'],targets=product['validation_targets'],numerical_preparation_revision=numerical))
            result.update(step=self.step,base_digest=identity['base_digest'],numerical_preparation_revision=numerical,
                tokeniser_revision=body['asset']['tokeniser_revision'],heldout_revision=heldout,heldout_target_count=product['validation_targets'],mean_loss=1.5 if self.step==0 else 2.5,
                prompt_sha256=hashlib.sha256(b'hello').hexdigest(),prompt_ids=ids,
                top_tokens=[{'id':i,'piece':str(i)} for i in (range(8) if self.step==0 else range(8,16))],
                probability_vector=dict(name='probabilities.f32',length=len(raw),sha256=hashlib.sha256(raw).hexdigest(),vocab_size=16,dtype='float32-le'),available=False,
                operation_cpu_seconds=.01,operation_wall_seconds=.02)
            if fault[0]=='heldout' and self.step:result['heldout_revision']='0'*64
            if fault[0]=='prompt' and self.step:result['prompt_ids']=[2,1]
            if fault[0]=='tokeniser' and self.step:result['tokeniser_revision']='0'*64
            if fault[0]=='vector':result['probability_vector']['sha256']='0'*64
            if fault[0]=='token_text' and self.step:result['top_tokens']=[{'id':i,'piece':'other' if i==0 else str(i)} for i in range(8)]
            return result
        def close(self):
            super().close();closed.append(self)
            path=self.job/'supervisor.json';receipt=json.loads(path.read_text())
            receipt.update(rss_sample_count=1,peak_sampled_child_rss_bytes=1024,sample_interval_ms=125)
            path.write_text(json.dumps(receipt))
    class Input:
        @classmethod
        def capture(cls,path,limit):
            value=cls();value.path=path;value.raw=path.read_bytes();assert len(value.raw)<=limit
            value.length=len(value.raw);value.sha256=hashlib.sha256(value.raw).hexdigest();return value
        def recheck(self):
            if self.path.read_bytes()!=self.raw:raise ValueError('Input changed')
        def read(self):self.recheck();return self.raw
        def record(self,name):self.recheck();return dict(name=name,length=self.length,sha256=self.sha256)
    comparison_runtimes=[]
    def checked(*args,**kwargs):
        from contextlib import contextmanager
        @contextmanager
        def polling():yield lambda: value.recheck()
        value=SimpleNamespace(ProductWorker=CompareNative,InputFile=Input,SessionBudget=native_runtime.SessionBudget,
            execution_identity=native_runtime.execution_identity,recheck=lambda:lease.assert_active(),polling=polling)
        comparison_runtimes.append(value)
        return value
    from modellab.fine_tuning import gpt2_assets
    segments.structural_constructor(monkeypatch,gpt2_assets,comparison_runtimes)
    from contextlib import contextmanager
    @contextmanager
    def structural_access(runs,run,asset,access,private,confirm,health):
        # This fixture has synthetic assets. Concrete metadata pins have their
        # own file-backed tests and the actual-dispatch copy regression.
        def check():
            health();runs.assets._authorise(access,confirm,'compare');runs.recheck_run(run)
        yield check
    monkeypatch.setattr(comparison,'CheckedComparisonAccess',structural_access)
    monkeypatch.setattr(comparison,'checked_runtime',checked,raising=False)
    provider=comparison.ComparisonJobs(runs,lease_verifier=runs.worker.verifies_auxiliary_lease)
    try:
        yield provider,request,lease,owners,closed,operations,fault
    finally:
        for owner,_ in owners:owner.abort()
        if ticket is not None:ticket.seal_no_native()
        lease.confirm_teardown();context.__exit__(None,None,None)
        if ticket is not None:ticket.finish()
        assert not runs.worker._pending_custody and runs.worker._auxiliary is None


def test_sequential_comparison_keeps_worse_loss_and_exact_union(comparison_runtime):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    result=provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:(check(),result)[1])
    assert result.revision==request.expected_revision and result.zero_revision==request.zero_revision
    assert result.zero_mean_loss==1.5 and result.final_mean_loss==2.5
    assert result.prompt_ids==[1,2] and len(result.zero_next_tokens)==len(result.final_next_tokens)==16
    assert [t.id for t in result.zero_next_tokens]==[t.id for t in result.final_next_tokens]
    assert len(owners)==len(closed)==2 and all(w.process.poll()==0 for w,_ in owners)
    assert operations[0]['observation']['prompt_ids'] is None and operations[1]['observation']['prompt_ids']==[1,2]
    assert closed[0].session_budget is closed[1].session_budget


def test_same_token_id_with_different_text_in_the_two_saved_states_is_refused(comparison_runtime):
    # Both arms name their top tokens by ID and text; the union keeps one text per ID, so
    # an ID whose text differs between the step 0 save and the chosen save is refused.
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    fault[0]='token_text'
    with pytest.raises(ValueError) as refused:
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:(check(),result)[1])
    assert str(refused.value)=='The two saved states give different text for the same token ID'


@pytest.mark.parametrize('failure',['second_failure','heldout','prompt','tokeniser','vector'])
def test_one_successful_arm_never_returns_partial_result(comparison_runtime,failure):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    fault[0]=failure
    with pytest.raises((ValueError,RuntimeError)):provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:(check(),result)[1])
    assert all(owner.process.poll() is not None for owner,_ in owners)


def test_view_revalidates_current_permission_without_models_or_execution_grants(comparison_runtime,monkeypatch):
    from modellab.fine_tuning import gpt2_comparison as comparison
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    result=provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda value,check:(check(),value)[1])
    grants=provider.runs._grants.copy()
    monkeypatch.setattr(comparison,'checked_runtime',lambda *a,**k:(_ for _ in ()).throw(AssertionError('Passive view starts models')))
    assert provider.view(request,result,False)==result
    assert provider.runs._grants==grants and len(owners)==2
    provider.assets.private=True
    with pytest.raises(PermissionError):provider.view(request,result,False)
    assert provider.view(request,result,True).effective_private is True
    with pytest.raises(ValueError):provider.view(request,result.model_copy(update={'revision':'0'*64}),True)


def test_publication_callback_keeps_handles_and_refuses_revoked_authority(comparison_runtime,monkeypatch):
    from contextlib import contextmanager
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    opened=provider.runs.open_owned;holding=[];published=[]
    @contextmanager
    def tracked(*args,**kwargs):
        with opened(*args,**kwargs) as value:
            holding.append(True)
            try:yield value
            finally:holding.pop()
    monkeypatch.setattr(provider.runs,'open_owned',tracked)
    def publish(result,recheck):
        assert holding==[True] and len(closed)==2
        provider.assets.private=True
        recheck()
        published.append(result)
        return result
    with pytest.raises(PermissionError):provider.execute(request,lease=lease,check_stop=lambda:None,publish=publish)
    assert not holding and not published and all(owner.process.poll()==0 for owner,_ in owners)


@pytest.mark.parametrize('field',['zero_revision','expected_revision'])
def test_swapped_saved_revision_refuses_before_child(comparison_runtime,field):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    request=request.model_copy(update={field:'0'*64})
    with pytest.raises(ValueError):provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:result)
    assert owners==[]


def test_saved_zero_can_be_observed_in_both_arms(comparison_runtime):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    request=request.model_copy(update={'step':0,'expected_revision':request.zero_revision})
    result=provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:(check(),result)[1])
    assert result.zero_mean_loss==result.final_mean_loss and len(result.zero_next_tokens)==8
    assert len(owners)==2 and all(owner.process.poll()==0 for owner,_ in owners)


@pytest.mark.parametrize('change',['private','cancel'])
def test_revoke_between_arms_does_not_launch_second_or_publish(comparison_runtime,monkeypatch,change):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    arm=provider._arm;cancelled=[False];published=[]
    def first(*args,**kwargs):
        result=arm(*args,**kwargs)
        if change=='private':provider.assets.private=True
        else:cancelled[0]=True
        return result
    def stop():
        if cancelled[0]:raise InterruptedError('Cancelled')
    monkeypatch.setattr(provider,'_arm',first)
    with pytest.raises((PermissionError,InterruptedError)):
        provider.execute(request,lease=lease,check_stop=stop,publish=lambda result,check:published.append(result))
    assert len(owners)==1 and owners[0][0].process.poll()==0 and not published


def test_publication_refusal_has_no_returned_receipt(comparison_runtime):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    def refuse(result,check):check();raise OSError('Injected final rename refusal')
    with pytest.raises(OSError):provider.execute(request,lease=lease,check_stop=lambda:None,publish=refuse)
    assert len(owners)==2 and all(owner.process.poll()==0 for owner,_ in owners)


def test_live_watchdog_keeps_inputs_held_until_confirmed_settlement(comparison_runtime,monkeypatch):
    import threading,time
    from contextlib import contextmanager
    from modellab.fine_tuning import gpt2_comparison as comparison
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    released=threading.Event();entered=threading.Event();holding=[];errors=[];published=[]
    checked=comparison.checked_runtime;opened=provider.runs.open_owned
    @contextmanager
    def held(*args,**kwargs):
        with opened(*args,**kwargs) as value:
            holding.append(True)
            try:yield value
            finally:holding.pop()
    def watch(*args,**kwargs):
        runtime=checked(*args,**kwargs);native=runtime.ProductWorker
        class Watched(native):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                self._watchdog_thread=threading.Thread(target=lambda:(entered.set(),released.wait(10)))
                self._watchdog_thread.start()
        runtime.ProductWorker=Watched;return runtime
    def execute():
        try:provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:published.append(result))
        except BaseException as error:errors.append(error)
    # The watchdog is let go only after the comparison has judged its closed worker's exit
    # with the watchdog still alive. Releasing on `closed` alone raced that judgement on a
    # busy machine: the worker then looked settled and the comparison went on to publish.
    from modellab.fine_tuning import gpt2_assets as assets
    judged=threading.Event();unsettled=assets.worker_unsettled
    def judge(worker):
        try:return unsettled(worker)
        finally:
            if getattr(worker,'closed',False):judged.set()
    monkeypatch.setattr(comparison,'checked_runtime',watch);monkeypatch.setattr(provider.runs,'open_owned',held)
    monkeypatch.setattr(assets,'worker_unsettled',judge)
    thread=threading.Thread(target=execute);thread.start()
    try:
        assert entered.wait(30)
        deadline=time.monotonic()+30
        while not closed and time.monotonic()<deadline:time.sleep(.01)
        assert judged.wait(30),'the comparison never judged its closed worker'
        assert thread.is_alive() and holding==[True] and not published
        with pytest.raises(RuntimeError):lease.confirm_teardown()
    finally:
        released.set()
        for owner,_ in owners:owner._watchdog_thread.join(30)
        thread.join(30)
    assert not thread.is_alive() and not holding and errors and not published


def test_isolated_acceptance_measurements_keep_visible_activation_label(comparison_runtime):
    from types import SimpleNamespace
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    provider.assets.executor=SimpleNamespace(activation_mode='isolated_acceptance')
    result=provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda value,check:(check(),value)[1])
    assert result.activation_mode=='isolated_acceptance'
    assert provider.view(request,result,False).activation_mode=='isolated_acceptance'


@pytest.mark.parametrize('changed',['probabilities','zero'])
def test_final_publication_recheck_refuses_changed_owned_evidence(comparison_runtime,changed):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    def publish(result,recheck):
        if changed=='probabilities':
            path=owners[0][0].job/'output/probabilities.f32';path.write_bytes(b'\0'*64)
        else:
            path=provider.runs.worker.store.root/request.run_id/'gpt2/checkpoints/step_0/step-0.safetensors';path.unlink()
        recheck()
        return result
    with pytest.raises((ValueError,OSError)):
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=publish)
    assert all(owner.process.poll()==0 for owner,_ in owners)


def test_one_budget_expires_between_closed_arms(comparison_runtime,monkeypatch):
    import time
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    arm=provider._arm
    def expire(*args,**kwargs):
        result=arm(*args,**kwargs);closed[0].session_budget.deadline_monotonic=time.monotonic()-1;return result
    monkeypatch.setattr(provider,'_arm',expire)
    with pytest.raises(TimeoutError):provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:result)
    assert len(owners)==1 and owners[0][0].process.poll()==0


@pytest.mark.parametrize('fault_name',['guard_boolean_alias','profile'])
def test_unconfirmed_guard_metadata_cannot_publish(comparison_runtime,fault_name):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    fault[0]=fault_name
    with pytest.raises(ValueError):provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:result)
    assert all(owner.process.poll() is not None for owner,_ in owners)


@pytest.mark.parametrize('comparison_runtime',['prepare','missing'],indirect=True)
def test_real_lease_requires_attached_comparison_custody(comparison_runtime):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    assert provider.runs.worker.verifies_auxiliary_lease(lease)
    with pytest.raises(ValueError,match='ownership'):
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:result)
    assert owners==[]


def test_actual_scheduler_lease_must_match_requested_operation(comparison_runtime):
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    request=request.model_copy(update={'operation_id':str(uuid4())})
    with pytest.raises(ValueError,match='ownership'):
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda result,check:result)
    assert owners==[]


def test_foreign_real_scheduler_lease_cannot_authorise_comparison(comparison_runtime,tmp_path):
    from test_gpt2_training import worker_at
    provider,request,lease,owners,closed,operations,fault=comparison_runtime
    folder=tmp_path/'foreign-scheduler';folder.mkdir()
    other=worker_at(folder)
    ticket=other.pending_job_custody(operation_id=request.operation_id,kind='compare',job_id='job_'+uuid4().hex,request_digest='a'*64)
    try:
        with other.auxiliary_job(operation_id=request.operation_id,kind='compare',check_stop=lambda:None) as foreign:
            try:
                assert ticket.matches_lease(foreign) and other.verifies_auxiliary_lease(foreign)
                with pytest.raises(ValueError,match='ownership'):
                    provider.execute(request,lease=foreign,check_stop=lambda:None,publish=lambda result,check:result)
                assert owners==[] and ticket.ever_registered==0
            finally:
                ticket.seal_no_native();foreign.confirm_teardown()
        ticket.finish()
    finally:other.shutdown(1)


def test_copy_polling_does_not_rehash_saved_checkpoints(comparison_runtime,monkeypatch):
    from modellab.fine_tuning.gpt2_publication import OpenCheckpoint
    provider,request,lease,*_=comparison_runtime
    original=OpenCheckpoint.recheck;arm=provider._arm;reads=[]
    def counted(self):
        reads.append(self.record.step)
        return original(self)
    def copying(*args,**kwargs):
        check=args[6]
        before=len(reads)
        for _ in range(16):check()
        assert len(reads)==before, 'copy polling hashes whole saved files repeatedly'
        return arm(*args,**kwargs)
    monkeypatch.setattr(OpenCheckpoint,'recheck',counted)
    monkeypatch.setattr(provider,'_arm',copying)
    provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda value,check:(check(),value)[1])
    assert reads.count(0)>=4 and reads.count(2)>=4


def test_saved_mutation_after_first_arm_refuses_second(comparison_runtime,monkeypatch):
    provider,request,lease,owners,*_=comparison_runtime
    arm=provider._arm;published=[]
    def changed(*args,**kwargs):
        value=arm(*args,**kwargs)
        path=provider.runs.worker.store.root/request.run_id/'gpt2/checkpoints/step_0/step-0.safetensors'
        raw=path.read_bytes();path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        return value
    monkeypatch.setattr(provider,'_arm',changed)
    with pytest.raises((ValueError,OSError)):
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda value,check:published.append(value))
    assert len(owners)==1 and not published


@pytest.mark.parametrize('revocation',['source','private','cancel'])
def test_copy_polling_still_refuses_current_revocation(comparison_runtime,monkeypatch,revocation):
    from modellab.fine_tuning import gpt2_comparison as comparison
    provider,request,lease,owners,*_=comparison_runtime
    checked=comparison.checked_runtime;revoked=[False];published=[]
    def runtime(*args,**kwargs):
        value=checked(*args,**kwargs);original=value.recheck
        def recheck():
            if revoked[0] and revocation=='source':raise ValueError('Execution source changed')
            original()
        value.recheck=recheck
        return value
    def stop():
        if revoked[0] and revocation=='cancel':raise InterruptedError('Cancelled')
    def copying(*args,**kwargs):
        revoked[0]=True
        if revocation=='private':provider.assets.private=True
        args[6]()
        pytest.fail('Revoked copy callback was admitted')
    monkeypatch.setattr(comparison,'checked_runtime',runtime)
    monkeypatch.setattr(provider,'_arm',copying)
    with pytest.raises((ValueError,PermissionError,InterruptedError)):
        provider.execute(request,lease=lease,check_stop=stop,publish=lambda value,check:published.append(value))
    assert not owners and not published


def test_same_step_mutation_at_publication_is_refused(comparison_runtime):
    provider,request,lease,*_=comparison_runtime
    request=request.model_copy(update={'step':0,'expected_revision':request.zero_revision})
    def publish(value,check):
        path=provider.runs.worker.store.root/request.run_id/'gpt2/checkpoints/step_0/step-0.safetensors'
        raw=path.read_bytes();path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        check()
        pytest.fail('Changed saved state published')
    with pytest.raises((ValueError,OSError)):
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=publish)


def test_copy_polling_refuses_saved_file_mutation_before_launch(comparison_runtime,monkeypatch):
    provider,request,lease,owners,*_=comparison_runtime
    def copying(*args,**kwargs):
        path=provider.runs.worker.store.root/request.run_id/'gpt2/checkpoints/step_0/step-0.safetensors'
        raw=path.read_bytes();path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        args[6]()
        pytest.fail('Changed saved source passed copy polling')
    monkeypatch.setattr(provider,'_arm',copying)
    with pytest.raises((ValueError,OSError)):
        provider.execute(request,lease=lease,check_stop=lambda:None,publish=lambda value,check:value)
    assert not owners


def test_actual_dispatch_copy_polls_do_not_reconstruct_run_catalogue(comparison_runtime,monkeypatch,tmp_path):
    import threading
    from contextlib import contextmanager
    from modellab.fine_tuning.gpt2_jobs import JobService,Job
    from modellab.fine_tuning.gpt2_assets import ProductAssetReceipt
    from modellab.fine_tuning import gpt2_contracts as c
    provider,request,lease,owners,*_=comparison_runtime
    jobs=JobService.__new__(JobService)
    jobs.assets=provider.assets;jobs.comparisons=provider;jobs._lock=threading.RLock();jobs._closed=False;jobs._unreconciled=False
    jobs._save=lambda job:None
    @contextmanager
    def existing_owned_lease(**kwargs):
        kwargs['check_stop']()
        yield lease
    jobs.lease_factory=existing_owned_lease
    def finish(job,current=None,context=None):
        if current is not None:current.confirm_teardown();context.__exit__(None,None,None)
    jobs._finish_custody=finish
    source_id,private=provider.metadata(request)
    job=Job(c.JobInfo(job_id='job_'+'e'*32,operation_id=request.operation_id,kind='compare',status='queued',result=None,error=None),request,source_id,private,threading.Event())
    source=tmp_path/'bounded-copy-input';source.mkdir()
    for name in ('config.json','tokenizer.json','tokenizer_config.json'):(source/name).write_bytes(b'{}')
    (source/'model.safetensors').write_bytes(bytes(2*1024**2))
    target=tmp_path/'bounded-copy-output';target.mkdir();completed=[]
    class CopyComplete(Exception):pass
    def copy(runtime,receipt,lease,budget,operation,inputs,check,*args):
        with monkeypatch.context() as patch:
            patch.setattr(provider.runs.worker.store,'_info',lambda *a,**k:pytest.fail('poll reconstructed RunInfo'))
            with ProductAssetReceipt(source,lambda:None) as real_receipt:real_receipt.copy_to(target,check)
        completed.append(True)
        raise CopyComplete()
    monkeypatch.setattr(provider,'_arm',copy)
    jobs._run(job)
    assert completed==[True] and not owners
    assert (target/'model.safetensors').stat().st_size==2*1024**2
