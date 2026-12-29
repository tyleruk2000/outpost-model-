"""Queue orchestration uses structural fixtures, not invented inference evidence."""
import copy
import json
import threading
from types import SimpleNamespace

import pytest
from test_chat_tuning_runs import saved_zero
from modellab.tuning import chat_lesson_contract as c
from modellab.errors import LabError


@pytest.fixture
def final_run(saved_zero):
    from modellab.training.worker import TrainingWorker
    from modellab.events import EventBus
    from modellab.tuning.chat_run import ChatRunService
    from modellab.tuning.chat_saved import read_saved
    store,run,inputs,payload,_=saved_zero
    n=int.from_bytes(payload[:8],'little');header=json.loads(payload[8:8+n])
    manifest=json.loads(header['__metadata__']['manifest']);manifest.update(step=12,next_cursor=12)
    shapes=manifest['named_shapes'];specs={'rng.cpu':('U8',[5056])}
    for name,shape in shapes.items():
        specs['adapter.'+name]=('F32',shape)
        for field in ('step','exp_avg','exp_avg_sq'):
            specs[f'adam.{field}.{name}']=('F32',[] if field=='step' else shape)
    cursor=0;header={'__metadata__':{'manifest':json.dumps(manifest)}}
    for name,(dtype,shape) in specs.items():
        count=1
        for size in shape:count*=size
        length=count*(1 if dtype=='U8' else 4)
        header[name]=dict(dtype=dtype,shape=shape,data_offsets=[cursor,cursor+length]);cursor+=length
    raw=json.dumps(header).encode();data=len(raw).to_bytes(8,'little')+raw+bytes(cursor)
    store.save_step(run.id,'checkpoints',12,lambda out:out.write(data),exclusive=True)
    store.set_status(run.id,'running');run=store.get(run.id,measure=False)
    bus=EventBus();events=[];bus.listen(events.append)
    worker=TrainingWorker(store.root.parent,bus,store);worker._run_id=run.id
    service=ChatRunService(store.root.parent,worker,None)
    ctx=SimpleNamespace(run=run,store=store,chat_service=service,chat_inputs=inputs,
                        should_stop=lambda:False,wait_if_paused=lambda:None,_chat_force_stop=threading.Event())
    saved=read_saved(store,run,12)
    return ctx,saved,events


def illustrated_envelope(ctx,saved,*,incomplete=False):
    from modellab.tuning.chat_results import make_envelope
    value=copy.deepcopy(c.contract_examples()['comparison'])
    value.update(run_id=ctx.run.id,identity=ctx.chat_inputs.identity.model_dump(mode='json'),checkpoint_revision=saved.revision)
    value.pop('receipt_revision');value['receipt_revision']=c.digest(value)
    return make_envelope(value,{'failures':{'base':'unavailable' if incomplete else None,'tuned':None}})


def test_missing_comparison_is_passive_and_pending(saved_zero,monkeypatch):
    from modellab.tuning.chat_comparison import saved_comparison
    import subprocess
    monkeypatch.setattr(subprocess,'Popen',lambda *_a,**_kw:pytest.fail('Passive reader launched a process'))
    store,run,*_=saved_zero
    response,status,reason=saved_comparison(store,run)
    assert response.status=='pending' and response.result is None
    assert status=='pending' and reason
    assert not (store.root/run.id/'comparison.json').exists()


@pytest.mark.parametrize('incomplete',[False,True])
def test_hook_owns_slot_and_notifies_every_durable_phase(final_run,monkeypatch,incomplete):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    ctx,saved,events=final_run;envelope=illustrated_envelope(ctx,saved,incomplete=incomplete)
    checks=[]
    def evaluate(receipt,run_id,identity,actual,**kwargs):
        assert ctx.chat_service.worker.active_run_id==run_id
        assert ctx.chat_service.busy
        assert kwargs['worker_factory'] is not None
        for phase in ('base','tuned','measured'):kwargs['phase_changed'](phase)
        return envelope
    monkeypatch.setattr(e,'evaluate_comparison',evaluate)
    monkeypatch.setattr(e,'recheck_comparison_inputs',lambda *args:checks.append('publication'))
    q.finish_comparison(ctx,object(),saved,training=SimpleNamespace(closed=True))
    assert checks==['publication']
    assert (ctx.store.root/ctx.run.id/'comparison.json').exists()
    updates=[event for event in events if event['type']=='run.status']
    assert [event['comparison_phase'] for event in updates]==['base','tuned','measured','published']
    assert all(event['status']=='running' for event in updates)
    assert updates[-1]['comparison_status']==('incomplete' if incomplete else 'complete')
    assert not ctx.chat_service.busy


def test_unreaped_training_child_cannot_start_evaluation(final_run,monkeypatch):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    ctx,saved,_=final_run
    monkeypatch.setattr(e,'evaluate_comparison',lambda *_a,**_kw:pytest.fail('Unreaped training child was reused'))
    with pytest.raises(LabError):q.finish_comparison(ctx,object(),saved,training=SimpleNamespace(closed=False))
    assert not (ctx.store.root/ctx.run.id/'comparison.json').exists()


@pytest.mark.parametrize('failure',[TimeoutError('bound'),ValueError('changed identity')])
def test_evaluator_failure_preserves_training_and_reports_incomplete(final_run,monkeypatch,failure):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    ctx,saved,events=final_run;before=ctx.store.checkpoint_path(ctx.run.id,12).read_bytes()
    def evaluate(*_a,**_kw):raise failure
    monkeypatch.setattr(e,'evaluate_comparison',evaluate)
    q.finish_comparison(ctx,object(),saved,training=SimpleNamespace(closed=True))
    assert ctx.store.checkpoint_path(ctx.run.id,12).read_bytes()==before
    assert not (ctx.store.root/ctx.run.id/'comparison.json').exists()
    response,status,reason=q.saved_comparison(ctx.store,ctx.run)
    assert response.status=='failed' and status=='incomplete' and reason
    assert events[-1]['comparison_phase']=='failed'


def test_stop_during_evaluation_withholds_publication(final_run,monkeypatch):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    ctx,saved,events=final_run
    def evaluate(*args,**kwargs):
        kwargs['phase_changed']('base')
        ctx._chat_force_stop.set();kwargs['check_stop']()
    monkeypatch.setattr(e,'evaluate_comparison',evaluate)
    with pytest.raises(InterruptedError):q.finish_comparison(ctx,object(),saved,training=SimpleNamespace(closed=True))
    assert not (ctx.store.root/ctx.run.id/'comparison.json').exists()
    assert events[-1]['comparison_phase']=='stopped'
    assert ctx.store.checkpoint_path(ctx.run.id,12).exists()
    assert not ctx.chat_service.busy


def test_prepublication_recheck_is_mandatory(final_run,monkeypatch):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    ctx,saved,events=final_run;envelope=illustrated_envelope(ctx,saved)
    monkeypatch.setattr(e,'evaluate_comparison',lambda *_a,**_kw:envelope)
    def changed(*args):raise ValueError('dependencies changed after evaluation')
    monkeypatch.setattr(e,'recheck_comparison_inputs',changed)
    q.finish_comparison(ctx,object(),saved,training=SimpleNamespace(closed=True))
    assert not (ctx.store.root/ctx.run.id/'comparison.json').exists()
    assert not list((ctx.store.root/ctx.run.id).glob('comparison-*.writing'))
    assert events[-1]['comparison_status']=='incomplete'


def test_available_partial_evidence_is_not_labelled_complete(final_run,monkeypatch):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    from modellab.tuning.chat_results import publish_comparison
    from modellab.tuning.chat_saved import run_evidence
    ctx,saved,_=final_run;envelope=illustrated_envelope(ctx,saved,incomplete=True)
    publish_comparison(ctx.store.root/ctx.run.id,envelope,lambda:None)
    monkeypatch.setattr(q,'read_receipt',lambda *_:object())
    monkeypatch.setattr(e,'read_verified_comparison',lambda *_:c.ComparisonResponse(
        run_id=ctx.run.id,status='available',reason=None,result=c.Comparison.model_validate(envelope['comparison'])))
    monkeypatch.setattr(e,'evaluate_comparison',lambda *_a,**_kw:pytest.fail('GET performed inference'))
    response,status,reason=q.saved_comparison(ctx.store,ctx.run)
    assert response.status=='available' and status=='incomplete' and 'base' in reason
    evidence,_=run_evidence(ctx.store,ctx.run)
    assert evidence.comparison_status=='incomplete'


def test_interrupted_phase_read_is_passive(final_run):
    from modellab.tuning import chat_comparison as q
    ctx,saved,_=final_run;q._state(ctx,saved,'base','running','Comparing the base arm.')
    path=ctx.store.root/ctx.run.id/q.STATE;before=path.read_bytes()
    ctx.store.set_status(ctx.run.id,'interrupted')
    run=ctx.store.get(ctx.run.id,measure=False)
    response,status,reason=q.saved_comparison(ctx.store,run)
    assert response.status=='failed' and status=='incomplete'
    assert path.read_bytes()==before


def test_service_allocates_evaluation_before_constructor_and_releases_after_reap(final_run,monkeypatch):
    from modellab.tuning import chat_evaluation as e
    ctx,saved,_=final_run;attempts=[]
    class Refused(e.EvaluationWorker):
        def __init__(self,*_a,**_kw):
            self.closed=False;self.process=SimpleNamespace(poll=lambda:0 if self.closed else None)
            assert ctx.chat_service.busy
            raise RuntimeError('constructor failed after spawn')
        def abort(self):
            attempts.append('reaped');self.closed=True
    monkeypatch.setattr(e,'EvaluationWorker',Refused)
    with pytest.raises(RuntimeError,match='constructor failed'):
        ctx.chat_service.allocate_evaluation(object(),ctx.chat_inputs.identity,saved,'base')
    assert attempts==['reaped'] and not ctx.chat_service.busy


def test_normal_stop_callback_never_takes_worker_condition(final_run,monkeypatch):
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    ctx,saved,events=final_run
    def forbidden():raise AssertionError('watchdog must not acquire worker condition')
    ctx.should_stop=forbidden
    def evaluate(*args,**kwargs):
        kwargs['check_stop']()
        ctx.chat_service.worker._stop_requested=True
        kwargs['check_stop']()
    monkeypatch.setattr(e,'evaluate_comparison',evaluate)
    with pytest.raises(InterruptedError):
        q.finish_comparison(ctx,object(),saved,training=SimpleNamespace(closed=True))
    assert events[-1]['comparison_phase']=='stopped'
    assert not ctx.chat_service.busy


from test_chat_tuning_custody import injected_lifecycle
from prerequisites import needs_measured_mac, needs_optional_runtime


# injected_lifecycle states the available memory the constructors check.
@pytest.mark.parametrize('kind',[pytest.param('evaluation',marks=needs_optional_runtime),
                                  pytest.param('device',marks=[needs_measured_mac,needs_optional_runtime])])
def test_service_retains_actual_failed_constructor_until_reap(final_run,injected_lifecycle,kind,tmp_path):
    import time
    ctx,_,_=final_run
    receipt,identity,saved,children,attempts=injected_lifecycle
    service=ctx.chat_service;errors=[]
    def allocate():
        try:
            if kind=='evaluation':service.allocate_evaluation(receipt,identity,saved,'base',job_parent=tmp_path/'jobs')
            else:service.allocate_device(receipt,'cpu',job_parent=tmp_path/'jobs')
        except BaseException as error:errors.append(error)
    thread=threading.Thread(target=allocate);thread.start()
    try:
        deadline=time.monotonic()+5
        while not children and time.monotonic()<deadline:time.sleep(.01)
        assert len(children)==1
        child,wait=children[0]
        assert child.poll() is None and thread.is_alive() and service.busy
        with pytest.raises(LabError,match='not relinquished'):service.close(timeout=.05)
        assert service.busy and service._active
        child.wait=wait;child.kill();child.wait(timeout=3)
        thread.join(timeout=3)
        assert not thread.is_alive() and not service.busy
        assert len(errors)==1
        chain=[];error=errors[0]
        while error is not None:
            chain.append(str(error));error=error.__cause__ or error.__context__
        assert any('injected original probe failure' in item for item in chain)
    finally:
        for child,wait in children:
            child.wait=wait
            if child.poll() is None:child.kill()
            child.wait(timeout=3)
        thread.join(timeout=3)


def test_comparison_http_projects_partial_receipt_without_native_work(final_run,monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from modellab.errors import install_error_handler
    from modellab.tuning.chat_run_routes import router
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    from modellab.tuning.chat_results import publish_comparison
    ctx,saved,_=final_run;envelope=illustrated_envelope(ctx,saved,incomplete=True)
    publish_comparison(ctx.store.root/ctx.run.id,envelope,lambda:None)
    monkeypatch.setattr(q,'read_receipt',lambda *_:object())
    monkeypatch.setattr(e,'read_verified_comparison',lambda *_:c.ComparisonResponse(
        run_id=ctx.run.id,status='available',reason=None,result=c.Comparison.model_validate(envelope['comparison'])))
    import subprocess
    monkeypatch.setattr(subprocess,'Popen',lambda *_a,**_kw:pytest.fail('GET launched subprocess'))
    app=FastAPI();install_error_handler(app);app.state.worker=ctx.chat_service.worker;app.include_router(router)
    with TestClient(app) as client:
        evidence=client.get('/api/chat-tuning/runs/'+ctx.run.id)
        response=client.get('/api/chat-tuning/runs/'+ctx.run.id+'/comparison')
    assert evidence.status_code==response.status_code==200
    assert evidence.json()['comparison_status']=='incomplete'
    assert response.json()['status']=='available' and response.json()['result']==envelope['comparison']


def test_registry_passes_service_device_factory_and_reaps_on_helper_refusal(final_run,monkeypatch):
    ctx,_,_=final_run;service=ctx.chat_service;registry=service.devices;calls=[]
    receipt=SimpleNamespace(asset_revision=c.ASSET_REVISION)
    monkeypatch.setattr(registry,'_current',lambda device:(receipt,{}))
    child=SimpleNamespace()
    def factory(*args,**kwargs):
        assert registry.busy
        calls.append(('allocate',args,kwargs));return child
    def release(value):assert value is child;calls.append(('reap',))
    registry.worker_factory=factory;registry.worker_release=release
    def helper(receipt,device,app_revision,check_stop,*,job_parent,worker_factory):
        worker_factory(receipt,device,check_stop,job_parent=job_parent)
        raise RuntimeError('refused after constructor')
    registry.helper=helper
    with pytest.raises(LabError):registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    assert [call[0] for call in calls]==['allocate','reap'] and not registry.busy
    assert calls[0][1][:2]==(receipt,'cpu')


def test_closed_worker_with_live_watchdog_retains_custody(final_run,monkeypatch):
    from modellab.tuning import chat_evaluation as e
    from modellab.tuning.chat_custody import unsettled
    import time
    ctx,_,_=final_run;service=ctx.chat_service;release=threading.Event();registered=threading.Event();errors=[];children=[]
    class Closing(e.EvaluationWorker):
        def __init__(self,*_a,**_kw):
            self.closed=True;self.process=None;self.lock_fd=None
            self._watchdog_thread=threading.Thread(target=release.wait)
            self._watchdog_thread.start();children.append(self);registered.set()
            raise RuntimeError('constructor failed during watchdog join')
        def abort(self):
            self._watchdog_thread.join(timeout=.01)
            if self._watchdog_thread.is_alive():raise RuntimeError('watchdog exit unconfirmed')
    monkeypatch.setattr(e,'EvaluationWorker',Closing)
    def allocate():
        try:service.allocate_evaluation(object(),ctx.chat_inputs.identity,object(),'base')
        except BaseException as error:errors.append(error)
    thread=threading.Thread(target=allocate);thread.start()
    try:
        assert registered.wait(2);time.sleep(.03)
        assert unsettled(children[0])
        assert service.busy and thread.is_alive() and children[0] in service._active
        with pytest.raises(LabError):service.close(timeout=.03)
        release.set();thread.join(timeout=2)
        assert not thread.is_alive() and not service.busy and not unsettled(children[0])
        assert len(errors)==1 and 'constructor failed' in str(errors[0])
    finally:
        release.set();thread.join(timeout=2)
        for child in children:child._watchdog_thread.join(timeout=2)


@pytest.mark.parametrize('resource',['watchdog','process','lock'])
def test_returned_closed_worker_waits_for_every_owned_resource(final_run,resource):
    from modellab.tuning.chat_custody import unsettled
    ctx,_,_=final_run;service=ctx.chat_service;release=threading.Event();attempted=threading.Event()
    class Returned:
        closed=True
        def __init__(self):
            self.lock_fd=123 if resource=='lock' else None
            self.process=SimpleNamespace(poll=lambda:None if not release.is_set() else 0) if resource=='process' else None
            if resource=='watchdog':
                self._watchdog_thread=threading.Thread(target=release.wait);self._watchdog_thread.start()
        def abort(self):
            attempted.set()
            if not release.wait(.01):raise RuntimeError('owned resource exit unconfirmed')
            self.lock_fd=None
            if hasattr(self,'_watchdog_thread'):self._watchdog_thread.join(timeout=1)
    child=Returned();service._active.add(child)
    thread=threading.Thread(target=service.reap_native,args=(child,));thread.start()
    try:
        assert attempted.wait(2) and unsettled(child)
        assert thread.is_alive() and service.busy and child in service._active
        with pytest.raises(LabError):service.close(timeout=.03)
        release.set();thread.join(timeout=2)
        assert not thread.is_alive() and not service.busy and not unsettled(child)
    finally:
        release.set();thread.join(timeout=2)
        if hasattr(child,'_watchdog_thread'):child._watchdog_thread.join(timeout=2)


def test_a_comparison_saved_by_older_code_is_kept_and_the_reason_says_what_to_do(final_run,monkeypatch):
    """A lock change (lab-cug moved chat_tuning_evaluator and chat_tuning_device) makes a
    comparison saved before it fail its identity check. It is not deleted or rewritten,
    and the reason says why it may not read and how a new one is made."""
    from modellab.tuning import chat_comparison as q,chat_evaluation as e
    from modellab.tuning.chat_results import publish_comparison
    from modellab.tuning.chat_saved import run_evidence
    ctx,saved,_=final_run;envelope=illustrated_envelope(ctx,saved)
    publish_comparison(ctx.store.root/ctx.run.id,envelope,lambda:None)
    path=ctx.store.root/ctx.run.id/'comparison.json';before=path.read_bytes()
    monkeypatch.setattr(q,'read_receipt',lambda *_:object())
    def older(*_a):raise ValueError('saved evaluation source or checkpoint changed')
    monkeypatch.setattr(e,'read_verified_comparison',older)
    response,status,reason=q.saved_comparison(ctx.store,ctx.run)
    assert response.status=='failed' and response.result is None and status=='unavailable'
    assert 'saved by older code' in reason and 'reaches update 12' in reason
    assert path.read_bytes()==before
    evidence,_=run_evidence(ctx.store,ctx.run)
    assert evidence.comparison_status=='unavailable' and evidence.comparison_reason==reason
