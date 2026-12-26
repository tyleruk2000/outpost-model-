"""Parent lifecycle composition refuses generic starts and retains ordinary ownership."""
import pytest
from modellab.errors import LabError


def test_registered_kind_has_no_generic_model_capability():
    from modellab.kinds import registry
    registry.register_builtin()
    kind=registry.get('gpt2_lora')
    assert kind.capabilities==kind.abilities==kind.explore_panels==[]
    assert kind.settings()['fields']==[]
    with pytest.raises(LabError):kind.load(None,None,None,None)


def test_generic_start_cannot_supply_product_config(lab):
    response=lab.client.post('/api/runs',json={'kind':'gpt2_lora','config':{'steps':1,'gpt2_product':{}}})
    assert response.status_code in (409,422)
    assert lab.app.state.worker.store.list()==[]


def config(run_id='a'*12):
    from test_gpt2_checkpoint import identity
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_preparation import digest
    value=identity();value['run_id']=run_id
    operation_id=str(uuid4())
    value.pop('lineage_revision')
    value['lineage_revision']=digest(dict(version=1,identity=value,effective_private=False,start_operation_id=operation_id))
    return {'steps':3,'seed':42,'learning_rate':.005,'device':'cpu',
            'gpt2_product':{'version':1,'identity':value,'effective_private':False,'start_operation_id':operation_id}}


def worker_at(tmp_path):
    from modellab.kinds import registry
    registry.register_builtin()
    from modellab.events import EventBus
    from modellab.training.runs import RunStore
    from modellab.training.worker import TrainingWorker
    return TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path))


def test_continue_validates_native_restore_before_rewinding_history(tmp_path, monkeypatch):
    from types import SimpleNamespace
    worker=worker_at(tmp_path)
    run=worker.store.create('gpt2_lora',config(),run_id='a'*12)
    worker.store.set_status(run.id,'stopped')
    events=[]
    monkeypatch.setattr(worker,'_latest_continue_step',lambda run:1)
    monkeypatch.setattr(worker.store,'rewind',lambda *a:events.append('rewind'))
    def restore(run,lease,resume_step,**kwargs):
        assert worker._starting==run.id and lease.registered()
        events.append('actual_restore')
        raise ValueError('Native restore refused')
    worker.gpt2_runs=SimpleNamespace(open_training=restore,require_consent=lambda *a:None)
    with pytest.raises(ValueError,match='restore refused'):
        worker.start(run.id,resume=True)
    assert events==['actual_restore']
    assert worker._starting is None and worker._gpt2_lease is None
    worker.shutdown(1)


def test_ordinary_run_keeps_same_generation_across_launch_and_stop(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    from modellab.kinds import registry
    registry.register_builtin()
    worker=worker_at(tmp_path);entered=threading.Event();finish=threading.Event();seen=[]
    run=worker.store.create('gpt2_lora',config(),run_id='a'*12)
    worker.store.set_status(run.id,'stopped')
    monkeypatch.setattr(worker,'_latest_continue_step',lambda run:None)
    class Execution:
        resume_step=None
        def recheck(self):pass
        def close(self):pass
    def restore(run,lease,resume_step,**kwargs):
        seen.append(lease);return Execution()
    worker.gpt2_runs=SimpleNamespace(open_training=restore,require_consent=lambda *a:None)
    def train(ctx):
        assert ctx.gpt2_lease is seen[0] and ctx.gpt2_lease.registered()
        assert worker._run_id==run.id and worker._starting is None
        entered.set();assert finish.wait(5);ctx.should_stop()
    monkeypatch.setattr(registry.get('gpt2_lora'),'train',train)
    worker.start(run.id,resume=True)
    try:
        assert entered.wait(5)
        worker.stop(run.id)
        seen[0].assert_active()  # Graceful Stop must not revoke current segment.
    finally:
        finish.set();worker._thread.join(5);worker.shutdown(1)
    assert worker._gpt2_lease is None and not worker.work_status()[2]


def test_failed_run_thread_launch_releases_only_after_prepared_custody(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from modellab.catalogue import owner as catalogue_owner
    from modellab.kinds import registry
    registry.register_builtin();worker=worker_at(tmp_path)
    run=worker.store.create('gpt2_lora',config(),run_id='a'*12);worker.store.set_status(run.id,'stopped')
    monkeypatch.setattr(worker,'_latest_continue_step',lambda run:None)
    closed=[]
    execution=SimpleNamespace(resume_step=None,recheck=lambda:None,close=lambda:closed.append(True))
    worker.gpt2_runs=SimpleNamespace(open_training=lambda *a,**k:execution,require_consent=lambda *a:None)
    monkeypatch.setattr(catalogue_owner,'start_thread',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('thread refused')))
    with pytest.raises(RuntimeError,match='thread refused'):worker.start(run.id,resume=True)
    assert closed and worker._gpt2_lease is None and worker._run_id is None
    assert worker._starting is None
    worker.shutdown(1)


def test_stopped_queued_validation_keeps_claim_until_return_then_releases(tmp_path,monkeypatch):
    import threading
    from types import SimpleNamespace
    from modellab.kinds import registry
    registry.register_builtin();worker=worker_at(tmp_path)
    run=worker.store.create('gpt2_lora',config(),run_id='a'*12)
    monkeypatch.setattr(worker,'_latest_continue_step',lambda run:None)
    entered,release=threading.Event(),threading.Event();closed=[]
    def restore(*a,**k):
        entered.set();assert release.wait(5)
        return SimpleNamespace(resume_step=None,recheck=lambda:None,close=lambda:closed.append(True))
    worker.gpt2_runs=SimpleNamespace(open_training=restore,require_consent=lambda *a:None)
    thread=threading.Thread(target=worker._hand_over_safely)
    thread.start()
    try:
        assert entered.wait(5);worker.stop(run.id)
        assert worker._starting==run.id and worker._gpt2_lease is not None
    finally:
        release.set();thread.join(5)
    assert not thread.is_alive()
    assert closed and worker._starting is None and worker._gpt2_lease is None
    worker.shutdown(1)


def test_driver_reports_only_committed_boundaries_and_honours_graceful_stop():
    from types import SimpleNamespace
    from modellab.fine_tuning.gpt2_training import drive_gpt2
    calls=[];stopped=[False]
    class Execution:
        step=None
        identity={'goal':3}
        def pause_health(self):pass
        def advance(self):
            self.step=0 if self.step is None else self.step+1
            calls.append(('committed',self.step))
            if self.step==1:stopped[0]=True
            return SimpleNamespace(step=self.step,revision='a'*64),({'loss':1.5} if self.step else None)
    ctx=SimpleNamespace(run=SimpleNamespace(id='b'*12),should_stop=lambda:stopped[0],wait_if_paused=lambda:None,
                        report=lambda row:calls.append(('reported',row['step'])))
    drive_gpt2(ctx,Execution())
    assert calls==[('committed',0),('reported',0),('committed',1),('reported',1),('reported',1)]


def test_driver_never_reports_a_failed_publication():
    from types import SimpleNamespace
    from modellab.fine_tuning.gpt2_training import drive_gpt2
    reports=[]
    def fail():raise ValueError('Publication refused')
    execution=SimpleNamespace(step=None,identity={'goal':3},pause_health=lambda:None,advance=fail)
    ctx=SimpleNamespace(run=SimpleNamespace(id='b'*12),should_stop=lambda:False,wait_if_paused=lambda:None,report=reports.append)
    with pytest.raises(ValueError,match='Publication refused'):drive_gpt2(ctx,execution)
    assert reports==[]


def test_product_service_empty_sources_cannot_create_descendant(tmp_path):
    from modellab.fine_tuning.gpt2_training import Gpt2RunService
    from modellab.fine_tuning.gpt2_assets import AssetService
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    from uuid import uuid4
    worker=worker_at(tmp_path);assets=AssetService(tmp_path,policy_revision='a'*64)
    service=Gpt2RunService(tmp_path,assets,worker)
    with pytest.raises((ValueError,LabError,OSError)):
        service.start(StartRequest(preparation_id='a'*32,preparation_revision='b'*64,operation_id=str(uuid4())))
    assert worker.store.list()==[] and worker._gpt2_lease is None
    assets.close();worker.shutdown(1)


def test_internal_worker_record_requires_concrete_product_admission(tmp_path):
    from modellab.training.worker import NewRun,TrainInputs,_recorded
    from modellab.fine_tuning.gpt2_training import recorded_inputs
    conf=config()
    new=NewRun('gpt2_lora',conf,TrainInputs(None,None,None,gpt2=recorded_inputs(conf)))
    with pytest.raises(LabError):_recorded(tmp_path,new)


@pytest.fixture
def admitted_service(tmp_path,monkeypatch):
    import os,json
    from contextlib import contextmanager
    from types import SimpleNamespace
    from test_gpt2_preparation import dataset,authority_and_asset,worker_result,ID
    from modellab.fine_tuning import gpt2_preparation as prep
    from modellab.fine_tuning.gpt2_training import Gpt2RunService
    from modellab.datasets import builds
    def inline(fn,options,**kwargs):
        out=tmp_path/'read';out.mkdir(exist_ok=True);fn([],out,lambda *a,**k:None,**options)
        return json.loads((out/'result.json').read_text())
    monkeypatch.setattr(builds,'read_split_in_child',inline)
    data,folder=dataset(tmp_path);asset,authority=authority_and_asset()
    with prep.stage_documents(tmp_path,ID,data.fingerprint,False,lambda:None) as receipt:
        info=prep.publish_preparation(tmp_path,receipt,asset,worker_result(receipt.payload(),asset),False,authorize_asset=authority)
    owned=tmp_path/'owned-config.json';owned.write_text('{"n_layer":1,"n_embd":8}')
    permission=[True]
    @contextmanager
    def open_asset(*args):
        fd=os.open(owned,os.O_RDONLY)
        def check(*_):
            if not permission[0]:raise PermissionError('Revoked')
        value=SimpleNamespace(files={'config.json':fd},authority=authority(asset),recheck=check,records=[SimpleNamespace(bytes=asset.bundle_bytes)])
        try:
            yield value
            value.recheck(lambda:None)
        finally:os.close(fd)
    assets=SimpleNamespace(asset_view=lambda value,consent:value.model_copy(update={'available':permission[0]}),
        open_asset=open_asset,_asset_metadata=lambda _: (asset,{'execution':{'worker_source_revision':'d'*64,'policy_revision':'e'*64}}))
    assets.private=False
    assets.access=lambda *args:SimpleNamespace(effective_private=assets.private)
    def authorise(access,consent,action):
        if access.effective_private!=assets.private or (access.effective_private and not consent):raise PermissionError('Current private permission')
    assets._authorise=authorise
    worker=worker_at(tmp_path);worker._run_id='other'
    monkeypatch.setattr(worker,'_hand_over_in_background',lambda:None)
    service=Gpt2RunService(tmp_path,assets,worker);worker.gpt2_runs=service
    yield service,info,folder,permission
    worker._run_id=None;worker.shutdown(1)


def test_start_operation_is_idempotent_and_descendant_pins_unicode_preparation(admitted_service):
    import shutil
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    service,info,dataset,permission=admitted_service
    request=StartRequest(preparation_id=info.preparation_id,preparation_revision=info.revision,operation_id=str(uuid4()))
    run=service.start(request);again=service.start(request)
    assert run.id==again.id and len(service.worker.store.list())==1
    assert run.status=='queued' and run.config['gpt2_product']['identity']['run_id']==run.id
    shutil.rmtree(dataset)
    with service.open_owned(run) as (_,_,path,shape):
        assert path.is_file() and shape=={'n_layer':1,'n_embd':8}
    with pytest.raises(LabError):service.start(request.model_copy(update={'steps':4}))
    permission[0]=False
    with pytest.raises(LabError):
        with service.open_owned(run):pass


def test_pinned_preparation_replacement_is_refused_while_run_receipt_is_held(admitted_service):
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    service,info,_,_=admitted_service
    run=service.start(StartRequest(preparation_id=info.preparation_id,preparation_revision=info.revision,operation_id=str(uuid4())))
    with pytest.raises(ValueError):
        with service.open_owned(run) as (_,receipt,path,_):
            body=path.read_bytes();path.unlink();path.write_bytes(body)
            receipt.recheck(lambda:None)


def test_generic_marker_rejected_before_unrelated_input_lookup(lab):
    response=lab.client.post('/api/runs',json={'kind':'gpt','config':{'gpt2_product':{},'dataset_id':'missing','tokeniser_id':'missing'}})
    assert response.status_code==409
    assert response.json()['error']['code']=='gpt2_unavailable'


def test_unindexed_checkpoint_blocks_continuation_and_deletion(admitted_service):
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    service,info,_,_=admitted_service
    run=service.start(StartRequest(preparation_id=info.preparation_id,preparation_revision=info.revision,operation_id=str(uuid4())))
    service.worker.store.set_status(run.id,'failed')
    (service.worker.store.root/run.id/'gpt2/checkpoints/step_0').mkdir(parents=True)
    damaged=service.worker.store.get(run.id,measure=False)
    assert damaged.checkpoint_operation_pending and damaged.checkpoints==[]
    with pytest.raises(LabError):service.worker._latest_continue_step(damaged)
    with service.worker._changed,pytest.raises(LabError):service.worker.check_can_delete(run.id)


def test_generic_continue_does_not_bypass_lineage_receipt(lab):
    run=lab.app.state.worker.store.create('gpt2_lora',config(),run_id='a'*12)
    lab.app.state.worker.store.set_status(run.id,'stopped')
    response=lab.client.post('/api/runs/'+run.id+'/continue',json={})
    assert response.status_code==422
    assert response.headers['cache-control']=='no-store'


def test_descendant_inherits_current_source_privacy_after_preparation(admitted_service):
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    service,info,_,_=admitted_service
    service.assets.private=True
    request=StartRequest(preparation_id=info.preparation_id,preparation_revision=info.revision,operation_id=str(uuid4()),confirm_private=True)
    run=service.start(request)
    assert run.config['gpt2_product']['effective_private'] is True
    with pytest.raises(PermissionError):service.require_consent(run,False)


def test_recorded_lineage_rejects_tampered_digest_and_boolean_controls():
    from modellab.fine_tuning.gpt2_training import recorded_inputs
    from copy import deepcopy
    good=config()
    bad=deepcopy(good);bad['gpt2_product']['identity']['lineage_revision']='0'*64
    with pytest.raises(LabError):recorded_inputs(bad)
    bad=deepcopy(good);bad['seed']=True;bad['gpt2_product']['identity']['seed']=1
    with pytest.raises((LabError,ValueError)):recorded_inputs(bad)


@pytest.mark.parametrize('fault',['shape','version'])
def test_pinned_shape_must_match_current_owned_base_config(admitted_service,fault):
    import json
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    service,prep,_,_=admitted_service
    run=service.start(StartRequest(preparation_id=prep.preparation_id,preparation_revision=prep.revision,operation_id=str(uuid4())))
    path=service.worker.store.root/run.id/'gpt2'/'lineage.json'
    body=json.loads(path.read_text())
    if fault=='shape':body['shape']['n_embd']=16
    else:body['version']=True
    path.unlink();path.write_text(json.dumps(body))
    with pytest.raises((LabError,ValueError)):
        with service.open_owned(run):pass


def test_start_retry_binds_full_request_and_survives_service_restart(admitted_service):
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    from modellab.fine_tuning.gpt2_training import Gpt2RunService
    service,prep,_,_=admitted_service
    request=StartRequest(preparation_id=prep.preparation_id,preparation_revision=prep.revision,operation_id=str(uuid4()))
    run=service.start(request)
    restarted=Gpt2RunService(service.data_dir,service.assets,service.worker)
    assert restarted.start(request).id==run.id
    assert restarted.operation_for(run.id)==request.operation_id
    assert restarted._grants=={}  # Retry reads do not replace execution authority.
    for changed in ({'preparation_id':'a'*32},{'confirm_private':True}):
        with pytest.raises(LabError):restarted.start(request.model_copy(update=changed))


def test_current_run_config_rejects_numerical_json_alias(admitted_service):
    import json
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    service,prep,_,_=admitted_service
    run=service.start(StartRequest(preparation_id=prep.preparation_id,preparation_revision=prep.revision,operation_id=str(uuid4())))
    path=service.worker.store.root/run.id/'config.json'
    body=json.loads(path.read_text());body['config']['seed']=float(body['config']['seed']);path.write_text(json.dumps(body))
    with pytest.raises(LabError):service.recheck_run(run)


def test_latest_refuses_current_private_permission_before_saved_bytes(admitted_service,monkeypatch):
    from uuid import uuid4
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    from modellab.fine_tuning import gpt2_publication
    service,prep,_,_=admitted_service
    run=service.start(StartRequest(preparation_id=prep.preparation_id,preparation_revision=prep.revision,operation_id=str(uuid4())))
    service.assets.private=True
    reads=[]
    monkeypatch.setattr(gpt2_publication,'committed_steps',lambda *a:(reads.append(True),())[1])
    with pytest.raises(PermissionError):service.latest(run)
    assert reads==[]


def test_execution_cleanup_failure_retains_run_even_without_live_child(tmp_path):
    import threading,time
    from types import SimpleNamespace
    from modellab.training.gpt2_ownership import Gpt2RunLease
    worker=worker_at(tmp_path)
    run=worker.store.create('gpt2_lora',config(),run_id='a'*12)
    worker._starting=run.id;worker._starting_token=object()
    lease=Gpt2RunLease.claim(worker,run.id,worker._starting_token)
    release=threading.Event();attempted=threading.Event()
    def close():
        attempted.set()
        if not release.is_set():raise RuntimeError('Resource cleanup is unconfirmed')
    lease.execution=SimpleNamespace(close=close)
    thread=threading.Thread(target=worker._finish_gpt2_custody,args=(run.id,));thread.start()
    try:
        assert attempted.wait(2)
        time.sleep(.05)
        assert worker._gpt2_lease is lease and worker._starting==run.id
        assert worker.store.get(run.id,measure=False).status=='interrupted'
    finally:
        release.set();thread.join(3)
        worker._starting=None;worker._starting_token=None;worker.shutdown(1)
    assert not thread.is_alive() and worker._gpt2_lease is None
