"""Shared queue and passive admission boundaries for the fixed Qwen lesson."""
import pytest
from modellab.errors import LabError
from modellab.tuning import chat_lesson_contract as c


def test_missing_device_helper_never_makes_ready(tmp_path):
    from modellab.tuning.chat_admission import DeviceRegistry
    registry = DeviceRegistry(tmp_path)
    assert all(s.status == 'unavailable' for s in registry.statuses())
    with pytest.raises(LabError):
        registry.require('cpu')
    assert not registry.busy


def test_qwen_only_typed_admission():
    from modellab.training.worker import TrainInputs, _check_input_kind
    with pytest.raises(LabError):
        _check_input_kind('chat_tuning', TrainInputs(None, None, None))


def test_no_gpt_or_openai_capabilities():
    from modellab.kinds.chat_tuning_kind import ChatTuningKind
    kind = ChatTuningKind()
    assert kind.capabilities == kind.abilities == []
    with pytest.raises(LabError):
        kind.load(None, None, None, 'cpu')


def test_generic_qwen_preparation_refused(tmp_path):
    from modellab.training.worker import prepare_training_inputs
    with pytest.raises(LabError):
        prepare_training_inputs(tmp_path, 'chat_tuning', {})


def test_saved_reader_rejects_wrong_revision_without_native_work(tmp_path):
    from modellab.tuning.chat_saved import read_file
    from modellab.downloads.safefs import Folder, CompletedFile
    (tmp_path / 'state').write_bytes(b'bounded invalid checkpoint')
    with Folder.anchored(tmp_path) as folder:
        handle = CompletedFile.capture(folder, 'state')
    with pytest.raises(LabError):
        read_file(handle, identity=None, step=0, revision='0' * 64)


def test_saved_reader_checks_manifest_cursor(tmp_path):
    from modellab.tuning.chat_saved import read_file
    from modellab.downloads.safefs import Folder, CompletedFile
    import json
    manifest = dict(version=1, worker_revision='0'*64, step=0, next_cursor=1, identity={}, named_shapes={}, evidence=None)
    header=json.dumps({'__metadata__': {'manifest': json.dumps(manifest)}}).encode()
    (tmp_path / 'state').write_bytes(len(header).to_bytes(8, 'little')+header+b'payload')
    with Folder.anchored(tmp_path) as folder:
        handle = CompletedFile.capture(folder, 'state')
    with pytest.raises(LabError):
        read_file(handle, identity=None, step=0)


def test_qwen_cross_kind_typed_inputs_refused():
    from modellab.training.worker import TrainInputs, _check_input_kind
    for kind in ('gpt', 'embedding', 'minilm', 'chat_tuning'):
        with pytest.raises(LabError):
            _check_input_kind(kind, TrainInputs(None, None, None, chat=object()))


def test_qwen_queued_continuation_defers_history_rewind(tmp_path):
    from modellab.training.worker import TrainingWorker, TrainInputs
    from modellab.training.runs import RunStore
    from modellab.events import EventBus
    from types import SimpleNamespace
    worker = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    run=SimpleNamespace(kind='chat_tuning', id='missing')
    worker._rewind_verified(run, 4, TrainInputs(None,None,None), None)


def prepared_inputs():
    import json
    from pathlib import Path
    from modellab.tuning.chat_run import make_inputs
    raw=json.loads((Path(__file__).parent/'fixtures/chat_tuning_accepted_preparation.json').read_text())
    return raw


def test_run_service_start_checks_queue_before_device_or_preparation(tmp_path):
    from modellab.tuning.chat_run import ChatRunService
    class Full:
        def check_queue_room(self):
            raise LabError('queue_full', 'Full')
    service=ChatRunService(tmp_path, Full(), None)
    with pytest.raises(LabError) as caught:
        service.start(c.StartRequest(preparation_revision='0'*64, device='cpu'))
    assert caught.value.code == 'queue_full'


def test_live_driver_refuses_absent_service_without_opening():
    from modellab.tuning.chat_run import drive
    from types import SimpleNamespace
    with pytest.raises(LabError):
        drive(SimpleNamespace(chat_service=None))


def test_native_observation_is_direct_checked_mapping():
    import json
    from pathlib import Path
    from modellab.tuning.chat_run import make_inputs, observe_open
    prep=c.Preparation.model_validate(prepared_inputs())
    inputs=make_inputs(prep, 'cpu')
    raw=json.loads((Path(__file__).parent/'fixtures/chat_tuning_native_open.json').read_text())
    observation=observe_open('abc123abc123', inputs, raw, '0'*64)
    assert observation.inventory.model_dump(mode='json') == raw['inventory']
    assert observation.adapter_inventory.model_dump(mode='json') == raw['adapter_inventory']


def test_resume_mismatch_preserves_existing_history(tmp_path):
    from modellab.tuning.chat_run import make_inputs, restore_before_rewind
    from types import SimpleNamespace
    prep=c.Preparation.model_validate(prepared_inputs())
    inputs=make_inputs(prep, 'cpu')
    class Store:
        rewound=False
        def rewind(self, *args): self.rewound=True
    store=Store()
    ctx=SimpleNamespace(store=store, run=SimpleNamespace(id='abc123abc123'), should_stop=lambda:False)
    saved=SimpleNamespace(revision='0'*64, manifest={'step':4})
    worker=SimpleNamespace(command=lambda *_: {'sha256':'1'*64,'manifest':{}}, check_stop=lambda:None)
    with pytest.raises(LabError): restore_before_rewind(ctx, worker, saved, inputs)
    assert not store.rewound


@pytest.fixture
def checked_registry(tmp_path, monkeypatch):
    from modellab.tuning import chat_admission as a
    from types import SimpleNamespace
    raw=c.contract_examples()['device_check']
    fingerprint={key:raw[key] for key in ('source_revision','probe_revision','numerical_history_revision',
                 'runtime_revision','guard_policy_revision','asset_revision')}
    receipt=SimpleNamespace(asset_revision=c.ASSET_REVISION, recheck=lambda *_:None)
    monkeypatch.setattr(a, 'read_receipt', lambda _:receipt)
    calls=[]
    def helper(receipt, device, app_instance_revision, check_stop, **kwargs):
        calls.append(device)
        return c.DeviceCheck.model_validate({**raw,'device':device,'observed_device':device,
                                            'app_instance_revision':app_instance_revision})
    registry=a.DeviceRegistry(tmp_path, helper=helper, dependencies=lambda *_:dict(fingerprint))
    return registry, fingerprint, calls


def test_device_registry_passive_reads_never_invoke_helper(checked_registry):
    registry, _, calls=checked_registry
    assert all(s.status=='unavailable' for s in registry.statuses())
    registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    assert registry.require('cpu').app_instance_revision == registry.app_instance_revision
    assert registry.statuses()[0].status == 'ready'
    assert calls == ['cpu']


@pytest.mark.parametrize('key',['source_revision','probe_revision','numerical_history_revision',
                               'runtime_revision','guard_policy_revision','asset_revision'])
def test_device_registry_invalidates_changed_dependency(checked_registry,key):
    registry, fingerprint, calls=checked_registry
    registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    fingerprint[key]='e'*64
    assert registry.statuses()[0].status=='unavailable'
    assert calls == ['cpu']


def test_device_registry_failed_recheck_removes_old_eligibility(checked_registry):
    registry, _, _=checked_registry
    registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    registry.helper=lambda *_a,**_kw: (_ for _ in ()).throw(ValueError('probe failed'))
    with pytest.raises(LabError):
        registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    assert registry.statuses()[0].status=='unavailable'


def test_device_registry_close_keeps_busy_until_helper_reaped(checked_registry):
    registry, _, _=checked_registry
    import threading
    entered=threading.Event(); release=threading.Event()
    def held(*_args,**_kw):
        entered.set(); release.wait(2); raise InterruptedError()
    registry.helper=held
    def run():
        try: registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
        except LabError: pass
    thread=threading.Thread(target=run); thread.start(); assert entered.wait(1)
    try:
        with pytest.raises(LabError): registry.close(timeout=0)
        assert registry.busy
    finally:
        release.set(); thread.join(2)
    assert not registry.busy


@pytest.fixture
def saved_zero(tmp_path):
    """Structurally valid bounded bytes; no claim these are native numerical evidence."""
    import json
    from pathlib import Path
    from modellab.tuning.chat_run import make_inputs, MARKER
    from modellab.tuning.chat_process import checked_sources
    from modellab.training.runs import RunStore
    prep=c.Preparation.model_validate(prepared_inputs()); inputs=make_inputs(prep,'cpu')
    store=RunStore(tmp_path)
    run=store.create('chat_tuning',dict(steps=12,device='cpu',checkpoint_location_id='local',**{MARKER:inputs.recorded()}))
    opened=json.loads((Path(__file__).parent/'fixtures/chat_tuning_native_open.json').read_text())
    shapes=opened['adapter_inventory']['named_shapes']
    manifest=dict(version=1,worker_revision=checked_sources(),step=0,next_cursor=0,
                  identity=inputs.identity.model_dump(mode='json'),named_shapes=shapes,evidence=None)
    header={'__metadata__':{'manifest':json.dumps(manifest)}}
    cursor=0
    for name,shape in {'rng.cpu':[5056],**{'adapter.'+n:s for n,s in shapes.items()}}.items():
        length=1
        for n in shape: length*=n
        dtype='U8' if name=='rng.cpu' else 'F32'; length*=1 if dtype=='U8' else 4
        header[name]=dict(dtype=dtype,shape=shape,data_offsets=[cursor,cursor+length]); cursor+=length
    raw=json.dumps(header).encode(); payload=len(raw).to_bytes(8,'little')+raw+bytes(cursor)
    store.save_step(run.id,'checkpoints',0,lambda out:out.write(payload),exclusive=True)
    return store, store.get(run.id,measure=False), inputs, payload, opened


def test_exact_saved_read_and_passive_catalogue(saved_zero):
    import hashlib
    from modellab.tuning.chat_saved import run_evidence, evidence
    store, run, inputs, payload, _=saved_zero
    saved, revisions=run_evidence(store,run)
    assert saved.saved_steps==(0,)
    assert revisions[0]==hashlib.sha256(payload).hexdigest()
    result=evidence(store,run,0,revisions[0])
    assert result.checkpoint.file_bytes==len(payload)
    assert result.checkpoint.identity==inputs.identity
    assert result.row is None and result.resources is None
    assert result.checkpoint.optimiser=='empty'
    assert result.checkpoint.capture is None


def test_missing_latest_committed_file_refuses_continue(saved_zero):
    from modellab.tuning.chat_saved import latest
    store, run, _, _, _=saved_zero
    store.append_metric(run.id,dict(type='run.checkpoint',step=0,checkpoint_revision='a'*64))
    store.checkpoint_path(run.id,0).unlink()
    with pytest.raises(LabError): latest(store,store.get(run.id,measure=False))


def test_complete_file_survives_missing_event_and_is_not_overwritten(saved_zero):
    from modellab.tuning.chat_saved import latest
    store, run, _, payload, _=saved_zero
    assert store.read_metrics(run.id)==[]
    assert latest(store,run)==0
    with pytest.raises(OSError):
        store.save_step(run.id,'checkpoints',0,lambda out:out.write(b'new'),exclusive=True)
    assert store.checkpoint_path(run.id,0).read_bytes()==payload


def test_checkpoint_publication_cancellation_leaves_no_file_or_event(saved_zero,tmp_path):
    from modellab.tuning.chat_run import publish
    from modellab.tuning.chat_saved import read_saved
    from types import SimpleNamespace
    store, run, inputs, payload, _=saved_zero
    saved=read_saved(store,run,0)
    job=tmp_path/'job'; (job/'output').mkdir(parents=True)
    (job/'output/step-0.safetensors').write_bytes(payload)
    # Remove the fixture publication so the production writer owns a new slot.
    store.checkpoint_path(run.id,0).unlink()
    checks=0
    def check():
        nonlocal checks
        checks+=1
        if checks>=3: raise InterruptedError('forced cancellation during stream copy')
    native=SimpleNamespace(job=job, check_stop=check, receipt=SimpleNamespace(recheck=lambda *_:None))
    ctx=SimpleNamespace(run=run,store=store,report=lambda _:pytest.fail('No event before complete durable publication'))
    with pytest.raises(InterruptedError):
        publish(ctx,native,inputs,dict(bytes=len(payload),sha256=saved.revision,manifest=saved.manifest))
    assert not store.checkpoint_path(run.id,0).exists()
    assert list((store.root/run.id/'checkpoints').iterdir())==[]


def test_stop_after_native_restore_preserves_history(saved_zero):
    from modellab.tuning.chat_run import restore_before_rewind
    from modellab.tuning.chat_saved import read_saved
    from types import SimpleNamespace
    store, run, inputs, _, _=saved_zero
    store.append_metric(run.id,dict(type='run.step',step=1,train_loss=1.0))
    before=store.read_metrics(run.id)
    saved=read_saved(store,run,0)
    native=SimpleNamespace(command=lambda *_:dict(sha256=saved.revision,manifest=saved.manifest),check_stop=lambda:None)
    ctx=SimpleNamespace(store=store,run=run,should_stop=lambda:True)
    with pytest.raises(InterruptedError): restore_before_rewind(ctx,native,saved,inputs)
    assert store.read_metrics(run.id)==before


def test_paused_chat_wait_observes_native_failure(tmp_path):
    from modellab.training.worker import TrainingWorker
    from modellab.training.runs import RunStore
    from modellab.events import EventBus
    worker=TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path))
    worker._paused=True
    with pytest.raises(TimeoutError):
        worker._wait_if_paused(lambda: (_ for _ in ()).throw(TimeoutError('native lifetime expired')))


def test_replaced_saved_payload_cannot_acquire_new_reader_revision(saved_zero):
    import hashlib
    from modellab.tuning.chat_saved import run_evidence
    store, run, _, payload, _=saved_zero
    store.append_metric(run.id,dict(type='run.checkpoint',step=0,checkpoint_revision=hashlib.sha256(payload).hexdigest()))
    store.checkpoint_path(run.id,0).write_bytes(payload[:-1]+b'x')
    with pytest.raises(LabError): run_evidence(store,store.get(run.id,measure=False))


def test_qwen_waits_for_shared_queue_without_loading(tmp_path,monkeypatch):
    import time
    from types import SimpleNamespace
    from modellab.tuning import chat_run
    from modellab.training.worker import TrainingWorker
    from modellab.training.runs import RunStore
    from modellab.kinds import registry
    from modellab.events import EventBus
    registry.register_builtin()
    store=RunStore(tmp_path); worker=TrainingWorker(tmp_path,EventBus(),store)
    prep=c.Preparation.model_validate(prepared_inputs())
    monkeypatch.setattr(chat_run,'read_preparation',lambda *_:prep)
    monkeypatch.setattr(chat_run,'read_receipt',lambda *_:object())
    opened=[]
    def native(*args,**kwargs):
        opened.append(worker.active_run_id)
        raise RuntimeError('Test ends at actual owned-slot model factory boundary')
    service=chat_run.ChatRunService(tmp_path,worker,None,native_factory=native)
    service.devices.require=lambda _:None
    worker._run_id='occupied'
    run=service.start(c.StartRequest(preparation_revision=prep.preparation_revision,device='cpu'))
    assert store.get(run.id,measure=False).status=='queued'
    assert opened==[]
    worker._run_id=None
    worker.start_queued()
    deadline=time.monotonic()+3
    while store.get(run.id,measure=False).status in ('queued','running') and time.monotonic()<deadline:
        time.sleep(.01)
    assert opened==[run.id]
    assert store.get(run.id,measure=False).status=='failed'
    worker.shutdown()


def test_publication_retains_actual_sampled_resources(saved_zero,tmp_path):
    from modellab.tuning.chat_run import publish
    from modellab.tuning.chat_saved import read_saved,evidence
    from types import SimpleNamespace
    store,run,inputs,payload,_=saved_zero;saved=read_saved(store,run,0)
    store.checkpoint_path(run.id,0).unlink()
    job=tmp_path/'job';(job/'output').mkdir(parents=True);(job/'output/step-0.safetensors').write_bytes(payload)
    resource=dict(child_rss_bytes=123456,mps_driver_bytes=None,mps_active_bytes=None,elapsed_seconds=1.0,sample_interval_ms=125,device='cpu')
    native=SimpleNamespace(job=job,check_stop=lambda:None,receipt=SimpleNamespace(recheck=lambda *_:None))
    ctx=SimpleNamespace(run=run,store=store,report=lambda r:store.append_metric(run.id,r))
    publish(ctx,native,inputs,dict(bytes=len(payload),sha256=saved.revision,manifest=saved.manifest,resources=resource))
    actual=evidence(store,run,0,saved.revision)
    assert actual.resources is not None
    assert actual.resources.model_dump(mode='json')==resource


def test_helper_failure_is_a_structured_unavailability(checked_registry):
    registry,_,_=checked_registry
    registry.helper=lambda *_a,**_kw: (_ for _ in ()).throw(OSError('missing installed tool'))
    with pytest.raises(LabError) as caught:
        registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    assert caught.value.code=='chat_device_unavailable'


def test_generic_provenance_refuses_authored_chat(saved_zero):
    from modellab.training.routes import run_trained_on
    from types import SimpleNamespace
    store,run,*_=saved_zero
    request=SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(worker=SimpleNamespace(store=store),data_dir=store.root.parent)))
    with pytest.raises(LabError) as caught:run_trained_on(run.id,request)
    assert caught.value.code=='ability_unavailable'


def test_changed_admission_after_restore_preserves_history(saved_zero):
    from modellab.tuning.chat_run import restore_before_rewind
    from modellab.tuning.chat_saved import read_saved
    from types import SimpleNamespace
    store,run,inputs,*_=saved_zero
    store.append_metric(run.id,dict(type='run.step',step=1,loss=1.0));before=store.read_metrics(run.id)
    saved=read_saved(store,run,0)
    native=SimpleNamespace(command=lambda *_:dict(sha256=saved.revision,manifest=saved.manifest),check_stop=lambda:None)
    def invalidated(_):raise LabError('chat_device_unavailable','Changed after restore')
    service=SimpleNamespace(devices=SimpleNamespace(require=invalidated))
    ctx=SimpleNamespace(store=store,run=run,should_stop=lambda:False,chat_service=service)
    with pytest.raises(LabError):restore_before_rewind(ctx,native,saved,inputs)
    assert store.read_metrics(run.id)==before


def test_kind_links_to_registered_lesson():
    from modellab.kinds.chat_tuning_kind import ChatTuningKind
    assert ChatTuningKind().settings()['lesson_url']=='/train/chat-tuning'


def test_close_refuses_unconfirmed_native_custody_and_rebind_is_explicit(tmp_path):
    from modellab.tuning.chat_run import ChatRunService
    from modellab.tuning.chat_assets import ChatAssetService
    from types import SimpleNamespace
    original=object();replacement=object()
    assets=ChatAssetService(tmp_path,downloads=original)
    service=ChatRunService(tmp_path,SimpleNamespace(),assets)
    service.rebind_downloads(replacement)
    assert assets.downloads is replacement
    owned=object();service._active.add(owned)
    assets.close()
    assert service.busy
    with pytest.raises(LabError) as caught:service.close(timeout=0)
    assert caught.value.code=='chat_run_busy'
    assert service.busy
    service._active.remove(owned)  # the run's finally path does this only after native.closed
    service.close(timeout=0)
    assert not service.busy


def test_constructor_failure_keeps_custody_until_confirmed_reap(saved_zero,monkeypatch):
    from modellab.tuning import chat_run
    from types import SimpleNamespace
    import threading
    store,run,inputs,*_=saved_zero
    monkeypatch.setattr(chat_run,'read_preparation',lambda *_:inputs.preparation)
    monkeypatch.setattr(chat_run,'read_receipt',lambda *_:object())
    attempts=[]
    class FailingNative(chat_run.NativeWorker):
        def __init__(self,*_a,**_kw):
            self.closed=False;self.process=SimpleNamespace(poll=lambda:0 if self.closed else None)
            raise RuntimeError('constructor could not confirm child exit')
        def abort(self):
            assert service.busy
            attempts.append('reap')
            if len(attempts)==1:raise RuntimeError('still exiting')
            self.closed=True
    service=chat_run.ChatRunService(store.root.parent,SimpleNamespace(),None,native_factory=FailingNative)
    service.devices.require=lambda _:None
    ctx=SimpleNamespace(chat_service=service,chat_inputs=inputs,run=run,store=store,resume_step=0,
                        should_stop=lambda:False,_chat_force_stop=threading.Event())
    with pytest.raises(RuntimeError,match='constructor could not confirm'):chat_run.drive(ctx)
    assert attempts==['reap','reap']
    assert not service.busy


def test_initial_setup_can_check_installed_tools_before_device_eligibility(checked_registry,tmp_path):
    from modellab.tuning.chat_run import ChatRunService
    from types import SimpleNamespace
    registry,_,calls=checked_registry
    initial=c.default_setup().model_copy(update={'assets':c.AssetStatus(status='ready',asset_revision=c.ASSET_REVISION)})
    service=ChatRunService(tmp_path,SimpleNamespace(),SimpleNamespace(setup=lambda:initial))
    service.devices=registry
    setup=service.setup()
    assert setup.training_tools=='ready'
    assert all(d.status=='unavailable' for d in setup.devices)
    assert calls==[]
    registry.check(c.DeviceCheckRequest(device='cpu',asset_revision=c.ASSET_REVISION))
    assert service.setup().devices[0].status=='ready'
    registry.helper=None
    setup=service.setup()
    assert setup.training_tools=='unavailable'
    assert all(d.status=='unavailable' for d in setup.devices)


def test_actual_native_constructor_early_platform_refusal_releases_unowned_state(saved_zero,monkeypatch):
    from modellab.tuning import chat_run,chat_process
    from types import SimpleNamespace
    import threading
    store,run,inputs,*_=saved_zero
    monkeypatch.setattr(chat_run,'read_preparation',lambda *_:inputs.preparation)
    monkeypatch.setattr(chat_run,'read_receipt',lambda *_:object())
    monkeypatch.setattr(chat_process.platform,'system',lambda:'unsupported-test-platform')
    service=chat_run.ChatRunService(store.root.parent,SimpleNamespace(),None)
    service.devices.require=lambda _:None
    ctx=SimpleNamespace(chat_service=service,chat_inputs=inputs,run=run,store=store,resume_step=0,
                        should_stop=lambda:False,_chat_force_stop=threading.Event())
    with pytest.raises(ValueError,match='native guard is unavailable'):chat_run.drive(ctx)
    assert not service.busy
    assert not (service.data_dir/chat_run.JOBS).exists()


def test_queued_revision_replacement_preserves_history(saved_zero):
    import hashlib,time
    from modellab.training.worker import TrainingWorker
    from modellab.events import EventBus
    from modellab.kinds import registry
    store,run,_,payload,_=saved_zero
    registry.register_builtin();worker=TrainingWorker(store.root.parent,EventBus(),store)
    store.append_metric(run.id,dict(type='run.checkpoint',step=0,checkpoint_revision=hashlib.sha256(payload).hexdigest()))
    store.append_metric(run.id,dict(type='run.step',step=1,loss=1.0));store.set_status(run.id,'stopped')
    before=store.read_metrics(run.id)
    worker._run_id='occupied';worker.start(run.id,resume=True)
    assert store.get(run.id,measure=False).status=='queued'
    store.checkpoint_path(run.id,0).write_bytes(payload[:-1]+b'x')
    worker._run_id=None;worker.start_queued()
    deadline=time.monotonic()+2
    while store.get(run.id,measure=False).status=='queued' and time.monotonic()<deadline:time.sleep(.01)
    assert store.get(run.id,measure=False).status=='failed'
    assert store.read_metrics(run.id)==before
    worker.shutdown()


def test_active_same_step_and_unsupported_archive_mutations_refused(saved_zero):
    from modellab.training.worker import TrainingWorker
    from modellab.events import EventBus
    from modellab.tuning.chat_saved import read_saved
    from dataclasses import replace
    store,run,*_=saved_zero;worker=TrainingWorker(store.root.parent,EventBus(),store)
    store.set_status(run.id,'running');worker._run_id=run.id
    with pytest.raises(LabError) as error:worker.start(run.id,resume=True,step=0)
    assert error.value.code=='run_not_resumable'
    with pytest.raises(LabError):worker.delete(run.id)
    worker._run_id=None;store.set_status(run.id,'stopped')
    with pytest.raises(LabError) as error:
        worker.storage_operation(run.id,lambda:pytest.fail('Unsupported transfer was started'))
    assert error.value.code=='ability_unavailable'
    with pytest.raises(LabError):worker.delete_snapshots(run.id)
    with pytest.raises(LabError):read_saved(store,replace(run,archived=True),0)


def test_prepare_uses_owned_tokeniser_only_job_and_preserves_digest(tmp_path):
    from modellab.tuning.chat_run import ChatRunService,JOBS
    from types import SimpleNamespace
    observed=[];prep=c.Preparation.model_validate(prepared_inputs())
    class TokeniserWorker:
        def __init__(self,receipt,check_stop,**options):
            observed.append(options);self.closed=False;self.job=tmp_path/'fake'
        def command(self,name,payload):
            assert name=='prepare' and payload=={}
            return prep.model_dump(mode='json')
        def close(self):self.closed=True
        def abort(self):self.closed=True
    service=ChatRunService(tmp_path,SimpleNamespace(),None,native_factory=TokeniserWorker)
    result=service.prepare_authored(object(),lambda:None)
    assert result.model_dump_json()==prep.model_dump_json()
    assert observed==[{'weights':False,'job_parent':tmp_path/JOBS}]
    assert not service.busy


@pytest.mark.parametrize(('field','value'),[
    ('header',None),('header',[]),('header',1),('header',False),('header','scalar'),
    ('metadata',None),('metadata',[]),('metadata',1),('metadata','scalar'),
    ('manifest',None),('manifest',[]),('manifest',1),('manifest','scalar'),
    ('named_shapes',None),('named_shapes',[]),('named_shapes',1),('named_shapes','scalar'),
    ('tensor',None),('tensor',[]),('tensor',1),('tensor','scalar'),
])
def test_malformed_recovery_checkpoint_is_structured_and_preserves_history(saved_zero,field,value):
    import json
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from modellab.errors import install_error_handler
    from modellab.events import EventBus
    from modellab.training.worker import TrainingWorker
    from modellab.training.routes import router as training_router
    from modellab.tuning.chat_run_routes import router as chat_router
    store,run,_,payload,_=saved_zero
    size=int.from_bytes(payload[:8],'little');header=json.loads(payload[8:8+size])
    if field=='header':header=value
    elif field=='metadata':header['__metadata__']=value
    elif field in ('manifest','named_shapes'):
        manifest=json.loads(header['__metadata__']['manifest'])
        if field=='manifest':manifest=value
        else:manifest['named_shapes']=value
        header['__metadata__']['manifest']=json.dumps(manifest)
    else:header['rng.cpu']=value
    raw=json.dumps(header).encode();damaged=len(raw).to_bytes(8,'little')+raw+payload[8+size:]
    path=store.checkpoint_path(run.id,0);path.write_bytes(damaged)
    # Complete file before checkpoint event: recovery cannot reject via an event digest.
    store.append_metric(run.id,dict(type='run.step',step=1,loss=1.0))
    store.set_status(run.id,'stopped');before=store.read_metrics(run.id)
    worker=TrainingWorker(store.root.parent,EventBus(),store)
    app=FastAPI();install_error_handler(app);app.state.worker=worker
    app.include_router(chat_router);app.include_router(training_router)
    with TestClient(app,raise_server_exceptions=False) as client:
        replies=[client.get(f'/api/chat-tuning/runs/{run.id}'),
                 client.get(f'/api/chat-tuning/runs/{run.id}/steps/0',params={'revision':'a'*64}),
                 client.post(f'/api/runs/{run.id}/continue',json={})]
    for reply in replies:
        assert reply.status_code==409,reply.text
        assert reply.json()['error']['code']=='chat_checkpoint_changed'
    assert path.read_bytes()==damaged
    assert store.read_metrics(run.id)==before
    assert store.get(run.id,measure=False).status=='stopped'
    assert worker.active_run_id is None
