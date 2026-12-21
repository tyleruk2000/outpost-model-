import importlib.util
import pytest

def test_history_is_bound_to_accepted_numerical_source():
    assert importlib.util.find_spec('modellab.tuning.chat_device_probe') is not None,'lightweight probe is missing'
    from modellab.tuning.chat_device_probe import verified_numerical_history
    cpu,revision=verified_numerical_history('cpu')
    mps,other=verified_numerical_history('mps')
    assert revision==other=='1f4e54e44ece56d8629ca430a8e23743c7e881e7834ac02f851676b3c7f78335'
    assert cpu['source_revision']=='b5306db374c04f0a83858bbf4618f57fa82e22a5f646764e8a63f8aa80d1d1cc'
    assert [v['tensor_count'] for v in cpu['device_history']['checkpoints']]==[449,449]
    assert [v['tensor_count'] for v in mps['device_history']['checkpoints']]==[450,450]
    from modellab.tuning.chat_lesson_contract import STOP_SAVE_STEPS
    for history in (cpu,mps):
        restarts=history['device_history']['stop_restarts']['restarts']
        assert tuple(r['restored_from'] for r in restarts)==STOP_SAVE_STEPS==(2,3,5,6,7,9,10,11)
        assert all(r['all_tensors_bitwise_equal'] and r['subsequent_losses_identical'] for r in restarts)


def _history_copy(tmp_path,monkeypatch,change,*,whole=False):
    """A copy of the real history, changed, with the code's pinned digest following it."""
    import hashlib,json
    from modellab.tuning import chat_device_probe as p
    history=json.loads((p.ROOT/p.HISTORY_PATH).read_bytes())
    change(history if whole else history['devices']['mps']['stop_restarts'])
    raw=json.dumps(history,indent=2).encode()
    target=tmp_path/p.HISTORY_PATH;target.parent.mkdir(parents=True);target.write_bytes(raw)
    monkeypatch.setattr(p,'ROOT',tmp_path);monkeypatch.setattr(p,'HISTORY_SHA256',hashlib.sha256(raw).hexdigest())
    return p


def test_history_copy_unchanged_is_accepted(tmp_path,monkeypatch):
    p=_history_copy(tmp_path,monkeypatch,lambda value:None)
    assert p.verified_numerical_history('mps')[0]['device_history']['stop_restarts']['restarts']


def _drop_stop_step(value):value['restarts'].pop(3)
def _failed_comparison(value):value['restarts'][0]['all_tensors_bitwise_equal']=False
def _failed_save(value):value['restarts'][4]['saves'][0]['all_tensors_bitwise_equal']=False
def _losses_differ(value):value['restarts'][1]['subsequent_losses_identical']=False
def _digest_differs(value):value['restarts'][2]['saves'][-1]['tensors_sha256']='0'*64
def _save_missing(value):value['restarts'][0]['saves'].pop(0)
def _no_evidence(value):value.clear()

@pytest.mark.parametrize('change',[_drop_stop_step,_failed_comparison,_failed_save,_losses_differ,_digest_differs,
                                   _save_missing,_no_evidence])
def test_history_refuses_missing_or_failed_stop_restart(tmp_path,monkeypatch,change):
    p=_history_copy(tmp_path,monkeypatch,change)
    with pytest.raises((ValueError,KeyError,TypeError)):p.verified_numerical_history('mps')
    assert p.verified_numerical_history('cpu')  # the other device's evidence is untouched


# Independent review of 21 December: cases the first tests did not cover.
def _end_to_end_differs(value):value['end_to_end']['bitwise_equal']=False
def _end_to_end_missing(value):del value['end_to_end']
def _end_to_end_not_stopped_between_saves(value):value['end_to_end'].update(stopped_at=4,saved_steps=[0,1,4,8,12])
def _end_to_end_missing_stop_save(value):value['end_to_end']['saved_steps']=[0,1,4,8,12]
def _flag_is_one_not_true(value):value['restarts'][0]['saves'][0]['all_tensors_bitwise_equal']=1
def _unknown_field(value):value['unexpected']='a claim nothing checks'
def _unknown_restart_field(value):value['restarts'][5]['note']='failed on retry'
def _unknown_save_field(value):value['restarts'][6]['saves'][0]['max_abs_difference']=1e-3
def _duplicate_reference(value):value['reference_saves'].append(dict(value['reference_saves'][5]))
def _reference_step_missing(value):value['reference_saves'].pop(7)
def _wrong_tensor_count(value):
    for item in value['reference_saves'][1:]:item['tensor_count']=449
    for restart in value['restarts']:
        for save in restart['saves']:save['tensor_count']=449
def _extra_restart(value):value['restarts'].append(dict(value['restarts'][-1],restored_from=4))
def _restart_reaches_reference_wrong_step(value):value['restarts'][0]['saves'][0]['tensors_sha256']=value['reference_saves'][3]['tensors_sha256']

@pytest.mark.parametrize('change',[_end_to_end_differs,_end_to_end_missing,_end_to_end_not_stopped_between_saves,
    _end_to_end_missing_stop_save,_flag_is_one_not_true,_unknown_field,_unknown_restart_field,_unknown_save_field,
    _duplicate_reference,_reference_step_missing,_wrong_tensor_count,_extra_restart,_restart_reaches_reference_wrong_step])
def test_history_refuses_unchecked_or_inconsistent_stop_evidence(tmp_path,monkeypatch,change):
    p=_history_copy(tmp_path,monkeypatch,change)
    with pytest.raises((ValueError,KeyError,TypeError)):p.verified_numerical_history('mps')
    assert p.verified_numerical_history('cpu')


def test_history_refuses_swapped_devices(tmp_path,monkeypatch):
    def swap(history):
        devices=history['devices'];devices['cpu'],devices['mps']=devices['mps'],devices['cpu']
    p=_history_copy(tmp_path,monkeypatch,swap,whole=True)
    for device in ('cpu','mps'):
        with pytest.raises(ValueError):p.verified_numerical_history(device)


def test_history_refuses_one_device_evidence_copied_to_the_other(tmp_path,monkeypatch):
    import copy
    def copied(history):
        history['devices']['mps']['stop_restarts']=copy.deepcopy(history['devices']['cpu']['stop_restarts'])
    p=_history_copy(tmp_path,monkeypatch,copied,whole=True)
    with pytest.raises(ValueError):p.verified_numerical_history('mps')
    assert p.verified_numerical_history('cpu')

def test_historical_check_refuses_runtime_lie():
    assert importlib.util.find_spec('modellab.tuning.chat_device_probe') is not None,'lightweight probe is missing'
    from modellab.tuning.chat_device_probe import validate_probe_observation
    from modellab.tuning import chat_lesson_contract as c
    observed=dict(mps=None,device='cpu',dtype='float32',result=4.0,runtime=c.RUNTIME,
        system='Darwin',machine='arm64',macos_version='15.6.1',hardware='Apple M2 Max',
        network_errno=1,outside_read_errno=1,outside_write_errno=1,
        model_opened=False,training_performed=False,inference_available=False)
    validate_probe_observation(observed,'cpu')
    for field,bad in [('device','mps'),('dtype','float16'),('result',float('nan')),('result',3.0),('runtime',{}),('system','Linux'),('network_errno',0),('model_opened',True)]:
        with pytest.raises(ValueError):validate_probe_observation({**observed,field:bad},'cpu')

@pytest.mark.parametrize('change',['missing','changed','source'])
def test_history_refuses_missing_or_stale_proof(tmp_path,monkeypatch,change):
    from modellab.tuning import chat_device_probe as p
    if change=='source':monkeypatch.setattr(p.process,'checked_sources',lambda:'0'*64)
    else:
        monkeypatch.setattr(p,'ROOT',tmp_path)
        if change=='changed':
            target=tmp_path/p.HISTORY_PATH;target.parent.mkdir(parents=True);target.write_text('{}')
    with pytest.raises(ValueError):p.verified_numerical_history('cpu')

def test_helper_lock_detects_modified_helper_and_supervisor(tmp_path,monkeypatch):
    import shutil
    from modellab.tuning import chat_device_probe as p
    original=p.ROOT
    for name in (*p.LOCK_MEMBERS,p.LOCK_PATH):
        dest=tmp_path/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(original/name,dest)
    monkeypatch.setattr(p,'ROOT',tmp_path)
    assert p.verified_probe_sources()
    supervisor=tmp_path/'server/modellab/tuning/chat_process.py';supervisor.write_text(supervisor.read_text()+'\n# changed\n')
    with pytest.raises(ValueError):p.verified_probe_sources()

def test_missing_runtime_refuses_before_launch(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from modellab.tuning import chat_device_probe as p
    history,revision=p.verified_numerical_history('cpu')
    monkeypatch.setattr(p,'verified_numerical_history',lambda device:(history,revision))
    monkeypatch.setattr(p,'verified_probe_sources',lambda:'a'*64)
    monkeypatch.setattr(p,'ROOT',tmp_path)
    monkeypatch.setattr(p.platform,'system',lambda:'Darwin');monkeypatch.setattr(p.platform,'machine',lambda:'arm64')
    monkeypatch.setattr(p.platform,'mac_ver',lambda:('15.6.1','',''))
    monkeypatch.setattr(p.subprocess,'check_output',lambda *a,**kw:'Apple M2 Max\n')
    def forbidden(*a,**kw):pytest.fail('missing runtime launched a child')
    monkeypatch.setattr(p.subprocess,'Popen',forbidden)
    with pytest.raises(ValueError,match='runtime missing'):p.DeviceProbe(SimpleNamespace(asset_revision=p.c.ASSET_REVISION),'cpu')

def test_platform_refuses_before_launch(monkeypatch):
    from types import SimpleNamespace
    from modellab.tuning import chat_device_probe as p
    monkeypatch.setattr(p.platform,'system',lambda:'Linux')
    def forbidden(*a,**kw):pytest.fail('unsupported platform launched a child')
    monkeypatch.setattr(p.subprocess,'Popen',forbidden)
    with pytest.raises(ValueError,match='platform'):p.DeviceProbe(SimpleNamespace(asset_revision=p.c.ASSET_REVISION),'cpu')

@pytest.mark.parametrize('failure',['deadline','stop','pressure'])
def test_probe_subclass_reaps_during_idle(tmp_path,monkeypatch,failure):
    import subprocess,sys,time,psutil
    from types import SimpleNamespace
    from modellab.tuning import chat_device_probe as p
    w=object.__new__(p.DeviceProbe)
    w.process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    w.creation_time=psutil.Process(w.process.pid).create_time();w.lock_fd=None;w.sequence=0;w.buffer=b'';w.stderr=b''
    w.samples=[];w.checkpoint_observations=[];w.closed=False;w.started=time.monotonic();w.job=tmp_path
    w._probe_deadline=w.started+(.05 if failure=='deadline' else 600);w.stage_deadline=w.started+600
    w.profile_revision='a'*64;w.source_revision='b'*64;w.signal_outcome=None;w.stop_reason=None;w._caller_check_stop=lambda:None
    if failure=='stop':
        def stop():raise InterruptedError('probe cancelled')
        w._caller_check_stop=stop
    if failure=='pressure':monkeypatch.setattr(p.process.psutil,'virtual_memory',lambda:SimpleNamespace(available=0))
    try:
        w._start_watchdog();deadline=time.monotonic()+2
        while not w.closed and time.monotonic()<deadline:time.sleep(.01)
        assert w.closed and w.process.poll() is not None
        with pytest.raises((TimeoutError,InterruptedError,RuntimeError)):w.close()
        assert not w._watchdog_thread.is_alive()
    finally:w.abort()

def helper_module():
    import importlib.util
    from modellab.tuning.chat_device_probe import ROOT,PROBE_PATH
    spec=importlib.util.spec_from_file_location('fixed_probe_test',ROOT/PROBE_PATH)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def test_native_helper_refuses_runtime_mismatch_before_torch(tmp_path,monkeypatch):
    helper=helper_module()
    monkeypatch.setattr(helper.importlib.metadata,'version',lambda name:'wrong-version')
    with pytest.raises(ValueError,match='runtime mismatch'):helper.observe(tmp_path,'cpu')

def test_probe_allocator_retention_and_limit():
    from types import SimpleNamespace
    helper=helper_module()
    driver=[1000]
    torch=SimpleNamespace(mps=SimpleNamespace(driver_allocated_memory=lambda:driver[0],current_allocated_memory=lambda:8,recommended_max_memory=lambda:10000))
    samples=helper.DeviceMemory(torch,False);samples.active=True
    samples.read();driver[0]=5
    for _ in range(16000):samples.read()
    value=samples.close()
    assert value['sample_count']==16001 and value['peak_driver_bytes']==1000
    assert value['driver_bytes']==5 and not hasattr(samples,'samples')
    driver[0]=12*2**30+1
    with pytest.raises(ValueError,match='driver limit'):samples.read()

def test_runtime_install_fingerprint_detects_package_file_change_without_process(tmp_path,monkeypatch):
    from modellab.tuning import chat_device_probe as p
    assert hasattr(p,'runtime_install_fingerprint'),'passive runtime fingerprint missing'
    root=tmp_path/'venv';python=root/'bin/python';python.parent.mkdir(parents=True);python.write_bytes(b'interpreter')
    (root/'pyvenv.cfg').write_text('version = 3.13.0\n')
    site=root/'lib/python3.13/site-packages';site.mkdir(parents=True)
    for name,version in p.c.RUNTIME.items():
        if name=='python':continue
        dist=site/f'{name}-{version}.dist-info';dist.mkdir()
        (dist/'METADATA').write_text(f'Name: {name}\nVersion: {version}\n')
        (dist/'RECORD').write_text(f'{name}.py,,\n')
        (site/f'{name}.py').write_text('# package code\n')
    def forbidden(*a,**kw):pytest.fail('passive fingerprint spawned a process')
    monkeypatch.setattr(p.subprocess,'Popen',forbidden)
    before=p.runtime_install_fingerprint(python)
    (site/'torch.py').write_text('# changed package code\n')
    assert p.runtime_install_fingerprint(python)!=before
