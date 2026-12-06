"""Metadata-only parent, guarded lifecycle and owned publication regression tests."""
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def api():
    from gpt2_tuning import supervision
    return supervision


def test_parent_import_does_not_load_model_runtime():
    code="import sys;sys.path.insert(0,sys.argv[1]);import gpt2_tuning.supervision;assert not {'torch','transformers','safetensors'} & sys.modules.keys()"
    result=subprocess.run([sys.executable,'-I','-c',code,str(ROOT)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_protocol_refuses_unbounded_or_unknown_commands():
    from gpt2_tuning.protocol import encode,decode
    assert decode(encode('probe',{},1))['command']=='probe'
    for raw in [b'{}',b'{"version":1,"version":1}',b'x'*262145,b'{"x":NaN}']:
        with pytest.raises(ValueError):decode(raw)
    with pytest.raises(ValueError):encode('shell',{},1)


def test_guard_and_policy_are_explicit_and_distinct(tmp_path):
    module=api(); env=module.runtime_environment(tmp_path)
    assert env['OMP_NUM_THREADS']=='1'
    assert not set(env)&{'HOME','HF_TOKEN','SSH_AUTH_SOCK','HTTPS_PROXY','PYTHONPATH'}
    profile=module.seatbelt_profile([ROOT/'gpt2_tuning'],tmp_path)
    assert '(deny network*)' in profile and '(deny file-write*)' in profile
    assert module.POLICY['scope']=='exact_authored_v3_proof_only' and module.POLICY['available'] is False
    assert module.POLICY['child_rss_bytes']==4*1024**3


def test_publication_replacement_and_interruption_refuse(tmp_path):
    from gpt2_tuning.publication import OwnedPublication
    target=tmp_path/'final'; target.mkdir()
    source=tmp_path/'source';source.write_bytes(b'checkpoint')
    identity={'base':'a'*64,'source':'b'*64}; sha=hashlib.sha256(source.read_bytes()).hexdigest()
    owned=OwnedPublication(target,'operation-1',identity)
    target.rename(tmp_path/'moved');target.mkdir();(target/'sentinel').write_text('keep')
    with pytest.raises(ValueError):owned.publish(source,'step-0.safetensors',sha,10,{'child_exit_confirmed':True,'return_code':0,'stop_reason':None})
    assert (target/'sentinel').read_text()=='keep' and not (target/'step-0.safetensors').exists()
    owned.close()


def test_completed_publication_recovery_and_uncertain_refusal(tmp_path):
    from gpt2_tuning.publication import OwnedPublication,recover
    target=tmp_path/'final';target.mkdir();source=tmp_path/'source';source.write_bytes(b'checkpoint')
    identity={'base':'a'*64,'source':'b'*64};sha=hashlib.sha256(source.read_bytes()).hexdigest()
    with OwnedPublication(target,'operation-1',identity) as owned:
        result=owned.publish(source,'step-0.safetensors',sha,10,{'child_exit_confirmed':True,'return_code':0,'stop_reason':None})
    assert recover(target,'operation-1',identity)==result
    with pytest.raises(ValueError):recover(target,'other',identity)
    (target/'step-0.safetensors').write_bytes(b'corruption')
    with pytest.raises(ValueError):recover(target,'operation-1',identity)


def test_incomplete_or_failed_worker_never_publishes(tmp_path):
    from gpt2_tuning.publication import OwnedPublication,recover
    target=tmp_path/'final';target.mkdir();source=tmp_path/'source';source.write_bytes(b'checkpoint')
    identity={'base':'a'*64};sha=hashlib.sha256(source.read_bytes()).hexdigest()
    with OwnedPublication(target,'operation-1',identity) as owned:
        with pytest.raises(ValueError):owned.publish(source,'step-0.safetensors',sha,10,{'child_exit_confirmed':False,'return_code':None,'stop_reason':'timeout'})
    with pytest.raises(ValueError):recover(target,'operation-1',identity)
    assert not (target/'step-0.safetensors').exists()


def test_guarded_probe_and_confirmed_close(tmp_path):
    fixture=os.environ.get('MODELLAB_AUTHORED_GPT2')
    if not fixture:pytest.skip('explicit locally authored fixture required')
    module=api()
    with module.AssetReceipt(Path(fixture)/'base') as receipt:
        with module.NativeWorker(receipt,job_parent=tmp_path) as worker:
            assert worker.probe['guard']=={'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}
            assert worker.probe['policy']=='gpt2-authored-v3-supervised-proof-v1'
            worker.close()
            saved=json.loads((worker.job/'supervisor.json').read_text())
            assert saved['child_exit_confirmed'] and saved['return_code']==0
            assert saved['parent_loaded_model_bytes'] is False


def test_lifetime_timeout_and_cancellation_without_followup(tmp_path,monkeypatch):
    import psutil
    module=api()
    for cancel in (False,True):
        worker=object.__new__(module.NativeWorker)
        worker.process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
        worker.creation_time=psutil.Process(worker.process.pid).create_time();worker.closed=False;worker.sequence=0;worker.buffer=b'';worker.stderr=b'';worker.samples=[]
        worker.started=time.monotonic();worker.job=tmp_path/str(cancel);worker.job.mkdir();(worker.job/'output').mkdir()
        worker.output_identity=module.stamp((worker.job/'output').stat())[:2]
        worker.profile_revision='a'*64;worker.source_revision='b'*64;worker.signal_outcome=None;worker.stop_reason=None
        worker._job_peak=0;worker._temporary_peak=0;worker._child_cpu_peak=0.;worker.stage_deadline=worker.started+(.05 if not cancel else 60)
        def check():
            if cancel:raise InterruptedError('cancel')
        worker._caller_check_stop=check
        worker._start_watchdog();time.sleep(.2)
        assert worker.process.poll() is not None
        worker.abort()
        assert json.loads((worker.job/'supervisor.json').read_text())['child_exit_confirmed']


@pytest.mark.parametrize('stage',['fsync','link','complete'])
def test_interrupted_publication_has_no_recoverable_success(tmp_path,monkeypatch,stage):
    import gpt2_tuning.publication as p
    target=tmp_path/'final';target.mkdir();source=tmp_path/'source';source.write_bytes(b'checkpoint')
    identity={'base':'a'*64};sha=hashlib.sha256(source.read_bytes()).hexdigest()
    with p.OwnedPublication(target,'operation',identity) as owned:
        def interrupt(*args,**kwargs):raise OSError('interrupted')
        if stage=='complete':monkeypatch.setattr(owned,'_record',interrupt)
        else:monkeypatch.setattr(p.os,stage,interrupt)
        with pytest.raises(OSError):owned.publish(source,'step-0.safetensors',sha,10,{'child_exit_confirmed':True,'return_code':0,'stop_reason':None})
    with pytest.raises(ValueError):p.recover(target,'operation',identity)
    if stage!='complete':assert not (target/'step-0.safetensors').exists()


def test_existing_destination_is_preserved(tmp_path):
    from gpt2_tuning.publication import OwnedPublication
    target=tmp_path/'final';target.mkdir();old=target/'step-0.safetensors';old.write_bytes(b'older')
    source=tmp_path/'source';source.write_bytes(b'checkpoint')
    with OwnedPublication(target,'operation',{}) as owned:
        with pytest.raises(FileExistsError):owned.publish(source,old.name,hashlib.sha256(b'checkpoint').hexdigest(),10,{'child_exit_confirmed':True,'return_code':0,'stop_reason':None})
    assert old.read_bytes()==b'older'


def test_malformed_child_frame_and_output_replacement_are_reaped(tmp_path):
    fixture=os.environ.get('MODELLAB_AUTHORED_GPT2')
    if not fixture:pytest.skip('explicit authored fixture required')
    module=api()
    for failure in ('frame','replacement'):
        with module.AssetReceipt(Path(fixture)/'base') as receipt:
            worker=module.NativeWorker(receipt,job_parent=tmp_path)
            if failure=='frame':worker.process.stdin.write(b'{}\n')
            else:
                (worker.job/'output').rename(worker.job/'old-output');(worker.job/'output').mkdir()
            deadline=time.monotonic()+3
            while worker.process.poll() is None and time.monotonic()<deadline:time.sleep(.02)
            worker.abort()
            assert worker.process.poll() is not None
            with pytest.raises(Exception):worker.command('close',{})
            saved=json.loads((worker.job/'supervisor.json').read_text())
            assert saved['child_exit_confirmed'] and saved['stop_reason'] is not None


def test_boolean_exit_code_cannot_authorise_publication(tmp_path):
    from gpt2_tuning.publication import OwnedPublication
    target=tmp_path/'final';target.mkdir();source=tmp_path/'source';source.write_bytes(b'checkpoint')
    with OwnedPublication(target,'operation',{}) as owned:
        with pytest.raises(ValueError):owned.publish(source,'step-0.safetensors',hashlib.sha256(b'checkpoint').hexdigest(),10,{'child_exit_confirmed':True,'return_code':False,'stop_reason':None})


def test_publication_cancellation_before_link_refuses_success(tmp_path):
    from gpt2_tuning.publication import OwnedPublication,recover
    target=tmp_path/'final';target.mkdir();source=tmp_path/'source';source.write_bytes(b'checkpoint')
    def cancel():raise InterruptedError('cancelled before publish')
    with OwnedPublication(target,'operation',{},check_stop=cancel) as owned:
        with pytest.raises(InterruptedError):owned.publish(source,'step-0.safetensors',hashlib.sha256(b'checkpoint').hexdigest(),10,{'child_exit_confirmed':True,'return_code':0,'stop_reason':None})
    with pytest.raises(ValueError):recover(target,'operation',{})
    assert not (target/'step-0.safetensors').exists()


def test_expected_optional_runtime_is_frozen_in_proof_policy():
    assert api().POLICY['runtime']=={'python': '3.13.5', 'torch': '2.15.0', 'transformers': '4.57.6', 'tokenizers': '0.22.2', 'peft': '0.18.1', 'safetensors': '0.8.0', 'numpy': '2.5.5', 'psutil': '7.2.2'}


def test_child_runtime_mismatch_refuses_before_model_import():
    # Other test modules may legitimately import torch during collection. This
    # worker boundary must be checked in a fresh process, as production starts it.
    code="""
import sys
sys.path.insert(0,sys.argv[1])
from gpt2_tuning import worker
assert 'torch' not in sys.modules
expected=worker.POLICY['runtime']
worker.runtime_versions=lambda:expected.copy()
assert worker.check_runtime()==expected
assert 'torch' not in sys.modules
worker.runtime_versions=lambda:{**expected,'torch':'unsupported'}
try:
    worker.check_runtime()
except ValueError as error:
    assert 'runtime' in str(error)
else:
    raise AssertionError('Mismatched runtime was accepted')
assert 'torch' not in sys.modules
"""
    result=subprocess.run([sys.executable,'-I','-c',code,str(ROOT)],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr


# Adapted unchanged lifetime regressions from the accepted Qwen supervisor.
def test_model_slot_stays_owned_until_child_reaped(tmp_path,monkeypatch):
    import subprocess,sys,os
    from gpt2_tuning import supervision as p
    monkeypatch.setattr(p.tempfile,'gettempdir',lambda:str(tmp_path))
    first=object.__new__(p.NativeWorker);first.lock_fd=None;first._acquire_model_slot()
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],pass_fds=(first.lock_fd,),start_new_session=True)
    try:
        first._release_model_slot()
        second=object.__new__(p.NativeWorker);second.lock_fd=None
        with pytest.raises(p.ModelSlotBusy):second._acquire_model_slot()  # a held slot says so
        child.terminate();child.wait(timeout=2)
        second._acquire_model_slot();second._release_model_slot()
    finally:
        if child.poll() is None:child.kill();child.wait()

def idle_worker(tmp_path,exit_code=0):
    import subprocess,sys,time,psutil
    from gpt2_tuning.supervision import NativeWorker
    w=object.__new__(NativeWorker)
    w.process=subprocess.Popen([sys.executable,'-c','import sys,time;\nfor line in sys.stdin:\n import json; x=json.loads(line); x["payload"]={}; print(json.dumps(x),flush=True);\n if x["command"]=="close":break'+f'\nsys.exit({exit_code})'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    w.creation_time=psutil.Process(w.process.pid).create_time();w.lock_fd=None
    w.closed=False;w.sequence=0;w.buffer=b'';w.stderr=b'';w.samples=[];w.checkpoint_observations=[]
    w.started=time.monotonic();w.stage_deadline=w.started+1800;w.job=tmp_path
    (tmp_path/'output').mkdir()
    w.output_identity=((tmp_path/'output').stat().st_dev,(tmp_path/'output').stat().st_ino)
    w._job_peak=0;w._temporary_peak=0;w._child_cpu_peak=0.;w.stage_observations=[]
    w.profile_revision='a'*64;w.source_revision='b'*64;w.signal_outcome=None;w.stop_reason=None
    w._caller_check_stop=lambda:None
    from types import SimpleNamespace
    w.receipt=SimpleNamespace(recheck=lambda check:check())
    return w

@pytest.mark.parametrize('limit',['deadline','rss','parent_memory','stop'])
def test_watchdog_stops_idle_worker_without_next_command(tmp_path,monkeypatch,limit):
    import time,subprocess,sys
    from types import SimpleNamespace
    from gpt2_tuning import supervision as p
    w=idle_worker(tmp_path)
    other=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],start_new_session=True)
    try:
        if limit=='deadline':monkeypatch.setitem(p.contract.STAGE_LIMITS,'training_seconds',.05)
        if limit=='rss':monkeypatch.setitem(p.contract.STAGE_LIMITS,'sampled_child_rss_bytes',1)
        if limit=='parent_memory':monkeypatch.setattr(p.psutil,'virtual_memory',lambda:SimpleNamespace(available=0))
        if limit=='stop':
            def stop():raise InterruptedError('stop while paused')
            w._caller_check_stop=stop
        w._start_watchdog()
        deadline=time.monotonic()+2
        while not w.closed and time.monotonic()<deadline:time.sleep(.01)
        assert w.closed and w.process.poll() is not None
        assert other.poll() is None
        with pytest.raises((RuntimeError,TimeoutError,InterruptedError)):w.command('update',{})
        w.abort();w.abort()
        assert not w._watchdog_thread.is_alive()
        import json
        receipt=json.loads((tmp_path/'supervisor.json').read_text())
        assert receipt['child_exit_confirmed'] and receipt['stop_reason']
    finally:
        w.abort();other.terminate();other.wait(timeout=2)

def test_idle_close_is_idempotent_and_joins_watchdog(tmp_path):
    w=idle_worker(tmp_path)
    try:
        w._start_watchdog()
        assert w.command('probe',{})=={}
        assert w.close()=={}
        assert w.close()=={}
        w.abort()
        assert w.process.returncode==0 and not w._watchdog_thread.is_alive()
        assert w.stop_reason is None
    finally:w.abort()

def test_watchdog_failure_wins_over_buffered_success(tmp_path,monkeypatch):
    import threading,time
    w=idle_worker(tmp_path);cancel=threading.Event()
    def check():
        if cancel.is_set():raise InterruptedError('stop before reply publication')
    w._caller_check_stop=check
    original=w._take_reply
    def intercept(command,sequence):
        value=original(command,sequence)
        if value is not None:
            cancel.set()
            deadline=time.monotonic()+2
            while w._failure is None and time.monotonic()<deadline:time.sleep(.01)
            assert w._failure is not None
        return value
    monkeypatch.setattr(w,'_take_reply',intercept)
    try:
        with pytest.raises(InterruptedError):w.command('probe',{})
        assert w.closed and not w._watchdog_thread.is_alive()
        with pytest.raises(InterruptedError):w.close()
        with pytest.raises(InterruptedError):w.close()
    finally:w.abort()

def test_idle_abort_races_close_without_thread_or_child_leak(tmp_path):
    import threading
    for index in range(8):
        folder=tmp_path/str(index);folder.mkdir()
        w=idle_worker(folder);w._start_watchdog();errors=[]
        def close():
            try:w.close()
            except (InterruptedError,RuntimeError,ValueError) as error:errors.append(type(error).__name__)
        thread=threading.Thread(target=close);thread.start()
        w.abort();thread.join(timeout=3)
        assert not thread.is_alive() and not w._watchdog_thread.is_alive()
        assert w.closed and w.process.poll() is not None

@pytest.mark.parametrize('limit',['rss','parent_memory'])
def test_watchdog_detects_pressure_after_command_returns(tmp_path,monkeypatch,limit):
    import time
    from types import SimpleNamespace
    from gpt2_tuning import supervision as p
    w=idle_worker(tmp_path)
    try:
        assert w.command('probe',{})=={}
        if limit=='rss':monkeypatch.setitem(p.contract.STAGE_LIMITS,'sampled_child_rss_bytes',1)
        else:monkeypatch.setattr(p.psutil,'virtual_memory',lambda:SimpleNamespace(available=0))
        deadline=time.monotonic()+2
        while not w.closed and time.monotonic()<deadline:time.sleep(.01)
        assert w.closed and w.process.poll() is not None
        with pytest.raises(RuntimeError):w.close()
        assert not w._watchdog_thread.is_alive()
    finally:w.abort()


def test_close_reply_followed_by_bad_exit_is_stored_failure(tmp_path):
    import json
    w=idle_worker(tmp_path,exit_code=7)
    try:
        with pytest.raises(RuntimeError):w.close()
        with pytest.raises(RuntimeError):w.close()
        receipt=json.loads((tmp_path/'supervisor.json').read_text())
        assert receipt['return_code']==7 and receipt['stop_reason']=='RuntimeError'
        assert w.closed and not w._watchdog_thread.is_alive()
    finally:w.abort()


@pytest.mark.parametrize('command',['open','restore'])
@pytest.mark.parametrize('available_gib',[6,8])
def test_model_allocation_admission_rechecked_before_command_write(tmp_path,monkeypatch,command,available_gib):
    from types import SimpleNamespace
    from gpt2_tuning import supervision as module
    worker=idle_worker(tmp_path);writes=[];original=worker.process.stdin
    class RecordingInput:
        @property
        def closed(self):return original.closed
        def write(self,raw):
            writes.append(raw);return original.write(raw)
        def close(self):original.close()
    worker.process.stdin=RecordingInput()
    monkeypatch.setattr(module.psutil,'virtual_memory',lambda:SimpleNamespace(available=available_gib*1024**3))
    try:
        # Six GiB remains above the distinct running-pressure stop threshold.
        worker._check_health()
        assert worker.process.poll() is None
        if available_gib==6:
            with pytest.raises(RuntimeError,match='insufficient parent available memory before model open'):
                worker.command(command,{})
            assert writes==[]
            assert worker.process.poll() is not None
        else:
            assert worker.command(command,{})=={}
            assert len(writes)==1 and json.loads(writes[0])['command']==command
            worker.close()
            assert worker.process.returncode==0
    finally:worker.abort()
