"""Product guard/preflight tests use tiny authored inputs, never owner content."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
from test_gpt2_tuning_inputs import bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_product_protocol_is_distinct_and_rejects_unbounded_requests():
    from gpt2_product.protocol import encode, decode
    frame = encode('preflight', {}, 1)
    assert decode(frame)['command'] == 'preflight'
    with pytest.raises(ValueError):
        decode(frame.replace(b'"version":2', b'"version":1'))
    with pytest.raises(ValueError):
        encode('preflight', {'text': 'x' * 8192}, 2)
    with pytest.raises(ValueError):
        encode('shell', {}, 3)


def test_worker_requires_active_lease_before_process_or_input(tmp_path):
    from gpt2_product.supervision import ProductWorker
    class Receipt:
        def recheck(self, stop):
            raise AssertionError('input used without lease')
    with pytest.raises(ValueError, match='lease'):
        ProductWorker(Receipt(), job_parent=tmp_path, lease=None, check_stop=lambda: None)


def test_real_tiny_preflight_is_finite_without_optimiser_or_weight_update(bundle, monkeypatch):
    import torch
    from gpt2_product.admission import inspect_product_base, product_policy
    from gpt2_product.worker import preflight
    source = bundle
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    base = inspect_product_base(source, policy=product_policy())
    def forbidden(*args, **kwargs):
        raise AssertionError('preflight constructed an optimiser')
    monkeypatch.setattr(torch.optim.AdamW, '__init__', forbidden)
    result = preflight(base)
    assert result['finite_logits'] is True and result['finite_loss'] is True
    assert result['device'] == 'cpu' and result['dtype'] == 'float32'
    assert result['parameter_count'] == base.parameter_count
    assert result['base_digest'] == base.digest
    assert result['updates'] == 0 and 2 <= result['prompt_tokens'] <= 64
    assert result['loaded_weights_sha256'] == next(f.sha256 for f in base.files if f.name == 'model.safetensors')
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}


def test_finite_source_with_overflowing_forward_is_refused(bundle):
    import torch
    from safetensors.torch import load_file, save_file
    from gpt2_product.admission import inspect_product_base, product_policy
    from gpt2_product.worker import preflight
    path = bundle / 'model.safetensors'
    weights = load_file(path)
    for value in weights.values():
        value.fill_(1e38)
    save_file(weights, path)
    base = inspect_product_base(bundle, policy=product_policy())
    with pytest.raises(ValueError, match='non-finite'):
        preflight(base)


def test_worker_rejects_runtime_drift_before_opening_bundle(tmp_path, monkeypatch):
    from gpt2_product import worker
    monkeypatch.setattr(worker, 'runtime_versions', lambda: {})
    with pytest.raises(ValueError, match='runtime'):
        worker.main(tmp_path)


def test_guard_job_creation_refuses_symlink_ancestor_and_preserves_unrelated_files(tmp_path):
    from gpt2_product.supervision import JobDirectory
    outside = tmp_path / 'outside'; outside.mkdir()
    link = tmp_path / 'link'; link.symlink_to(outside, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        JobDirectory(link)
    assert list(outside.iterdir()) == []
    parent = tmp_path / 'jobs'; parent.mkdir()
    sentinel = parent / 'outside-sentinel'; sentinel.write_bytes(b'keep')
    job = JobDirectory(parent)
    try:
        assert sentinel.read_bytes() == b'keep'
        parent.rename(tmp_path / 'moved')
        parent.mkdir()
        with pytest.raises(ValueError, match='changed'):
            job.recheck()
    finally:
        job.close()

# Adapted unchanged lifetime regressions from the accepted Qwen supervisor.
def test_model_slot_stays_owned_until_child_reaped(tmp_path,monkeypatch):
    import subprocess,sys,os
    from gpt2_product import supervision as p
    monkeypatch.setattr(p.tempfile,'gettempdir',lambda:str(tmp_path))
    first=object.__new__(p.ProductWorker);first.lock_fd=None;first._acquire_model_slot()
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],pass_fds=(first.lock_fd,),start_new_session=True)
    try:
        first._release_model_slot()
        second=object.__new__(p.ProductWorker);second.lock_fd=None
        with pytest.raises(p.ModelSlotBusy):second._acquire_model_slot()  # a held slot says so
        child.terminate();child.wait(timeout=2)
        second._acquire_model_slot();second._release_model_slot()
    finally:
        if child.poll() is None:child.kill();child.wait()

def idle_worker(tmp_path,exit_code=0):
    import subprocess,sys,time,psutil
    from gpt2_product.supervision import ProductWorker
    w=object.__new__(ProductWorker)
    w.process=subprocess.Popen([sys.executable,'-c','import sys,time;\nfor line in sys.stdin:\n import json; x=json.loads(line); x["payload"]={}; print(json.dumps(x),flush=True);\n if x["command"]=="close":break'+f'\nsys.exit({exit_code})'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    w.creation_time=psutil.Process(w.process.pid).create_time();w.lock_fd=None
    w.closed=False;w.sequence=0;w.buffer=b'';w.stderr=b'';w.samples=[];w.checkpoint_observations=[]
    w.started=time.monotonic();w.stage_deadline=w.started+1800
    from gpt2_product.supervision import JobDirectory,stamp
    w._job_anchor=JobDirectory(tmp_path);w.job=w._job_anchor.path
    w._job_anchor.mkdir('output');w._job_anchor.mkdir('model')
    w.model_identity=stamp((w.job/'model').stat())[:2]
    w.output_identity=stamp((w.job/'output').stat())[:2]
    w._job_peak=0;w._temporary_peak=0;w._child_cpu_peak=0.;w.stage_observations=[]
    w.profile_revision='a'*64;w.source_revision='b'*64;w.signal_outcome=None;w.stop_reason=None
    w._caller_check_stop=lambda:None
    from types import SimpleNamespace
    w.receipt=SimpleNamespace(recheck=lambda check:check())
    w.lease=SimpleNamespace(assert_active=lambda:None)
    return w

@pytest.mark.parametrize('limit',['deadline','rss','parent_memory','stop'])
def test_watchdog_stops_idle_worker_without_next_command(tmp_path,monkeypatch,limit):
    import time,subprocess,sys
    from types import SimpleNamespace
    from gpt2_product import supervision as p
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
        receipt=json.loads((w.job/'supervisor.json').read_text())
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
    from gpt2_product import supervision as p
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
        receipt=json.loads((w.job/'supervisor.json').read_text())
        assert receipt['return_code']==7 and receipt['stop_reason']=='RuntimeError'
        assert w.closed and not w._watchdog_thread.is_alive()
    finally:w.abort()


@pytest.mark.parametrize('command',['open','restore'])
@pytest.mark.parametrize('available_gib',[6,8])
def test_model_allocation_admission_rechecked_before_command_write(tmp_path,monkeypatch,command,available_gib):
    from types import SimpleNamespace
    from gpt2_product import supervision as module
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


def test_inspection_error_frame_is_bounded_and_does_not_echo_source(tmp_path, monkeypatch):
    import io
    from gpt2_product import worker, admission
    from gpt2_product.protocol import encode, decode
    revision = 'a'*64
    (tmp_path/'launch.json').write_text(json.dumps({'source_revision':revision,'policy':worker.POLICY}))
    monkeypatch.setattr(worker, 'runtime_versions', lambda: worker.POLICY['runtime'])
    monkeypatch.setattr(worker, 'checked_sources', lambda: revision)
    def unsupported(*args, **kwargs):
        raise ValueError('/private/secret/source/model has incompatible tensor names')
    monkeypatch.setattr(admission, 'inspect_product_base', unsupported)
    incoming = io.BytesIO(encode('inspect', {}, 1) + encode('close', {}, 2))
    outgoing = io.BytesIO()
    from types import SimpleNamespace
    monkeypatch.setattr(worker.sys, 'stdin', SimpleNamespace(buffer=incoming))
    monkeypatch.setattr(worker.sys, 'stdout', SimpleNamespace(buffer=outgoing))
    worker.main(tmp_path)
    data = outgoing.getvalue()
    result = decode(data.splitlines()[0])['payload']
    assert result['error'] == {'code':'unsupported_bundle'}
    assert b'/private/secret' not in data


def test_owned_job_close_waits_for_inflight_receipt_write(tmp_path, monkeypatch):
    import threading
    from gpt2_product import supervision as module
    job = module.JobDirectory(tmp_path)
    at_rename = threading.Event(); allow_write = threading.Event(); closed = threading.Event()
    errors = []
    replace = module.os.replace
    def held_replace(*args, **kwargs):
        if kwargs.get('src_dir_fd') == job.fd:
            at_rename.set()
            assert allow_write.wait(2)
        return replace(*args, **kwargs)
    monkeypatch.setattr(module.os, 'replace', held_replace)
    def write():
        try: job.write('supervisor.json', b'{}', replace=True)
        except BaseException as error: errors.append(error)
    def close():
        try: job.close()
        finally: closed.set()
    writer = threading.Thread(target=write)
    closer = threading.Thread(target=close)
    writer.start()
    try:
        assert at_rename.wait(2)
        closer.start()
        assert not closed.wait(.1), 'Directory descriptor closed during receipt replacement'
    finally:
        allow_write.set(); writer.join(3)
        if closer.ident is not None: closer.join(3)
        job.close()
    assert not errors and not writer.is_alive() and not closer.is_alive()


# Memory, storage and deadline: what is checked when, and the reason the app states.
GIB=1024**3


def recording_worker(tmp_path):
    worker=idle_worker(tmp_path);writes=[];original=worker.process.stdin
    class RecordingInput:
        @property
        def closed(self):return original.closed
        def write(self,raw):
            writes.append(raw);return original.write(raw)
        def close(self):original.close()
    worker.process.stdin=RecordingInput()
    return worker,writes


def available(monkeypatch,module,gib):
    from types import SimpleNamespace
    monkeypatch.setattr(module.psutil,'virtual_memory',lambda:SimpleNamespace(available=int(gib*GIB)))


@pytest.mark.parametrize('command',['open','restore'])
def test_opening_a_run_below_the_open_floor_is_not_started_and_says_so(tmp_path,monkeypatch,command):
    from gpt2_product import supervision as module
    worker,writes=recording_worker(tmp_path)
    available(monkeypatch,module,6)
    try:
        with pytest.raises(RuntimeError) as caught:worker.command(command,{})
        assert writes==[]
        assert caught.value.gpt2_reason=={'cause':'memory_not_started','needed_bytes':8*GIB,'available_bytes':6*GIB}
        assert worker.process.poll() is not None
    finally:worker.abort()


@pytest.mark.parametrize('command',['update','save'])
def test_update_and_save_with_six_gib_free_proceed(tmp_path,monkeypatch,command):
    from gpt2_product import supervision as module
    worker,writes=recording_worker(tmp_path)
    available(monkeypatch,module,6)
    payload={'name':'step-1.safetensors'} if command=='save' else {}
    try:
        assert worker.command(command,payload)=={}
        assert len(writes)==1 and json.loads(writes[0])['command']==command
        worker.close()
        assert worker.process.returncode==0 and worker.stop_reason is None
    finally:worker.abort()


@pytest.mark.parametrize('command',['update','save'])
def test_update_or_save_below_the_running_limit_stops_and_says_memory(tmp_path,monkeypatch,command):
    from gpt2_product import supervision as module
    worker,writes=recording_worker(tmp_path)
    available(monkeypatch,module,3.5)
    payload={'name':'step-1.safetensors'} if command=='save' else {}
    try:
        with pytest.raises(RuntimeError) as caught:worker.command(command,payload)
        assert writes==[]
        assert caught.value.gpt2_reason=={'cause':'memory_stopped','limit_bytes':4*GIB,'available_bytes':int(3.5*GIB)}
        assert worker.closed and worker.process.poll() is not None
        receipt=json.loads((worker.job/'supervisor.json').read_text())
        assert receipt['stop_reason']=='MemoryStopped' and receipt['child_exit_confirmed']
    finally:worker.abort()


def test_later_segments_of_a_running_attempt_restore_at_the_running_limit(tmp_path,monkeypatch):
    from gpt2_product import supervision as module
    worker,writes=recording_worker(tmp_path)
    worker._admission_floor=module.POLICY['parent_available_stop_below_bytes']
    available(monkeypatch,module,6)
    try:
        assert worker.command('restore',{})=={}
        available(monkeypatch,module,3)
        with pytest.raises(RuntimeError) as caught:worker.command('update',{})
        assert caught.value.gpt2_reason['cause']=='memory_stopped'
    finally:worker.abort()


def test_running_attempt_floor_is_only_for_training(tmp_path):
    from types import SimpleNamespace
    from gpt2_product.supervision import ProductWorker
    with pytest.raises(ValueError,match='running attempt'):
        ProductWorker(SimpleNamespace(),job_parent=tmp_path,lease=SimpleNamespace(assert_active=lambda:None),
                      check_stop=lambda:None,within_running_attempt=True)


def test_watchdog_memory_stop_carries_the_running_limit(tmp_path,monkeypatch):
    import time
    from gpt2_product import supervision as module
    worker=idle_worker(tmp_path)
    try:
        assert worker.command('probe',{})=={}
        available(monkeypatch,module,2)
        deadline=time.monotonic()+2
        while not worker.closed and time.monotonic()<deadline:time.sleep(.01)
        assert worker._failure.gpt2_reason=={'cause':'memory_stopped','limit_bytes':4*GIB,'available_bytes':2*GIB}
    finally:worker.abort()


def test_attempt_deadline_carries_its_length(tmp_path,monkeypatch):
    import time
    from gpt2_product import supervision as module
    worker=idle_worker(tmp_path)
    monkeypatch.setitem(module.contract.STAGE_LIMITS,'training_seconds',.05)
    try:
        worker._start_watchdog()
        deadline=time.monotonic()+2
        while not worker.closed and time.monotonic()<deadline:time.sleep(.01)
        assert isinstance(worker._failure,TimeoutError)
        assert worker._failure.gpt2_reason=={'cause':'deadline','scope':'attempt','seconds':0}
    finally:worker.abort()


def test_stage_deadline_names_the_step_and_its_limit(tmp_path,monkeypatch):
    from gpt2_product import supervision as module
    worker=idle_worker(tmp_path)
    monkeypatch.setitem(module.POLICY['stages'],'update',0)
    try:
        with pytest.raises(TimeoutError) as caught:worker.command('update',{})
        assert caught.value.gpt2_reason=={'cause':'deadline','scope':'update','seconds':0}
    finally:worker.abort()


def test_session_budget_deadline_carries_its_length():
    from gpt2_product.execution import SessionBudget
    budget=SessionBudget('a'*32,10.,910.)
    with pytest.raises(TimeoutError) as caught:budget.check(now=911.)
    assert caught.value.gpt2_reason=={'cause':'deadline','scope':'attempt','seconds':900}


def test_job_storage_limit_stop_carries_the_numbers(tmp_path,monkeypatch):
    from gpt2_product import supervision as module
    worker=idle_worker(tmp_path)
    (worker.job/'output'/'.partial').write_bytes(b'x'*100)
    monkeypatch.setitem(module.POLICY,'temporary_bytes',10)
    try:
        with pytest.raises(ValueError) as caught:worker._check_disk()
        assert caught.value.gpt2_reason=={'cause':'storage','measure':'temporary_bytes','limit_bytes':10,'observed_bytes':100}
    finally:worker.abort()


def test_disk_pressure_stop_carries_the_numbers(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from gpt2_product import supervision as module
    worker=idle_worker(tmp_path)
    monkeypatch.setattr(module.shutil,'disk_usage',lambda path:SimpleNamespace(free=GIB))
    try:
        with pytest.raises(ValueError) as caught:worker._check_disk()
        assert caught.value.gpt2_reason=={'cause':'storage','measure':'disk_free','limit_bytes':module.MIN_WRITE_FREE,'observed_bytes':GIB}
    finally:worker.abort()


def test_memory_falling_between_the_health_check_and_the_floor_check_of_a_running_attempt_says_stopped(tmp_path,monkeypatch):
    """A running attempt's floor is the running limit: falling below it is a stop, not 'not started'."""
    from types import SimpleNamespace
    from gpt2_product import supervision as module
    worker,writes=recording_worker(tmp_path)
    worker._admission_floor=module.POLICY['parent_available_stop_below_bytes'];worker._within_running_attempt=True
    import sys as _sys
    # Above the running limit for the health check (and the watchdog), below it at the floor check in command().
    def reading():
        return SimpleNamespace(available=int(3.5*GIB) if _sys._getframe(1).f_code.co_name=='command' else 5*GIB)
    monkeypatch.setattr(module.psutil,'virtual_memory',reading)
    try:
        with pytest.raises(RuntimeError) as caught:worker.command('restore',{})
        assert writes==[]
        assert caught.value.gpt2_reason=={'cause':'memory_stopped','limit_bytes':4*GIB,'available_bytes':int(3.5*GIB)}
    finally:worker.abort()


def test_the_storage_check_is_the_last_check_before_the_launch_marker():
    """A file placed while the sources are hashed must be seen before the child starts:
    the attempt storage is checked after the source and stop checks, then the marker, then Popen."""
    import ast,inspect,textwrap
    from gpt2_product.supervision import ProductWorker
    source=textwrap.dedent(inspect.getsource(ProductWorker.__init__))
    body=source[source.index('self._capture_staged_inputs()'):source.index('self.process=subprocess.Popen(')]
    order=[line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith('#')]
    marker=next(i for i,line in enumerate(order) if 'mark_launch_attempted' in line)
    storage=next(i for i,line in enumerate(order) if '_attempt_storage.check()' in line)
    sources=next(i for i,line in enumerate(order) if 'checked_sources()' in line)
    stop=next(i for i,line in enumerate(order) if line=='self.check_stop()')
    assert sources<stop<storage==marker-1, order
    ast.parse(source)
