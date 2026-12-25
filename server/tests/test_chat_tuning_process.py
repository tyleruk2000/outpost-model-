import importlib.util
import io
import pytest

def test_frames_are_bounded_and_strict():
    assert importlib.util.find_spec('modellab.tuning.chat_protocol') is not None, 'bounded worker protocol missing'
    from modellab.tuning.chat_protocol import encode,decode,MAX_FRAME
    raw=encode('prepare',{},1)
    assert decode(raw)['command']=='prepare'
    for raw in [b'{}',b'{"version":1,"version":1}',b'x'*(MAX_FRAME+1),b'{"value":NaN}']:
        with pytest.raises(ValueError):decode(raw)
    with pytest.raises(ValueError):encode('shell',{},1)

def test_guard_has_no_ambient_credentials(tmp_path):
    assert importlib.util.find_spec('modellab.tuning.chat_process') is not None, 'supervised process missing'
    from modellab.tuning.chat_process import runtime_environment,seatbelt_profile
    env=runtime_environment(tmp_path)
    assert not set(env)&{'HOME','HF_TOKEN','SSH_AUTH_SOCK','HTTPS_PROXY','PYTHONPATH'}
    profile=seatbelt_profile([tmp_path/'runtime'],tmp_path/'job')
    assert '(deny network*)' in profile
    assert '(deny file-write*)' in profile
    assert str(tmp_path/'job') in profile

def test_guard_allows_package_discovery_without_sibling_code(tmp_path):
    from modellab.tuning.chat_process import seatbelt_profile
    root=tmp_path/'tools'/'chat_tuning'
    profile=seatbelt_profile([root],tmp_path/'job')
    assert f'(literal "{root.parent}")' in profile
    assert f'(subpath "{root.parent}")' not in profile

def test_supervisor_cancellation_reaps_owned_group(tmp_path):
    import subprocess,sys,time,psutil
    from modellab.tuning.chat_process import NativeWorker
    worker=object.__new__(NativeWorker)
    worker.process=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    worker.creation_time=psutil.Process(worker.process.pid).create_time()
    worker.closed=False;worker.sequence=0;worker.buffer=b'';worker.stderr=b'';worker.samples=[]
    worker.started=time.monotonic();worker.job=tmp_path;worker.profile_revision='a'*64;worker.source_revision='b'*64
    worker.signal_outcome=None;worker.stop_reason=None
    def cancel():raise InterruptedError('requested stop')
    worker.check_stop=cancel
    with pytest.raises(InterruptedError):worker.command('update',{})
    assert worker.process.poll() is not None
    assert worker.closed
    import json
    receipt=json.loads((tmp_path/'supervisor.json').read_text())
    assert receipt['child_exit_confirmed'] is True
    assert receipt['signal_outcome']=='delivered'

def test_complete_reply_is_read_before_observing_exit(tmp_path):
    import subprocess,sys,time,psutil
    from modellab.tuning.chat_process import NativeWorker
    from modellab.tuning.chat_protocol import encode
    worker=object.__new__(NativeWorker)
    worker.process=subprocess.Popen([sys.executable,'-c','pass'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    worker.creation_time=psutil.Process(worker.process.pid).create_time()
    worker.process.wait()
    worker.closed=False;worker.sequence=0;worker.buffer=encode('close',{'finished':True},1)
    worker.stderr=b'';worker.samples=[];worker.started=time.monotonic();worker.job=tmp_path
    worker.profile_revision='a'*64;worker.source_revision='b'*64;worker.signal_outcome=None;worker.stop_reason=None
    worker.check_stop=lambda:None
    # A reply already drained from stdout remains authoritative after waitpid sees exit.
    assert worker._take_reply('close',1)=={'finished':True}
    worker.abort()

@pytest.mark.parametrize('limit',['deadline','rss','parent_memory','oversize_frame'])
def test_supervisor_limits_reap_real_owned_child(tmp_path,monkeypatch,limit):
    import subprocess,sys,time,psutil
    from types import SimpleNamespace
    from modellab.tuning import chat_process as process
    worker=object.__new__(process.NativeWorker)
    script='import time; time.sleep(60)'
    if limit=='oversize_frame':script='import sys,time; sys.stdin.readline(); sys.stdout.write("x"*300000); sys.stdout.flush(); time.sleep(60)'
    worker.process=subprocess.Popen([sys.executable,'-c',script],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    worker.creation_time=psutil.Process(worker.process.pid).create_time()
    worker.closed=False;worker.sequence=0;worker.buffer=b'';worker.stderr=b'';worker.samples=[]
    worker.started=time.monotonic();worker.job=tmp_path;worker.profile_revision='a'*64;worker.source_revision='b'*64
    worker.signal_outcome=None;worker.stop_reason=None;worker.check_stop=lambda:None
    if limit=='deadline':monkeypatch.setitem(process.contract.STAGE_LIMITS,'training_seconds',0)
    if limit=='rss':monkeypatch.setitem(process.contract.STAGE_LIMITS,'sampled_child_rss_bytes',1)
    if limit=='parent_memory':monkeypatch.setattr(process.psutil,'virtual_memory',lambda:SimpleNamespace(available=0))
    with pytest.raises((ValueError,RuntimeError,TimeoutError)):worker.command('update',{})
    assert worker.process.poll() is not None
    assert worker.closed

def test_model_slot_stays_owned_until_child_reaped(tmp_path,monkeypatch):
    import subprocess,sys,os
    from modellab.tuning import chat_process as p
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
    from modellab.tuning.chat_process import NativeWorker
    w=object.__new__(NativeWorker)
    w.process=subprocess.Popen([sys.executable,'-c','import sys,time;\nfor line in sys.stdin:\n import json; x=json.loads(line); x["payload"]={}; print(json.dumps(x),flush=True);\n if x["command"]=="close":break'+f'\nsys.exit({exit_code})'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    w.creation_time=psutil.Process(w.process.pid).create_time();w.lock_fd=None
    w.closed=False;w.sequence=0;w.buffer=b'';w.stderr=b'';w.samples=[];w.checkpoint_observations=[]
    w.started=time.monotonic();w.stage_deadline=w.started+1800;w.job=tmp_path
    w.profile_revision='a'*64;w.source_revision='b'*64;w.signal_outcome=None;w.stop_reason=None
    w._caller_check_stop=lambda:None
    from types import SimpleNamespace
    w.receipt=SimpleNamespace(recheck=lambda check:check())
    return w

@pytest.mark.parametrize('limit',['deadline','rss','parent_memory','stop'])
def test_watchdog_stops_idle_worker_without_next_command(tmp_path,monkeypatch,limit):
    import time,subprocess,sys
    from types import SimpleNamespace
    from modellab.tuning import chat_process as p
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
    from modellab.tuning import chat_process as p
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


def test_error_output_past_64_kib_is_counted_not_fatal(tmp_path):
    """lab-dvy: on MPS the evaluator child writes macOS graph-cache warnings to standard
    error, and the held-back comparison's base arm passed 64 KiB and was ended before its
    last case. The supervisor keeps the first 64 KiB, counts the rest and lets the child
    finish."""
    import json,subprocess,sys,time,psutil
    w=idle_worker(tmp_path)
    w.process.kill();w.process.wait()
    # Each command: 100,000 bytes of warnings, a pause so the supervisor has read them all,
    # then the reply.
    script=('import sys,time,json\nfor line in sys.stdin:\n x=json.loads(line); x["payload"]={}\n'
            ' for i in range(100): sys.stderr.write(str(i%10)*999+"\\n")\n sys.stderr.flush(); time.sleep(.3)\n'
            ' print(json.dumps(x),flush=True)\n if x["command"]=="close":break\n')
    w.process=subprocess.Popen([sys.executable,'-c',script],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    w.creation_time=psutil.Process(w.process.pid).create_time()
    try:
        assert w.command('probe',{})=={}
        assert w.command('update',{})=={}  # 200,000 bytes written: the child is still ours and alive
        assert w.process.poll() is None
        assert w.close()=={}
        assert w.process.returncode==0 and w.stop_reason is None
        written=b''.join((str(i%10)*999+'\n').encode() for i in range(100))*3
        kept=(tmp_path/'stderr.log').read_bytes()
        assert kept==written[:65536]
        receipt=json.loads((tmp_path/'supervisor.json').read_text())
        assert receipt['stderr_discarded_bytes']==len(written)-65536
        assert receipt['child_exit_confirmed'] is True and receipt['return_code']==0
    finally:w.abort()


def test_error_output_under_64_kib_is_kept_whole(tmp_path):
    import json
    w=idle_worker(tmp_path)
    try:
        assert w.close()=={}
        assert json.loads((tmp_path/'supervisor.json').read_text())['stderr_discarded_bytes']==0
    finally:w.abort()


def _stderr_worker(tmp_path,body):
    """An idle worker whose child runs `body` (Python, indented one space, with `sys`,
    `time` and `json` imported) on each command before it replies."""
    import subprocess,sys,psutil
    w=idle_worker(tmp_path)
    w.process.kill();w.process.wait()
    script=('import sys,time,json\nfor line in sys.stdin:\n x=json.loads(line); x["payload"]={}\n'
            +body+' print(json.dumps(x),flush=True)\n if x["command"]=="close":break\n')
    w.process=subprocess.Popen([sys.executable,'-c',script],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
    w.creation_time=psutil.Process(w.process.pid).create_time()
    return w


@pytest.mark.parametrize('written,kept,discarded',[
    (b'a'*65536,b'a'*65536,0),                      # exactly the limit: all kept, nothing counted
    (b'a'*65537,b'a'*65536,1),                      # one byte over
    (b'a'*65535+'é'.encode(),b'a'*65535+b'\xc3',1),  # a two-byte character cut at the limit
])
def test_error_output_is_cut_at_exactly_64_kib(tmp_path,written,kept,discarded):
    """Review of lab-dvy: the cut and the count at the boundary. The log keeps raw bytes,
    so a character split at the limit leaves its first byte; nothing decodes stderr.log."""
    import json
    w=_stderr_worker(tmp_path,f' if x["command"]=="probe": sys.stderr.buffer.write({written!r}); sys.stderr.flush(); time.sleep(.3)\n')
    try:
        assert w.command('probe',{})=={}
        assert w.close()=={}
        assert (tmp_path/'stderr.log').read_bytes()==kept
        assert json.loads((tmp_path/'supervisor.json').read_text())['stderr_discarded_bytes']==discarded
    finally:w.abort()


@pytest.mark.parametrize('limit',['stop','deadline'])
def test_endless_error_output_is_drained_bounded_and_still_stoppable(tmp_path,monkeypatch,limit):
    """Review of lab-dvy: a child that writes error output without end and never replies.
    The supervisor keeps reading (so the child never blocks on a full pipe), holds only
    64 KiB, and Stop or the stage deadline still ends the child."""
    import json,time
    from modellab.tuning import chat_process as p
    w=_stderr_worker(tmp_path,' while True: sys.stderr.write("w"*4096)\n')
    began=time.monotonic()
    if limit=='stop':
        def stop():
            if time.monotonic()-began>1.5:raise InterruptedError('stop while writing error output')
        w._caller_check_stop=stop
        expected=InterruptedError
    else:
        monkeypatch.setattr(p,'stage_seconds',lambda command:1.5)
        expected=TimeoutError
    try:
        with pytest.raises(expected):w.command('probe',{})
        assert time.monotonic()-began<10
        assert w.closed and w.process.returncode is not None
        assert len(w.stderr)==65536
        receipt=json.loads((tmp_path/'supervisor.json').read_text())
        assert receipt['child_exit_confirmed'] is True and receipt['stop_reason']==expected.__name__
        # Far more than one pipe's worth was read after the kept part: the pipe was drained.
        assert receipt['stderr_discarded_bytes']>1_000_000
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
