"""GPT-2 tuning and chat tuning supervisors: profile quoting, inline profile and
process-group teardown, as for the GPT-2 product (test_gpt2_product_sandbox).

Real sandboxed children run only /usr/bin/touch or /bin/cat; the teardown tests
start harmless Python children with this interpreter and drive each real
NativeWorker teardown on an instance built without its constructor. No model is
opened and nothing is downloaded.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from prerequisites import SANDBOX_EXEC, needs_optional_runtime
from test_gpt2_product_sandbox import AWKWARD, CHILD, alive, run, wait_dead

ROOT = Path(__file__).resolve().parents[2]
PILOTS = ('gpt2_tuning', 'chat')

needs_sandbox_exec = pytest.mark.skipif(
    sys.platform != 'darwin' or not SANDBOX_EXEC.is_file(),
    reason='needs macOS /usr/bin/sandbox-exec to apply a real profile')


def pilot(name):
    if name == 'chat':
        from modellab.tuning import chat_process
        return chat_process
    sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
    try:
        from gpt2_tuning import supervision
        return supervision
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize('name', PILOTS)
def test_non_ascii_paths_are_written_as_utf8_not_escapes(name):
    job = Path('/private/tmp') / AWKWARD / 'job'
    profile = pilot(name).seatbelt_profile([job.parent / 'é.py'], job)
    assert '\\u' not in profile
    assert '(subpath "/private/tmp/café \\"q\\\\ (x)/job/cache")' in profile
    assert '(subpath "/private/tmp/café \\"q\\\\ (x)/é.py") (literal "/private/tmp/café \\"q\\\\ (x)")' in profile


@pytest.mark.parametrize('name', PILOTS)
@pytest.mark.parametrize('bad', ['\x00', '\n', '\x1b', '\x85', '\udcff'])
def test_control_characters_are_refused(name, bad):
    good = Path('/private/tmp/ok')
    with pytest.raises(ValueError, match='control character'):
        pilot(name).seatbelt_profile([good / ('x' + bad)], good)
    with pytest.raises(ValueError, match='control character'):
        pilot(name).seatbelt_profile([good], good / ('x' + bad))


@needs_sandbox_exec
@pytest.mark.parametrize('name', PILOTS)
def test_real_sandbox_allows_and_refuses_inside_an_awkward_path(tmp_path, name):
    base = Path(os.path.realpath(tmp_path)) / AWKWARD
    job = base / 'job'
    for folder in (job / 'output', job / 'cache'):
        folder.mkdir(parents=True)
    source = base / 'é source.py'
    source.write_text('pinned\n')
    outside = base / 'outside.txt'
    outside.write_text('private\n')
    profile = pilot(name).seatbelt_profile([job, source], job)
    assert run(profile, '/usr/bin/touch', job / 'output' / 'written').returncode == 0
    assert (job / 'output' / 'written').is_file()
    assert run(profile, '/bin/cat', source).stdout == b'pinned\n'
    assert run(profile, '/usr/bin/touch', job / 'denied').returncode != 0
    assert not (job / 'denied').exists()
    refused = run(profile, '/bin/cat', outside)
    assert refused.returncode != 0 and refused.stdout == b''


# Inline profile ---------------------------------------------------------------

def _harmless_constructor(module, tmp_path, monkeypatch):
    import fcntl
    monkeypatch.setattr(module.platform, 'system', lambda: 'Darwin')
    monkeypatch.setattr(module.platform, 'machine', lambda: 'arm64')
    monkeypatch.setattr(module.platform, 'mac_ver', lambda: ('15.6.1', '', ''))
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'Apple M2 Max')
    monkeypatch.setattr(module.psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 1024**3))
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda path: SimpleNamespace(free=1024**4))
    monkeypatch.setattr(module, 'checked_sources', lambda: 'a' * 64)
    monkeypatch.setattr(module, 'copy_receipt', lambda receipt, destination, *a, **k: destination.mkdir() or 0)

    def slot(self):
        self.lock_fd = os.open(tmp_path / 'private-test-lock', os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(module.NativeWorker, '_acquire_model_slot', slot)


class Refused(Exception):
    pass


@needs_optional_runtime
@pytest.mark.parametrize('name', PILOTS)
def test_launch_carries_the_exact_pinned_profile_inline(tmp_path, monkeypatch, name):
    module = pilot(name)
    _harmless_constructor(module, tmp_path, monkeypatch)
    if name == 'gpt2_tuning':
        monkeypatch.setitem(module.POLICY, 'platform', dict(system='Darwin', machine='arm64', mac_version='15.6.1',
                                                            hardware='Apple M2 Max'))
    launched = []

    def popen(argv, **kwargs):
        launched.append((list(argv), (Path(kwargs['cwd']) / 'profile.sb').read_bytes()))
        raise Refused()
    monkeypatch.setattr(module.subprocess, 'Popen', popen)
    if name == 'chat':
        frozen = json.loads((ROOT / 'runtime/chat_tuning/policy.json').read_bytes())
        receipt = SimpleNamespace(asset_revision=module.contract.ASSET_REVISION,
                                  files={name: None for name in frozen['asset_files']}, recheck=lambda *a: None)
    else:
        receipt = SimpleNamespace(records=[], recheck=lambda *a: None)
    with pytest.raises(Refused):
        module.NativeWorker(receipt, job_parent=tmp_path / 'jobs')
    (argv, recorded), = launched
    assert argv[:2] == ['/usr/bin/sandbox-exec', '-p'] and '-f' not in argv
    assert argv[2].encode() == recorded
    assert_exec_and_signal_limited(argv[2], module, argv[3])


def assert_exec_and_signal_limited(profile, module, python):
    """Exec only of the interpreter it runs (its files), signals only to itself."""
    assert '(deny process-exec)\n' in profile and '(deny signal)\n(allow signal (target self))\n' in profile
    allowed = profile.split('(allow process-exec ', 1)[1].split('\n', 1)[0][:-1]
    assert allowed == ' '.join(f'(literal {module.profile_string(str(p))})'
                               for p in sorted(module.interpreter_executables(python)))


# Grandchildren ----------------------------------------------------------------

def idle_worker(module, tmp_path, variant, *, sampled=True):
    w = object.__new__(module.NativeWorker)
    w.process = subprocess.Popen([sys.executable, '-c', CHILD, variant], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, start_new_session=True, bufsize=0)
    w.creation_time = psutil.Process(w.process.pid).create_time()
    w.lock_fd = None
    w.closed = False
    w.sequence = 0
    w.buffer = b''
    w.stderr = b''
    w.samples = []
    w.checkpoint_observations = []
    w.started = time.monotonic()
    w.stage_deadline = w.started + 1800
    w.job = tmp_path
    (tmp_path / 'output').mkdir()
    node = (tmp_path / 'output').stat()
    w.output_identity = (node.st_dev, node.st_ino)
    w._job_peak = 0
    w._temporary_peak = 0
    w._child_cpu_peak = 0.
    w.stage_observations = []
    w.profile_revision = 'a' * 64
    w.source_revision = 'b' * 64
    w.signal_outcome = None
    w.stop_reason = None
    w._caller_check_stop = lambda: None
    w.receipt = SimpleNamespace(recheck=lambda check: check())
    w._ensure_lifetime()
    if not sampled:
        w._record_descendants = lambda: None
    return w


@pytest.mark.parametrize('name', PILOTS)
@pytest.mark.parametrize('variant,ending', [('group', 'close'), ('group', 'abort'), ('setsid', 'close')])
def test_grandchildren_are_killed_before_the_child_is_collected(tmp_path, name, variant, ending):
    module = pilot(name)
    w = idle_worker(module, tmp_path, variant)
    pid = w.command('probe', {})['grandchild']
    created = psutil.Process(pid).create_time()
    try:
        if variant == 'setsid':
            deadline = time.monotonic() + 3
            while ((pid, created) not in w._descendants or os.getpgid(pid) == w.process.pid) \
                    and time.monotonic() < deadline:
                time.sleep(.02)
            assert (pid, created) in w._descendants and os.getpgid(pid) == pid
        if ending == 'close':
            assert w.close() == {}
            assert w.process.returncode == 0
        else:
            w.abort()
            assert w.signal_outcome == 'delivered'
        assert wait_dead(pid, created)
        assert json.loads((tmp_path / 'supervisor.json').read_text())['child_exit_confirmed'] is True
    finally:
        w.abort()
        if alive(pid, created):
            os.kill(pid, 9)


@pytest.mark.parametrize('name', PILOTS)
def test_setsid_grandchild_never_sampled_survives_the_job(tmp_path, name):
    module = pilot(name)
    w = idle_worker(module, tmp_path, 'setsid', sampled=False)
    pid = w.command('probe', {})['grandchild']
    created = psutil.Process(pid).create_time()
    try:
        deadline = time.monotonic() + 3
        while os.getpgid(pid) == w.process.pid and time.monotonic() < deadline:
            time.sleep(.02)
        assert w.close() == {}
        assert alive(pid, created)
    finally:
        w.abort()
        if alive(pid, created):
            os.kill(pid, 9)


# The chat evaluator and device probe build their own launch on chat_process.
from test_chat_tuning_custody import injected_lifecycle  # noqa: E402,F401
from prerequisites import needs_measured_mac  # noqa: E402


def _recording(monkeypatch):
    # The constructors check the machine's real available memory (8 GiB); this
    # test is about the launch line, so it stands in for that fact.
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 1024**3))
    inner = subprocess.Popen
    seen = []

    def popen(argv, **kwargs):
        seen.append((list(argv), (Path(kwargs['cwd']) / 'profile.sb').read_bytes()))
        return inner(argv, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', popen)
    return seen


@needs_optional_runtime
def test_evaluator_launch_carries_the_profile_inline(injected_lifecycle, tmp_path, monkeypatch):  # noqa: F811
    from modellab.tuning import chat_evaluation as e
    receipt, identity, saved, children, _ = injected_lifecycle
    seen = _recording(monkeypatch)
    with pytest.raises(RuntimeError):
        e.evaluate_comparison(receipt, 'abcdef123456', identity, saved, job_parent=tmp_path / 'jobs')
    (argv, recorded), = seen
    assert argv[:2] == ['/usr/bin/sandbox-exec', '-p'] and argv[2].encode() == recorded
    from modellab.tuning import chat_process
    assert_exec_and_signal_limited(argv[2], chat_process, argv[3])


@needs_measured_mac
@needs_optional_runtime
def test_device_probe_launch_carries_the_profile_inline(injected_lifecycle, tmp_path, monkeypatch):  # noqa: F811
    from modellab.tuning import chat_device_probe as d
    receipt, _, _, children, _ = injected_lifecycle
    seen = _recording(monkeypatch)
    with pytest.raises(RuntimeError):
        d.check_training_device(receipt, 'cpu', 'a' * 64, job_parent=tmp_path / 'jobs')
    (argv, recorded), = seen
    assert argv[:2] == ['/usr/bin/sandbox-exec', '-p'] and argv[2].encode() == recorded


HIGH_DESCRIPTOR = 1100  # above FD_SETSIZE (1024), where select() refuses a descriptor


@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
def test_replies_are_read_when_pipe_descriptors_exceed_fd_setsize(tmp_path, name, monkeypatch):
    """select() refuses descriptors at or above 1024; the lab process can hold
    more (an own-Qwen checked execution alone holds about 2,000).

    Each pipe the worker's Popen makes is moved to a number at or above 1100
    with F_DUPFD_CLOEXEC, so the worker's pipes are above FD_SETSIZE whatever
    else this process holds. (Filling the low numbers with 1,100 descriptors
    was not enough: a pipe left by an earlier test, finalised by the garbage
    collector meanwhile, freed a low number and the worker's stdout took it.)
    The soft limit is raised within the hard limit for the test and restored."""
    import fcntl
    import resource
    from test_gpt2_product_sandbox import idle_worker as product_worker, supervisor
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    needed = HIGH_DESCRIPTOR + 100
    if soft != resource.RLIM_INFINITY and soft < needed:
        if hard != resource.RLIM_INFINITY and hard < needed:
            pytest.skip(f'the hard descriptor limit ({hard}) is below {needed}, so no descriptor can reach 1100')
        resource.setrlimit(resource.RLIMIT_NOFILE, (needed, hard))
    plain_pipe = os.pipe
    moved = []

    def high_pipe():
        ends = plain_pipe()
        try:
            high = tuple(fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, HIGH_DESCRIPTOR) for fd in ends)
        finally:
            for fd in ends:
                os.close(fd)
        moved.extend(high)
        return high
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, 'pipe', high_pipe)
            if name == 'gpt2_product':
                w = product_worker(supervisor(), tmp_path, 'group', watchdog=False)
            else:
                w = idle_worker(pilot(name), tmp_path, 'group')
        try:
            assert moved and min(moved) >= HIGH_DESCRIPTOR
            assert {w.process.stdin.fileno(), w.process.stdout.fileno(), w.process.stderr.fileno()} <= set(moved)
            pid = w.command('probe', {})['grandchild']
            created = psutil.Process(pid).create_time()
            assert w.close() == {}
            assert wait_dead(pid, created)
        finally:
            w.abort()
            for stream in (w.process.stdin, w.process.stdout, w.process.stderr):
                stream.close()
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


# A child collected by someone else ---------------------------------------------

def _collected_elsewhere():
    """A harmless child in its own session, collected behind its Popen's back."""
    child = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
    created = psutil.Process(child.pid).create_time()
    os.waitpid(child.pid, 0)
    assert child.returncode is None
    return child, created


@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
def test_a_child_collected_elsewhere_is_never_signalled(name, monkeypatch):
    """Once another waiter has collected the child its process ID (and group
    ID) can be reused, so no signal may go to that number: teardown takes the
    unknown path, fail closed, before sending anything."""
    from test_gpt2_product_sandbox import supervisor
    module = supervisor() if name == 'gpt2_product' else pilot(name)
    child, created = _collected_elsewhere()
    sent = []
    monkeypatch.setattr(module.os, 'killpg', lambda *a: sent.append(('killpg', *a)))
    monkeypatch.setattr(module, 'kill_descendants', lambda *a: sent.append(('descendants', *a)))
    with pytest.raises(RuntimeError, match='collected elsewhere'):
        module.signal_owned_group(child, created, ((1, 0.),))
    with pytest.raises(RuntimeError, match='collected elsewhere'):
        module.reap_owned_group(child, created, ((1, 0.),), seconds=.1)
    assert sent == []


def test_qwen_supervisor_never_signals_a_child_collected_elsewhere(monkeypatch):
    import threading
    sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
    try:
        from qwen_examples import supervision
    finally:
        sys.path.pop(0)
    child, created = _collected_elsewhere()
    native = object.__new__(supervision.NativeSupervisor)
    native.process, native.creation_time, native.reaped = child, created, False
    native.descendants, native.failure = {(1, 0.)}, None
    native._state, native._lifecycle = threading.RLock(), threading.RLock()
    sent = []
    monkeypatch.setattr(supervision.os, 'killpg', lambda *a: sent.append(a))
    monkeypatch.setattr(native, '_kill_descendants', lambda: sent.append('descendants'))
    native._kill()
    assert sent == [] and native.failure == 'RuntimeError'
    with pytest.raises(RuntimeError, match='collected elsewhere'):
        native._exited()


# Descendants recorded again at teardown ------------------------------------------

@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
def test_setsid_grandchild_made_between_samples_is_killed_while_the_worker_lives(tmp_path, name):
    """A grandchild that calls setsid() leaves the group, but stays the worker's
    child until the worker exits. Teardown records descendants again just
    before it signals and on each pass of its wait, so one that no watchdog
    sample saw is still found while the worker is alive. What can still escape:
    one created and detached after the last record, or one already re-parented
    because the worker exited first (test_setsid_grandchild_never_sampled_survives_the_job)."""
    import threading
    from test_gpt2_product_sandbox import idle_worker as product_worker, supervisor
    if name == 'gpt2_product':
        w = product_worker(supervisor(), tmp_path, 'setsid', watchdog=False)
    else:
        w = idle_worker(pilot(name), tmp_path, 'setsid')
    # Stand in for "between two samples": nothing records descendants until teardown.
    real, caller, teardown = w._record_descendants, threading.current_thread(), []
    w._record_descendants = lambda: real() if teardown and threading.current_thread() is caller else None
    pid = w.command('probe', {})['grandchild']
    created = psutil.Process(pid).create_time()
    try:
        deadline = time.monotonic() + 3
        while os.getpgid(pid) == w.process.pid and time.monotonic() < deadline:
            time.sleep(.02)
        assert os.getpgid(pid) == pid and not w._descendants
        assert w.process.poll() is None  # the worker is still alive at teardown
        teardown.append(True)
        w.abort()
        assert (pid, created) in w._descendants
        assert wait_dead(pid, created)
    finally:
        w.abort()
        if alive(pid, created):
            os.kill(pid, 9)


# The model slot held by someone else ----------------------------------------------

@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
def test_a_held_model_slot_is_refused_with_a_clear_message(tmp_path, name, monkeypatch):
    """A native lock still held (by another native job, or by a grandchild an
    earlier job left behind) was a bare BlockingIOError. It now says what holds
    the slot and what the person can do, and leaves no descriptor behind."""
    import fcntl
    from test_gpt2_product_sandbox import supervisor
    module = supervisor() if name == 'gpt2_product' else pilot(name)
    monkeypatch.setattr(module.tempfile, 'gettempdir', lambda: str(tmp_path))
    holder = os.open(tmp_path / f'modellab-chat-native-{os.getuid()}.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = len(os.listdir('/dev/fd'))
        w = object.__new__(module.ProductWorker if name == 'gpt2_product' else module.NativeWorker)
        w.lock_fd = None
        with pytest.raises(module.ModelSlotBusy) as caught:
            w._acquire_model_slot()
        assert w.lock_fd is None and len(os.listdir('/dev/fd')) == before
        error = caught.value
        assert error.code == 'model_slot_busy'
        assert str(error) == error.message
        assert 'Another local model job, or a process left running by an earlier one' in error.message
        assert 'Wait for it to finish, or restart the lab' in error.message and 'restarting the computer' in error.hint
    finally:
        os.close(holder)


def test_a_held_model_slot_reaches_a_chat_run_as_its_message_and_hint(tmp_path, monkeypatch):
    from modellab.errors import LabError
    from modellab.training.worker import error_info
    module = pilot('chat')
    error = module.ModelSlotBusy()
    assert isinstance(error, LabError) and error.status == 409
    assert error_info(error) == {'code': 'model_slot_busy', 'message': error.message, 'hint': error.hint}


def test_a_held_model_slot_reaches_a_gpt2_job_and_run(monkeypatch):
    from modellab.fine_tuning.gpt2_assets import refusal_reason
    from modellab.fine_tuning.gpt2_training import failure_info
    from test_gpt2_product_sandbox import supervisor
    error = supervisor().ModelSlotBusy()
    reason = refusal_reason(error)
    assert reason.code == 'model_slot_busy'
    assert reason.message == f'{error.message} {error.hint}'
    assert failure_info(error) == {'code': 'model_slot_busy', 'message': error.message, 'hint': error.hint}
    assert failure_info(RuntimeError('other'))['code'] == 'gpt2_training_failed'
    assert failure_info()['code'] == 'gpt2_training_failed'


# A close reply written between an empty read wait and the exit check (lab-cug) ------

CLOSE_CHILD = r'''
import json, subprocess, sys
for line in sys.stdin:
    message = json.loads(line)
    message["payload"] = {}
    if message["command"] != "close":
        print(json.dumps(message), flush=True)
        continue
    if "held" in sys.argv[1]:
        # A grandchild that holds standard output open, so no end of file comes.
        subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"], stdin=subprocess.DEVNULL)
    reply = json.dumps(message) + "\n"
    if sys.argv[1].startswith("split"):
        # The first piece goes out before the read wait; the rest only once it is let go.
        sys.stdout.write(reply[:12])
        sys.stdout.flush()
        reply = reply[12:]
    sys.stdin.readline()  # nothing more is written until the test lets it go
    if sys.argv[1] == "flood":
        # A grandchild that writes to standard output without end, before and after the exit.
        subprocess.Popen([sys.executable, "-c", "import os\nwhile True: os.write(1, b'x' * 4096)"],
                         stdin=subprocess.DEVNULL)
        import time
        time.sleep(.5)
        break
    sys.stdout.write(reply[:12] if sys.argv[1].startswith("part") else reply)
    sys.stdout.flush()
    break
'''


def close_race_worker(name, tmp_path, mode, monkeypatch):
    """A worker of each supervisor whose child writes its close reply, and exits,
    only once the supervisor's read wait has come back empty and it is checking
    for the exit: the order the race needs, made certain rather than left to timing."""
    import threading
    from test_gpt2_product_sandbox import idle_worker as product_worker, supervisor
    if name == 'gpt2_product':
        module = supervisor()
        w = product_worker(module, tmp_path, 'group', watchdog=False)
    else:
        module = pilot(name)
        w = idle_worker(module, tmp_path, 'group')
    w.process.kill()
    w.process.wait()
    w.process = subprocess.Popen([sys.executable, '-c', CLOSE_CHILD, mode], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, bufsize=0)
    w.creation_time = psutil.Process(w.process.pid).create_time()
    real = module.child_exited
    released = []

    def child_exited(process):
        # Only the command loop's own exit check after a read wait, never the
        # health check (which runs before the frame is written) or the watchdog.
        if (process is w.process and not released and sys._getframe(1).f_code.co_name == 'command'
                and threading.current_thread() is threading.main_thread()):
            released.append(time.monotonic())
            process.stdin.write(b'go\n')
            deadline = time.monotonic() + 10
            while not real(process) and time.monotonic() < deadline:
                time.sleep(.01)
            assert real(process), 'the fake child did not exit'
        return real(process)
    monkeypatch.setattr(module, 'child_exited', child_exited)
    return w, released


@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
@pytest.mark.parametrize('mode', ['whole', 'whole-held', 'split', 'split-held'])
def test_a_close_reply_written_just_before_the_exit_is_read(tmp_path, name, mode, monkeypatch):
    """The child wrote its whole close reply and exited after the read wait came
    back empty and before the exit check. Everything it wrote is in the pipe, so
    the reply is read and the close succeeds, also while a grandchild holds the
    pipe open, and also when the first piece of the reply came before the read wait
    and only the rest after it; before lab-cug's fix this was "native incomplete reply
    at exit"."""
    w, released = close_race_worker(name, tmp_path, mode, monkeypatch)
    try:
        assert w.close() == {}
        assert released, 'the exit check after an empty read wait was never reached'
        assert w.process.returncode == 0 and w.stop_reason is None
    finally:
        w.abort()


@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
@pytest.mark.parametrize('mode', ['part', 'part-held'])
def test_a_reply_cut_short_at_exit_still_fails_and_never_waits_for_the_pipe(tmp_path, name, mode, monkeypatch):
    """A child that exits after writing only part of its reply fails as before,
    at once, even when a grandchild holds the pipe open and no end of file comes."""
    w, released = close_race_worker(name, tmp_path, mode, monkeypatch)
    try:
        with pytest.raises(RuntimeError, match='native incomplete reply at exit'):
            w.close()
        assert released and time.monotonic() - released[0] < 3
        assert w.closed and w.stop_reason == 'RuntimeError'
    finally:
        w.abort()


@pytest.mark.parametrize('name', ('gpt2_product', *PILOTS))
def test_reading_after_the_exit_ends_while_a_grandchild_floods_the_pipe(tmp_path, name, monkeypatch):
    """The reads without waiting after the exit go on only while each pass brings
    more output; a grandchild that writes without end still meets the reply-size
    bound, so the close fails soon instead of reading for ever."""
    w, released = close_race_worker(name, tmp_path, 'flood', monkeypatch)
    try:
        with pytest.raises((RuntimeError, ValueError), match='native (incomplete reply at exit|reply bound)'):
            w.close()
        assert released and time.monotonic() - released[0] < 5
        assert w.closed
    finally:
        w.abort()
