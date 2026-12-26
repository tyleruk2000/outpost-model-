"""GPT-2 product supervisor: profile quoting, inline profile and process-group teardown.

Real sandboxed children run only harmless code (/usr/bin/touch, /bin/cat or a
small Python script); no model is opened and nothing is downloaded. The
teardown tests start harmless children with this interpreter and drive the
real ProductWorker teardown on an instance built without its constructor, as
the examples supervision tests do.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import psutil
import pytest

from prerequisites import SANDBOX_EXEC

ROOT = Path(__file__).resolve().parents[2]
AWKWARD = 'café "q\\ (x)'

needs_sandbox_exec = pytest.mark.skipif(
    sys.platform != 'darwin' or not SANDBOX_EXEC.is_file(),
    reason='needs macOS /usr/bin/sandbox-exec to apply a real profile')


def supervisor():
    sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
    try:
        from gpt2_product import supervision
        return supervision
    finally:
        sys.path.pop(0)


def run(profile, *argv):
    return subprocess.run([str(SANDBOX_EXEC), '-p', profile, *map(str, argv)], capture_output=True, timeout=30)


# 1. Profile quoting -----------------------------------------------------------

def test_non_ascii_paths_are_written_as_utf8_not_escapes():
    module = supervisor()
    job = Path('/private/tmp') / AWKWARD / 'job'
    profile = module.seatbelt_profile([job.parent / 'é.py'], job, executables=[job.parent / 'é python'])
    assert '(allow process-exec (literal "/private/tmp/café \\"q\\\\ (x)/é python"))' in profile
    assert '\\u' not in profile
    assert '(subpath "/private/tmp/café \\"q\\\\ (x)/job/output")' in profile
    assert '(subpath "/private/tmp/café \\"q\\\\ (x)/é.py") (literal "/private/tmp/café \\"q\\\\ (x)")' in profile
    # The deny rules are fixed ASCII roots, so they never depended on the quoting.
    assert ('(deny file-read-data (subpath "/Users") (subpath "/Volumes") (subpath "/private/var/root") '
            '(subpath "/private/var/folders") (subpath "/private/tmp"))') in profile


@pytest.mark.parametrize('bad', ['\x00', '\n', '\r', '\t', '\x1b', '\x7f', '\x85', '\udcff'])
@pytest.mark.parametrize('where', ['job', 'read_roots'])
def test_control_characters_in_any_profile_path_are_refused(bad, where):
    module = supervisor()
    good = Path('/private/tmp/ok')
    value = good / ('x' + bad + 'y')
    job, roots = (value, [good]) if where == 'job' else (good, [value])
    with pytest.raises(ValueError, match='control character'):
        module.seatbelt_profile(roots, job, executables=[good])
    with pytest.raises(ValueError, match='control character'):
        module.seatbelt_profile([good], good, executables=[value])


@needs_sandbox_exec
def test_real_sandbox_allows_and_refuses_inside_an_awkward_path(tmp_path):
    module = supervisor()
    base = Path(os.path.realpath(tmp_path)) / AWKWARD
    job = base / 'job'
    for folder in (job / 'output', job / 'cache'):
        folder.mkdir(parents=True)
    source = base / 'é source.py'
    source.write_text('pinned\n')
    outside = base / 'outside.txt'
    outside.write_text('private\n')
    profile = module.seatbelt_profile([job, source], job, executables=['/usr/bin/touch', '/bin/cat'])
    assert run(profile, '/usr/bin/touch', job / 'output' / 'written').returncode == 0
    assert (job / 'output' / 'written').is_file()
    assert run(profile, '/usr/bin/touch', job / 'cache' / 'written').returncode == 0
    read = run(profile, '/bin/cat', source)
    assert read.returncode == 0 and read.stdout == b'pinned\n'
    assert run(profile, '/usr/bin/touch', job / 'denied').returncode != 0
    assert not (job / 'denied').exists()
    refused = run(profile, '/bin/cat', outside)
    assert refused.returncode != 0 and refused.stdout == b''


@needs_sandbox_exec
def test_old_escaped_quoting_pointed_an_allow_at_a_different_path(tmp_path):
    """Why the fix matters: the profile language reads ``\\u`` as ``u``."""
    base = Path(os.path.realpath(tmp_path))
    for name, text in (('café', 'accented'), ('cafu00e9', 'other')):
        (base / name).mkdir()
        (base / name / 'f').write_text(text)
    old = f'(version 1)(allow default)(deny file-read-data (subpath "/private/var/folders"))' \
          f'(allow file-read-data (subpath {json.dumps(str(base / "café"))}))'
    assert run(old, '/bin/cat', base / 'café' / 'f').returncode != 0
    assert run(old, '/bin/cat', base / 'cafu00e9' / 'f').stdout == b'other'


# 2. Inline profile ------------------------------------------------------------

def test_launch_carries_the_exact_pinned_profile_inline(tmp_path, monkeypatch):
    import fcntl
    module = supervisor()
    monkeypatch.setattr(module, 'OPTIONAL_PYTHON', Path(sys.executable))
    monkeypatch.setattr(module.platform, 'system', lambda: module.POLICY['platform']['system'])
    monkeypatch.setattr(module.platform, 'machine', lambda: module.POLICY['platform']['machine'])
    monkeypatch.setattr(module.platform, 'mac_ver', lambda: (module.POLICY['platform']['mac_version'], '', ''))
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: module.POLICY['platform']['hardware'])
    monkeypatch.setattr(module.psutil, 'virtual_memory', lambda: SimpleNamespace(available=16 * 1024**3))
    monkeypatch.setattr(module.shutil, 'disk_usage', lambda path: SimpleNamespace(free=16 * 1024**3))
    monkeypatch.setattr(module, 'checked_sources', lambda: 'a' * 64)

    def slot(self):
        self.lock_fd = os.open(tmp_path / 'private-test-lock', os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    monkeypatch.setattr(module.ProductWorker, '_acquire_model_slot', slot)
    launched = []

    class Refused(Exception):
        pass

    kwargs_cwd = []

    def popen(argv, **kwargs):
        job = Path(kwargs['cwd'])
        kwargs_cwd.append(job)
        launched.append((list(argv), (job / 'profile.sb').read_bytes()))
        raise Refused()
    monkeypatch.setattr(module.subprocess, 'Popen', popen)

    class Receipt:
        records = []

        def copy_to(self, path, check):
            check()
    parent = tmp_path / 'jobs'
    parent.mkdir()
    with pytest.raises(Refused):
        module.ProductWorker(Receipt(), job_parent=parent, lease=SimpleNamespace(assert_active=lambda: None),
                             check_stop=lambda: None)
    (argv, recorded), = launched
    assert argv[:2] == ['/usr/bin/sandbox-exec', '-p'] and '-f' not in argv
    assert argv[2].encode() == recorded
    launch = json.loads(next(parent.glob('gpt2-worker-*/launch.json')).read_bytes())
    import hashlib
    assert launch['profile_revision'] == hashlib.sha256(argv[2].encode()).hexdigest()
    # -I: isolated (no environment, user site or script directory); -B: the
    # child never tries to write bytecode, which the sandbox refuses anyway.
    assert argv[3:6] == [sys.executable, '-I', '-B']
    assert argv[6:] == [str(module.ROOT / 'examples/standard_tools/gpt2_product/worker.py'), str(Path(kwargs_cwd[0]))]


# 4. Grandchildren -------------------------------------------------------------

CHILD = r'''
import json, os, subprocess, sys, time
grandchild = None
for line in sys.stdin:
    message = json.loads(line)
    if message["command"] == "probe":
        if sys.argv[1] == "setsid":
            grandchild = subprocess.Popen([sys.executable, "-c", "import os,time;os.setsid();time.sleep(60)"])
        else:
            grandchild = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(60)"])
        message["payload"] = {"grandchild": grandchild.pid}
    else:
        message["payload"] = {}
    print(json.dumps(message), flush=True)
    if message["command"] == "close":
        break
'''


def idle_worker(module, tmp_path, variant, *, watchdog=True):
    w = object.__new__(module.ProductWorker)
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
    w._job_anchor = module.JobDirectory(tmp_path)
    w.job = w._job_anchor.path
    w._job_anchor.mkdir('output')
    w._job_anchor.mkdir('model')
    w.model_identity = module.stamp((w.job / 'model').stat())[:2]
    w.output_identity = module.stamp((w.job / 'output').stat())[:2]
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
    w.lease = SimpleNamespace(assert_active=lambda: None)
    w._ensure_lifetime()
    if watchdog:
        w._start_watchdog()
    return w


def alive(pid, created):
    try:
        found = psutil.Process(pid)
        return found.create_time() == created and found.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def wait_dead(pid, created, seconds=3):
    deadline = time.monotonic() + seconds
    while alive(pid, created) and time.monotonic() < deadline:
        time.sleep(.02)
    return not alive(pid, created)


def grandchild_of(w):
    pid = w.command('probe', {})['grandchild']
    return pid, psutil.Process(pid).create_time()


@pytest.mark.parametrize('ending', ['close', 'abort'])
def test_grandchild_left_in_the_group_is_killed_before_the_child_is_collected(tmp_path, ending):
    module = supervisor()
    w = idle_worker(module, tmp_path, 'group')
    pid, created = grandchild_of(w)
    try:
        assert os.getpgid(pid) == w.process.pid
        if ending == 'close':
            assert w.close() == {}
            assert w.process.returncode == 0 and w.signal_outcome is None
        else:
            w.abort()
            assert w.signal_outcome == 'delivered'
        assert wait_dead(pid, created)
        assert w.closed and not w._watchdog_thread.is_alive()
    finally:
        w.abort()
        if alive(pid, created):
            os.kill(pid, 9)


def test_grandchild_that_left_with_setsid_is_killed_once_the_watchdog_saw_it(tmp_path):
    module = supervisor()
    w = idle_worker(module, tmp_path, 'setsid')
    pid, created = grandchild_of(w)
    try:
        deadline = time.monotonic() + 3
        while ((pid, created) not in w._descendants or os.getpgid(pid) == w.process.pid) and time.monotonic() < deadline:
            time.sleep(.02)
        assert (pid, created) in w._descendants and os.getpgid(pid) == pid
        assert w.close() == {}
        assert wait_dead(pid, created)
    finally:
        w.abort()
        if alive(pid, created):
            os.kill(pid, 9)


def test_setsid_grandchild_never_sampled_survives_the_job(tmp_path):
    """The limit, recorded: a grandchild that calls setsid() and is not seen
    by a watchdog sample (every 125 ms) before the child exits is named by
    nothing, so teardown cannot find it. Here sampling is switched off to
    stand in for that window."""
    module = supervisor()
    w = idle_worker(module, tmp_path, 'setsid', watchdog=False)
    w._record_descendants = lambda: None

    pid, created = grandchild_of(w)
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


def test_exit_is_observed_without_collecting_the_child(tmp_path):
    module = supervisor()
    child = subprocess.Popen([sys.executable, '-c', 'pass'], start_new_session=True)
    try:
        assert module.wait_exited(child)
        assert child.returncode is None
        # Still ours: the PID is reserved until collected.
        assert psutil.Process(child.pid).status() == psutil.STATUS_ZOMBIE
    finally:
        child.wait(5)
    assert module.signal_owned_group(child, None) == 'already_collected'


def test_exit_grace_covers_the_slowest_measured_exit():
    """On 26 December 2026 the product child took up to 3.5 s to exit after
    close on a Mac at a one-minute load of about 48; the old 2 s grace would
    have reported that exit as unconfirmed. A child that ends 3.5 s after it
    starts is confirmed within the default grace."""
    module = supervisor()
    assert module.REAP_SECONDS == 5.
    child = subprocess.Popen(['/bin/sleep', '3.5'], start_new_session=True)
    try:
        assert module.wait_exited(child)
        assert child.returncode is None
    finally:
        child.kill()
        child.wait(5)
