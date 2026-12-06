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


@pytest.mark.serial
@needs_optional_runtime
def test_evaluator_launch_carries_the_profile_inline(injected_lifecycle, tmp_path, monkeypatch):  # noqa: F811
    from modellab.tuning import chat_evaluation as e
    receipt, identity, saved, children, _ = injected_lifecycle
    seen = _recording(monkeypatch)
    with pytest.raises(RuntimeError):
        e.evaluate_comparison(receipt, 'abcdef123456', identity, saved, job_parent=tmp_path / 'jobs')
    (argv, recorded), = seen
    assert argv[:2] == ['/usr/bin/sandbox-exec', '-p'] and argv[2].encode() == recorded


@pytest.mark.serial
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
