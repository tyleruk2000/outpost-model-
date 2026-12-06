"""Run one export child with no network, few readable folders, bounded time and output.

The converter and the reference reader are third-party code from the pinned
llama.cpp checkout, so each runs as a child under macOS ``sandbox-exec`` with the
same fence as the lab's other native children (docs/architecture.md, "Guarded
native children"):

- no network;
- no file reads under /Users, /Volumes, /private/var/root, /private/var/folders and
  /private/tmp, except the job folder and the named folders;
- writes only to the job's ``output/`` and ``cache/`` folders and /dev/null;
- exec only of the named programs, and signals only to itself.

The child starts in a new session with a fixed environment. The parent checks the
clock, the size of ``output/`` and an optional Stop every 0.1 s, and records every
descendant it sees.

Teardown, on every way out: see the child's exit without collecting it
(``waitid`` with ``WNOWAIT``), so its process ID and group cannot be reused; send
SIGKILL to its whole group and to every descendant seen; wait until none of them
is alive; only then collect it.

When the app runs a step (``receipt=True``) the job folder is
``<data>/chat-export-jobs/export-<32 hex>``. Every check that can fail runs
before ``launch.json`` is written and before Popen. The child inherits the lab's
shared native lock (the one every native child holds), so no other native child
can start while it or anything it started is alive. After teardown the lock must
be free again, and only then is ``supervisor.json`` written, with
``child_exit_confirmed``; the lab's "no earlier native job" check
(``modellab.tuning.chat_ownership``) refuses any export job folder without it. A
Popen call that raised leaves no receipt: that folder stays unresolved.

On a computer without sandbox-exec the child is refused unless the caller passes
``sandbox=False`` (the tests do on Linux); the guide says what that leaves open.
A step run inside an app job (``--nested``) is already inside that job's fence:
its own children then run with ``sandbox=False`` and ``new_session=False``, so
they stay in the fenced child's group and its teardown reaches them.
"""
import fcntl
import json
import os
import shutil
import signal
import stat
import subprocess
import tempfile
import time
import unicodedata
from pathlib import Path

SANDBOX = Path('/usr/bin/sandbox-exec')
PROTECTED = ('/Users', '/Volumes', '/private/var/root', '/private/var/folders', '/private/tmp')
POLL_SECONDS = 0.1
MAX_LOG_BYTES = 4 * 2**20
REAP_SECONDS = 5.0
LOCK_NAME = 'modellab-chat-native-{uid}.lock'


class Refused(RuntimeError):
    """The child passed a limit or failed; nothing it wrote is used."""


class Unsettled(RuntimeError):
    """The child or a descendant could not be confirmed ended: no receipt is written."""


def _quote(path):
    """One path as a profile string: UTF-8 with only " and \\ escaped; control characters refused."""
    text = str(path)
    if any(unicodedata.category(ch) in ('Cc', 'Cs') for ch in text):
        raise ValueError('a sandbox path contains a control character')
    return json.dumps(text, ensure_ascii=False)


def executables(program):
    """A program, the file a link resolves to, and a framework Python's re-executed app binary."""
    found = {Path(program), Path(program).resolve()}
    app = Path(program).resolve().parent.parent / 'Resources/Python.app/Contents/MacOS/Python'
    if app.is_file():
        found.add(app)
    return sorted(found)


def profile(job, reads, programs):
    """The sandbox profile text for one job folder."""
    protected = ' '.join(f'(subpath {_quote(p)})' for p in PROTECTED)
    readable = ' '.join([f'(subpath {_quote(job)})', *(f'(subpath {_quote(p)})' for p in sorted(map(str, reads)))])
    runnable = ' '.join(f'(literal {_quote(p)})' for p in programs)
    return ('(version 1)\n(allow default)\n(deny network*)\n'
            f'(deny process-exec)\n(allow process-exec {runnable})\n'
            '(deny signal)\n(allow signal (target self))\n'
            f'(deny file-read-data {protected})\n(allow file-read-data {readable})\n'
            '(deny file-write*)\n'
            f'(allow file-write* (subpath {_quote(Path(job) / "output")}) '
            f'(subpath {_quote(Path(job) / "cache")}) (literal "/dev/null"))\n')


def environment(job):
    """No inherited variables; caches and temporary files stay in job/cache."""
    cache = str(Path(job) / 'cache')
    return {'PATH': '/usr/bin:/bin', 'HOME': cache, 'TMPDIR': cache, 'XDG_CACHE_HOME': cache,
            'HF_HOME': cache + '/hub', 'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
            'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'PYTHONHASHSEED': '0',
            'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1'}


def folder_bytes(folder):
    """Total bytes of the regular files under one folder."""
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:
                pass
    return total


def sandboxed():
    """The kernel's own report that this process runs under a macOS sandbox.

    False on any other platform or if the check is unavailable, so a caller that
    relies on an outer fence refuses rather than assumes one.
    """
    import sys
    if sys.platform != 'darwin':
        return False
    import ctypes
    try:
        check = ctypes.CDLL('/usr/lib/libSystem.B.dylib').sandbox_check
    except (OSError, AttributeError):
        return False
    check.restype = ctypes.c_int
    check.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
    return check(os.getpid(), None, 0) == 1


def lock_path():
    """The lab's shared native lock: every native child holds it while alive."""
    return Path(tempfile.gettempdir()) / LOCK_NAME.format(uid=os.getuid())


def _take_lock():
    """The shared native lock, taken without waiting; Refused while another native child holds it."""
    path = lock_path()
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        node = os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_uid != os.getuid():
            raise Refused('the shared native lock is not a private regular file')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused('another native model job is running') from None
        return fd, (node.st_dev, node.st_ino)
    except BaseException:
        os.close(fd)
        raise


def _lock_free(identity):
    """True when nothing still holds the shared lock this child inherited."""
    fd = os.open(lock_path(), os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        node = os.fstat(fd)
        if (node.st_dev, node.st_ino) != identity:
            raise Unsettled('the shared native lock was replaced')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(fd, fcntl.LOCK_UN)
        return True
    finally:
        os.close(fd)


class _Child:
    """One launched child: its exit seen without collecting it, its descendants recorded."""

    def __init__(self, process, psutil):
        self.process = process
        self.psutil = psutil
        self.descendants = set()
        self.reaped = False

    def record(self):
        if self.psutil is None or self.reaped:
            return
        try:
            children = self.psutil.Process(self.process.pid).children(recursive=True)
        except self.psutil.NoSuchProcess:
            return
        for found in children:
            try:
                self.descendants.add((found.pid, found.create_time()))
            except self.psutil.NoSuchProcess:
                pass

    def exited(self):
        """Whether the child has exited, without collecting it (WNOWAIT).

        A child collected by anyone else is unknown: its number can be reused,
        so this fails closed rather than settle.
        """
        if self.reaped:
            return True
        try:
            return os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        except ChildProcessError:
            raise Unsettled('the child was collected elsewhere') from None

    def kill(self):
        """SIGKILL the uncollected child's group and every descendant seen."""
        if self.reaped:
            return
        self.exited()  # refuses a child collected elsewhere before any signal
        self.record()
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        for pid, created in sorted(self.descendants):
            try:
                found = self.psutil.Process(pid)
                if found.create_time() == created and found.status() != self.psutil.STATUS_ZOMBIE:
                    found.kill()
            except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                pass

    def others_alive(self):
        """Any live process left in the child's group, or any seen descendant alive."""
        if self.psutil is None:
            return False
        leader = self.process.pid
        for pid in self.psutil.pids():
            if pid == leader:
                continue
            try:
                if os.getpgid(pid) == leader and self.psutil.Process(pid).status() != self.psutil.STATUS_ZOMBIE:
                    return True
            except (ProcessLookupError, PermissionError, self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                continue
        for pid, created in self.descendants:
            try:
                found = self.psutil.Process(pid)
                if found.create_time() == created and found.status() != self.psutil.STATUS_ZOMBIE:
                    return True
            except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                continue
        return False

    def teardown(self, *, kill):
        """Kill if asked, wait for the exit uncollected, clear the group, then collect.

        Returns the exit status. Raises Unsettled when anything stays alive.
        """
        if self.reaped:
            return self.process.returncode
        if kill:
            self.kill()
        deadline = time.monotonic() + REAP_SECONDS
        while not self.exited():
            self.record()
            if time.monotonic() >= deadline:
                self.kill()
                raise Unsettled('the child did not end after SIGKILL')
            time.sleep(0.02)
        # Exited but uncollected: the group is still ours. Signal it on every path.
        deadline = time.monotonic() + REAP_SECONDS
        while True:
            self.kill()
            if not self.others_alive():
                break
            if time.monotonic() >= deadline:
                raise Unsettled('a process the child started is still alive')
            time.sleep(0.02)
        self.process.wait(timeout=REAP_SECONDS)
        self.reaped = True
        return self.process.returncode


def _write_json(path, value):
    stage = path.with_name('.' + path.name + '.writing')
    with open(stage, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False))
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(stage, path)


def run(job, command, *, reads, programs, seconds, max_output_bytes, stdin=None, sandbox=True,
        on_line=None, stop=None, progress=None, receipt=False, new_session=True):
    """Run command in job (which gets output/ and cache/), within the limits.

    Returns {'seconds', 'output_bytes', 'log', 'lines'}. Raises Refused on a
    limit, a non-zero exit, Stop (``stop()`` true) or a missing sandbox. With
    stdin given (a list of request lines), the reply lines are returned as
    'lines'. ``progress(seconds, output_bytes)`` is called at each check. With
    ``receipt=True`` the child takes the shared native lock and the job gets
    ``launch.json`` before Popen and ``supervisor.json`` after confirmed
    teardown (module docstring).
    """
    job = Path(job)
    if receipt and not new_session:
        raise ValueError('a child with a receipt leads its own session and group')
    for name in ('output', 'cache'):
        (job / name).mkdir(parents=True, exist_ok=True)
    psutil = None
    try:
        import psutil
    except ImportError:
        if receipt:
            raise Refused('psutil is needed to record the child\'s descendants') from None
    if not new_session:
        # Inside an app job's child: that child's guard records and ends the whole group.
        psutil = None
    command = [str(part) for part in command]
    if sandbox:
        if not SANDBOX.is_file():
            raise Refused('sandbox-exec is not on this computer, so the child would run unfenced')
        text = profile(job, reads, programs)
        (job / 'profile.sb').write_text(text)
        command = [str(SANDBOX), '-p', text, *command]
    if receipt and (job / 'launch.json').exists():
        raise Refused('this job folder has already launched a child')
    log_path = job / 'cache' / 'child.log'
    lock_fd = identity = None
    if receipt:
        lock_fd, identity = _take_lock()
    child = None
    try:
        with open(log_path, 'wb') as log:
            if receipt:
                # Nothing fallible between this marker and Popen.
                _write_json(job / 'launch.json', {'version': 1, 'command': command, 'sandboxed': bool(sandbox),
                                                  'seconds': seconds, 'max_output_bytes': max_output_bytes})
            started = time.monotonic()
            process = subprocess.Popen(command, cwd=job, env=environment(job), start_new_session=new_session,
                                       stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                       stdout=subprocess.PIPE if stdin is not None else log, stderr=log,
                                       pass_fds=() if lock_fd is None else (lock_fd,))
            child = _Child(process, psutil)
            failure = None
            lines = None
            try:
                def check():
                    child.record()
                    if stop is not None and stop():
                        raise Refused('stopped')
                    _limits(started, seconds, job, max_output_bytes, log_path)
                    if progress is not None:
                        progress(round(time.monotonic() - started, 1), folder_bytes(job / 'output'))
                if stdin is not None:
                    lines = _exchange(process, stdin, check, child.exited)
                while not child.exited():
                    check()
                    time.sleep(POLL_SECONDS)
                check()
            except BaseException as error:
                failure = error
            status = child.teardown(kill=True)
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except BrokenPipeError:
                        pass
        elapsed = round(time.monotonic() - started, 2)
        if lock_fd is not None:
            fd, lock_fd = lock_fd, None
            os.close(fd)
            if not _lock_free(identity):
                raise Unsettled('a process still holds the shared native lock')
        if receipt:
            _write_json(job / 'supervisor.json', {
                'version': 1, 'child_exit_confirmed': True, 'return_code': status, 'seconds': elapsed,
                'descendants_seen': len(child.descendants), 'stopped': isinstance(failure, Refused)
                and str(failure) == 'stopped', 'failure': None if failure is None else str(failure)[:300]})
        if failure is not None:
            raise failure
        if status != 0:
            raise Refused(f'the child stopped with exit status {status}')
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
    return {'seconds': elapsed, 'output_bytes': folder_bytes(job / 'output'),
            'log': log_path.read_bytes()[-4096:].decode('utf-8', 'replace'), 'lines': lines}


def _limits(started, seconds, job, max_output_bytes, log_path):
    if time.monotonic() - started > seconds:
        raise Refused(f'the child ran longer than its {seconds} s limit')
    if folder_bytes(job / 'output') > max_output_bytes:
        raise Refused(f'the child wrote more than its {max_output_bytes:,} byte limit')
    if log_path.stat().st_size > MAX_LOG_BYTES:
        raise Refused('the child printed more than the log limit')


def _exchange(process, requests, check, exited):
    """Send each request line and read exactly one reply line for it, within the limits."""
    import selectors
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    replies, buffer = [], b''

    def read_line():
        nonlocal buffer
        while b'\n' not in buffer:
            check()
            if not selector.select(POLL_SECONDS):
                if exited():
                    raise Refused('the child ended before it replied')
                continue
            chunk = os.read(process.stdout.fileno(), 1 << 20)
            if not chunk:
                raise Refused('the child closed its output early')
            buffer += chunk
            if len(buffer) > 16 * 2**20:
                raise Refused('the child printed a line longer than the limit')
        line, buffer = buffer.split(b'\n', 1)
        return line.decode('utf-8')

    replies.append(read_line())  # the start line
    for request in requests:
        process.stdin.write(request + b'\n')
        process.stdin.flush()
        replies.append(read_line())
    process.stdin.close()
    return replies


def fresh_job(parent, name):
    """A new empty job folder under parent."""
    job = Path(parent) / name
    if job.exists():
        shutil.rmtree(job)
    job.mkdir(parents=True)
    return job
