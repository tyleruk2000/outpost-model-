"""Own-Qwen supervisor: one sandboxed child per role.

Preparation roles are tokeniser-only. The training role and the two held-back
evaluation arms read the weights (policy ``weight_roles``), so their checked
execution must have hashed every byte of them before the launch marker.

Loaded only by ``modellab.fine_tuning.qwen_process`` from source bytes checked
against the operation's execution inventory; the loader then removes its
temporary module names, so every dependency is imported at the top of this file.

Order inside the constructor, each step durable or owned before the next:
take the shared native lock; write the sandbox profile and the launch plan into
the job folder; place the outside sentinel; recheck current authority; write the
durable launch marker (nothing fallible after it); Popen under ``sandbox-exec`` with the
pinned interpreter in isolated mode; retain the process group and creation time;
start the watchdog; send ``probe`` and require the sandbox's refusals.

Teardown (``finish``) waits for our own child's exit without collecting it,
SIGKILLs its process group and every descendant the watchdog saw, collects it
only once none is alive, joins the watchdog,
closes the pipes, releases the lock and checks no descendant still holds it,
checks the sentinel was not changed, and only then writes the supervisor
receipt. A marker followed by no Popen call settles as ``marked_without_popen``.
A Popen call whose process handle was never returned is permanently unknown:
it is never treated as not launched and no PID is guessed or signalled.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import select
import signal
import stat
import subprocess
import tempfile
import threading
import time
import unicodedata
from uuid import uuid4

import psutil

from .common import canonical, digest
from .protocol import decode_reply, encode_request, MAX_FRAME, MAX_REQUEST, VERSION
from .execution import LaunchDescription

ROOT = Path(__file__).resolve().parents[3]
VENV = ROOT / 'examples/standard_tools/.venv'
PYTHON = VENV / 'bin/python'
ENTRYPOINT = ROOT / 'examples/standard_tools/qwen_examples/entrypoint.py'
SANDBOX = Path('/usr/bin/sandbox-exec')
LOCK_DIR = Path(tempfile.gettempdir())
KIND = 'qwen_examples_prepare'
ROLES = ('prepare-train', 'prepare-heldout', 'train', 'evaluate-base', 'evaluate-tuned')
WEIGHT_ROLES = ('train', 'evaluate-base', 'evaluate-tuned')
POLICY_PATH = 'runtime/qwen_examples/policy.json'
# Exactly what the child imports or reads from the installation. Each must be
# in the checked source inventory; nothing else under the protected roots is
# readable by the child. modellab.downloads.safefs is stdlib-only.
CHILD_SOURCES = (
    'examples/standard_tools/qwen_examples/__init__.py',
    'examples/standard_tools/qwen_examples/checkpoint.py',
    'examples/standard_tools/qwen_examples/common.py',
    'examples/standard_tools/qwen_examples/entrypoint.py',
    'examples/standard_tools/qwen_examples/evaluate.py',
    'examples/standard_tools/qwen_examples/identity.py',
    'examples/standard_tools/qwen_examples/owned_io.py',
    'examples/standard_tools/qwen_examples/prepare.py',
    'examples/standard_tools/qwen_examples/protocol.py',
    'examples/standard_tools/qwen_examples/worker.py',
    'examples/standard_tools/chat_tuning/__init__.py',
    'examples/standard_tools/chat_tuning/common.py',
    'examples/standard_tools/chat_tuning/maths.py',
    'examples/standard_tools/chat_tuning/recipe.py',
    'examples/standard_tools/chat_tuning/resources.py',
    'examples/standard_tools/chat_tuning/targets.py',
    'runtime/chat_tuning/policy.json',
    'server/modellab/__init__.py',
    'server/modellab/downloads/__init__.py',
    'server/modellab/downloads/safefs.py',
)
# Import roots the entrypoint puts on sys.path; listing them shows names only.
CHILD_PATH_ROOTS = ('server', 'examples/standard_tools')
PROTECTED = ('/Users', '/Volumes', '/private/var/root', '/private/var/folders', '/private/tmp')
SENTINEL = 'outside-sentinel'
SENTINEL_BYTES = b'own-Qwen preparation boundary sentinel\n'
REAP_SECONDS = 2.0
# How long teardown waits for a child that has acknowledged close to exit by itself
# before killing it. The real child's exit after its close reply was measured at 0.3 to
# 1.3 s (load average up to 52 on 12 cores) and up to 3.7 s under the full gates; 2 s
# killed good preparations. The watchdog keeps judging the child (deadline, memory)
# throughout, and a child still alive when it ends is killed as before.
EXIT_GRACE_SECONDS = 10.0
JOIN_SECONDS = 3.0
MAX_DESCENDANTS = 256
MAX_STDERR = 65536
FD_ROLES = ('startup', 'job', 'input', 'output', 'model', 'native_lock')


def _require(condition):
    if not condition:
        raise ValueError('invalid_qwen_supervisor_state')


def _stamp(node):
    return (node.st_dev, node.st_ino, node.st_mode, node.st_uid, node.st_gid,
            node.st_nlink, node.st_size, node.st_mtime_ns, node.st_ctime_ns)


def environment(job):
    """No inherited variables; caches and temporary files stay in job/cache."""
    cache = str(Path(job) / 'cache')
    return {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin', 'TMPDIR': cache, 'XDG_CACHE_HOME': cache,
            'HF_HOME': cache + '/hub', 'HF_HUB_OFFLINE': '1', 'HF_HUB_DISABLE_TELEMETRY': '1',
            'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '1',
            'VECLIB_MAXIMUM_THREADS': '1', 'PYTHONHASHSEED': '0', 'PYTHONDONTWRITEBYTECODE': '1',
            'PYTHONNOUSERSITE': '1', 'PYTORCH_ENABLE_MPS_FALLBACK': '0'}


def require_weights_mode(policy, execution, role=None):
    """The cheap tokeniser-only check cannot be used silently for weights.

    ``checked_execution`` records ``weights_verified`` (True only when every
    byte of the weights was hashed). The policy pinned by the operation's
    source revision, which the launch plan names, says whether the child reads
    weights (``tokeniser_only``). A job that reads them needs a verified
    execution; a missing or non-boolean mode always refuses.
    """
    verified = getattr(execution, 'weights_verified', None)
    if type(verified) is not bool or type(policy.get('tokeniser_only')) is not bool:
        raise ValueError('weights_mode_unrecorded')
    reads = reads_weights(policy, role)
    if reads and not verified:
        raise ValueError('weights_not_verified')


def reads_weights(policy, role=None):
    """Whether this role's child opens the weights: preparation never does
    (``tokeniser_only``); every role in ``weight_roles`` does."""
    if role is None:
        return not policy['tokeniser_only']
    weight_roles = policy.get('weight_roles')
    if type(weight_roles) is not list or role not in policy.get('roles', ()):
        raise ValueError('weights_mode_unrecorded')
    return (not policy['tokeniser_only']) or role in weight_roles


def profile_string(path):
    """One path as a profile string literal (review fix A).

    Written as UTF-8, never ``\\uXXXX``: the profile language does not decode
    that escape, so a rule for a non-ASCII path would silently match nothing
    (a deny would not apply). Only the double quote and the backslash are
    escaped; a real sandbox-exec test checks both, with spaces, parentheses
    and a non-ASCII name. NUL, control characters and undecodable bytes are
    refused before anything launches.
    """
    text = str(path)
    if any(unicodedata.category(ch) in ('Cc', 'Cs') for ch in text):
        raise ValueError('Sandbox profile path contains a control character or undecodable byte')
    return json.dumps(text, ensure_ascii=False)


def seatbelt_profile(job, sources, directories, runtime_roots, executables):
    """The pilot fence plus three Qwen-only rules (review S4).

    No network; no reads under protected roots except the named files,
    directories and runtime; writes only to job/output and job/cache. Also:
    exec only of the pinned interpreter's files (the venv link, the binary it
    resolves to and the framework app binary that one re-executes); signals
    only to the child itself. Each rule was kept only after a real sandboxed
    child showed it still runs and the forbidden action is refused."""
    quote = profile_string
    protected = ' '.join(f'(subpath {quote(p)})' for p in PROTECTED)
    reads = ' '.join([f'(subpath {quote(str(job))})',
                      *(f'(literal {quote(str(p))})' for p in sorted(sources)),
                      *(f'(literal {quote(str(p))})' for p in sorted(directories)),
                      *(f'(subpath {quote(str(p))})' for p in sorted(runtime_roots))])
    runnable = ' '.join(f'(literal {quote(str(p))})' for p in sorted(executables))
    return ('(version 1)\n(allow default)\n(deny network*)\n'
            f'(deny process-exec)\n(allow process-exec {runnable})\n'
            '(deny signal)\n(allow signal (target self))\n'
            f'(deny file-read-data {protected})\n(allow file-read-data {reads})\n'
            '(deny file-write*)\n'
            f'(allow file-write* (subpath {quote(str(Path(job) / "output"))}) '
            f'(subpath {quote(str(Path(job) / "cache"))}) (literal "/dev/null"))\n')


def interpreter_executables(python, resolved):
    """The venv link, its target, and a framework build's re-executed app binary."""
    found = [Path(python), Path(resolved)]
    app = Path(resolved).parent.parent / 'Resources/Python.app/Contents/MacOS/Python'
    if app.is_file():
        found.append(app)
    return found


class _JobWriter:
    """Parent-held writer for supervisor records in the child's job folder."""
    def __init__(self, path):
        self.path = Path(path)
        self.fd = None
        self.pins = {}
        self.closed = False
        self.cleanup_failed = False
        self.fd = os.open(str(self.path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.identity = _stamp(os.fstat(self.fd))[:5]

    def recheck(self):
        _require(not self.closed and not self.cleanup_failed and self.fd is not None)
        _require(_stamp(os.fstat(self.fd))[:5] == self.identity
                 and _stamp(os.stat(str(self.path), follow_symlinks=False))[:5] == self.identity)

    def write(self, name, raw, mode=0o400):
        self.recheck()
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.fd)
        try:
            view = memoryview(raw)
            while view:
                written = os.write(fd, view)
                _require(written > 0)
                view = view[written:]
            os.fchmod(fd, mode)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.fsync(self.fd)
        self.recheck()

    def mkdir(self, name):
        self.recheck()
        os.mkdir(name, 0o700, dir_fd=self.fd)
        os.fsync(self.fd)

    def pin(self, name, expected):
        self.recheck()
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.fd)
        self.pins[name] = (fd, None)
        node = os.fstat(fd)
        _require(stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and stat.S_IMODE(node.st_mode) == 0o400
                 and node.st_size == len(expected) and os.pread(fd, len(expected) + 1, 0) == expected)
        self.pins[name] = (fd, _stamp(node))

    def read_pin(self, name):
        self.recheck()
        fd, before = self.pins[name]
        _require(before is not None and _stamp(os.fstat(fd)) == before
                 and _stamp(os.stat(name, dir_fd=self.fd, follow_symlinks=False)) == before)
        raw = os.pread(fd, before[6] + 1, 0)
        _require(len(raw) == before[6])
        return raw

    def close(self):
        if self.cleanup_failed:
            raise RuntimeError('Supervisor ledger cleanup remains unconfirmed')
        if self.closed:
            return
        failure = None
        for name in list(self.pins):
            fd, _ = self.pins.pop(name)
            try:
                os.close(fd)
            except BaseException as error:
                self.cleanup_failed = True
                failure = failure or error
        if self.fd is not None:
            fd, self.fd = self.fd, None
            try:
                os.close(fd)
            except BaseException as error:
                self.cleanup_failed = True
                failure = failure or error
        if failure is not None:
            raise failure
        self.closed = True


class NativeSupervisor:
    """Owns one launched (or never launched) preparation child for its owner."""

    def __init__(self, owner):
        # Every predicate field exists before the first instruction that can fail.
        self.owner = owner
        self.constructing = True
        self.launch_state = 'none'  # none | attempted | launched | unknown
        self.popen_called = False
        self.process = None
        self.creation_time = None
        self.lock_fd = None
        self.lock_released = False
        self.writer = None
        self.sentinel = None
        self.sentinel_removed = False
        self.watchdog = None
        self.watch_stop = threading.Event()
        self.failure = None
        self.sequence = 0
        self.buffer = b''
        self.stderr_bytes = 0
        self.stderr_closed = False
        self.close_acknowledged = False
        # Set just before the close frame is written. From then on the child may reply
        # and exit before the command thread has recorded the reply, so its exit is
        # judged by that thread, which holds the reply (lab-44b), not by the watchdog.
        self.close_sent = False
        self.probe = None
        self.reaped = False
        self.watchdog_joined = False
        self.pipes_closed = False
        self.process_done = False
        self.receipt_raw = None
        self.ledger_closed = False
        self.cleanup_failed = False
        self.samples = 0
        self.peak_rss = 0
        # (pid, creation time) of every descendant the watchdog has seen, so a
        # descendant that left the process group can still be signalled.
        self.descendants = set()
        self._state = threading.RLock()
        self._lifecycle = threading.RLock()
        self._command = threading.Lock()
        try:
            self._construct()
        except BaseException:
            try:
                self._abort()
            finally:
                self.constructing = False
            raise
        self.constructing = False

    # Construction -----------------------------------------------------------

    def _construct(self):
        owner = self.owner
        child = owner.child
        files = owner.files
        execution = owner.execution
        self.child = child
        self.clock = child.parent.clock
        inventory = dict(execution.source_inventory)
        raw = execution.pins.add(ROOT / POLICY_PATH, 65536)
        _require(hashlib.sha256(raw).hexdigest() == inventory[POLICY_PATH])
        self.policy = policy = json.loads(raw)
        _require(policy['version'] == 1 and policy['protocol'] == VERSION and policy['device'] == 'cpu'
                 and policy['tokeniser_only'] is True and policy['prepare_seconds'] == 600
                 and policy['train_seconds'] == 1800
                 and policy['maximum_request_bytes'] == MAX_REQUEST and policy['maximum_reply_bytes'] == MAX_FRAME
                 and tuple(policy['roles']) == ROLES and tuple(policy['weight_roles']) == WEIGHT_ROLES
                 and child.role in policy['roles'] and child.role in child.parent.roles)
        require_weights_mode(policy, execution, child.role)
        _require(platform.system() == 'Darwin' and SANDBOX.is_file())
        _require(all(name in inventory for name in CHILD_SOURCES))
        self.clock.check()
        if psutil.virtual_memory().available < policy['minimum_parent_available_bytes_before_open']:
            raise RuntimeError('insufficient_parent_memory')
        python = Path(os.path.abspath(PYTHON))
        resolved = python.resolve(strict=True)
        _require(execution.runtime.python == resolved)
        interpreter = {path: sha for path, sha, _ in execution.runtime.files}
        _require(str(resolved) in interpreter)
        job = files.path
        _require(child.folder is not None and Path(child.folder.path) == Path(job))
        self.writer = _JobWriter(job)
        _require(self.writer.identity[:2] == _stamp(os.fstat(child.folder.fd))[:2])
        self._acquire_lock()
        self.writer.mkdir('cache')
        sources = [ROOT / name for name in CHILD_SOURCES]
        if ENTRYPOINT not in sources:
            sources.append(Path(ENTRYPOINT))
        directories = {p.parent for p in sources} | {ROOT / name for name in CHILD_PATH_ROOTS}
        runtime_roots = {VENV, resolved.parent.parent}
        self.profile = seatbelt_profile(job, sources, directories, runtime_roots,
                                        interpreter_executables(python, resolved)).encode()
        self.profile_revision = hashlib.sha256(self.profile).hexdigest()
        self.writer.write('profile.sb', self.profile)
        self.writer.pin('profile.sb', self.profile)
        startup_fd = files.startup_fd
        startup = os.pread(startup_fd, 8193, 0)
        _require(0 < len(startup) <= 8192)
        # Inline (-p), not by path: nothing is read from disk between the
        # pinned check and sandbox-exec applying it. profile.sb stays as the
        # record whose digest the launch plan names.
        self.argv = [str(SANDBOX), '-p', self.profile.decode(), str(python), '-I',
                     str(ENTRYPOINT), str(startup_fd)]
        self.env = environment(job)
        lock = os.fstat(self.lock_fd)
        fds = dict(startup=startup_fd, job=files.folders['job'].fd, input=files.folders['input'].fd,
                   output=files.folders['output'].fd, model=files.folders['model'].fd, native_lock=self.lock_fd)
        inherited = []
        for role in FD_ROLES:
            node = lock if role == 'native_lock' else os.fstat(fds[role])
            inherited.append(dict(role=role, fd=fds[role], device=node.st_dev, inode=node.st_ino, mode=node.st_mode))
        op = child.parent.operation
        remaining = max(0.0, self.clock.deadline - time.monotonic())
        self.plan_record = dict(version=1, protocol=VERSION, role=child.role, device='cpu',
            operation_revision=digest(op), binding_revision=digest(child.binding),
            source_revision=op['source_revision'], runtime_revision=op['runtime_revision'],
            guard_revision=op['guard_revision'], profile_revision=self.profile_revision,
            acceptance_session=execution.acceptance.record['session'],
            interpreter_sha256=interpreter[str(resolved)], startup_sha256=hashlib.sha256(startup).hexdigest(),
            argv_revision=digest(self.argv), environment_revision=digest(self.env),
            deadline_ns=time.time_ns() + int(remaining * 1e9), request_bytes=MAX_REQUEST, reply_bytes=MAX_FRAME,
            inherited=inherited, reads_weights=reads_weights(policy, child.role),
            weights_verified=execution.weights_verified)
        plan = LaunchDescription.from_record(self.plan_record)
        self.plan_revision = plan.revision
        raw_plan = canonical(self.plan_record)
        self.writer.write('launch-plan.json', raw_plan)
        self.writer.pin('launch-plan.json', raw_plan)
        self._place_sentinel()
        self.pass_fds = tuple(fds[role] for role in FD_ROLES)
        _require(len(set(self.pass_fds)) == len(self.pass_fds))
        # Every fallible check runs before the durable marker. Between the
        # marker and Popen nothing can fail except the marker write itself, so
        # a marker with no process is a recorded state (marked_without_popen),
        # never an unresolvable one.
        self.writer.recheck()
        _require(self.writer.read_pin('profile.sb') == self.profile
                 and self.writer.read_pin('launch-plan.json') == raw_plan)
        owner.check()
        self.clock.check()
        # Durable intent before action: the marker names this exact plan/profile.
        child.mark_launch_attempted(self.plan_revision, self.profile_revision, self.plan_record['weights_verified'])
        with self._lifecycle:
            self.launch_state = 'attempted'
            # From here a raising Popen may have forked: unknown, fail closed.
            self.popen_called = True
            try:
                self.process = subprocess.Popen(
                    self.argv, cwd=str(job), env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, start_new_session=True, bufsize=0, pass_fds=self.pass_fds,
                    close_fds=True)
            except BaseException:
                # No trustworthy handle: permanently unknown, never "not launched".
                self.launch_state = 'unknown'
                raise
            self.launch_state = 'launched'
            try:
                self.creation_time = psutil.Process(self.process.pid).create_time()
            except psutil.Error:
                self.creation_time = None
        self._start_watchdog()
        probe = self.command('probe', {})
        _require(set(probe) == {'network_errno', 'outside_read_errno', 'outside_write_errno'}
                 and all(probe[key] in (1, 13) for key in probe))
        self.probe = probe

    def _acquire_lock(self):
        # The pilot's shared inherited lock: a surviving child or descendant keeps
        # it, so another native job cannot start while one is still alive.
        path = LOCK_DIR / f'modellab-chat-native-{os.getuid()}.lock'
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            node = os.fstat(fd)
            _require(stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and node.st_uid == os.getuid()
                     and stat.S_IMODE(node.st_mode) == 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(fd)
            raise
        self.lock_path = path
        self.lock_identity = (node.st_dev, node.st_ino)
        self.lock_fd = fd

    def _place_sentinel(self):
        operation = self.child.parent.store.folder
        operation.recheck()
        fd = os.open(SENTINEL, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=operation.fd)
        try:
            self.sentinel = (operation, None)
            _require(os.write(fd, SENTINEL_BYTES) == len(SENTINEL_BYTES))
            os.fsync(fd)
            self.sentinel = (operation, _stamp(os.fstat(fd)))
        finally:
            os.close(fd)

    # Commands ---------------------------------------------------------------

    def command(self, name, payload):
        with self._command:
            try:
                with self._state:
                    _require(self.launch_state == 'launched' and self.failure is None
                             and not self.close_acknowledged and not self.reaped)
                self.clock.check()
                self.sequence += 1
                frame = encode_request(name, payload, self.sequence)
                _require(len(frame) <= MAX_REQUEST)
                if name == 'close':
                    with self._state:
                        self.close_sent = True
                stdin = self.process.stdin.fileno()
                view = memoryview(frame)
                while view:
                    view = view[os.write(stdin, view):]
                reply = self._read_reply(name)
                if name == 'close':
                    with self._state:
                        self.close_acknowledged = True
                return reply
            except BaseException as error:
                self._fail(error)
                self._kill()
                raise ValueError('worker_failed') from None

    def _read_reply(self, name):
        stdout = self.process.stdout.fileno()
        stderr = self.process.stderr.fileno()
        # poll, not select: checked executions hold thousands of descriptors,
        # so pipe numbers can exceed select's FD_SETSIZE.
        poller = select.poll()
        poller.register(stdout, select.POLLIN)
        if not self.stderr_closed:
            poller.register(stderr, select.POLLIN)
        while b'\n' not in self.buffer:
            with self._state:
                if self.failure is not None:
                    raise RuntimeError('native_failure')
            self.clock.check()
            for fd, _ in poller.poll(125):
                self._take(poller, fd, stdout, stderr)
            if b'\n' in self.buffer:
                break
            # This thread watches for the exit itself, as the GPT-2 and chat
            # supervisors do: a descendant can hold the pipe open, so no end of
            # file need ever come. Once the child has exited, everything it
            # wrote is already in the pipe: read what is there without waiting,
            # and judge. A reply is never lost to the order of the two events.
            with self._lifecycle:
                exited = self._exited()
            if exited:
                ready = True
                while ready and b'\n' not in self.buffer:
                    ready = poller.poll(0)
                    for fd, _ in ready:
                        self._take(poller, fd, stdout, stderr)
                if b'\n' not in self.buffer:
                    raise RuntimeError('native_exit_before_reply')
        line, self.buffer = self.buffer.split(b'\n', 1)
        _require(not self.buffer)
        reply = decode_reply(line + b'\n')
        _require(reply['sequence'] == self.sequence and reply['command'] == name)
        if 'error' in reply['payload']:
            raise RuntimeError('worker_reported_failure')
        return reply['payload']

    def _take(self, poller, fd, stdout, stderr):
        """One read from a ready pipe, within the reply and stderr bounds."""
        block = os.read(fd, 65536)
        if fd == stdout:
            if not block:
                raise RuntimeError('native_incomplete_reply')
            self.buffer += block
            _require(len(self.buffer) <= MAX_FRAME + 1)
        elif not block:
            poller.unregister(stderr)
            self.stderr_closed = True
        else:
            # The child writes nothing to stderr by design; never kept.
            self.stderr_bytes += len(block)
            _require(self.stderr_bytes <= MAX_STDERR)

    # Watchdog ---------------------------------------------------------------

    def _start_watchdog(self):
        self.watchdog = threading.Thread(target=self._watch, name='qwen-examples-watchdog', daemon=True)
        self.watchdog.start()

    def _watch(self):
        interval = self.policy['sample_interval_ms'] / 1000
        while not self.watch_stop.wait(interval):
            try:
                self._check_health()
            except BaseException as error:
                self._fail(error)
                self._kill()
                return

    def _check_health(self):
        if time.monotonic() >= self.clock.deadline:
            raise TimeoutError('preparation_deadline')
        if psutil.virtual_memory().available < self.policy['parent_available_stop_below_bytes']:
            raise RuntimeError('parent_memory_pressure')
        with self._lifecycle:
            if self.reaped:
                return
            # Observe the exit without collecting it: while the child stays
            # uncollected its PID and process-group ID cannot be reused.
            exited = self._exited()
            try:
                process = psutil.Process(self.process.pid)
                children = process.children(recursive=True)
            except psutil.NoSuchProcess:
                children = []
            seen = set()
            for descendant in children:
                try:
                    seen.add((descendant.pid, descendant.create_time()))
                except psutil.NoSuchProcess:
                    pass
            self.descendants |= seen
            if len(self.descendants) > MAX_DESCENDANTS:
                raise RuntimeError('too_many_descendants')
            if exited:
                # After the close frame the exit is the command thread's to judge: it
                # may already hold the reply (lab-44b), and it sees the exit itself
                # within one read wait, reply or not, whoever holds the pipe.
                with self._state:
                    if not (self.close_acknowledged or self.close_sent):
                        raise RuntimeError('native_exit_before_close')
                return
            try:
                rss = process.memory_info().rss
                for descendant in children:
                    try:
                        rss += descendant.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                return
        with self._state:
            self.samples += 1
            self.peak_rss = max(self.peak_rss, rss)
        if rss > self.policy['child_rss_bytes']:
            raise RuntimeError('child_rss_limit')

    def _fail(self, error):
        with self._state:
            if self.failure is None:
                self.failure = type(error).__name__

    def _exited(self):
        """Whether our child has exited, without collecting it (WNOWAIT).

        A child collected by anyone else is unknown: its PID and group ID can
        be reused, so fail closed rather than treat it as exited and settle.
        """
        if self.reaped or self.process.returncode is not None:
            return True
        try:
            result = os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            raise RuntimeError('owned child collected elsewhere') from None
        return result is not None

    def _record_seen(self):
        """At teardown, under the lifecycle lock: record every descendant again.
        A grandchild that left the group with setsid() between two watchdog
        samples is still the child's own child while the child lives."""
        try:
            children = psutil.Process(self.process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            return
        for descendant in children:
            try:
                self.descendants.add((descendant.pid, descendant.create_time()))
            except psutil.NoSuchProcess:
                pass

    def _kill(self):
        """SIGKILL our own uncollected child's process group and every
        descendant the watchdog has seen, even after the child itself exited.

        The child leads its own session (start_new_session), so its group ID is
        its PID; a session leader cannot change group, and while the child is
        uncollected neither number can be reused. A zombie leader still lets
        the signal reach the rest of its group.
        """
        with self._lifecycle:
            process = self.process
            if process is None or self.reaped or process.returncode is not None:
                return
            # Before any signal, establish that the PID is still our uncollected
            # child (live, or a zombie only we can collect). One collected by
            # another waiter has a reusable number: send nothing, fail closed.
            try:
                os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                self._fail(RuntimeError('owned child collected elsewhere'))
                return
            self._record_seen()
            try:
                if self.creation_time is not None and psutil.Process(process.pid).create_time() != self.creation_time:
                    return
            except psutil.NoSuchProcess:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                # Nothing left but the uncollected leader; _group_alive confirms.
                pass
            self._kill_descendants()

    def _kill_descendants(self):
        for pid, created in sorted(self.descendants):
            try:
                found = psutil.Process(pid)
                if found.create_time() == created and found.status() != psutil.STATUS_ZOMBIE:
                    found.kill()
            except psutil.NoSuchProcess:
                pass

    def _group_alive(self):
        """Any live process still in our group, or any seen descendant alive."""
        leader = self.process.pid
        for pid in psutil.pids():
            if pid == leader:
                continue
            try:
                if os.getpgid(pid) == leader and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                    return True
            except (ProcessLookupError, PermissionError, psutil.NoSuchProcess):
                continue
        for pid, created in self.descendants:
            try:
                found = psutil.Process(pid)
                if found.create_time() == created and found.status() != psutil.STATUS_ZOMBIE:
                    return True
            except psutil.NoSuchProcess:
                continue
        return False

    # Teardown ---------------------------------------------------------------

    def _abort(self):
        # Constructor failure. Before Popen nothing ran; afterwards kill only.
        # Reaping and receipts belong to finish(), which the owner must call.
        if self.launch_state == 'launched':
            self._fail(RuntimeError('constructor_failed'))
            self._kill()

    def close_without_launch(self):
        _require(not self.constructing and self.launch_state == 'none')
        if self.cleanup_failed:
            raise RuntimeError('Supervisor cleanup remains unconfirmed')
        try:
            self._release_lock()
            self._remove_sentinel()
            if self.writer is not None:
                self.writer.close()
        except BaseException:
            self.cleanup_failed = True
            raise

    def settled_without_launch(self):
        return (not getattr(self, 'constructing', True) and getattr(self, 'launch_state', None) == 'none'
                and not getattr(self, 'cleanup_failed', True) and self.lock_fd is None
                and (self.sentinel is None or self.sentinel_removed)
                and (self.writer is None or (self.writer.closed and not self.writer.cleanup_failed)))

    def finish(self, *, commands_completed, output_sha256):
        """Confirm exit, watchdog, pipes, lock and sentinel; then write the receipt.

        Returns True once settled, False while something is still unconfirmed
        (call again later). Raises for an unknown launch or any sticky failure.
        """
        _require(not self.constructing and not self.cleanup_failed)
        if self.process_done:
            return True
        if self.launch_state == 'none' and not self.popen_called and self.process is None:
            return self._finish_without_popen()
        if self.launch_state != 'launched':
            raise RuntimeError('native_launch_unknown')
        try:
            self._grace_after_close()
            with self._lifecycle:
                if not self.reaped:
                    with self._state:
                        acknowledged = self.close_acknowledged and self.failure is None
                    if not acknowledged:
                        self._kill()
                    deadline = time.monotonic() + REAP_SECONDS
                    while not self._exited():
                        self._record_seen()
                        if time.monotonic() >= deadline:
                            self._kill()
                            return False
                        time.sleep(0.02)
                    # The child has exited but is not collected, so its group
                    # is still ours: signal it on every path, then collect only
                    # once nothing in the group or seen below it is alive.
                    deadline = time.monotonic() + REAP_SECONDS
                    while True:
                        self._kill()
                        if not self._group_alive():
                            break
                        if time.monotonic() >= deadline:
                            return False
                        time.sleep(0.02)
                    self.process.wait(timeout=REAP_SECONDS)
                    self.reaped = True
            self.watch_stop.set()
            if not self.watchdog_joined:
                if self.watchdog is not None:
                    self.watchdog.join(timeout=JOIN_SECONDS)
                    if self.watchdog.is_alive():
                        return False
                self.watchdog_joined = True
            if not self.pipes_closed:
                for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                    if stream is not None and not stream.closed:
                        try:
                            stream.close()
                        except BrokenPipeError:
                            pass
                self.pipes_closed = True
            self._release_lock()
            if not self._lock_free():
                return False
            self._remove_sentinel()
            record = dict(version=1, kind=self.child.parent.operation['kind'], role=self.child.role,
                          operation_revision=digest(self.child.parent.operation),
                          execution={k: self.child.parent.operation[k]
                                     for k in ('source_revision', 'runtime_revision', 'guard_revision')},
                          launch_attempted=True, popen_called=True, child_exit_confirmed=True,
                          return_code=self.process.returncode,
                          profile_revision=self.profile_revision, plan_revision=self.plan_revision,
                          commands_completed=commands_completed is True and self.close_acknowledged
                          and self.failure is None and self.process.returncode == 0,
                          output_sha256=output_sha256)
            if not record['commands_completed']:
                record['output_sha256'] = None
            raw = canonical(record)
            _require(len(raw) <= 8192)
            self.writer.write('supervisor.json', raw)
            self.writer.pin('supervisor.json', raw)
            self.receipt_raw = raw
            self.process_done = True
            return True
        except BaseException:
            self.cleanup_failed = True
            raise

    def _grace_after_close(self):
        """Give a child that acknowledged close, with no failure recorded, up to
        EXIT_GRACE_SECONDS to exit by itself. The lifecycle lock is taken only for
        each look, so the watchdog can still judge and kill the child meanwhile.
        Only waits: whatever the outcome, the teardown that follows decides."""
        deadline = time.monotonic() + EXIT_GRACE_SECONDS
        while True:
            with self._state:
                if not (self.close_acknowledged and self.failure is None):
                    return
            with self._lifecycle:
                if self.reaped or self._exited():
                    return
                self._record_seen()
            if time.monotonic() >= deadline:
                return
            time.sleep(0.02)

    def _finish_without_popen(self):
        """The durable marker was written but Popen was never called.

        Only the parent ever held the lock descriptor and no process exists, so
        releasing the lock, checking the sentinel and recording the receipt is
        complete settlement. A marker whose own write did not complete stays
        unknown (fail closed).
        """
        child = self.child
        if not (child.launch_attempted and child.launch_durable and child.launch_record is not None
                and child.launch_record['plan_revision'] == self.plan_revision
                and child.launch_record['profile_revision'] == self.profile_revision
                and child.launch_record['weights_verified'] is self.plan_record['weights_verified']):

            raise RuntimeError('native_launch_unknown')
        try:
            self._release_lock()
            self._remove_sentinel()
            record = dict(version=1, kind=child.parent.operation['kind'], role=child.role,
                          operation_revision=digest(child.parent.operation),
                          execution={k: child.parent.operation[k]
                                     for k in ('source_revision', 'runtime_revision', 'guard_revision')},
                          launch_attempted=True, popen_called=False, child_exit_confirmed=False, return_code=None,
                          profile_revision=self.profile_revision, plan_revision=self.plan_revision,
                          commands_completed=False, output_sha256=None)
            raw = canonical(record)
            _require(len(raw) <= 8192)
            self.writer.write('supervisor.json', raw)
            self.writer.pin('supervisor.json', raw)
            self.receipt_raw = raw
            self.process_done = True
            return True
        except BaseException:
            self.cleanup_failed = True
            raise

    def _release_lock(self):
        if self.lock_fd is not None:
            fd, self.lock_fd = self.lock_fd, None
            os.close(fd)
            self.lock_released = True

    def _lock_free(self):
        """No descendant may still hold the inherited lock description."""
        fd = os.open(str(self.lock_path), os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            node = os.fstat(fd)
            _require((node.st_dev, node.st_ino) == self.lock_identity)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(fd, fcntl.LOCK_UN)
            return True
        finally:
            os.close(fd)

    def _remove_sentinel(self):
        if self.sentinel is None or self.sentinel_removed:
            return
        operation, before = self.sentinel
        operation.recheck()
        try:
            node = os.stat(SENTINEL, dir_fd=operation.fd, follow_symlinks=False)
        except FileNotFoundError:
            # Created but never confirmed, or removed by someone else: unknown.
            raise RuntimeError('sentinel_missing') from None
        if before is None or _stamp(node) != before:
            raise RuntimeError('sentinel_changed')
        fd = os.open(SENTINEL, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=operation.fd)
        try:
            if os.pread(fd, len(SENTINEL_BYTES) + 1, 0) != SENTINEL_BYTES or _stamp(os.fstat(fd)) != before:
                raise RuntimeError('sentinel_changed')
        finally:
            os.close(fd)
        os.unlink(SENTINEL, dir_fd=operation.fd)
        os.fsync(operation.fd)
        self.sentinel_removed = True

    def process_settled(self):
        if not (not getattr(self, 'constructing', True) and not getattr(self, 'cleanup_failed', True)
                and self.process_done and self.lock_fd is None and self.sentinel_removed
                and self.receipt_raw is not None):
            return False
        if not self.popen_called:
            return self.process is None and self.launch_state == 'none'
        return self.reaped and self.watchdog_joined and self.pipes_closed

    def receipt(self):
        _require(self.process_settled() and not self.ledger_closed)
        raw = self.writer.read_pin('supervisor.json')
        _require(raw == self.receipt_raw)
        return json.loads(raw)

    def close_ledger(self):
        _require(self.process_settled())
        if self.ledger_closed:
            return
        try:
            self.writer.close()
        except BaseException:
            self.cleanup_failed = True
            raise
        self.ledger_closed = True

    def settled(self):
        return self.process_settled() and self.ledger_closed
