"""Own-Qwen native supervisor with real sandboxed harmless children (macOS only).

Each test admits a real operation (pending ticket, queued record, heavy lease,
closed admission, registered composite), stages one role's inputs with dummy
tokeniser bytes in a temporary data folder, and starts a real child under
sandbox-exec with the pinned optional interpreter. The children are harmless:
the real entrypoint, or a small script that reuses it with a stand-in prepare
step. No model or tokeniser is opened and nothing is downloaded.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

from modellab.events import EventBus
from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_constructor as contracts
from modellab.fine_tuning import qwen_process as process
from modellab.fine_tuning.qwen_contracts import ImportRequest, canonical, digest
from modellab.fine_tuning.qwen_custody import CleanupUnconfirmed, OwnerRegistry, PreparationClock, create_owner
from modellab.fine_tuning.qwen_data import ExamplesService
from modellab.fine_tuning.qwen_ledger_io import read_ledger
from modellab.fine_tuning.qwen_preparation import partition_inputs
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning.chat_ownership import assert_jobs_settled
from prerequisites import needs_macos_sandbox, OPTIONAL_RUNTIME
from test_qwen_examples_constructor_binding import source_rows
from test_qwen_examples_constructor_contract import request

ROOT = Path(__file__).resolve().parents[2]
TOKENISER_FILES = ('LICENSE', 'README.md', 'config.json', 'generation_config.json', 'merges.txt',
                   'tokenizer.json', 'tokenizer_config.json', 'vocab.json')


@pytest.fixture
def service(tmp_path):
    data = tmp_path / 'data'
    data.mkdir(mode=0o700)
    worker = TrainingWorker(data, EventBus(), RunStore(data))
    s = ExamplesService(worker)
    yield s
    try:
        worker.shutdown(timeout=0.01)
    except RuntimeError:
        assert getattr(s, 'expected_unsettled', False)


def _write(path, raw):
    path.write_bytes(raw)
    path.chmod(0o400)


def role_input(owned, operation_id, role):
    group = 'train' if role == 'prepare-train' else 'heldout'
    rows = partition_inputs(owned.document.rows)[group]
    info = owned.info
    receipt = dict(version=1, operation_id=operation_id, group=group, examples_revision=info.revision,
                   permission_revision=info.permission_revision, effective_private=info.effective_private,
                   input_sha256=digest(rows), input_bytes=len(canonical(rows)),
                   rows=[dict(id=r['id'], split=r['split'], source_sha256=digest(r)) for r in rows])
    return receipt, canonical(rows)


def stage(child, owned, operation_id, tokeniser=None):
    job = Path(child.folder.path)
    for name in ('input', 'output', 'model'):
        os.mkdir(job / name, 0o700)
    receipt, rows = role_input(owned, operation_id, child.role)
    _write(job / 'input' / 'receipt.json', canonical(receipt))
    _write(job / 'input' / 'rows.json', rows)
    for name in TOKENISER_FILES:
        _write(job / 'model' / name, (Path(tokeniser) / name).read_bytes() if tokeniser else b'stand-in\n')


def execution_for(binding):
    """A CheckedExecution carrying real source hashes; acceptance/asset are stand-ins.

    The positive asset/acceptance issuance is exercised separately with the real
    model files (test_qwen_examples_tokeniser.py). Here only the supervisor's own
    use of the execution (inventory, policy pin, interpreter) matters.
    """
    from modellab.fine_tuning.qwen_execution import CheckedExecution, Pins, RuntimeInventory, source_paths
    inventory = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
                 for rel in source_paths() if (ROOT / rel).is_file()}
    python = OPTIONAL_RUNTIME.resolve()
    raw = python.read_bytes()
    checked = CheckedExecution.__new__(CheckedExecution)
    checked.pins = Pins()
    checked.binding = binding
    checked.acceptance = SimpleNamespace(record={'session': 'c' * 32})
    checked.asset = None
    checked.runtime = RuntimeInventory(python, ((str(python), hashlib.sha256(raw).hexdigest(), len(raw)),), 'f' * 64)
    checked.source_inventory = tuple(sorted(inventory.items()))
    checked.operation_revision = binding.operation_revision
    checked.weights_verified = False
    checked.recheck = lambda: None
    return checked


HARMLESS = '''
import os, sys, time
sys.path.insert(0, {server!r}); sys.path.insert(0, {optional!r})
from qwen_examples import entrypoint
variant = {variant!r}
def prepare(self, group):
    self.owned.verify_snapshot()
    if variant == 'exit-early':
        os._exit(3)
    if variant == 'hang':
        time.sleep(60)
    outcomes = [dict(id=r['id'], split=r['split'], row=None, reason='token_boundary') for r in self.rows]
    return {{**self._publish('preparation.json', outcomes), 'row_count': len(outcomes)}}
original_close = entrypoint.PreparationBackend.close
def close(self):
    if variant == 'exit-at-close':
        os._exit(0)
    if variant == 'exit-at-close-holding-pipe':
        # A descendant keeps the reply pipe open while the worker ends without a reply.
        if os.fork() == 0:
            time.sleep(30)
            os._exit(0)
        os._exit(0)
    if variant == 'malformed-at-close':
        os.write(1, b'{{"not": "a reply"}}\\n')
        os._exit(0)
    if variant == 'truncated-at-close':
        os.write(1, b'{{"command": "close", "seq')
        os._exit(0)
    if variant == 'hang-at-close':
        time.sleep(60)
    if variant == 'slow-exit-after-reply':
        # Ends normally, but later than the old 2 s teardown wait allowed: a loaded
        # computer was measured taking up to 3.7 s.
        import atexit
        atexit.register(time.sleep, 3.0)
    if variant in ('exit-7-after-reply', 'killed-after-reply', 'hang-after-reply'):
        import atexit, signal
        atexit.register({{'exit-7-after-reply': lambda: os._exit(7),
                         'killed-after-reply': lambda: os.kill(os.getpid(), signal.SIGKILL),
                         'hang-after-reply': lambda: time.sleep(60)}}[variant])
    result = original_close(self)
    if variant == 'grandchild':
        if os.fork() == 0:
            os.setsid()
            # Lives, holding the inherited lock, until the test releases it (at most 30 s).
            release = os.path.join(os.environ['TMPDIR'], 'release')
            for _ in range(3000):
                if os.path.exists(release):
                    break
                time.sleep(0.01)
            os._exit(0)
    if variant == 'boundary':
        import json, signal, subprocess
        found = {{}}
        try:
            subprocess.run(['/bin/echo', 'exec-ran'], stdout=subprocess.DEVNULL)
            found['exec'] = 0
        except OSError as error:
            found['exec'] = error.errno
        for name, target in (('signal_parent', os.getppid()), ('signal_self', os.getpid())):
            try:
                os.kill(target, 0)
                found[name] = 0
            except OSError as error:
                found[name] = error.errno
        for name, path in (('write_job', os.path.join(os.getcwd(), 'outside-write')),
                           ('write_cache', os.path.join(os.environ['TMPDIR'], 'inside-write'))):
            try:
                os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
                found[name] = 0
            except OSError as error:
                found[name] = error.errno
        with open(os.path.join(os.environ['TMPDIR'], 'boundary.json'), 'w') as out:
            json.dump(found, out)
    if variant == 'escape-unsampled':
        # The worker outlives its close reply by a second, so it is still
        # alive when the parent's teardown begins.
        import atexit
        atexit.register(time.sleep, 1.0)
    if variant in ('linger', 'escape', 'escape-unsampled'):
        if os.fork() == 0:
            if variant != 'linger':
                os.setsid()
            # Give up the inherited lock and every other descriptor: only the
            # process group (or the watchdog's sampling) can still find it.
            with open(os.path.join(os.environ['TMPDIR'], variant + '.pid'), 'w') as out:
                out.write(str(os.getpid()))
            os.closerange(3, 65536)
            time.sleep(30)
            os._exit(0)
        if variant == 'escape':
            time.sleep(0.6)
    return result
def probe(self):
    if variant == 'bad-probe':
        return dict(network_errno=2, outside_read_errno=2, outside_write_errno=2)
    return original_probe(self)
original_probe = entrypoint.PreparationBackend.probe
entrypoint.PreparationBackend.prepare = prepare
entrypoint.PreparationBackend.close = close
entrypoint.PreparationBackend.probe = probe
raise SystemExit(entrypoint.cli())
'''


def harmless(tmp_path, variant):
    folder = tmp_path / 'harmless'
    folder.mkdir(exist_ok=True)
    script = folder / f'{variant}.py'
    script.write_text(HARMLESS.format(server=str(ROOT / 'server'), optional=str(ROOT / 'examples/standard_tools'),
                                      variant=variant))
    return script


@contextmanager
def admitted(service, tmp_path, monkeypatch, *, entrypoint=None, seconds_left=None, available=16 * 1024 ** 3,
             tokeniser=None):
    import psutil
    # The supervisor's parent-memory floors are facts about this Mac at that
    # moment; harmless children need none of it, so tests state the reading.
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=available))
    info = service.import_bytes(b'\n'.join(canonical(r) for r in source_rows()),
        ImportRequest(display_name='Authored', reviewed=True, confirm_private=True, operation_id=str(uuid4())))
    operation_id = str(uuid4()); reader_id = str(uuid4())
    lock_dir = tmp_path / 'locks'
    lock_dir.mkdir(exist_ok=True)
    original = process._supervisor
    def loaded(execution):
        cls = original(execution)
        # The real loader ran on checked bytes; point this test's copy at a
        # private lock and, if asked, a harmless child script.
        cls.__init__.__globals__['LOCK_DIR'] = lock_dir
        if entrypoint is not None:
            cls.__init__.__globals__['ENTRYPOINT'] = entrypoint
        return cls
    monkeypatch.setattr(process, '_supervisor', loaded)
    with service.read(info.examples_id, info.revision, confirm_private=True, operation_id=reader_id) as owned:
        req = request()
        req.update(operation_id=operation_id, reader_operation_id=reader_id, examples_id=info.examples_id,
                   examples_revision=info.revision, permission_revision=info.permission_revision)
        req['inputs'] = contracts.input_bindings(owned, operation_id)
        revision = contracts.request_revision(req)
        ticket = service.worker.pending_job_custody(operation_id=operation_id, kind='prepare',
                                                    job_id=req['job_id'], request_digest=revision)
        op = {**req, 'request_revision': revision, 'generation': ticket.generation}
        admission.publish_operation(service.data_dir, op)
        try:
            with service.worker.auxiliary_job(operation_id=operation_id, kind='prepare', check_stop=lambda: None) as lease:
                binding = contracts.OperationBinding(lease, owned, op)
                record = admission.close_admission(binding)
                clock = PreparationClock()
                if seconds_left is not None:
                    object.__setattr__(clock, 'started', time.monotonic() - 600 + seconds_left)
                composite = create_owner(binding, OwnerRegistry(), clock)
                child = composite.begin_child('prepare-train')
                stage(child, owned, operation_id, tokeniser)
                files = child.prepare_files()
                execution = execution_for(binding)
                yield SimpleNamespace(binding=binding, composite=composite, child=child, files=files,
                                      execution=execution, owned=owned, path=composite.path)
                admission.retire_admission(record)
                lease.confirm_teardown()
        finally:
            ticket.seal_no_native()
            if ticket._lease is None or ticket._lease.finished.is_set():
                ticket.finish()


def settle(job, native, seconds=60.0):
    # Each unconfirmed attempt can take the supervisor's reap and join windows (2 s and
    # 3 s); a loaded computer needs several. Give up loudly, never fall through to read
    # a receipt that was not written.
    deadline = time.monotonic() + seconds
    while True:
        try:
            native.finish_after_launch()
            break
        except CleanupUnconfirmed:
            if native.cleanup_failed:
                raise
            if time.monotonic() >= deadline:
                raise AssertionError(f'the child\'s teardown was not confirmed within {seconds:.0f} s') from None
            time.sleep(0.05)
    job.child.finish_after_exit()
    assert job.child.settled()
    job.composite.finish('failed')
    assert job.composite.settled()


@needs_macos_sandbox
def test_real_entrypoint_starts_sandboxed_probes_and_closes(service, tmp_path, monkeypatch):
    order = []
    real_popen = subprocess.Popen
    def popen(*args, **kwargs):
        order.append(('popen', (Path(kwargs['cwd']).parent / 'prepare-train-launch.json').is_file()))
        return real_popen(*args, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', popen)
    with admitted(service, tmp_path, monkeypatch) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        # The durable marker existed when Popen ran; the probe saw the refusals.
        assert order == [('popen', True)]
        backend = native.backend
        assert backend.launch_state == 'launched' and set(backend.probe.values()) <= {1, 13}
        assert (job.path / 'outside-sentinel').read_bytes() == backend.__class__.__init__.__globals__['SENTINEL_BYTES']
        assert backend.command('close', {})['bytes'] > 0
        # The plan and the durable marker both record the execution's mode.
        plan = json.loads((Path(native.files.path) / 'launch-plan.json').read_bytes())
        marker = json.loads((job.path / 'prepare-train-launch.json').read_bytes())
        assert plan['reads_weights'] is False and plan['weights_verified'] is job.execution.weights_verified
        assert marker['weights_verified'] is plan['weights_verified']
        settle(job, native)
        assert not (job.path / 'outside-sentinel').exists()

        result = read_ledger(job.path, job.binding.operation, require_admission=True)
        assert result['outcome'] == 'failed' and result['roles_settled'] == 1
        receipt = (Path(job.child.native_owners[0].files.path) / 'supervisor.json').read_bytes()
        assert b'"return_code":0' in receipt and b'"commands_completed":false' in receipt
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_harmless_child_command_and_output_path_completes(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'omit')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        outcomes = native.run()
        rows = partition_inputs(job.owned.document.rows)['train']
        assert [o['id'] for o in outcomes] == [r['id'] for r in rows]
        assert native.commands_completed and native.output_sha256 is not None
        settle(job, native)
        assert job.child.terminal['return_code'] == 0
        assert job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_child_that_exits_before_replying_is_reaped_and_recorded(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'exit-early')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        settle(job, native)
        assert job.child.terminal['return_code'] == 3 and not job.child.successful
    assert_jobs_settled(service.data_dir)


WATCHDOG = 'qwen-examples-watchdog'


def _exited_uncollected(pid):
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _wait_for_exit(pid, seconds=30.0):
    """Block until the child exits, without collecting it (a kqueue exit note, not a sleep)."""
    import select
    queue = select.kqueue()
    try:
        event = select.kevent(pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                              select.KQ_NOTE_EXIT)
        try:
            found = queue.control([event], 1, seconds)
        except ProcessLookupError:
            found = None  # Already exited before the note was registered.
        assert found or _exited_uncollected(pid), 'the child did not exit'
    finally:
        queue.close()
    # The exit note can come a moment before the exit is waitable; this blocking wait
    # (still without collecting) returns once it is, so the supervisor sees it too.
    os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)


def _hold_the_close_reply_until_the_watchdog_judges_the_exit(monkeypatch):
    """lab-44b, forced: the parent's command thread has read the close reply and is held
    before it records it, as a loaded computer can hold it, until the watchdog has taken a
    sample that saw the child's exit and has finished judging that sample (returned, or
    raised and recorded the failure). The child has replied and exited meanwhile.

    Ordered by events, not by sleeping: the command thread waits for ``judged``, which the
    watchdog sets once its judgement of an exit is complete."""
    held = SimpleNamespace(judged=threading.Event(), pending=False, failure_seen=None)
    original = process._supervisor

    def loaded(execution):
        cls = original(execution)
        found = cls._read_reply.__globals__
        decode = found['decode_reply']
        check, fail = cls._check_health, cls._fail

        def slow(line):
            reply = decode(line)
            if reply['command'] == 'close':
                assert held.judged.wait(30), 'no watchdog sample judged the exit'
            return reply

        def health(self):
            saw = (threading.current_thread().name == WATCHDOG and self.process is not None
                   and not self.reaped and _exited_uncollected(self.process.pid))
            try:
                result = check(self)
            except BaseException:
                # The watchdog records the failure next (_fail); judged is set there.
                held.pending = saw
                raise
            if saw:
                held.judged.set()
            return result

        def failed(self, error):
            fail(self, error)
            if held.pending and threading.current_thread().name == WATCHDOG:
                held.failure_seen = self.failure
                held.judged.set()
        found['decode_reply'] = slow
        cls._check_health, cls._fail = health, failed
        return cls
    monkeypatch.setattr(process, '_supervisor', loaded)
    return held


@needs_macos_sandbox
def test_a_child_that_exits_after_its_close_reply_is_not_judged_to_have_exited_early(service, tmp_path, monkeypatch):
    """lab-44b: under load the watchdog saw the child's normal exit after its close reply
    before the parent had recorded the reply, called it an exit before close, and the run
    failed with a receipt that contradicted the parent's own record. An exit after the
    close frame is now judged by the command thread, which has the reply."""
    held = _hold_the_close_reply_until_the_watchdog_judges_the_exit(monkeypatch)
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'boundary')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        assert held.judged.is_set() and held.failure_seen is None
        assert native.backend.failure is None
        settle(job, native)
        assert job.child.successful and job.child.terminal['return_code'] == 0
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_the_watchdog_still_judges_an_exit_before_any_close_was_sent(service, tmp_path, monkeypatch):
    """The other side of the lab-44b fix: an exit while no close is in flight (here, during
    the prepare command) is still the watchdog's to judge, at once."""
    held = _hold_the_close_reply_until_the_watchdog_judges_the_exit(monkeypatch)
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'exit-early')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        backend = native.backend
        # Only the watchdog may judge here: the command thread waits for its verdict.
        real_read = backend._read_reply
        def after_the_watchdog(name):
            if name == 'prepare':
                _wait_for_exit(backend.process.pid)
                assert held.judged.wait(30)
            return real_read(name)
        backend._read_reply = after_the_watchdog
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        assert held.failure_seen == 'RuntimeError'
        settle(job, native)
        assert job.child.terminal['return_code'] == 3 and not job.child.successful
    assert_jobs_settled(service.data_dir)


def _poll_returning_nothing_until_the_close_exit(monkeypatch):
    """Force the other order: the command thread's first wait for the close reply returns
    nothing until the child has replied and exited, so when it next looks the child has
    gone and the reply is still unread in the pipe. ``calls`` records each poll's timeout."""
    held = SimpleNamespace(calls=[], forced=False, forced_at=None)
    original = process._supervisor

    def loaded(execution):
        cls = original(execution)
        found = cls._read_reply.__globals__
        real_select, read = found['select'], cls._read_reply

        class Poller:
            def __init__(self, pid):
                self.real, self.pid = real_select.poll(), pid
            def register(self, *args):
                return self.real.register(*args)
            def unregister(self, *args):
                return self.real.unregister(*args)
            def poll(self, timeout=None):
                held.calls.append(timeout)
                if self.pid is not None and not held.forced:
                    held.forced, held.forced_at = True, len(held.calls)
                    _wait_for_exit(self.pid)
                    return []
                return self.real.poll(timeout)

        def reading(self, name):
            pid = self.process.pid if name == 'close' else None
            found['select'] = SimpleNamespace(poll=lambda: Poller(pid), POLLIN=real_select.POLLIN)
            try:
                return read(self, name)
            finally:
                found['select'] = real_select
        cls._read_reply = reading
        return cls
    monkeypatch.setattr(process, '_supervisor', loaded)
    return held


@needs_macos_sandbox
def test_a_close_reply_still_unread_when_the_child_has_exited_is_read(service, tmp_path, monkeypatch):
    """The command thread sees the child's exit before it has read the reply: everything the
    child wrote before it exited is already in the pipe, so it is read, not lost. The
    watchdog is switched off so the command thread is the only judge."""
    held = _poll_returning_nothing_until_the_close_exit(monkeypatch)
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'omit')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.backend._check_health = lambda: None
        native.run()
        assert held.forced
        # After the forced empty wait the thread looked once more without waiting: it read
        # what was in the pipe and did not wait another 125 ms.
        after = held.calls[held.forced_at:]
        assert after and set(after) == {0}
        assert native.commands_completed
        settle(job, native)
        assert job.child.successful and job.child.terminal['return_code'] == 0
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_the_command_thread_judges_an_exit_at_close_without_the_watchdog(service, tmp_path, monkeypatch):
    """lab-44b review: with the exit after a close left to the command thread, a worker that
    ended without replying while a descendant held the reply pipe was judged only at the
    whole attempt's deadline (no end of file ever comes). The command thread now sees the
    exit itself: with the watchdog switched off it still fails at once, long before the
    40 s deadline."""
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'exit-at-close-holding-pipe'),
                  seconds_left=40) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.backend._check_health = lambda: None
        started = time.monotonic()
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        assert time.monotonic() - started < 15
        assert native.backend.failure == 'RuntimeError'
        settle(job, native)
        assert not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_a_child_that_exits_when_told_to_close_without_replying_still_fails(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'exit-at-close')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        settle(job, native)
        assert not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_a_child_that_ends_at_close_while_a_descendant_holds_its_pipe_fails_at_once(service, tmp_path, monkeypatch):
    """No reply can come and the pipe never closes: the exit is judged at once, not left to
    the command thread to wait for the whole attempt's deadline (lab-44b review)."""
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'exit-at-close-holding-pipe'),
                  seconds_left=40) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        started = time.monotonic()
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        assert time.monotonic() - started < 15
        settle(job, native)
        assert not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
@pytest.mark.parametrize('variant', ['malformed-at-close', 'truncated-at-close'])
def test_a_bad_close_reply_then_an_exit_still_fails(service, tmp_path, monkeypatch, variant):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, variant)) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        settle(job, native)
        assert not job.child.successful and job.child.terminal['return_code'] == 0
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
@pytest.mark.parametrize('variant,code,order', [
    ('exit-7-after-reply', 7, 'unforced'), ('exit-7-after-reply', 7, 'exit seen first'),
    ('killed-after-reply', -9, 'unforced'), ('killed-after-reply', -9, 'exit seen first'),
    # A hanging child never exits by itself, so only teardown's kill ends it.
    ('hang-after-reply', -9, 'unforced')])
def test_a_child_that_replies_to_close_and_then_ends_badly_is_not_successful(service, tmp_path, monkeypatch,
                                                                              variant, code, order):
    """Found in the lab-44b review: the parent recorded the commands as completed from the
    close reply alone, the receipt also needs a zero exit, the two disagreed
    (invalid_qwen_custody_files) and custody was never confirmed. The supervisor's receipt
    is now the record: the parent withdraws a completion the receipt does not confirm, and
    the role settles as not successful. Both orders: the parent records the reply before
    the exit is seen, or the watchdog sees the exit first (forced by events)."""
    held = None
    if order == 'exit seen first':
        held = _hold_the_close_reply_until_the_watchdog_judges_the_exit(monkeypatch)
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, variant)) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        assert native.commands_completed and native.backend.failure is None
        if held is not None:
            assert held.judged.is_set() and held.failure_seen is None
        settle(job, native)
        assert job.child.terminal['return_code'] == code and not job.child.successful
        assert not native.commands_completed and native.output_sha256 is None
        receipt = json.loads((Path(native.files.path) / 'supervisor.json').read_bytes())
        assert receipt['return_code'] == code and receipt['commands_completed'] is False
        assert receipt['output_sha256'] is None
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_a_child_slow_to_exit_after_its_close_reply_is_given_time_to_end_normally(service, tmp_path,
                                                                                  monkeypatch):
    """A child that has replied to close may take a while to exit (its interpreter shutting
    down); under load the real one took up to 3.7 s. Teardown waits for it, within a bound,
    instead of killing it after 2 s and failing a good preparation."""
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'slow-exit-after-reply')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        grace = native.backend.finish.__globals__['EXIT_GRACE_SECONDS']
        assert grace > 3.0
        started = time.monotonic()
        settle(job, native)
        assert time.monotonic() - started < grace
        assert job.child.terminal['return_code'] == 0 and job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_a_child_that_never_exits_after_its_close_reply_is_killed_after_the_grace(service, tmp_path,
                                                                                  monkeypatch):
    """The grace is bounded: a child that replies to close and never exits is killed once it
    ends, its exit confirmed, and the role is not successful."""
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'hang-after-reply')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        grace = native.backend.finish.__globals__['EXIT_GRACE_SECONDS']
        reap = native.backend.finish.__globals__['REAP_SECONDS']
        started = time.monotonic()
        with pytest.raises(CleanupUnconfirmed):
            native.finish_after_launch()
        first = time.monotonic() - started
        assert grace <= first < grace + reap + 1.0
        settle(job, native)
        assert native.backend.reaped and job.child.terminal['return_code'] == -9
        assert not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_the_watchdog_still_judges_a_child_during_the_exit_grace(service, tmp_path, monkeypatch):
    """While teardown gives an acknowledged child time to exit, the watchdog keeps judging
    it (deadline, memory): teardown does not hold the lifecycle lock through the grace.
    Here the parent's memory runs short after the close reply: the watchdog kills the child
    at its next sample, long before the grace would have ended."""
    import psutil
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'hang-after-reply')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        grace = native.backend.finish.__globals__['EXIT_GRACE_SECONDS']
        monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=0))
        started = time.monotonic()
        settle(job, native)
        assert time.monotonic() - started < grace / 2
        assert native.backend.failure == 'RuntimeError'
        assert job.child.terminal['return_code'] == -9 and not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_the_watchdog_still_samples_the_childs_memory_during_the_exit_grace(service, tmp_path, monkeypatch):
    """The child's memory is sampled under the lifecycle lock, so this sample can only be
    taken if teardown lets go of the lock between its looks during the grace. Here the
    child's limit is lowered after the close reply: the sample ends it at once."""
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'hang-after-reply')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        backend = native.backend
        grace = backend.finish.__globals__['EXIT_GRACE_SECONDS']
        backend.policy = {**backend.policy, 'child_rss_bytes': 1}
        started = time.monotonic()
        settle(job, native)
        assert time.monotonic() - started < grace / 2
        assert backend.failure == 'RuntimeError'
        assert job.child.terminal['return_code'] == -9 and not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_a_receipt_that_cannot_be_read_after_teardown_leaves_no_work_descriptor_open(service, tmp_path,
                                                                                     monkeypatch):
    """The parent reads the supervisor's receipt after confirmed teardown (lab-44b). If that
    read fails the failure is sticky and the role stays retained, but the work files and the
    execution's pins are already closed: nothing of theirs is left open behind it."""
    service.expected_unsettled = True
    seen = {}
    # The retained role stops the job's own teardown; only what was seen inside counts.
    with pytest.raises(RuntimeError):
        with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'omit')) as job:
            native = process.open_preparation(job.child, job.execution, job.files)
            native.run()
            def unreadable():
                raise ValueError('invalid_qwen_supervisor_state')
            native.backend.receipt = unreadable
            try:
                while True:
                    try:
                        native.finish_after_launch()
                        break
                    except CleanupUnconfirmed:
                        if native.cleanup_failed:
                            raise
                        time.sleep(0.05)
            except ValueError as error:
                seen['error'] = str(error)
            seen.update(sticky=native.cleanup_failed, closed=native.closed,
                        settled=native.backend.process_settled(),
                        files=native.files.closed, pins=native.execution.pins.closed)
            try:
                job.composite.finish('failed')
            except CleanupUnconfirmed:
                seen['composite'] = 'unconfirmed'
    assert seen == dict(error='invalid_qwen_supervisor_state', sticky=True, closed=False, settled=True,
                        files=True, pins=True, composite='unconfirmed')


@needs_macos_sandbox
def test_the_deadline_still_ends_a_child_that_hangs_at_close(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'hang-at-close'),
                  seconds_left=3) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        started = time.monotonic()
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        assert time.monotonic() - started < 10
        settle(job, native)
        assert job.child.terminal['return_code'] == -9 and not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_whole_attempt_deadline_kills_the_owned_group(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'hang'), seconds_left=3) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        started = time.monotonic()
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        assert time.monotonic() - started < 10
        settle(job, native)
        assert job.child.terminal['return_code'] == -9
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_descendant_holding_the_inherited_lock_delays_settlement(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'grandchild')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        # Whether or not the watchdog happened to see this descendant, it is not
        # killed here: the inherited lock it holds (or, once seen, its being alive)
        # must delay settlement until it exits. It lives until the test releases
        # it, not for a fixed time a loaded computer could outrun.
        native.backend._kill_descendants = lambda: None
        native.run()
        with pytest.raises(CleanupUnconfirmed):
            native.finish_after_launch()
        assert not native.cleanup_failed and not native.settled()
        assert not native.backend.process_settled()
        release = Path(job.files.path) / 'cache' / 'release'
        release.write_bytes(b'')
        settle(job, native)
        assert job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_probe_without_refusals_fails_the_constructor_after_launch(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'bad-probe')) as job:
        with pytest.raises(ValueError):
            process.open_preparation(job.child, job.execution, job.files)
        native = job.child.native_owners[0]
        assert job.child.launch_attempted and native.backend.launch_state == 'launched'
        settle(job, native)
        assert not job.child.successful
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_memory_floor_refuses_before_the_marker_and_settles_without_launch(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, available=1024 ** 3) as job:
        with pytest.raises(RuntimeError, match='insufficient_parent_memory'):
            process.open_preparation(job.child, job.execution, job.files)
        native = job.child.native_owners[0]
        assert not job.child.launch_attempted and native.settled_without_launch()
        assert not (job.path / 'outside-sentinel').exists()
        job.child.finish_without_launch()
        assert job.child.terminal['outcome'] == 'registered_without_launch'
        job.composite.finish('failed')
        assert job.composite.settled()
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_popen_failure_after_the_marker_stays_unresolved(service, tmp_path, monkeypatch):
    service.expected_unsettled = True
    def refuse(*args, **kwargs):
        raise OSError('no process handle')
    monkeypatch.setattr(subprocess, 'Popen', refuse)
    with pytest.raises(RuntimeError):
        with admitted(service, tmp_path, monkeypatch) as job:
            with pytest.raises(OSError):
                process.open_preparation(job.child, job.execution, job.files)
            native = job.child.native_owners[0]
            assert native.backend.launch_state == 'unknown'
            with pytest.raises(RuntimeError):
                native.finish_after_launch()
            with pytest.raises(CleanupUnconfirmed):
                job.child.finish_after_exit()
            with pytest.raises(CleanupUnconfirmed):
                job.composite.finish('failed')
    from modellab.errors import LabError
    with pytest.raises(LabError):
        assert_jobs_settled(service.data_dir)


def test_entrypoint_refuses_to_run_unsandboxed(tmp_path):
    """The real entrypoint, started without the sandbox, reads nothing and exits 70."""
    outside = tmp_path / 'outside-sentinel'
    outside.write_bytes(b'unchanged')
    completed = subprocess.run([sys.executable, '-I', str(ROOT / 'examples/standard_tools/qwen_examples/entrypoint.py'), '0'],
                               cwd=tmp_path, env={'PATH': '/usr/bin:/bin'}, input=b'', capture_output=True, timeout=30)
    assert completed.returncode == 70 and completed.stdout == b''
    assert outside.read_bytes() == b'unchanged'


@needs_macos_sandbox
def test_deadline_passing_just_after_the_marker_still_settles(service, tmp_path, monkeypatch):
    """Review M1: nothing fallible runs between the durable marker and Popen.

    The whole-attempt deadline expiring right after the marker no longer
    strands a marker with no process: the child is started, the expired
    deadline fails its probe, the group is killed and the role settles.
    """
    from modellab.fine_tuning.qwen_custody import ChildOwner
    real_mark = ChildOwner.mark_launch_attempted
    def mark_then_expire(self, *args):
        real_mark(self, *args)
        object.__setattr__(self.parent.clock, 'started', time.monotonic() - 601)
    monkeypatch.setattr(ChildOwner, 'mark_launch_attempted', mark_then_expire)
    with admitted(service, tmp_path, monkeypatch) as job:
        with pytest.raises(Exception):
            process.open_preparation(job.child, job.execution, job.files)
        native = job.child.native_owners[0]
        assert native.backend.launch_state == 'launched'
        for _ in range(200):
            try:
                native.finish_after_launch()
                break
            except CleanupUnconfirmed:
                assert not native.cleanup_failed
                time.sleep(0.05)
        job.child.finish_after_exit()
        assert job.child.terminal['outcome'] == 'child_exited'
        # The expired clock refuses publication checks, not the failed terminal.
        job.composite.finish('failed')
        assert job.composite.settled()
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_marker_without_popen_settles_as_marked_without_popen(service, tmp_path, monkeypatch):
    """Review M1: a failure after the marker but before Popen is a known state."""
    from modellab.fine_tuning.qwen_custody import ChildOwner
    calls = []
    real_popen = subprocess.Popen
    def spy(*args, **kwargs):
        calls.append(args)
        return real_popen(*args, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', spy)
    real_mark = ChildOwner.mark_launch_attempted
    def mark_then_fail(self, *args):
        real_mark(self, *args)
        raise TimeoutError('arrived between the marker and Popen')
    monkeypatch.setattr(ChildOwner, 'mark_launch_attempted', mark_then_fail)
    with admitted(service, tmp_path, monkeypatch) as job:
        with pytest.raises(TimeoutError):
            process.open_preparation(job.child, job.execution, job.files)
        assert calls == []
        native = job.child.native_owners[0]
        assert job.child.launch_attempted and job.child.launch_durable
        assert native.backend.launch_state == 'none' and native.backend.popen_called is False
        native.finish_after_launch()
        job.child.finish_after_exit()
        terminal = job.child.terminal
        assert terminal['outcome'] == 'marked_without_popen' and terminal['return_code'] is None
        assert not job.child.successful
        receipt = json.loads((job.path / job.child.child['name'] / 'supervisor.json').read_bytes())
        assert receipt['launch_attempted'] is True and receipt['popen_called'] is False
        assert receipt['return_code'] is None and receipt['child_exit_confirmed'] is False
        assert not (job.path / 'outside-sentinel').exists()
        job.composite.finish('failed')
        assert job.composite.settled()
        result = read_ledger(job.path, job.binding.operation, require_admission=True)
        assert result['outcome'] == 'failed' and result['roles_settled'] == 1
    assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_popen_raising_after_the_marker_is_never_marked_without_popen(service, tmp_path, monkeypatch):
    """Review M1 (4): a Popen that itself raises stays unknown, fail closed."""
    service.expected_unsettled = True
    def refuse(*args, **kwargs):
        raise OSError('fork outcome unknown')
    monkeypatch.setattr(subprocess, 'Popen', refuse)
    with pytest.raises(RuntimeError):
        with admitted(service, tmp_path, monkeypatch) as job:
            with pytest.raises(OSError):
                process.open_preparation(job.child, job.execution, job.files)
            native = job.child.native_owners[0]
            assert native.backend.popen_called is True and native.backend.launch_state == 'unknown'
            with pytest.raises(RuntimeError, match='native_launch_unknown'):
                native.finish_after_launch()
            assert not (job.path / job.child.child['name'] / 'supervisor.json').exists()
    from modellab.errors import LabError
    with pytest.raises(LabError):
        assert_jobs_settled(service.data_dir)


@needs_macos_sandbox
def test_settled_real_child_is_archived_without_its_staged_copies(service, tmp_path, monkeypatch):
    """Review M2 and S7: a settled one-role preparation charged 29 guard
    entries for ever and kept the tokeniser copy, the staged rows and the
    child's cache. Archived, the guard charges nothing for it and the three
    folders are empty; the ledger still validates in the archive."""
    from modellab.fine_tuning import qwen_archive as archive
    from modellab.tuning import chat_ownership as co
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'omit')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        native.run()
        settle(job, native)
        child = job.child.child['name']
        assert os.listdir(job.path / child / 'model') and os.listdir(job.path / child / 'input')
        assert archive.archive_operation(service.data_dir, job.binding.operation['operation_id']) == 'composite'
        kept = service.data_dir / 'qwen-prepare-archive' / job.binding.operation['operation_id']
        for name in ('input', 'model', 'cache'):
            assert os.listdir(kept / child / name) == []
        assert set(os.listdir(kept / child / 'output')) == {'preparation.json', 'close.json'}
        assert {'startup.json', 'profile.sb', 'launch-plan.json', 'supervisor.json'} <= set(os.listdir(kept / child))
        result = read_ledger(kept, job.binding.operation, require_admission=True)
        assert result['outcome'] == 'failed' and result['roles_settled'] == 1
    seen = {}
    real = co._Budget
    class Counting(real):
        def __init__(self):
            super().__init__()
            seen['budget'] = self
    monkeypatch.setattr(co, '_Budget', Counting)
    assert_jobs_settled(service.data_dir)
    assert seen['budget'].entries == 0


def _stray(job, variant):
    import psutil
    path = Path(job.files.path) / 'cache' / (variant + '.pid')
    for _ in range(100):
        if path.is_file() and path.read_text():
            break
        time.sleep(0.02)
    pid = int(path.read_text())
    return psutil.Process(pid)


def _gone(process):
    import psutil
    try:
        return process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest.mark.parametrize('variant', ['linger', 'escape'])
@needs_macos_sandbox
def test_descendants_are_killed_before_the_child_is_collected(service, tmp_path, monkeypatch, variant):
    """Review S1: the watchdog collected the child's exit, so the group was
    never signalled. A grandchild that stays in the group without the lock, or
    one that leaves it with setsid() while the watchdog watches, is now killed
    before the child is collected and settlement waits until it has gone."""
    stray = None
    try:
        with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, variant)) as job:
            native = process.open_preparation(job.child, job.execution, job.files)
            native.run()
            stray = _stray(job, variant)
            assert not _gone(stray)
            settle(job, native)
            assert job.child.successful
            for _ in range(50):
                if _gone(stray):
                    break
                time.sleep(0.02)
            assert _gone(stray)
        assert_jobs_settled(service.data_dir)
    finally:
        if stray is not None and not _gone(stray):
            stray.kill()


@needs_macos_sandbox
def test_setsid_grandchild_no_sample_saw_is_killed_while_the_worker_lives(service, tmp_path, monkeypatch):
    """Review: descendants were recorded only by watchdog samples. A grandchild
    that left the group with setsid() and that no sample saw (sampling is
    switched off here to stand in for the gap between two samples) is still
    the worker's child while the worker lives, so teardown, which records
    descendants again on each pass of its wait, now finds and kills it. What
    can still escape: one created and detached after the last record, or one
    already re-parented because the worker exited first."""
    variant = 'escape-unsampled'
    stray = None
    try:
        with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, variant)) as job:
            native = process.open_preparation(job.child, job.execution, job.files)
            native.backend._check_health = lambda: None
            native.run()
            stray = _stray(job, variant)
            assert not _gone(stray) and stray.pid == os.getpgid(stray.pid)
            assert (stray.pid, stray.create_time()) not in native.backend.descendants
            settle(job, native)
            assert (stray.pid, stray.create_time()) in native.backend.descendants
            for _ in range(50):
                if _gone(stray):
                    break
                time.sleep(0.02)
            assert _gone(stray)
        assert_jobs_settled(service.data_dir)
    finally:
        if stray is not None and not _gone(stray):
            stray.kill()


@needs_macos_sandbox
def test_watchdog_does_not_collect_the_childs_exit(service, tmp_path, monkeypatch):
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'exit-early')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        with pytest.raises(ValueError, match='worker_failed'):
            native.run()
        time.sleep(0.4)
        # Several watchdog samples later the exit is still uncollected.
        assert native.backend.process.returncode is None and not native.backend.reaped
        settle(job, native)
        assert job.child.terminal['return_code'] == 3


@needs_macos_sandbox
def test_qwen_profile_refuses_exec_signals_and_writes_outside_its_folders(service, tmp_path, monkeypatch):
    """Review S4: the child could run any binary and signal other processes of
    the same user. The Qwen profile now allows exec of the pinned interpreter
    only, signals to the child itself only, and writes to job/output and
    job/cache only; it is passed inline, so no file is read at exec time."""
    with admitted(service, tmp_path, monkeypatch, entrypoint=harmless(tmp_path, 'boundary')) as job:
        native = process.open_preparation(job.child, job.execution, job.files)
        argv = native.backend.argv
        assert argv[1] == '-p' and argv[2] == native.backend.profile.decode()
        native.run()
        settle(job, native)
        assert job.child.successful
        found = json.loads((Path(job.files.path) / 'cache' / 'boundary.json').read_bytes())
        assert found['exec'] in (1, 13)
        assert found['signal_parent'] == 1 and found['signal_self'] == 0
        assert found['write_job'] in (1, 13) and found['write_cache'] == 0
        assert not (Path(job.files.path) / 'outside-write').exists()
    assert_jobs_settled(service.data_dir)
