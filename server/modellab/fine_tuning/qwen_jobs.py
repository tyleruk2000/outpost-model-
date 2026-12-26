"""Own-Qwen preparation job service (Patch A); not registered with the app.

Admission order, each step durable or owned before the next:

1. Hold a distinct non-heavy examples reader and derive the strict request.
2. Issue the scheduler's pending ticket, then keep a strong job entry.
3. Publish operation.json and queued.json together, then start the job thread
   through `catalogue.owner` so the host owns the thread until it returns.
4. On the thread: take the heavy prepare lease (the shared prior-job guard
   runs first), bind the operation, close the admission, then register the
   composite owner and run the supplied body inside it.
5. Settle: a composite must reach its durable terminal and confirmed closure;
   a failure before any composite publishes the scheduler's sealed witness.
   If cleanup cannot be confirmed the thread stays in a bounded-wait loop and
   keeps the lease, ticket, reader and host work; nothing is released early.

The body (the preparation coordinator) is supplied by the caller. This module
launches nothing itself and grants no permission beyond the reader it holds.
"""
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import re
import stat
import threading
from uuid import UUID, uuid4

from modellab.catalogue import owner as catalogue_owner
from . import qwen_admission as admission
from . import qwen_archive as archive
from . import qwen_constructor as contracts
from .qwen_custody import CleanupUnconfirmed, OwnerRegistry, PreparationClock, create_owner

IDENTITY = ('asset_revision', 'source_revision', 'runtime_revision', 'guard_revision')
STATES = frozenset(('queued', 'running', 'completed', 'failed', 'stopped', 'retained'))
MAX_JOBS = 64
# One lab process per data folder may prepare (fix check B): ``_LIVE`` below is
# per process, so without this another process's queued operation, staging
# folder or temporary record would look dead. Beside qwen-prepare-work, not in
# it, because the prior-job guard refuses unknown entries there.
LOCK_NAME = 'qwen-prepare-work.lock'
# Operations a job in this process may still run or settle. The archive sweep
# never moves one of these, nor any queued operation; settled ones may be moved.
_LIVE_LOCK = threading.Lock()
_LIVE = set()


def live_operations():
    with _LIVE_LOCK:
        return frozenset(_LIVE)


def _forget(operation_id):
    with _LIVE_LOCK:
        _LIVE.discard(operation_id)


def _require(condition):
    if not condition:
        raise ValueError('invalid_qwen_preparation_job')


def failure_code(error):
    """A failure's code when its message is one (``insufficient_parent_memory``), else ``unexplained``.

    The lab's own refusals are raised with snake_case codes; any other message is
    dropped, because it could repeat text from the person's examples.
    """
    from modellab.errors import LabError
    if isinstance(error, LabError):
        # The lab's own refusals with a fixed code (``training_busy``); never the person's text.
        return error.code if re.fullmatch('[a-z][a-z0-9_]{2,63}', error.code) else 'unexplained'
    message = str(error)
    return message if re.fullmatch('[a-z][a-z0-9_]{2,63}', message) else 'unexplained'


class PreparationFolderBusy(RuntimeError):
    """Another holder has, or this service no longer has, the preparation folder lock."""


def _take_folder_lock(data_dir, name=LOCK_NAME):
    """Exclusive, non-blocking flock on data_dir/qwen-prepare-work.lock.

    Returns (fd, identity). The lock lasts as long as the descriptor; a process
    that exits releases it. Close-on-exec, so no launched child inherits it.
    """
    path = Path(os.path.realpath(data_dir)) / name
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    try:
        node = os.fstat(fd)
        _require(stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and node.st_uid == os.getuid()
                 and stat.S_IMODE(node.st_mode) == 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PreparationFolderBusy(
                'Another Model lab process is using this data folder for own-example Qwen preparation. '
                'Stop the other lab, then start this one again.') from None
    except BaseException:
        os.close(fd)
        raise
    return fd, (path, node.st_dev, node.st_ino)


class PreparationJob:
    """One admitted operation. Status fields carry identities only, never text."""
    def __init__(self, service, operation_id):
        self.service = service
        self.operation_id = operation_id
        self.job_id = 'job_' + uuid4().hex
        self.reader_operation_id = str(uuid4())
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.state = 'queued'
        self.outcome = None
        self.preparation_revision = None
        # Why the body failed, as a code only (never a message: it could carry text).
        self.failure_code = None
        self.stack = ExitStack()
        self.ticket = None
        self.operation = None
        self.thread = None
        self.composite = None
        self.admission = None
        self.binding = None
        self.retained = False
        # Training only: what the request names (the preparation), each
        # update's numbers as they arrive, and a graceful stop request.
        self.context = None
        self.progress = []
        self.stop_requested = threading.Event()

    def check_stop(self):
        if self.cancelled.is_set():
            raise InterruptedError('Preparation stopped')

    def cancel(self):
        self.cancelled.set()

    def request_stop(self):
        """Training: finish after the current update, keeping the saves made so far.
        A job that has not started yet is cancelled instead."""
        self.stop_requested.set()
        if self.state == 'queued':
            self.cancelled.set()

    def status(self):
        return dict(operation_id=self.operation_id, job_id=self.job_id, state=self.state,
                    outcome=self.outcome, preparation_revision=self.preparation_revision,
                    failure_code=self.failure_code)


class PreparationJobs:
    """Explicit own-Qwen preparation jobs on the shared TrainingWorker.

    ``identity`` holds the checked execution revisions frozen by the caller's
    acceptance (asset, source, runtime, guard). ``body(job, composite)`` runs on
    the admitted thread inside the registered composite and returns
    ``(outcome, preparation_revision)``; any exception records failed (or
    stopped after cancellation).
    """
    def __init__(self, worker, examples, *, identity, body, host=None, retry_seconds=1.0,
                 kind=contracts.KIND, request_inputs=None, clock_seconds=600):
        """``kind`` is an operation kind in ``qwen_constructor.KINDS``. A kind
        other than preparation supplies ``request_inputs(owned, operation_id)``,
        which derives its role inputs from held files; the binding calls it
        again at every check."""
        from modellab.training.worker import TrainingWorker
        from .qwen_data import ExamplesService
        _require(type(worker) is TrainingWorker and type(examples) is ExamplesService and examples.worker is worker)
        _require(type(identity) is dict and set(identity) == set(IDENTITY)
                 and all(type(v) is str and re.fullmatch('[0-9a-f]{64}', v) for v in identity.values()))
        _require(callable(body) and kind in contracts.KINDS and type(clock_seconds) is int
                 and 0 < clock_seconds <= 1800
                 and (request_inputs is None if kind == contracts.KIND else callable(request_inputs)))
        self.kind = kind
        self.spec = contracts.KINDS[kind]
        self.root = self.spec['root']
        self.request_inputs = request_inputs
        self.clock_seconds = clock_seconds
        self.worker = worker
        self.examples = examples
        self.identity = dict(identity)
        self.body = body
        self.host = host
        self.retry_seconds = retry_seconds
        self.registry = OwnerRegistry()
        self.jobs = {}
        self._lock = threading.Lock()
        self._closing = False
        # Before anything reads or changes qwen-prepare-work; refused services
        # reconcile and sweep nothing.
        self._folder_fd, self._folder_identity = _take_folder_lock(worker.data_dir, self.root + '.lock')
        self._archive_unconfirmed = False
        self.reconcile()
        self.archive_dead_queued()

    def _require_folder(self):
        """Still this process's lock, on the same file the path names."""
        with self._lock:
            fd = self._folder_fd
            if fd is None:
                raise PreparationFolderBusy('The own-example Qwen preparation folder lock is released')
            path, device, inode = self._folder_identity
            try:
                held = os.fstat(fd)
                named = os.stat(str(path), follow_symlinks=False)
            except OSError:
                held = named = None
            if held is None or (held.st_dev, held.st_ino) != (device, inode) \
                    or (named.st_dev, named.st_ino) != (device, inode):
                raise PreparationFolderBusy('The own-example Qwen preparation folder lock file was replaced')

    def reconcile(self):
        """Clear crash debris that provably never had an owner (see qwen_archive).

        Runs when the service starts and before each admission, so debris that
        would make the prior-job guard refuse every heavy lease is resolved
        first. Anything it cannot prove stays refused. Nothing runs unless this
        service still holds the folder lock.
        """
        try:
            self._require_folder()
            return archive.reconcile(self.worker, self.root)
        except Exception:
            return None

    def archive_dead_queued(self):
        """At start, holding the folder lock: archive queued operations whose job
        died (with an earlier process, or before taking its lease), so they stop
        using the shared guard's entry budget. See qwen_archive.archive_dead_queued.
        An unconfirmed move stops admission in this service."""
        try:
            return archive.archive_dead_queued(self.worker, live=lambda: live_operations(),
                                               require_lock=self._require_folder, root=self.root)
        except archive.ArchiveUnconfirmed:
            self._archive_unconfirmed = True
            return None
        except Exception:
            return None

    def submit(self, *, examples_id, examples_revision, confirm_private, operation_id, context=None):
        """Admit one preparation; returns its job once the thread has started."""
        _require(type(operation_id) is str and str(UUID(operation_id)) == operation_id)
        _require(type(confirm_private) is bool)
        with self._lock:
            _require(not self._closing)
        if self._archive_unconfirmed:
            raise RuntimeError('An own-example Qwen preparation archive move is unconfirmed. '
                               'Stop the lab and check qwen-prepare-archive by hand.')
        self._require_folder()
        self.reconcile()

        job = PreparationJob(self, operation_id)
        job.context = context
        with self._lock:
            _require(not self._closing and operation_id not in self.jobs and len(self.jobs) < MAX_JOBS)
            # Strong entry before any persistence or dispatch.
            self.jobs[operation_id] = job
            with _LIVE_LOCK:
                _require(operation_id not in _LIVE)
                _LIVE.add(operation_id)
        ticket = None
        try:
            owned = job.stack.enter_context(self.examples.read(
                examples_id, examples_revision, confirm_private=confirm_private,
                operation_id=job.reader_operation_id, check_stop=job.check_stop))
            info = owned.info
            request = dict(version=1, kind=self.kind, operation_id=operation_id,
                           reader_operation_id=job.reader_operation_id, job_id=job.job_id,
                           examples_id=info.examples_id, examples_revision=info.revision,
                           permission_revision=info.permission_revision,
                           effective_private=info.effective_private, **self.identity,
                           expected_roles=list(self.spec['roles']),
                           inputs=(contracts.input_bindings(owned, operation_id) if self.request_inputs is None
                                   else self.request_inputs(owned, operation_id, context)))
            revision = contracts.request_revision(request)
            ticket = self.worker.pending_job_custody(operation_id=operation_id, kind=self.spec['ticket'],
                                                     job_id=job.job_id, request_digest=revision)
            job.ticket = ticket
            job.operation = contracts.validate_operation(
                {**request, 'request_revision': revision, 'generation': ticket.generation})
            admission.publish_operation(self.worker.data_dir, job.operation)
            job.thread = threading.Thread(target=self._run, args=(job, owned), daemon=True,
                                          name='qwen-examples-' + self.spec['ticket'] + '-' + operation_id[:8])
            catalogue_owner.start_thread(job.thread, host=self.host)
            return job
        except BaseException:
            if job.thread is None or job.thread.ident is None:
                self._abandon_before_dispatch(job, ticket)
            raise

    def _abandon_before_dispatch(self, job, ticket):
        # Nothing ran: no lease was ever attached, so the sealed ticket can retire.
        # A published queued operation stays; it is a permitted no-owner state.
        try:
            if ticket is not None:
                ticket.seal_no_native()
                ticket.finish()
        finally:
            try:
                job.stack.close()
            finally:
                job.state = 'failed'
                job.outcome = 'failed'
                _forget(job.operation_id)
                job.done.set()

    def _run(self, job, owned):
        try:
            self._admitted(job, owned)
        finally:
            try:
                if job.ticket is not None and not job.retained:
                    job.ticket.seal_no_native()
                    job.ticket.finish()
            finally:
                try:
                    if not job.retained:
                        job.stack.close()
                finally:
                    if not job.retained:
                        _forget(job.operation_id)
                    job.done.set()

    def _admitted(self, job, owned):
        try:
            context = self.worker.auxiliary_job(operation_id=job.operation_id, kind=self.spec['ticket'],
                                                check_stop=job.check_stop)
            lease = context.__enter__()
        except BaseException as error:
            # The lease never yielded (guard refusal, busy slot, cancellation):
            # no owner can exist and the queued records remain a permitted state.
            job.state = job.outcome = 'stopped' if job.cancelled.is_set() else 'failed'
            job.failure_code = failure_code(error)
            return
        job.state = 'running'
        try:
            self._with_lease(job, owned, lease)
        except BaseException:
            if job.state == 'running':
                job.state = job.outcome = 'stopped' if job.cancelled.is_set() else 'failed'
        if job.retained or not lease._confirmed:
            # Keep the lease, ticket, reader and host work: never leave.
            job.retained = True
            self._retain(job)
        try:
            context.__exit__(None, None, None)
        except BaseException:
            # The release outcome is unknown (the lease may still be held):
            # keep the ticket, reader and thread exactly as for any other
            # unconfirmed cleanup, rather than finishing the ticket.
            job.retained = True
            self._retain(job)

    def _with_lease(self, job, owned, lease):
        clock = PreparationClock(seconds=self.clock_seconds)
        self._sweep(job)
        try:
            inputs = None
            if self.request_inputs is not None:
                operation_id, context = job.operation_id, job.context
                inputs = lambda: self.request_inputs(owned, operation_id, context)
            job.binding = contracts.OperationBinding(lease, owned, job.operation, inputs)
            job.admission = admission.close_admission(job.binding)
        except BaseException:
            self._settle_without_composite(job, lease)
            raise
        try:
            job.composite = create_owner(job.binding, self.registry, clock)
        except CleanupUnconfirmed:
            job.retained = True
            raise
        except BaseException:
            composite = self.registry.get(job.operation_id)
            if composite is None:
                self._settle_without_composite(job, lease)
                raise
            # create_owner settled its own registration-failure record.
            job.composite = composite
            self._finish(job, 'failed', None)
            raise
        try:
            outcome, revision = self.body(job, job.composite)
            _require(outcome in ('completed', 'failed', 'stopped'))
        except BaseException as error:
            outcome, revision = 'failed', None
            job.failure_code = failure_code(error)
        if job.cancelled.is_set() and outcome == 'failed':
            outcome = 'stopped'
        self._finish(job, outcome, revision)

    def _settle_without_composite(self, job, lease):
        """Failure before any composite: the sealed ticket proves no owner."""
        try:
            if job.admission is not None:
                admission.retire_admission(job.admission)
            witness = job.ticket.seal_no_native()
            _require(witness is not None)
            if job.binding is not None:
                # Queued-only needs nothing; a closed admission gets the receipt.
                admission.publish_no_composite(job.binding, witness)
            # This thread was the operation's only runner: queued or settled
            # without a composite, it leaves the guard's walk.
            self._archive(job, allow_queued=True)
            lease.confirm_teardown()
        except BaseException:
            job.retained = True
            raise
        job.state = job.outcome = 'stopped' if job.cancelled.is_set() else 'failed'

    def _finish(self, job, outcome, revision):
        composite = job.composite
        if outcome == 'completed' and revision is None:
            outcome = 'failed'
        while True:
            try:
                composite.finish(outcome, revision if outcome == 'completed' else None)
                break
            except CleanupUnconfirmed:
                if composite.cleanup_failed:
                    job.retained = True
                    raise
                # A child may still be settling: keep everything and try again.
                job.state = 'retained'
                threading.Event().wait(self.retry_seconds)
            except BaseException:
                if outcome == 'completed' and not composite.cleanup_failed:
                    # The completed join was refused before any terminal write.
                    outcome = 'stopped' if job.cancelled.is_set() else 'failed'
                    continue
                job.retained = True
                raise
        try:
            if job.admission is not None:
                admission.retire_admission(job.admission)
            self.registry.retire(composite)
            self._archive(job)
            job.binding.lease.confirm_teardown()
        except BaseException:
            job.retained = True
            raise
        job.state = job.outcome = outcome
        job.preparation_revision = revision if outcome == 'completed' else None

    def _sweep(self, job):
        """Under the heavy lease: archive earlier settled operations (never queued ones)."""
        self._require_folder()
        try:
            archive.sweep(self.worker.data_dir, live=live_operations() | {job.operation_id}, root=self.root)
        except archive.ArchiveUnconfirmed:
            job.retained = True
            raise

    def _archive(self, job, *, allow_queued=False):
        """Move this settled operation out of the guard's walk (best effort).

        If the move is refused the operation stays settled where it is and the
        next job's sweep tries again; only an unconfirmed move keeps the lease.
        """
        try:
            archive.archive_operation(self.worker.data_dir, job.operation_id, allow_queued=allow_queued,
                                      root=self.root)
        except archive.ArchiveUnconfirmed:
            job.retained = True
            raise
        except Exception:
            pass

    def _retain(self, job):
        """Unconfirmed cleanup: never return and never release what is held."""
        job.state = 'retained'
        pause = threading.Event()
        while True:
            pause.wait(self.retry_seconds)

    def get(self, operation_id):
        with self._lock:
            job = self.jobs.get(operation_id)
        _require(job is not None)
        return job.status()

    def cancel(self, operation_id):
        with self._lock:
            job = self.jobs.get(operation_id)
        _require(job is not None)
        job.cancel()

    def close(self, timeout=5.0):
        """Stop admitting, cancel every job and wait; retained jobs are reported."""
        with self._lock:
            self._closing = True
            jobs = list(self.jobs.values())
        for job in jobs:
            job.cancel()
        for job in jobs:
            if not job.done.wait(timeout):
                # A retained job still uses the folder: keep the lock with it.
                raise RuntimeError('Own-Qwen preparation custody remains retained')
            if job.retained:
                raise RuntimeError('Own-Qwen preparation custody remains retained')
        with self._lock:
            fd, self._folder_fd = self._folder_fd, None
        if fd is not None:
            os.close(fd)
