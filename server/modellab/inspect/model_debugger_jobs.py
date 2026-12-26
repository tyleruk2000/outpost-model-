"""One per-app capture slot, with exclusive reauthorisation and consume-once claim."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from secrets import compare_digest, token_urlsafe
from threading import Event, Lock, Thread, Timer
from time import monotonic
from typing import Protocol

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.inspect.model_debugger_frames import MAX_RECORD_BYTES, CapturedStep, checksum
from modellab.inspect.model_debugger_job_types import (
    CaptureProblem, CaptureStart, CaptureStatus, CaptureTicket, Phase, WorkerPhase,
)
from modellab.inspect.model_debugger_protocol import failure

READY_TTL_SECONDS = 120
# The whole capture's time, apart from the child's start (see `_StopCheck`), which has its
# own limit of `model_debugger_process.STARTUP_SECONDS`.
CAPTURE_DEADLINE_SECONDS = 45
SHUTDOWN_SECONDS = 2


@dataclass(frozen=True)
class CompletedCapture:
    capture: CapturedStep
    check_claim: Callable[[], None]
    protect_claim: Callable[[], AbstractContextManager] = nullcontext


type Producer = Callable[[CaptureStart, "StopCheck", Callable[[WorkerPhase], None]], CompletedCapture]
type Admission = Callable[[], AbstractContextManager[Producer]]


@dataclass
class _Job:
    request: CaptureStart
    token: str
    deadline: float
    stop: Event = field(default_factory=Event)
    phase: Phase = "preparing"
    active: bool = True
    claiming: bool = False
    revoked: bool = False
    result: CompletedCapture | None = None
    problem: CaptureProblem | None = None
    worker: Thread | None = None
    expiry: Timer | None = None
    expires_at: float | None = None

    @property
    def occupied(self) -> bool:
        return self.active or self.claiming

    def status(self) -> CaptureStatus:
        phase = "verifying" if self.claiming and self.phase == "ready" else self.phase
        return CaptureStatus(token=self.token, phase=phase, error=self.problem)


class StopCheck(Protocol):
    def __call__(self) -> None: ...

    def child_start(self) -> AbstractContextManager[Callable[[], None]]: ...


class _StopCheck:
    """The job's stop check: a cancel, or the job's deadline passing, raises.

    The capture child's start (Python and PyTorch importing) is not the capture's work
    (lab-016). Inside `child_start` only a cancel is checked; calling the callable it gives
    (when the child is ready) moves the deadline on by the time the start took. The child's
    start has its own limit in the exchange (`model_debugger_process.STARTUP_SECONDS`), and
    leaving without the child ready ends the exemption with the deadline unchanged.
    Only the job's worker thread calls it.
    """

    def __init__(self, job: _Job):
        self._job = job
        self._starting = False

    def __call__(self) -> None:
        if self._job.stop.is_set():
            raise LabError("debugger_cancelled", "The training capture was cancelled.", status=409)
        if not self._starting and monotonic() >= self._job.deadline:
            raise failure("debugger_timeout")

    @contextmanager
    def child_start(self) -> Iterator[Callable[[], None]]:
        asked = monotonic()
        self._starting = True

        def child_ready() -> None:
            if self._starting:
                self._job.deadline += monotonic() - asked
                self._starting = False

        try:
            yield child_ready
        finally:
            self._starting = False


def _busy() -> LabError:
    return LabError("debugger_busy", "A training capture is still working.",
                    "Wait for the current capture to settle, or stop that capture.", status=409)


def _unavailable() -> LabError:
    return LabError("debugger_job_unavailable", "This training capture is no longer available.",
                    "Start a new capture from the selected saved step.", status=404)


def _problem(error: Exception) -> CaptureProblem:
    """Use the same public diagnostics during preparation and a delayed claim."""
    if not isinstance(error, LabError):
        error = failure("debugger_failed")
    code = error.code
    # Shared readers can name a private host path, location or document.
    if code == "run_unreadable":
        return CaptureProblem(code=code, message="This run's saved record is unreadable.",
                              hint="Choose another run or restore its original record.")
    if code in {"archive_files", "location_offline", "location_record_damaged", "location_write_failed"}:
        return CaptureProblem(code=code, message="The recorded storage location could not be read safely.",
                              hint="Reconnect the original location and check its saved files.")
    if code in {"source_changed", "source_offline", "source_missing", "bad_source_folder"}:
        return CaptureProblem(code=code, message="The original training data are unavailable or have changed.",
                              hint="Reconnect the recorded storage or choose another saved step.")
    if code == "dataset_not_ready":
        return CaptureProblem(code=code, message="The training dataset is unavailable for this capture.",
                              hint="Wait for the dataset to be ready or choose another saved step.")
    return CaptureProblem(code=code, message=error.message, hint=error.hint)


class CaptureJobs:
    """The admission callback acquires only a thread-neutral, nonblocking slot.

    Its producer runs off the request thread and rechecks source/privacy before
    returning. Its completed claim callback may retain only the lightweight
    private identity required to check the source again.
    """

    def __init__(self, admit: Admission, *, ttl: float = READY_TTL_SECONDS,
                 deadline: float = CAPTURE_DEADLINE_SECONDS):
        self._admit = admit
        self._host = catalogue_owner.current()
        self._ttl = ttl
        self._deadline = deadline
        self._closed = False
        self._lock = Lock()
        self._job: _Job | None = None

    @property
    def occupied(self) -> bool:
        with self._lock:
            return bool(self._job and self._job.occupied)

    def start(self, request: CaptureStart) -> CaptureStatus:
        with self._lock:
            prior = self._job
            if self._closed:
                raise _unavailable()
            if prior and prior.occupied:
                raise _busy()
            with ExitStack() as entering:
                produce = entering.enter_context(self._admit())
                lease = entering.pop_all()
                job = _Job(request, token_urlsafe(24), monotonic() + self._deadline)
                worker = Thread(target=self._run, args=(job, produce, lease), name="saved-training-capture", daemon=True)
                self._job = job
                job.worker = worker
                try:
                    catalogue_owner.start_thread(worker, host=self._host or catalogue_owner.current())
                except (RuntimeError, LabError) as error:
                    self._job = prior
                    lease.close()
                    raise failure("debugger_failed") from error
                if prior:
                    self._retire(prior)
                return job.status()

    def _run(self, job: _Job, produce: Producer, lease: ExitStack) -> None:
        check_stop = _StopCheck(job)

        def phase(value: WorkerPhase) -> None:
            with self._lock:
                check_stop()
                job.phase = value

        result = None
        problem = None
        try:
            with lease:
                check_stop()
                result = produce(job.request, check_stop, phase)
                record = result.capture.record
                pinned = job.request.source
                if (record.source.run_id != pinned.run_id or record.source.step != pinned.step
                        or record.source.revision != pinned.expected_revision or record.probe != job.request.probe
                        or record.chosen_window != getattr(job.request, "chosen_window", None)
                        or (job.request.include_arithmetic and record.arithmetic is None)
                        or result.capture.checksum != checksum(record)
                        or len(result.capture.model_dump_json().encode("utf-8")) > MAX_RECORD_BYTES):
                    raise failure("debugger_failed")
                check_stop()
        except Exception as error:
            problem = _problem(error)
        with self._lock:
            job.active = False
            job.worker = None
            if job.revoked:
                self._retire(job)
            else:
                # The same lock adjudicates cancellation and ready publication.
                if job.stop.is_set():
                    job.phase = "cancelled"
                elif problem is not None:
                    job.phase, job.problem = "failed", problem
                else:
                    job.phase, job.result = "ready", result
                self._schedule_expiry(job)

    def status(self, ticket: CaptureTicket) -> CaptureStatus:
        with self._lock:
            job = self._matching(ticket)
            if job.phase != "ready" or job.claiming:
                return job.status()
            result = job.result
            assert result is not None
            job.claiming = True

        with ExitStack() as held:
            problem = None
            try:
                held.enter_context(result.protect_claim())
                result.check_claim()
            except Exception as error:
                problem = _problem(error)
            finally:
                with self._lock:
                    job.claiming = False
                    # If cancellation/revocation won while the identity was being
                    # checked, the ready record was already cleared under this lock.
                    if job.revoked or self._expired(job):
                        self._retire(job)
                        raise _unavailable()
                    if job.stop.is_set():
                        status = job.status()
                    elif problem is not None:
                        job.phase, job.problem, job.result = "failed", problem, None
                        status = job.status()
                    else:
                        self._retire(job)
                        status = CaptureStatus(token=job.token, phase="ready", capture=result.capture)
            return status

    def cancel(self, ticket: CaptureTicket) -> CaptureStatus:
        with self._lock:
            job = self._matching(ticket)
            job.stop.set()
            job.phase, job.result, job.problem = "cancelled", None, None
            self._schedule_expiry(job)
            return job.status()

    def _matching(self, ticket: CaptureTicket) -> _Job:
        job = self._job
        if (self._closed or job is None or job.revoked or not compare_digest(job.token, ticket.token)
                or job.request.source != ticket.source):
            raise _unavailable()
        if self._expired(job):
            self._retire(job)
            raise _unavailable()
        return job

    @staticmethod
    def _expired(job: _Job) -> bool:
        return job.expires_at is not None and monotonic() >= job.expires_at

    def _schedule_expiry(self, job: _Job) -> None:
        if job.expiry is None:
            job.expires_at = monotonic() + self._ttl
            timer = Timer(self._ttl, self._expire, args=(job,))
            timer.daemon = True
            job.expiry = timer
            timer.start()

    def _expire(self, job: _Job) -> None:
        with self._lock:
            self._retire(job)

    def _retire(self, job: _Job) -> None:
        job.revoked = True
        job.stop.set()
        job.result = job.problem = None
        if job.expiry is not None:
            job.expiry.cancel()
            job.expiry = None
        if self._job is job and not job.occupied:
            self._job = None

    def revoke_run(self, run_id: str) -> None:
        with self._lock:
            if self._job and self._job.request.source.run_id == run_id:
                self._retire(self._job)

    def revoke_all(self) -> bool:
        """Revoke capabilities and report whether the worker/claim has already settled."""
        with self._lock:
            if self._job:
                self._retire(self._job)
            return self._job is None

    def shutdown(self, *, timeout: float = SHUTDOWN_SECONDS) -> bool:
        with self._lock:
            self._closed = True
            worker = self._job.worker if self._job else None
            if self._job:
                self._retire(self._job)
        if worker is not None:
            worker.join(timeout)
        return not self.occupied
