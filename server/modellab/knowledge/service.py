"""Single knowledge-base work lease and cancellation-aware publication."""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from modellab import retention_host
from modellab.datasets.store import using_dataset
from modellab.errors import LabError

from . import limits, source
from .store import COLLECTIONS, KnowledgeStore
from .types import Collection, Evidence, JobStatus, PrepareRequest, PreviewRequest, WorkError, WorkKind

logger = logging.getLogger(__name__)
_OUTPUT = {"prepare": "snapshots", "search": "searches", "compare": "comparisons"}
_STAGES = {"prepare": "reading_source", "search": "reading_snapshot", "compare": "checking_model"}
_TASK_TITLES = {"prepare": "Preparing knowledge-base documents", "search": "Finding passages", "compare": "Comparing answers"}


class WorkStopped(Exception):
    """Cooperative stop signal for a knowledge worker."""


def _now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _busy():
    return LabError("knowledge_busy", "The knowledge-base lab is already doing work.",
                    "Wait for the current operation to finish or stop it and try again.", 409)


def _work_missing():
    return LabError("knowledge_work_missing", "This knowledge-base operation could not be found.",
                    "Start a new operation or reopen its saved evidence.", 404)


def _failure():
    return LabError("knowledge_work_failed", "The knowledge-base operation could not finish.",
                    "Review the selected inputs and try again.", 500)


def _deadline():
    return LabError("knowledge_work_deadline", "The knowledge-base operation exceeded its 180-second limit.",
                    "Use a smaller dataset, fewer passages or a shorter output allowance.", 503)


@dataclass
class _Job:
    status: JobStatus
    deadline: float
    event: threading.Event = field(default_factory=threading.Event)
    callbacks: dict[object, Callable[[], None]] = field(default_factory=dict)
    thread: threading.Thread | None = None
    recovery_id: str | None = None

    def update(self, **fields):
        self.status = self.status.model_copy(update=fields)
        return self.status


class JobControl:
    """Keep worker resources scoped to the job, including through publication."""

    def __init__(self, service, job, resources):
        self._service, self._job, self._resources = service, job, resources
        self.deadline = job.deadline

    @property
    def stopped(self) -> bool:
        return self._job.event.is_set()

    def check_stop(self) -> None:
        if self.stopped:
            raise WorkStopped()
        if time.monotonic() > self.deadline:
            raise _deadline()

    def progress(self, stage: str, done: int | None = None, total: int | None = None) -> None:
        self.check_stop()
        with self._service._lock:
            if not self.stopped:
                self._job.update(stage=stage, done=done, total=total)

    def recovery_record(self, identifier):
        self._job.recovery_id = identifier

    def enter_context(self, context):
        return self._resources.enter_context(context)

    def on_stop(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register quick interruption of a blocking provider read; return its unregister action."""
        key = object()
        with self._service._lock:
            stopped = self.stopped
            if not stopped:
                self._job.callbacks[key] = callback
        if stopped:
            with suppress(Exception):
                callback()

        def unregister():
            with self._service._lock:
                self._job.callbacks.pop(key, None)

        return unregister


class KnowledgeService:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).resolve()
        self._host = retention_host.current()
        self.store = KnowledgeStore(self.data_dir)
        self.store.recover()
        self._lock = threading.Condition()
        self._closing = threading.Event()
        self._jobs: OrderedDict[str, _Job] = OrderedDict()
        self._active: _Job | None = None
        self._previewing = False

    def busy(self) -> bool:
        with self._lock:
            return self._previewing or self._active is not None and self._active.thread.is_alive()

    def _require_idle(self):
        if self._closing.is_set() or self.busy():
            raise _busy()

    def catalogue(self, *, snapshot_after=None, search_after=None, comparison_after=None, limit=20) -> dict:
        pages = {name: self.store.catalogue(name, after, limit) for name, after in
                 zip(COLLECTIONS, (snapshot_after, search_after, comparison_after), strict=True)}
        return {**pages, "limits": limits.LIMITS.copy()}

    def _source_lease(self, dataset_id):
        # The selected prepared splits are themselves the source. A historic
        # linked original is display provenance rather than a read dependency.
        return using_dataset(self.data_dir, dataset_id, max_metadata_bytes=limits.MAX_METADATA_BYTES, verify_linked=False)

    def inspect(self, work):
        """Reserve the lease for a bounded, read-only preview without publishing a record."""
        with self._lock:
            self._require_idle()
            self._previewing = True

        def check_stop():
            if self._closing.is_set():
                raise _busy()

        try:
            check_stop()
            result = work(check_stop)
            check_stop()
            return result
        finally:
            with self._lock:
                self._previewing = False
                self._lock.notify_all()

    def preview(self, selection: PreviewRequest):
        def read(check_stop):
            with self._source_lease(selection.dataset_id):
                return source.read_snapshot(self.data_dir, selection, check_stop=check_stop)

        return self.inspect(read)

    def prepare(self, selection: PrepareRequest) -> JobStatus:
        def build(control):
            control.enter_context(self._source_lease(selection.dataset_id))
            snapshot = source.read_snapshot(self.data_dir, selection, check_stop=control.check_stop)
            if snapshot.digest != selection.expected_digest:
                raise LabError("knowledge_preview_changed", "The saved source or chunk settings changed after the preview.",
                               "Preview the selected dataset again before saving.", 409)
            control.progress("saving_snapshot", snapshot.totals.chunks, snapshot.totals.chunks)
            return snapshot

        return self.submit("prepare", build)

    def submit(self, kind: WorkKind, work: Callable[[JobControl], Evidence], *,
               cancelled: Callable[[Evidence], Evidence] | None = None,
               expired: Callable[[Evidence], Evidence] | None = None) -> JobStatus:
        with self._lock:
            self._require_idle()
            identifier = uuid4().hex
            initial = JobStatus(id=identifier, kind=kind, state="running", stage=_STAGES[kind], started_at=_now())
            job = _Job(initial, time.monotonic() + limits.EXPERIMENT_SECONDS)
            job.thread = threading.Thread(
                target=self._run, args=(job, work, cancelled, expired), name=f"knowledge-{kind}-{identifier}",
                daemon=True,
            )
            self._jobs[identifier] = self._active = job
            try:
                retention_host.start_thread(job.thread, host=self._host or retention_host.current())
            except (RuntimeError, LabError):
                self._active = None
                del self._jobs[identifier]
                raise _failure() from None
            if len(self._jobs) > limits.MAX_RETAINED_JOBS:
                self._jobs.popitem(last=False)
            return initial

    def _run(self, job, work, cancelled, expired):
        collection = _OUTPUT[job.status.kind]
        try:
            with ExitStack() as resources:
                control = JobControl(self, job, resources)
                result = work(control)
                if result.collection != collection:
                    raise _failure()
                publication_retries = 1
                while True:
                    state = getattr(result, "state", "complete")
                    try:
                        outcome = self._publish(job, collection, result, state)
                    except (LabError, OSError):
                        if collection != "comparisons" or publication_retries == 0:
                            raise
                        # Keep the observed output and resource lease. Retrying a
                        # write must never repeat inference or replace it with the
                        # empty pre-generation crash journal after a transient fault.
                        publication_retries -= 1
                        if job.event.is_set() and cancelled is not None:
                            result = cancelled(result)
                        elif state == "complete" and time.monotonic() > job.deadline and expired is not None:
                            result = expired(result)
                        continue
                    if outcome == "published":
                        break
                    callback = cancelled if outcome == "cancelled" else expired
                    if collection != "comparisons" or callback is None:
                        if outcome == "expired":
                            raise _deadline()
                        raise WorkStopped()
                    result = callback(result)
                    expected = "cancelled" if outcome == "cancelled" else "failed"
                    if result.collection != collection or result.state != expected:
                        raise _failure()
        except WorkStopped:
            self._finish_without_result(job, None)
        except LabError as error:
            self._finish_without_result(job, error)
        except Exception as error:
            # Worker errors can carry private input in request validation or a
            # provider exception. Log only the exception class.
            logger.warning("Knowledge work failed (%s)", type(error).__name__)
            self._finish_without_result(job, _failure())

    def _publish(self, job, collection, result, state):
        with self.store.stage(collection, result) as commit:
            with self._lock:
                if job.event.is_set() and state != "cancelled":
                    return "cancelled"
                if state == "complete" and time.monotonic() > job.deadline:
                    return "expired"
                commit()
                job.update(state=state, result_id=result.id, finished_at=_now(), error=getattr(result, "error", None))
                return "published"

    def _finish_without_result(self, job, error):
        with self._lock:
            recovered = None
            if job.recovery_id is not None and job.status.result_id is None:
                from .recovery import recover_attempts
                recover_attempts(self.store, cancelled_id=job.recovery_id if job.event.is_set() else None)
                try:
                    recovered = self.store.load("comparisons", job.recovery_id)
                except LabError:
                    pass
            if job.status.result_id is None:
                state = "cancelled" if job.event.is_set() or error is None else "failed"
                detail = None if error is None else WorkError(code=error.code, message=error.message, hint=error.hint)
                if recovered is not None:
                    state, detail = recovered.state, recovered.error
                job.update(state=state, error=detail, result_id=recovered.id if recovered else None, finished_at=_now())

    def status(self, identifier: str) -> JobStatus:
        with self._lock:
            job = self._jobs.get(identifier)
            if job is None:
                raise _work_missing()
            return job.status

    @staticmethod
    def _stop(job):
        if job.status.state != "running":
            return ()
        job.event.set()
        job.update(state="stopping")
        callbacks = tuple(job.callbacks.values())
        job.callbacks.clear()
        return callbacks

    @staticmethod
    def _interrupt(callbacks):
        for callback in callbacks:
            with suppress(Exception):
                callback()

    def cancel(self, identifier: str) -> JobStatus:
        with self._lock:
            job = self._jobs.get(identifier)
            if job is None:
                raise _work_missing()
            callbacks = self._stop(job)
            status = job.status
        self._interrupt(callbacks)
        return status

    def task(self) -> dict | None:
        with self._lock:
            if self._active is None or not self._active.thread.is_alive():
                return None
            status = self._active.status
        return {
            "id": f"knowledge:{status.id}", "kind": "knowledge", "title": _TASK_TITLES[status.kind],
            "state": "running", "subject": {"knowledge_work_id": status.id}, "stage": status.stage,
            "label": None, "done": status.done, "total": status.total, "unit": None, "rate_per_second": None,
            "eta_seconds": None, "started_at": status.started_at, "updated_at": None,
        }

    def deletion_plan(self, collection: Collection, identifier: str):
        return self.store.deletion_plan(collection, identifier)

    def delete(self, collection: Collection, identifier: str, cascade: tuple[str, ...]):
        with self._lock:
            self._require_idle()
            self.store.delete(collection, identifier, cascade)

    def reset(self):
        with self._lock:
            self._require_idle()
            self._jobs.clear()
            self._active = None

    def shutdown(self):
        with self._lock:
            self._closing.set()
            job = self._active
            callbacks = self._stop(job) if job is not None else ()
        self._interrupt(callbacks)
        if job is not None:
            job.thread.join()
        with self._lock:
            self._lock.wait_for(lambda: not self._previewing)
