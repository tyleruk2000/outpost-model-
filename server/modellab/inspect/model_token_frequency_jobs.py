"""Run one protected frequency observation, with an independently verified result claim."""
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, field
from secrets import compare_digest, token_urlsafe
from threading import Event, Lock, Thread, Timer
from time import monotonic
from typing import Protocol, TypeVar

from modellab.catalogue import owner as catalogue_owner
from modellab.datasets.input_evidence import mismatch
from modellab.errors import LabError
from modellab.inspect.model_debugger_jobs import _problem as _protected_input_problem
from modellab.inspect.model_token_frequency_counts import FrequencyCounts, count_verified_ids
from modellab.inspect.model_token_frequency_labels import frequency_result
from modellab.inspect.model_token_frequency_types import (
    FrequencyIdentity, FrequencyProblem, FrequencyResult, FrequencyStart, FrequencyStatus, FrequencyTicket,
    VerifiedFrequencyInput,
)

T = TypeVar("T")
type CheckStop = Callable[[], None]
_PROTECTED_ERRORS = {
    "run_unreadable", "archive_files", "location_offline", "location_record_damaged", "location_write_failed",
    "source_changed", "source_offline", "source_missing", "bad_source_folder",
}
_MESSAGES = {
    "run_metadata_too_large": ("The saved run metadata exceeds the inspection limits.",
                               "Choose a run with smaller saved metadata."),
    "private_training_data": ("This count uses private training data.", "Confirm this private model before counting."),
    "checkpoint_changed": ("The saved weights changed during the count.", "Reopen this saved step and count again."),
    "checkpoint_not_found": ("The selected save is unavailable.", "Choose an available saved step."),
    "checkpoint_revision_unavailable": ("The selected save's revision could not be verified.",
                                        "Reopen this step or choose an available save."),
    "checkpoint_read_failed": ("The selected save could not be read.", "Check that the recorded storage is connected."),
    "checkpoint_too_large": ("The selected save exceeds the inspection limits.", "Choose a smaller saved step."),
    "checkpoint_unreadable": ("The selected save could not be checked safely.", "Choose another saved GPT step."),
    "input_evidence_mismatch": ("The available input differs from the recorded split.",
                                "Reconnect or restore the recorded inputs and count again."),
    "private_target_dataset": ("The current privacy of the dataset differs from the run's recorded inputs.",
                                "Choose a save whose recorded input and privacy can still be verified."),
    "saved_input_fingerprint_unavailable": ("The dataset catalogue has no comparable fingerprint.",
                                            "Choose a save whose original prepared dataset can still be verified."),
    "target_dataset_changed": ("The dataset changed during the count.", "Choose a save with available recorded inputs."),
    "dataset_not_found": ("The recorded dataset is missing.", "Restore the recorded dataset or choose another save."),
    "dataset_not_ready": ("The recorded dataset is unavailable.", "Check the dataset's status before counting again."),
    "dataset_metadata_too_large": ("The saved dataset catalogue exceeds the metadata limit.",
                                   "Choose a save with a smaller dataset catalogue."),
    "dataset_unreadable": ("The saved dataset catalogue could not be read safely.",
                           "Restore the saved dataset catalogue or choose another save."),
    "dataset_metadata_changed": ("The saved dataset catalogue changed while it was read.",
                                 "Wait for dataset catalogue changes to finish, then count again."),
    "split_unavailable": ("The recorded split could not be read safely.", "Restore the original split and count again."),
    "token_files_unavailable": ("The recorded token files could not be read.",
                                "Reconnect their recorded storage or restore the original files."),
    "location_not_found": ("The recorded token location is no longer listed.",
                           "Reconnect its original storage or choose another saved split."),
    "target_read_budget": ("The recorded input exceeds this count's reading limits.",
                           "Choose a smaller saved split or vocabulary."),
    "ngram_evaluation_budget": ("The saved token records exceed this count's reading limits.",
                                "Choose a smaller saved split or vocabulary."),
    "token_frequency_limit": ("The recorded split exceeds this count's limits.",
                              "Choose a save with a smaller split or vocabulary."),
    "token_frequency_output_limit": ("The frozen vocabulary exceeds the complete result size limit.",
                                     "Choose a save with fewer or shorter vocabulary tokens."),
    "token_frequency_timeout": ("The saved input check took too long.", "Try again or choose a smaller saved split."),
    "model_state_busy": ("Another saved model observation is using the reader.", "Try counting again when it finishes."),
    "target_text_busy": ("The prepared text reader is busy.", "Try counting again when it finishes."),
}


class FrequencyObserver(Protocol):
    """Observe one verified input without allowing its buffers to escape."""

    def __call__(
        self, request: FrequencyStart, measure: Callable[[VerifiedFrequencyInput], T], *, check_stop: CheckStop,
    ) -> T: ...


type Admission = Callable[[], AbstractContextManager[FrequencyObserver]]


@dataclass(frozen=True)
class _Counted:
    identity: FrequencyIdentity
    counts: FrequencyCounts


@dataclass
class _Cache:
    value: _Counted
    expires_at: float
    timer: Timer | None = None


@dataclass
class _Job:
    request: FrequencyStart
    token: str
    stop: Event = field(default_factory=Event)
    worker: Thread | None = None
    claim_done: Event | None = None
    timer: Timer | None = None
    expires_at: float | None = None
    source_use: ExitStack | None = None
    revoked: bool = False
    state: str = "running"
    phase: str = "verifying"
    done: int | None = None
    total: int | None = None
    value: _Counted | None = None
    error: FrequencyProblem | None = None

    @property
    def occupied(self):
        return self.worker is not None or self.claim_done is not None

    def status(self):
        if self.state == "running":
            return FrequencyStatus(token=self.token, state=self.state, phase=self.phase, done=self.done, total=self.total)
        if self.claim_done is not None and self.state == "ready":
            return FrequencyStatus(token=self.token, state="running", phase="verifying")
        return FrequencyStatus(token=self.token, state=self.state, error=self.error)


def _busy():
    return LabError("token_frequency_busy", "A token count is still working.",
                    "Wait for it to finish or stop that count.", status=409)


def _unavailable():
    return LabError("token_frequency_job_unavailable", "This token count is no longer available.",
                    "Start a new count from the selected saved step.", status=404)


def _failed():
    return LabError("token_frequency_failed", "The saved token count could not be completed.",
                    "Try again with the same save or choose another one.", status=503)


def _public_error(error):
    if isinstance(error, LabError):
        if error.code in _PROTECTED_ERRORS:
            detail = _protected_input_problem(error)
            return LabError(detail.code, detail.message, detail.hint, status=error.status)
        if error.code in _MESSAGES:
            return LabError(error.code, *_MESSAGES[error.code], status=error.status)
    return _failed()


def _problem(error):
    return FrequencyProblem(code=error.code, message=error.message, hint=error.hint)


class FrequencyJobs:
    """Retain one cancellable job and one expiring numeric cache per app."""

    def __init__(self, admit: Admission, *, protect=lambda _: nullcontext(), ttl: float = 300, deadline: float = 30):
        self._admit = admit
        self._protect = protect
        self._host = catalogue_owner.current()
        self._ttl = ttl
        self._deadline = deadline
        self._lock = Lock()
        self._job: _Job | None = None
        self._cache: _Cache | None = None
        self._closed = False

    @property
    def occupied(self) -> bool:
        """Report active worker or claim operations for shutdown and reset."""
        with self._lock:
            return bool(self._job and self._job.occupied)

    def start(self, request: FrequencyStart) -> FrequencyStatus:
        """Reserve the shared reader and start one bounded background observation."""
        with self._lock:
            prior = self._job
            if self._closed:
                raise _unavailable()
            if prior and prior.occupied:
                raise _busy()
            with ExitStack() as entering:
                observe = entering.enter_context(self._admit())
                lease = entering.pop_all()
                job = _Job(request, token_urlsafe(24))
                deadline = monotonic() + self._deadline
                worker = Thread(target=self._run, args=(job, observe, lease, self._cache, deadline),
                                name="saved-token-frequency", daemon=True)
                job.worker = worker
                self._job = job
                try:
                    catalogue_owner.start_thread(worker, host=self._host or catalogue_owner.current())
                except (RuntimeError, LabError) as error:
                    self._job = prior
                    lease.close()
                    raise _failed() from error
                if prior:
                    self._retire(prior)
                return job.status()

    def _check_stop(self, job, deadline):
        if job.stop.is_set():
            raise _unavailable()
        if monotonic() >= deadline:
            raise LabError("token_frequency_timeout", "The saved input check took too long.", status=408)

    def _run(self, job, observe, lease, cache, deadline):
        def check_stop():
            self._check_stop(job, deadline)

        def progress(done, total):
            with self._lock:
                check_stop()
                job.phase, job.done, job.total = "counting", done, total

        def measure(view):
            identity = view.identity
            if not identity.matches(job.request):
                raise mismatch("The frequency observation names a different saved input.")
            if (cache is not None and monotonic() < cache.expires_at and cache.value.identity == identity):
                return cache.value
            counts = count_verified_ids(view.chunks(), vocab_size=view.tokeniser.vocab_size,
                                        expected_tokens=identity.tokens, check_stop=check_stop, progress=progress)
            return _Counted(identity, counts)

        with ExitStack() as source_use:
            value = error = None
            try:
                with lease:
                    check_stop()
                    source_use.enter_context(self._protect(job.request))
                    value = observe(job.request, measure, check_stop=check_stop)
                    if not isinstance(value, _Counted):
                        raise _failed()
                    check_stop()
            except Exception as failure:
                error = _public_error(failure)
            with self._lock:
                job.worker = None
                if job.revoked:
                    self._retire(job)
                else:
                    if job.stop.is_set():
                        job.state = "cancelled"
                    elif error is not None:
                        job.state, job.error = "failed", _problem(error)
                        self._forget_matching_cache(job.request)
                    else:
                        job.state, job.value = "ready", value
                        job.source_use = source_use.pop_all()
                    self._arm_job_expiry(job)

    def status(self, ticket: FrequencyTicket) -> FrequencyStatus:
        """Read only the phase, numeric progress and safe state for this capability."""
        with self._lock:
            return self._matching(ticket).status()

    def cancel(self, ticket: FrequencyTicket) -> FrequencyStatus:
        """Prevent this capability from publishing a result, including during a claim."""
        with self._lock:
            job = self._matching(ticket)
            job.stop.set()
            job.state, job.value, job.error = "cancelled", None, None
            self._release_source(job)
            self._arm_job_expiry(job)
            return job.status()

    def result(self, ticket: FrequencyTicket) -> FrequencyResult:
        """Reverify the complete input before claiming its frozen labels once."""
        with self._lock:
            job = self._matching(ticket)
            if job.occupied:
                raise _busy()
            if job.state != "ready" or job.value is None:
                raise _unavailable()
            value = job.value
            with ExitStack() as entering:
                observe = entering.enter_context(self._admit())
                lease = entering.pop_all()
            deadline = monotonic() + self._deadline
            claim_done = job.claim_done = Event()

        def check_stop():
            self._check_stop(job, deadline)

        def measure(view):
            if view.identity != value.identity:
                raise mismatch("The claimed input differs from the recorded count.")
            return frequency_result(view, value.counts, check_stop)

        answer = error = None
        completed = False
        try:
            with lease:
                check_stop()
                answer = observe(job.request, measure, check_stop=check_stop)
                if not isinstance(answer, FrequencyResult):
                    raise _failed()
                check_stop()
            completed = True
        except Exception as failure:
            error = _public_error(failure)
        finally:
            with self._lock:
                job.claim_done = None
                claim_done.set()
                unavailable = job.revoked or self._expired(job) or job.stop.is_set()
                if unavailable:
                    self._retire(job)
                elif error is not None:
                    job.state, job.value, job.error = "failed", None, _problem(error)
                    self._release_source(job)
                    self._forget_matching_cache(job.request)
                elif completed:
                    self._remember(value)
                    self._retire(job)
                else:
                    self._forget_matching_cache(job.request)
                    self._retire(job)
        if unavailable:
            raise _unavailable()
        if error is not None:
            raise error
        return answer

    def _matching(self, ticket):
        job = self._job
        if (self._closed or job is None or job.revoked or not compare_digest(job.token, ticket.token)
                or job.request.source != ticket.source or job.request.split != ticket.split or job.request.scope != ticket.scope):
            raise _unavailable()
        if self._expired(job):
            self._retire(job)
            raise _unavailable()
        return job

    @staticmethod
    def _expired(job):
        return job.expires_at is not None and monotonic() >= job.expires_at

    def _arm_job_expiry(self, job):
        if job.timer is None:
            job.expires_at = monotonic() + self._ttl
            job.timer = Timer(self._ttl, self._expire_job, args=(job,))
            job.timer.daemon = True
            job.timer.start()

    def _expire_job(self, job):
        with self._lock:
            self._retire(job)

    @staticmethod
    def _release_source(job):
        if not job.occupied and job.source_use is not None:
            job.source_use.close()
            job.source_use = None

    def _retire(self, job):
        job.revoked = True
        job.stop.set()
        job.value = job.error = None
        self._release_source(job)
        if job.timer is not None:
            job.timer.cancel()
            job.timer = None
        if self._job is job and not job.occupied:
            self._job = None

    def _remember(self, value):
        self._forget_cache()
        cache = self._cache = _Cache(value, monotonic() + self._ttl)
        cache.timer = Timer(self._ttl, self._expire_cache, args=(cache,))
        cache.timer.daemon = True
        cache.timer.start()

    def _forget_matching_cache(self, request):
        if self._cache and self._cache.value.identity.matches(request):
            self._forget_cache()

    def _forget_cache(self):
        if self._cache is not None:
            if self._cache.timer is not None:
                self._cache.timer.cancel()
            self._cache = None

    def _expire_cache(self, cache):
        with self._lock:
            if self._cache is cache:
                self._forget_cache()

    def revoke_all(self) -> bool:
        """Discard completed observations and report whether active operations have settled."""
        with self._lock:
            self._forget_cache()
            if self._job:
                self._retire(self._job)
            return self._job is None

    def revoke_run(self, run_id: str) -> None:
        """Forget this run's claim and numeric cache when its saved data change."""
        with self._lock:
            if self._cache and self._cache.value.identity.source.run_id == run_id:
                self._forget_cache()
            if self._job and self._job.request.source.run_id == run_id:
                self._retire(self._job)

    def shutdown(self, *, timeout: float = 5) -> bool:
        """Cancel or join protected work, retaining the slot until it has settled."""
        deadline = monotonic() + timeout
        with self._lock:
            self._closed = True
            self._forget_cache()
            worker = claim_done = None
            if self._job:
                worker, claim_done = self._job.worker, self._job.claim_done
                self._retire(self._job)
        if worker is not None:
            worker.join(max(0, deadline - monotonic()))
        if claim_done is not None:
            claim_done.wait(max(0, deadline - monotonic()))
        return not self.occupied
