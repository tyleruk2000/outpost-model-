"""One temporary embedding analysis, with exact cohort checks at publication."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from hmac import compare_digest
from math import ceil
from secrets import token_urlsafe
from threading import Event, Lock, Thread, Timer
from time import monotonic
from typing import TypeVar

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.inspect.model_projections_math import token_neighbours
from modellab.inspect.model_projections_process import project_in_child
from modellab.inspect.model_projections_records import (
    MAX_RECEIPT_BYTES, CancelProjection, FailedProjection, ObservedEmbedding, ProjectionClaim, ProjectionProblem,
    ProjectionProgress, ProjectionReceipt, ProjectionSourceProvider, ProjectionStart, ProjectionStatus, ReadyProjection,
    TokenEvidence, TokenFrame, TokenRequest, VerifiedProjection,
)

READY_TTL = 120
ANALYSIS_DEADLINE = 45
T = TypeVar("T")

# The source provider can raise reader or storage errors after the reader
# lifetime. Only these safe messages cross the temporary job boundary.
_PROBLEMS = {
    "private_training_data": (403, "This model requires private training-data confirmation."),
    "checkpoint_in_use": (409, "The lab is already using too many saved steps."),
    "retention_unavailable": (409, "The managed saved steps are unavailable."),
    "checkpoint_changed": (409, "The selected saved revision changed or became unavailable."),
    "checkpoint_not_found": (404, "The selected saved weights could not be opened."),
    "checkpoint_revision_unavailable": (409, "The exact saved revision could not be verified."),
    "checkpoint_too_large": (413, "The selected saved file exceeds the inspection limits."),
    "checkpoint_unreadable": (409, "The selected saved file could not be read safely."),
    "run_not_found": (404, "The saved run is no longer available."),
    "run_unreadable": (409, "The saved run record could not be read."),
    "run_metadata_too_large": (413, "The saved run metadata exceeds the inspection limits."),
    "out_of_memory": (503, "There was too little memory for the saved embedding analysis."),
    "checkpoint_read_failed": (503, "The selected saved file could not be read."),
    "location_offline": (409, "The recorded storage location is offline."),
    "location_record_damaged": (409, "The recorded storage location could not be read safely."),
    "location_write_failed": (409, "The recorded storage location could not be read safely."),
    "archive_not_connected": (409, "The recorded checkpoint archive is offline."),
    "archive_files": (409, "The recorded archive could not be read safely."),
    "storage_busy": (409, "A storage transfer is still pending for this run."),
    "model_state_busy": (409, "Another saved model inspection is in progress."),
    "input_evidence_mismatch": (409, "The saved frozen tokeniser or training record could not be verified."),
    "model_state_unsupported": (409, "This saved model does not support embedding maps."),
    "projection_values": (409, "The saved embedding tables could not be used for this map."),
    "projection_calculation": (409, "The reference directions could not be calculated."),
    "projection_budget": (413, "The saved embedding tables or projection exceed the analysis limits."),
    "projection_timeout": (503, "The saved embedding analysis exceeded its time limit."),
    "projection_worker_failed": (503, "The embedding worker did not return complete evidence."),
    "projection_source_mismatch": (409, "The saved frames differ in exact identity, shape or frozen tokeniser."),
    "projection_token_invalid": (422, "The token or saved frames are outside this analysis."),
}
_HINTS = {
    "run_not_found": "Choose a run that still has saved weights.",
    "run_metadata_too_large": "Choose a run with smaller saved metadata.",
    "storage_busy": "Wait for the storage transfer to finish, then start a new analysis.",
    "projection_budget": "Choose fewer saved steps or a model with fewer vocabulary entries or a smaller embedding width.",
}


class ProjectionClaimFailure(LabError):
    """A safe claim diagnostic carrying the affected exact step when known."""

    def __init__(self, problem: ProjectionProblem):
        super().__init__(problem.code, problem.message, problem.hint, status=_PROBLEMS[problem.code][0])
        self.problem = problem


def _unavailable() -> LabError:
    return LabError("projection_unavailable", "This embedding analysis is no longer available.",
                    "Start a new analysis from the selected saved steps.", status=404)


def _busy() -> LabError:
    return LabError("projection_busy", "A saved embedding analysis is still working.",
                    "Wait for it to finish or cancel it.", status=409)


def _problem(error: Exception, steps: set[int], fallback_step: int | None = None) -> ProjectionProblem:
    code = error.code if isinstance(error, LabError) and error.code in _PROBLEMS else "projection_worker_failed"
    step = getattr(error, "step", fallback_step)
    if type(step) is not int or step not in steps:
        step = None
    _, message = _PROBLEMS[code]
    if step is not None:
        message = f"Saved step {step}. {message}"
    return ProjectionProblem(code=code, message=message, hint=_HINTS.get(code), step=step)


@dataclass(frozen=True, slots=True)
class _Evidence:
    receipt: ProjectionReceipt
    observed: tuple[ObservedEmbedding, ...]


def _same_inventory(first: ObservedEmbedding, next_: ObservedEmbedding) -> bool:
    return (first.tokeniser == next_.tokeniser
            and first.table.vocabulary == next_.table.vocabulary
            and first.table.width == next_.table.width)


@dataclass(slots=True)
class _Job:
    ticket: str
    request: ProjectionStart
    deadline: float
    stop: Event = field(default_factory=Event)
    phase: ProjectionStatus | None = None
    active: bool = True
    claiming: bool = False
    revoked: bool = False
    evidence: _Evidence | None = None
    expires: float | None = None
    timer: Timer | None = None
    worker: Thread | None = None

    @property
    def occupied(self) -> bool:
        return self.active or self.claiming

    @property
    def steps(self) -> set[int]:
        return {source.step for source in self.request.sources}


class ProjectionJobs:
    """Keep only one live analysis and one bounded ready record per host."""

    def __init__(self, provider: ProjectionSourceProvider, *, ttl: float = READY_TTL, deadline: float = ANALYSIS_DEADLINE):
        if not 0 < ttl <= READY_TTL or not 0 < deadline <= ANALYSIS_DEADLINE:
            raise ValueError("Projection timing limits must fit the supported lifetime.")
        self._provider = provider
        self._host = catalogue_owner.current()
        self._ttl = ttl
        self._deadline = deadline
        self._lock = Lock()
        self._job: _Job | None = None
        self._closed = False

    @property
    def occupied(self) -> bool:
        with self._lock:
            return bool(self._job and self._job.occupied)

    def start(self, request: ProjectionStart) -> ProjectionProgress:
        with self._lock:
            if self._closed:
                raise _unavailable()
            prior = self._job
            if prior and prior.occupied:
                raise _busy()
            job = _Job(token_urlsafe(24), request, monotonic() + self._deadline)
            queued = ProjectionProgress(ticket=job.ticket, phase="queued")
            job.phase = queued
            thread = Thread(target=self._run, args=(job,), name="saved-embedding-projection", daemon=True)
            job.worker = thread
            self._job = job
            try:
                catalogue_owner.start_thread(thread, host=self._host or catalogue_owner.current())
            except (RuntimeError, LabError) as error:
                self._job = prior
                raise LabError("projection_worker_failed", "The embedding analysis did not start.", status=503) from error
            if prior:
                self._retire(prior)
            return queued

    def _run(self, job: _Job) -> None:
        def check_stop() -> None:
            if job.stop.is_set():
                raise LabError("projection_cancelled", "The analysis was cancelled.", status=409)
            if monotonic() >= job.deadline:
                raise LabError("projection_timeout", "The analysis exceeded its time limit.", status=503)

        def progress(phase: str, ordinal: int | None = None) -> None:
            with self._lock:
                check_stop()
                job.phase = ProjectionProgress(ticket=job.ticket, phase=phase, ordinal=ordinal, total=len(job.request.sources))

        with ExitStack() as held:
            evidence = None
            problem = None
            saved_step = None
            try:
                check_stop()
                held.enter_context(self._provider.protect(job.request.sources))
                observations: list[ObservedEmbedding] = []
                for index, source in enumerate(job.request.sources):
                    saved_step = source.step
                    reference = source.step == job.request.reference_step
                    progress("reading", index + 1)
                    item = self._provider.read(source, include_pieces=reference, check_stop=check_stop)
                    check_stop()
                    if (not item.source.matches(source) or reference != (item.pieces is not None)
                            or (observations and not _same_inventory(observations[0], item))
                            or (item.pieces is not None and (
                                len(item.pieces) != item.table.vocabulary
                                or any(piece.id != index for index, piece in enumerate(item.pieces))
                            ))):
                        raise LabError("projection_source_mismatch", "The saved embedding identity differs.", status=409)
                    observations.append(item)
                observed = tuple(observations)
                saved_step = None
                consent = job.request.sources[0].confirm_private
                self._provider.verify(observed, confirm_private=consent)
                progress("calculating")
                reference_index = next(index for index, item in enumerate(observed) if item.source.step == job.request.reference_step)
                projection = project_in_child(tuple(item.table for item in observed), reference_index=reference_index,
                                              check_stop=check_stop)
                ref = observed[reference_index]
                assert ref.pieces is not None
                receipt = ProjectionReceipt.from_projection(projection, tuple(item.source for item in observed),
                                                            ref.tokeniser, ref.pieces,
                                                            shape=(ref.table.vocabulary, ref.table.width))
                if len(receipt.model_dump_json().encode("utf-8")) > MAX_RECEIPT_BYTES:
                    raise LabError("projection_budget", "The projection receipt is too large.", status=413)
                check_stop()
                self._provider.verify(observed, confirm_private=consent)
                check_stop()
                evidence = _Evidence(receipt, observed)
            except Exception as error:
                problem = _problem(error, job.steps, saved_step)

            with self._lock:
                job.worker = None
                job.active = False
                if job.revoked or job.stop.is_set():
                    self._retire(job)
                    return
                job.evidence = evidence
                if problem is not None:
                    job.phase = FailedProjection(ticket=job.ticket, error=problem)
                job.expires = monotonic() + self._ttl
                timer = Timer(self._ttl, self._expire, args=(job,))
                job.timer = timer
                timer.daemon = True
                timer.start()

    def _retire(self, job: _Job) -> None:
        job.revoked = True
        job.stop.set()
        job.evidence = None
        if job.timer:
            job.timer.cancel()
            job.timer = None
        if self._job is job and not job.occupied:
            self._job = None

    def _expire(self, job: _Job) -> None:
        with self._lock:
            self._retire(job)

    def _matching(self, claim: ProjectionClaim) -> _Job:
        job = self._job
        if self._closed or job is None or job.revoked or not compare_digest(job.ticket, claim.ticket):
            raise _unavailable()
        if job.expires is not None and monotonic() >= job.expires:
            self._retire(job)
            raise _unavailable()
        if claim.confirm_private != job.request.sources[0].confirm_private:
            self._retire(job)
            if not claim.confirm_private:
                raise LabError("private_training_data", _PROBLEMS["private_training_data"][1], status=403)
            raise _unavailable()
        return job

    def _remaining(self, job: _Job) -> int:
        assert job.expires is not None
        return min(READY_TTL * 1000, max(1, ceil((job.expires - monotonic()) * 1000)))

    def _begin_claim(self, job: _Job) -> _Evidence:
        if job.claiming or job.active:
            raise _busy()
        if job.evidence is None:
            raise _unavailable()
        job.claiming = True
        return job.evidence

    def _claim(self, job: _Job, claim: ProjectionClaim, evidence: _Evidence,
               produce: Callable[[_Evidence], T], *, recheck_after: bool) -> T:
        with ExitStack() as held:
            problem = None
            try:
                held.enter_context(self._provider.protect(job.request.sources))
                self._provider.verify(evidence.observed, confirm_private=claim.confirm_private)
                result = produce(evidence)
                if recheck_after:
                    self._provider.verify(evidence.observed, confirm_private=claim.confirm_private)
            except Exception as error:
                problem = _problem(error, job.steps)
            finally:
                with self._lock:
                    job.claiming = False
                    if job.revoked:
                        self._retire(job)
                    self._matching(claim)
                    if problem:
                        if problem.code != "projection_token_invalid":
                            self._retire(job)
                        raise ProjectionClaimFailure(problem)
            return result

    def status(self, claim: ProjectionClaim) -> ProjectionStatus | bytes:
        with self._lock:
            job = self._matching(claim)
            if job.evidence is None:
                assert job.phase is not None
                return job.phase
            evidence = self._begin_claim(job)
        # Return complete JSON so FastAPI cannot encode the large receipt after
        # the claim releases its slot. Recheck the sources after encoding.
        return self._claim(job, claim, evidence, lambda data: ReadyProjection(
            ticket=job.ticket, expires_in_ms=self._remaining(job), receipt=data.receipt,
        ).model_dump_json().encode("utf-8"), recheck_after=True)

    def verify(self, claim: ProjectionClaim) -> VerifiedProjection:
        with self._lock:
            job = self._matching(claim)
            evidence = self._begin_claim(job)
        return self._claim(job, claim, evidence, lambda data: VerifiedProjection(
            sources=tuple(item.source for item in data.observed), expires_in_ms=self._remaining(job),
        ), recheck_after=False)

    def token(self, claim: TokenRequest) -> TokenEvidence:
        with self._lock:
            job = self._matching(claim)
            evidence = self._begin_claim(job)

        def measure(data: _Evidence) -> TokenEvidence:
            by_step = {item.source.step: item for item in data.observed}
            if claim.token_id >= data.receipt.shape[0] or any(step not in by_step for step in claim.steps):
                raise LabError("projection_token_invalid", "Choose a token and steps from this analysis.", status=422)
            frames = tuple(TokenFrame.from_neighbours(by_step[step].source, token_neighbours(by_step[step].table, claim.token_id))
                           for step in claim.steps)
            return TokenEvidence(token_id=claim.token_id, frames=frames)

        return self._claim(job, claim, evidence, measure, recheck_after=True)

    def export(self, claim: ProjectionClaim) -> bytes:
        with self._lock:
            job = self._matching(claim)
            evidence = self._begin_claim(job)
        return self._claim(job, claim, evidence, lambda data: data.receipt.model_dump_json().encode("utf-8"), recheck_after=True)

    def cancel(self, claim: CancelProjection) -> ProjectionProgress:
        with self._lock:
            job = self._job
            if job is not None and compare_digest(job.ticket, claim.ticket):
                pending = job.occupied
                self._retire(job)
                if pending:
                    return ProjectionProgress(ticket=claim.ticket, phase="cancelling")
            return ProjectionProgress(ticket=claim.ticket, phase="cancelled")

    def revoke_run(self, run_id: str) -> None:
        with self._lock:
            if self._job is not None and self._job.request.sources[0].run_id == run_id:
                self._retire(self._job)

    def revoke_all(self) -> bool:
        with self._lock:
            if self._job is not None:
                self._retire(self._job)
            return self._job is None

    def shutdown(self, *, timeout: float = 2) -> bool:
        with self._lock:
            self._closed = True
            worker = self._job.worker if self._job else None
            if self._job:
                self._retire(self._job)
        if worker:
            worker.join(timeout)
        return not self.occupied
