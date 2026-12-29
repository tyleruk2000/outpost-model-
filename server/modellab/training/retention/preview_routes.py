"""Preview, propose and apply a run's saved-file limit.

Preview is read-only and works on any lab. Propose and apply work only on a data
folder whose owner enrolled it by hand (a managed Host); elsewhere they refuse with
`retention_not_enrolled`. Apply removes only what one short-lived proposal showed,
and only after the person confirmed it. Responses never carry paths or raw file versions.
"""
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request

from modellab.catalogue import admission as catalogue_admission, owner as catalogue_owner
from modellab.errors import LabError
from modellab.inspect.model_state_routes import ModelStateRoute
from modellab.catalogue.owner import run_in_threadpool
from modellab.training.retention import apply as retention_apply, check as retention_check, confirmation as retention_confirmation, eligibility as retention_eligibility, preview as retention_preview, publication as retention_publication, retire as retention_retire
from modellab.training.retention.plan import Policy
from modellab.training.retention.preview import Facts, Preview


class PreviewRoute(ModelStateRoute):
    """Keep bounded inventory requests and their errors out of HTTP caches."""

    limit_message = "The retention preview request exceeds 1,024 bytes."
    limit_hint = "Send only the optional proposed retention policy."


router = APIRouter(route_class=PreviewRoute)


class ProposeRequest(Facts):
    """The policy the person chose, to show exactly what it would remove."""

    policy: Policy
    check: str | None = None


class Proposal(Facts):
    """The preview of the chosen policy, and the single-use token that confirms exactly it."""

    preview: Preview
    token: str
    expires_in_seconds: int


class ApplyRequest(Facts):
    """The token of the preview the person confirmed."""

    token: str


class RemovedFile(Facts):
    """One confirmed file that is gone, and the bytes it held."""

    format: Literal["checkpoint", "snapshot"]
    step: int
    bytes: int


class KeptFile(Facts):
    """One confirmed file that this apply did not remove."""

    format: Literal["checkpoint", "snapshot"]
    step: int


class Problem(Facts):
    """Why the apply stopped before every confirmed file was removed."""

    code: str
    message: str
    hint: str | None


class Applied(Facts):
    """What the apply did: the policy now recorded, the files removed and those not removed."""

    policy: Policy
    removed: tuple[RemovedFile, ...]
    removed_bytes: int
    not_removed: tuple[KeptFile, ...]
    stopped: Problem | None


_BUSY_HINTS = {
    "run_in_progress": "Stop it, or wait until it finishes, then preview its saved files again.",
    "run_queued": "Stop it to take it out of the queue, or wait until it has trained, then preview its saved files again.",
}


def _busy(worker, run_id) -> LabError | None:
    """`run_in_progress` or `run_queued` in this panel's words while the run trains or waits, else None."""
    try:
        worker.check_can_delete(run_id, action="move")
    except LabError as error:
        if error.code == "run_in_progress":
            return LabError(error.code, f"The run {run_id} is training, so its saved files are still being written.",
                            _BUSY_HINTS[error.code], status=409)
        if error.code == "run_queued":
            return LabError(error.code, f"The run {run_id} is waiting in the queue to train.", _BUSY_HINTS[error.code], status=409)
    return None


@contextmanager
def _while_training(request: Request, run_id: str):
    """Say that a run is training, not that its storage changed or that it can be moved.

    The worker's refusal (`check_can_delete`, in a source-locked file) ends "then move it",
    and a live run's saves change the folder under every preview's scan, which reads as
    `retention_inventory_unavailable` ("Check the original storage"). Try-out of 29 December 2026.
    """
    try:
        yield
    except LabError as error:
        if error.code in _BUSY_HINTS or error.code == "retention_inventory_unavailable":
            busy = _busy(request.app.state.worker, run_id)
            if busy is not None:
                raise busy from error
        raise


def _enrolled(request: Request):
    if catalogue_owner.current(request.app.state.data_dir) is None:
        raise retention_eligibility.refused("retention_not_enrolled")


class CheckRequest(Facts):
    """Run the continued-training check; confirm_private repeats the privacy choice for a private dataset."""

    confirm_private: bool = False


class Check(Facts):
    """A held continued-training proof: its id for preview and propose, the step it proved and its lifetime."""

    check: str
    step: int
    expires_in_seconds: int


def _proof(request: Request, run_id: str, check: str | None):
    if check is None:
        return None
    return retention_check.held(request.app.state.data_dir, run_id, check)


@router.post("/api/runs/{run_id}/retention/preview")
async def preview(run_id: str, body: retention_preview.Request, request: Request) -> Preview:
    """Inspect actual saved files only after an explicit preview request."""
    data_dir = request.app.state.data_dir

    def inspect():
        proof = _proof(request, run_id, body.check)
        view = retention_preview.preview(data_dir, run_id, body, None if proof is None else proof.source)
        return view.model_copy(update={"interrupted_removal": retention_retire.pending_format(data_dir, run_id),
                                       "unfinished_records": _unfinished(data_dir, run_id),
                                       "enrolled": catalogue_owner.current(data_dir) is not None})

    with _while_training(request, run_id):
        return await run_in_threadpool(inspect)


@router.post("/api/runs/{run_id}/retention/check")
async def check(run_id: str, body: CheckRequest, request: Request) -> Check:
    """Prove in a fresh CPU process that the latest full checkpoint continues training exactly."""
    _enrolled(request)
    with _while_training(request, run_id):
        checked = await run_in_threadpool(retention_check.check, request.app.state.worker, run_id,
                                          confirm_private=body.confirm_private)
    return Check(check=checked.id, step=checked.step, expires_in_seconds=checked.expires_in_seconds)


@router.post("/api/runs/{run_id}/retention/propose")
async def propose(run_id: str, body: ProposeRequest, request: Request) -> Proposal:
    """Preview the chosen policy and hold its exact removals for one confirmation."""
    _enrolled(request)

    def hold():
        return retention_confirmation.propose(request.app.state.data_dir, run_id, body.policy,
                                              _proof(request, run_id, body.check))

    with _while_training(request, run_id):
        view, token = await run_in_threadpool(hold)
    view = view.model_copy(update={"interrupted_removal": await run_in_threadpool(
        retention_retire.pending_format, request.app.state.data_dir, run_id), "enrolled": True})
    return Proposal(preview=view, token=token, expires_in_seconds=retention_confirmation.TTL_SECONDS)


def _applied(outcome: retention_apply.Outcome) -> Applied:
    stopped = outcome.stopped
    return Applied(
        policy=outcome.policy,
        removed=tuple(RemovedFile(format=item.source.format, step=item.source.step, bytes=item.bytes)
                      for item in outcome.removed),
        removed_bytes=sum(item.bytes for item in outcome.removed),
        not_removed=tuple(KeptFile(format=source.format, step=source.step) for source in outcome.not_removed),
        stopped=None if stopped is None else Problem(code=stopped.code, message=stopped.message, hint=stopped.hint),
    )


@router.post("/api/runs/{run_id}/retention/apply")
async def apply(run_id: str, body: ApplyRequest, request: Request) -> Applied:
    """Record the confirmed policy and remove exactly the confirmed files, stopping at the first refusal."""
    _enrolled(request)
    with _while_training(request, run_id):
        outcome = await run_in_threadpool(retention_apply.apply, request.app.state.worker, run_id, body.token)
    return _applied(outcome)


class SettleRequest(Facts):
    """Finish this run's interrupted removal; a full checkpoint's needs a current check id."""

    check: str | None = None


class Settled(Facts):
    """The interrupted removal's record is cleared: `settled` when that one file is gone,
    `restored` when its file was put back under its own name and nothing was removed."""

    settled: bool
    restored: bool


def _nothing_pending():
    return LabError("retention_nothing_pending", "This run has no interrupted saved-file removal.",
                    "Preview the saved files again.", status=409)


@router.post("/api/runs/{run_id}/retention/settle")
async def settle(run_id: str, body: SettleRequest, request: Request) -> Settled:
    """The "Finish the interrupted removal" action: settle exactly the one recorded removal, nothing else."""
    _enrolled(request)
    data_dir = request.app.state.data_dir
    worker = request.app.state.worker

    def finish():
        proof = _proof(request, run_id, body.check)

        def recover():
            source = retention_retire.pending_source(data_dir, run_id)
            if source is None or not retention_retire.pending(data_dir, run_id):
                raise _nothing_pending()
            return source, retention_retire.recover(data_dir, proof=proof)

        source, outcome = worker.storage_operation(run_id, recover)
        if outcome == "settled":
            # Outside the storage critical section, as after an apply.
            retention_apply.announce(worker, run_id, [source])
        return outcome

    with _while_training(request, run_id):
        outcome = await run_in_threadpool(finish)
    return Settled(settled=outcome == "settled", restored=outcome == "restored")


def _unfinished(data_dir, run_id) -> tuple[retention_preview.SavedStep, ...]:
    run = Path(data_dir) / "runs" / run_id
    return tuple(retention_preview.SavedStep(format=format, step=step)
                 for format, step in retention_publication.pending_registrations(run))


class FinishedRecords(Facts):
    """Which unfinished save records were finished and which were left as they were."""

    finished: tuple[retention_preview.SavedStep, ...]
    left: tuple[retention_preview.SavedStep, ...]


@router.post("/api/runs/{run_id}/retention/finish-records")
async def finish_records(run_id: str, request: Request) -> FinishedRecords:
    """The "Finish the save records" action (lab-hhq.17).

    A save whose ownership record was interrupted is complete on disk, but its record
    still carries the marker written before it, so the preview treats the run as
    moving. This finishes each such record only when the save file is still exactly
    the one the record describes (`retention_publication.reconcile_local`); otherwise
    it leaves the marker and the file as they are. It writes two small records and
    retires the marker. It never removes, moves or rewrites a saved file.
    """
    _enrolled(request)
    data_dir = request.app.state.data_dir
    worker = request.app.state.worker
    run = Path(data_dir) / "runs" / run_id

    def finish():
        host = catalogue_owner.current(data_dir)
        if host is None:
            raise retention_eligibility.refused("retention_not_enrolled")
        host.verify()
        pending = retention_publication.pending_registrations(run)
        if not pending:
            raise LabError("retention_no_unfinished_records", "This run has no unfinished save records.",
                           "Preview the saved files again.", status=409)
        finished, left = [], []
        for format, step in pending:
            step_view = retention_preview.SavedStep(format=format, step=step)
            try:
                done = retention_publication.reconcile_held(host, run, format, step) is not None
            except (LabError, OSError, ValueError, catalogue_admission.AdmissionUnavailable):
                done = False
            (finished if done else left).append(step_view)
        return FinishedRecords(finished=tuple(finished), left=tuple(left))

    with _while_training(request, run_id):
        return await run_in_threadpool(worker.storage_operation, run_id, finish)
