"""Routes for training on own examples (``qwen_training``).

Behind the same owner's switch and practice lab as preparation. Start takes
current access to the examples and names a completed preparation; the job
derives everything else from held files. Status carries numbers and
identities only (each update's loss and gradient norm), never row text. A run
is reported completed only through the saved record's join with its ledger
(``qwen_saved.read_run``); then each save is read again on its own
(``qwen_saved.reopen``).
"""
from fastapi import APIRouter, HTTPException, Request

from modellab.errors import LabError
from . import qwen_contracts as c
from . import qwen_saved
from .qwen_prepare_routes import FAILURES, PreparationRoute, _preparation, _uuid

router = APIRouter(prefix='/api/fine-tuning/qwen', tags=['qwen-examples'], route_class=PreparationRoute)

TRAINING_FAILURES = {
    **FAILURES,
    'unexplained': 'The training stopped with an error the lab does not describe, because its message could '
                   'repeat text from your examples. No run was saved as completed.',
}


class TrainingStart(c.Strict):
    preparation_id: c.OperationId
    examples_id: c.ExamplesId
    examples_revision: c.Digest
    confirm_private: bool = False
    operation_id: c.OperationId


def _training(request):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else None
    if preparation is None or preparation.training is None or not status['available']:
        raise LabError('qwen_training_unavailable', 'Training on your own examples is not available in this lab.',
                       'See the reasons on the page.', status=409)
    return preparation.training


def _job(request, operation_id):
    preparation = _preparation(request)
    service = preparation.training if preparation is not None else None
    if service is None:
        return None
    with service._lock:
        return service.jobs.get(operation_id)


def _summary(record):
    saves = {}
    for step in record['saves']:
        saves[step] = dict(record['saves'][step])
    return dict(preparation_id=record['preparation_id'], stopped=record['stopped'], updates=record['updates'],
                saves=saves, base=record['base'], frozen_parameters_digest=record['frozen_parameters_digest'],
                adapter_digest=record['adapter_digest'], adapter_inventory=record['adapter_inventory'],
                planned_updates=len(record['planned_row_ids']), train_rows=len(record['train_order']))


def _describe(request, operation_id, *, reopen=False):
    job = _job(request, operation_id)
    data_dir = request.app.state.data_dir
    joined = qwen_saved.read_run(data_dir, operation_id)
    job_state = job.state if job is not None else None
    if joined.state == 'completed':
        state = 'completed'
    elif job_state in ('queued', 'running', 'retained', 'failed', 'stopped'):
        state = job_state
    elif job_state == 'completed' or joined.state == 'staged_without_terminal':
        state = 'unconfirmed'
    else:
        raise HTTPException(404, 'training_not_found')
    code = job.failure_code if job is not None and state in ('failed', 'stopped') else None
    failure = dict(code=code, message=TRAINING_FAILURES.get(code, f'The training failed ({code}).')) if code else None
    result = dict(operation_id=operation_id, state=state, job_state=job_state,
                  progress=list(job.progress) if job is not None else [],
                  stop_requested=bool(job is not None and job.stop_requested.is_set()), failure=failure,
                  run=None, reopened=None)
    if state == 'completed':
        record = joined.record
        result['run'] = _summary(record)
        if reopen:
            reopened = {}
            for step in record['saves']:
                try:
                    saved, raw = qwen_saved.read_save(data_dir, operation_id, step)
                    reopened[step] = dict(ok=True, **qwen_saved.reopen(raw, saved, step))
                except (ValueError, OSError, KeyError):
                    reopened[step] = dict(ok=False)
            result['reopened'] = reopened
    return result


@router.get('/training')
def training_status(request: Request):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else dict(switch=False, available=False, reasons=[])
    available = status['available'] and preparation is not None and preparation.training is not None
    try:
        runs = qwen_saved.list_runs(request.app.state.data_dir)
    except (ValueError, OSError):
        raise LabError('qwen_training_store_damaged', 'A saved training run could not be read as written.',
                       'Nothing was changed. See the guide for checking the qwen-training-runs folder by hand.',
                       status=409) from None
    active = preparation.active(preparation.training) if available else []
    return dict(**{**status, 'available': available}, runs=runs, active=active)


@router.post('/training', status_code=202)
def start_training(request: Request, body: TrainingStart):
    service = _training(request)
    try:
        job = service.submit(examples_id=body.examples_id, examples_revision=body.examples_revision,
                             confirm_private=body.confirm_private, operation_id=body.operation_id,
                             context=body.preparation_id)
    except ValueError as error:
        if str(error) == 'invalid_qwen_preparation_job':
            raise LabError('qwen_training_refused', 'This training could not be admitted.',
                           'Wait for the job under way to finish, or use a new request.', status=409) from None
        if str(error) in ('preparation_not_completed', 'preparation_identity_changed'):
            raise LabError('qwen_training_preparation_changed',
                           'This preparation is not completed, or the examples or their permission changed since.',
                           'Prepare the examples again, then start training.', status=409) from None
        raise
    return dict(operation_id=job.operation_id, state=job.state)


@router.get('/training/{operation_id}')
def training(request: Request, operation_id: str):
    if not _uuid(operation_id):
        raise HTTPException(404, 'training_not_found')
    return _describe(request, operation_id, reopen=True)


@router.post('/training/{operation_id}/stop')
def stop_training(request: Request, operation_id: str):
    if not _uuid(operation_id):
        raise HTTPException(404, 'training_not_found')
    job = _job(request, operation_id)
    if job is None:
        raise HTTPException(404, 'training_not_found')
    job.request_stop()
    return _describe(request, operation_id)
