"""Routes for the own-example held-back comparison (``qwen_evaluation``).

Behind the same owner's switch and practice lab as preparation and training. Start
takes current access to the examples and names a completed training run; the job
derives everything else from held files. Status carries numbers only (each answered
row's finish, literal match and reference loss). A comparison is reported completed
only through its saved record's join with its ledger. The rows' exact inputs and
replies can hold your examples' text, so they are read only through ``rows``, which
takes current access to the same examples (and private consent), like the
preparation's rows.
"""
from fastapi import APIRouter, HTTPException, Request

from modellab.errors import LabError
from . import qwen_contracts as c
from . import qwen_evaluation
from .qwen_prepare_routes import FAILURES, PreparationRoute, _examples, _preparation, _uuid

router = APIRouter(prefix='/api/fine-tuning/qwen', tags=['qwen-examples'], route_class=PreparationRoute)

EVALUATION_FAILURES = {
    **FAILURES,
    'unexplained': 'The comparison stopped with an error the lab does not describe, because its message could '
                   'repeat text from your examples. No comparison was saved as completed.',
}


class RowsRequest(c.Strict):
    examples_id: c.ExamplesId
    expected_revision: c.Digest
    confirm_private: bool = False
    operation_id: c.OperationId


class EvaluationStart(c.Strict):
    training_run_id: c.OperationId
    examples_id: c.ExamplesId
    examples_revision: c.Digest
    confirm_private: bool = False
    operation_id: c.OperationId


def _service(request):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else None
    if preparation is None or preparation.evaluation is None or not status['available']:
        raise LabError('qwen_evaluation_unavailable', 'The held-back comparison is not available in this lab.',
                       'See the reasons on the page.', status=409)
    return preparation.evaluation


def _job(request, operation_id):
    preparation = _preparation(request)
    service = preparation.evaluation if preparation is not None else None
    if service is None:
        return None
    with service._lock:
        return service.jobs.get(operation_id)


def _rows(record):
    """Side by side: each row's exact input and both replies, and whether the reply changed."""
    arms = {arm: {case['id']: case for case in value['cases']} for arm, value in record['arms'].items()}
    rows = []
    for row in record['rows']:
        base, tuned = arms.get('base', {}).get(row['id']), arms.get('tuned', {}).get(row['id'])
        either = base or tuned
        rows.append(dict(id=row['id'], split=row['split'],
                         prompt_ids=either['prompt_ids'] if either else None,
                         reference_text=either['reference_text'] if either else None,
                         reference_ids=either['reference_ids'] if either else None,
                         base=base, tuned=tuned,
                         changed=None if base is None or tuned is None else base['output_ids'] != tuned['output_ids']))
    return rows


def describe(request, operation_id):
    job = _job(request, operation_id)
    joined = qwen_evaluation.read(request.app.state.data_dir, operation_id)
    job_state = job.state if job is not None else None
    if joined.state == 'completed':
        state = 'completed'
    elif job_state in ('queued', 'running', 'retained', 'failed', 'stopped'):
        state = job_state
    elif job_state == 'completed' or joined.state == 'staged_without_terminal':
        state = 'unconfirmed'
    else:
        raise HTTPException(404, 'evaluation_not_found')
    code = job.failure_code if job is not None and state in ('failed', 'stopped') else None
    failure = dict(code=code, message=EVALUATION_FAILURES.get(code, f'The comparison failed ({code}).')) if code else None
    result = dict(operation_id=operation_id, state=state, job_state=job_state,
                  progress=list(job.progress) if job is not None else [],
                  stop_requested=bool(job is not None and job.stop_requested.is_set()), failure=failure,
                  summary=None)
    if state == 'completed':
        record = joined.record
        result['summary'] = qwen_evaluation.summary(record)
        result['decoding'] = record['arms']['base']['open']['decoding'] if record['arms'].get('base') else None
        result['not_attempted'] = record['not_attempted']
        result['omitted'] = record['omitted']
    return result


@router.get('/evaluations')
def evaluations_status(request: Request):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else dict(switch=False, available=False, reasons=[])
    available = status['available'] and preparation is not None and preparation.evaluation is not None
    try:
        listed = qwen_evaluation.list_all(request.app.state.data_dir)
        done = []
        for item in listed:
            if item['state'] == 'completed':
                record = qwen_evaluation.read(request.app.state.data_dir, item['operation_id']).record
                done.append(qwen_evaluation.summary(record))
    except (ValueError, OSError):
        raise LabError('qwen_evaluation_store_damaged', 'A saved comparison could not be read as written.',
                       'Nothing was changed. See the guide for checking the qwen-evaluations folder by hand.',
                       status=409) from None
    active = preparation.active(preparation.evaluation) if available else []
    return dict(**{**status, 'available': available}, evaluations=done, active=active)


@router.post('/evaluations', status_code=202)
def start_evaluation(request: Request, body: EvaluationStart):
    service = _service(request)
    try:
        job = service.submit(examples_id=body.examples_id, examples_revision=body.examples_revision,
                             confirm_private=body.confirm_private, operation_id=body.operation_id,
                             context=body.training_run_id)
    except ValueError as error:
        if str(error) == 'invalid_qwen_preparation_job':
            raise LabError('qwen_evaluation_refused', 'This comparison could not be admitted.',
                           'Wait for the job under way to finish, or use a new request.', status=409) from None
        if str(error) in ('training_not_completed', 'training_identity_changed', 'preparation_not_completed',
                          'no_heldout_rows'):
            raise LabError('qwen_evaluation_inputs_changed',
                           'This run is not completed, has no held-back rows, or the examples, their permission '
                           'or its preparation changed since it was trained.',
                           'Prepare and train again, then compare.', status=409) from None
        raise
    return dict(operation_id=job.operation_id, state=job.state)


@router.get('/evaluations/{operation_id}')
def evaluation(request: Request, operation_id: str):
    if not _uuid(operation_id):
        raise HTTPException(404, 'evaluation_not_found')
    return describe(request, operation_id)


@router.post('/evaluations/{operation_id}/rows')
def evaluation_rows(request: Request, operation_id: str, body: RowsRequest):
    """Each held-back row's exact input and both replies, side by side, with current access."""
    if not _uuid(operation_id):
        raise HTTPException(404, 'evaluation_not_found')
    with _examples(request).read(body.examples_id, body.expected_revision, confirm_private=body.confirm_private,
                                 operation_id=body.operation_id) as owned:
        joined = qwen_evaluation.read(request.app.state.data_dir, operation_id, owned.recheck)
        if joined.state != 'completed':
            raise LabError('qwen_evaluation_not_completed', 'This comparison has no confirmed completed record.',
                           'Run the comparison again.', status=409)
        record = joined.record
        info = owned.info
        if (joined.operation['examples_id'] != body.examples_id
                or record['identity']['examples_revision'] != info.revision
                or record['identity']['permission_revision'] != info.permission_revision):
            raise LabError('qwen_evaluation_other_examples', 'This comparison was made from other examples, or '
                           'their permission changed since.', 'Choose the examples it was made from.', status=409)
        return dict(operation_id=operation_id, rows=_rows(record))


@router.post('/evaluations/{operation_id}/stop')
def stop_evaluation(request: Request, operation_id: str):
    if not _uuid(operation_id):
        raise HTTPException(404, 'evaluation_not_found')
    job = _job(request, operation_id)
    if job is None:
        raise HTTPException(404, 'evaluation_not_found')
    job.request_stop()
    return describe(request, operation_id)
