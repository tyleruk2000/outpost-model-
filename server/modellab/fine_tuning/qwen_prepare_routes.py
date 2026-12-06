"""Routes for checking own chat examples, their template text and their preparation.

Checking and the template view start no process and work on every computer.
Preparation is reachable only through ``app.state.qwen_preparation`` (see
``qwen_activation``): off by default, and then only in a disposable practice
lab. A preparation is reported ``completed`` only through the store's join
(``qwen_store.read_joined``), never from the job's own state, and its rows are
shown only after current access to the examples is taken again and the
record is rebuilt against them.
"""
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import Field, ValidationError

from modellab.errors import LabError
from . import qwen_contracts as c
from . import qwen_store
from .qwen_check import check_examples, template
from .qwen_data import ExamplesError


class PreparationRoute(APIRoute):
    """The import routes' private-safe error mapping (codes, never values),
    except that a LabError keeps its message and hint for the page."""
    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request):
            try:
                response = await original(request)
            except (RequestValidationError, ValidationError):
                response = JSONResponse({'code': 'invalid_request'}, status_code=422)
            except ExamplesError as error:
                response = JSONResponse({'code': error.code, 'line': error.line, 'field': error.field}, status_code=409)
            except PermissionError:
                response = JSONResponse({'code': 'current_private_permission_required'}, status_code=403)
            except LabError as error:
                response = JSONResponse({'error': {'code': error.code, 'message': error.message, 'hint': error.hint}},
                                        status_code=error.status)
            except (ValueError, OSError, RuntimeError):
                response = JSONResponse({'code': 'owned_examples_unavailable'}, status_code=409)
            except HTTPException as error:
                response = JSONResponse({'code': error.detail}, status_code=error.status_code)
            response.headers['Cache-Control'] = 'no-store'
            return response
        return handler


router = APIRouter(prefix='/api/fine-tuning/qwen', tags=['qwen-examples'], route_class=PreparationRoute)
MAX_PREVIEW_ROWS = 8
# Why a preparation failed, for the codes the lab's own checks raise; any other
# code is shown as it is. Messages never repeat the person's text.
FAILURES = {
    'insufficient_parent_memory': 'Less than 8 GiB of memory was free just before the tokeniser would have started, '
                                  'so the lab did not start it (runtime/qwen_examples/policy.json). Close other '
                                  'programs and prepare again.',
    'training_busy': 'Another job held the shared training slot when the preparation tried to take it, so it did '
                     'not start. Preparation does not wait for the slot. Prepare again when that job has finished.',
    'unexplained': 'The preparation stopped with an error the lab does not describe, because its message could '
                   'repeat text from your examples. Nothing was shown as prepared.',
}


class TemplateRequest(c.Strict):
    expected_revision: c.Digest
    confirm_private: bool = False
    operation_id: c.OperationId
    offset: Annotated[int, Field(ge=0, le=256)] = 0
    limit: Annotated[int, Field(ge=1, le=16)] = 16


class StartRequest(c.Strict):
    examples_id: c.ExamplesId
    examples_revision: c.Digest
    confirm_private: bool = False
    operation_id: c.OperationId


class RowsRequest(c.Strict):
    examples_id: c.ExamplesId
    expected_revision: c.Digest
    confirm_private: bool = False
    operation_id: c.OperationId
    offset: Annotated[int, Field(ge=0, le=256)] = 0
    limit: Annotated[int, Field(ge=1, le=MAX_PREVIEW_ROWS)] = MAX_PREVIEW_ROWS


def _examples(request):
    value = getattr(request.app.state, 'qwen_examples', None)
    if value is None:
        raise HTTPException(503, 'examples_service_unavailable')
    return value


def _preparation(request):
    return getattr(request.app.state, 'qwen_preparation', None)


def _jobs(request):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else None
    if preparation is None or preparation.jobs is None or not status['available']:
        raise LabError('qwen_preparation_unavailable', 'Own-example preparation is not available in this lab.',
                       'See the reasons on the page.', status=409)
    return preparation.jobs


@router.post('/examples/check')
async def check(request: Request):
    """Read the posted JSON Lines and report every refused line; nothing is saved."""
    if request.headers.get('content-type', '').split(';')[0].strip() != 'application/x-ndjson':
        raise HTTPException(415, 'ndjson_required')
    data = bytearray()
    async for block in request.stream():
        if len(data) + len(block) > c.MAX_UPLOAD:
            raise HTTPException(413, 'upload_byte_limit')
        data.extend(block)
    return check_examples(bytes(data))


@router.post('/examples/{examples_id}/template')
def examples_template(request: Request, examples_id: str, body: TemplateRequest):
    """Saved rows with their labelled template text, read with current access."""
    with _examples(request).read(examples_id, body.expected_revision, confirm_private=body.confirm_private,
                                 operation_id=body.operation_id) as owned:
        rows = owned.document.rows
        end = min(body.offset + body.limit, len(rows))
        page = [dict(id=row.id, family=row.family, split=row.split, **template(row)) for row in rows[body.offset:end]]
        owned.recheck()
        return dict(info=owned.info.model_dump(mode='json'), offset=body.offset, rows=page,
                    next_offset=end if end < len(rows) else None)


def _describe(request, operation_id):
    preparation = _preparation(request)
    jobs = preparation.jobs if preparation is not None else None
    job = None
    if jobs is not None:
        with jobs._lock:
            job = jobs.jobs.get(operation_id)
    joined = qwen_store.read_joined(request.app.state.data_dir, operation_id)
    job_state = job.state if job is not None else None
    if joined.state == 'completed':
        state = 'completed'
    elif job_state in ('queued', 'running', 'retained', 'failed', 'stopped'):
        state = job_state
    elif job_state == 'completed' or joined.state == 'staged_without_terminal':
        # Staged, or the job ended, without a completed terminal naming the
        # record: never shown as completed (crash, or the join was refused).
        state = 'unconfirmed'
    else:
        raise HTTPException(404, 'preparation_not_found')
    code = job.failure_code if job is not None and state in ('failed', 'stopped') else None
    failure = dict(code=code, message=FAILURES.get(code, f'The preparation failed ({code}).')) if code else None
    return dict(operation_id=operation_id, state=state, job_state=job_state,
                preparation_revision=joined.preparation_revision if state == 'completed' else None, failure=failure)


@router.get('/preparation')
def preparation_status(request: Request):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else dict(switch=False, available=False, reasons=[])
    try:
        staged = qwen_store.list_staged(request.app.state.data_dir)
    except (ValueError, OSError):
        raise LabError('qwen_preparation_store_damaged', 'A saved preparation could not be read as written.',
                       'Nothing was changed. See the guide for checking the qwen-preparations folder by hand.',
                       status=409) from None
    return dict(**status, preparations=staged, active=preparation.active() if preparation is not None else [],
                maximum_preview_rows=MAX_PREVIEW_ROWS)


@router.post('/preparation', status_code=202)
def start(request: Request, body: StartRequest):
    jobs = _jobs(request)
    try:
        job = jobs.submit(examples_id=body.examples_id, examples_revision=body.examples_revision,
                          confirm_private=body.confirm_private, operation_id=body.operation_id)
    except ValueError as error:
        if str(error) == 'invalid_qwen_preparation_job':
            raise LabError('qwen_preparation_refused', 'This preparation could not be admitted.',
                           'Wait for the one under way to finish, or use a new request.', status=409) from None
        raise
    return dict(operation_id=job.operation_id, state=job.state)


@router.get('/preparation/{operation_id}')
def preparation(request: Request, operation_id: str):
    if not _uuid(operation_id):
        raise HTTPException(404, 'preparation_not_found')
    return _describe(request, operation_id)


@router.post('/preparation/{operation_id}/stop')
def stop(request: Request, operation_id: str):
    jobs = _preparation(request).jobs if _preparation(request) is not None else None
    if jobs is None or not _uuid(operation_id):
        raise HTTPException(404, 'preparation_not_found')
    with jobs._lock:
        job = jobs.jobs.get(operation_id)
    if job is None:
        raise HTTPException(404, 'preparation_not_found')
    job.cancel()
    return _describe(request, operation_id)


def _uuid(value):
    from uuid import UUID
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


def _token(row, index):
    return dict(id=row['input_ids'][index], label=row['labels'][index], piece=row['pieces'][index],
                bytes=row['token_bytes'][index])


@router.post('/preparation/{operation_id}/rows')
def rows(request: Request, operation_id: str, body: RowsRequest):
    """One page of a completed preparation, rebuilt against the current examples."""
    from .qwen_preparation import FIXED_IDENTITY, OMISSIONS, build_preparation
    if not _uuid(operation_id):
        raise HTTPException(404, 'preparation_not_found')
    with _examples(request).read(body.examples_id, body.expected_revision, confirm_private=body.confirm_private,
                                 operation_id=body.operation_id) as owned:
        joined = qwen_store.read_joined(request.app.state.data_dir, operation_id, owned.recheck)
        if joined.state != 'completed':
            raise LabError('qwen_preparation_not_completed', 'This preparation has no confirmed completed record.',
                           'Prepare the examples again.', status=409)
        info = owned.info
        operation = joined.operation
        if operation['examples_id'] != body.examples_id or operation['examples_revision'] != info.revision:
            raise LabError('qwen_preparation_other_examples', 'This preparation was made from other examples.',
                           'Choose the examples it was made from, or prepare these.', status=409)
        identity = dict(FIXED_IDENTITY, examples_revision=info.revision, permission_revision=info.permission_revision,
                        split_revision=info.split_revision, order_revision=info.order_revision,
                        guard_revision=operation['guard_revision'], source_revision=operation['source_revision'],
                        effective_private=info.effective_private)
        source = list(owned.document.rows)
        try:
            rebuilt = build_preparation(source, joined.record['outcomes'], identity)
        except ValueError:
            raise LabError('qwen_preparation_changed', 'The saved preparation no longer matches these examples or '
                           'their permission.', 'Prepare the examples again.', status=409) from None
        if c.canonical(rebuilt) != c.canonical(joined.record):
            raise LabError('qwen_preparation_changed', 'The saved preparation no longer matches these examples or '
                           'their permission.', 'Prepare the examples again.', status=409)
        outcomes = rebuilt['outcomes']
        by_id = {row.id: row for row in source}
        end = min(body.offset + body.limit, len(outcomes))
        page = []
        for outcome in outcomes[body.offset:end]:
            prepared = outcome['row']
            entry = dict(id=outcome['id'], split=outcome['split'], reason=outcome['reason'],
                         **template(by_id[outcome['id']]))
            if prepared is not None:
                entry.update(assistant_start=prepared['assistant_start'], assistant_end=prepared['assistant_end'],
                             tokens=[_token(prepared, i) for i in range(len(prepared['input_ids']))])
            page.append(entry)
        omitted = {reason: sum(o['reason'] == reason for o in outcomes) for reason in sorted(OMISSIONS)}
        owned.recheck()
        return dict(operation_id=operation_id, preparation_revision=rebuilt['revision'],
                    total=len(outcomes), offset=body.offset, next_offset=end if end < len(outcomes) else None,
                    admitted_counts=rebuilt['admitted_counts'], data_eligible=rebuilt['data_eligible'],
                    omitted={k: v for k, v in omitted.items() if v}, train_order=rebuilt['train_order'],
                    planned_row_ids=rebuilt['planned_row_ids'], rows=page)
