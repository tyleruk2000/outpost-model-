"""Dedicated bounded authored-run API. Preparation has one owner: assets routes."""
from dataclasses import asdict
from fastapi import APIRouter, Request
from . import chat_lesson_contract as c
from .chat_saved import run_evidence, evidence, invalid

router = APIRouter(prefix='/api/chat-tuning', tags=['chat-tuning'])


@router.post('/devices/check', response_model=c.DeviceCheck)
def check_device(request: Request, body: c.DeviceCheckRequest):
    return request.app.state.chat_runs.devices.check(body)


@router.post('/runs')
def start(request: Request, body: c.StartRequest):
    return asdict(request.app.state.chat_runs.start(body))


@router.get('/runs/{run_id}', response_model=c.RunEvidence)
def saved_run(request: Request, run_id: str):
    store = request.app.state.worker.store
    run = store.get(run_id, measure=False, recover_placed=False)
    return run_evidence(store, run)[0]


@router.get('/runs/{run_id}/steps/{step}', response_model=c.StepEvidence)
def saved_step(request: Request, run_id: str, step: int, revision: str):
    store = request.app.state.worker.store
    run = store.get(run_id, measure=False, recover_placed=False)
    current, revisions = run_evidence(store, run)
    if current.revision != revision or step not in revisions:
        raise invalid()
    return evidence(store, run, step, revisions[step])


@router.get('/runs/{run_id}/comparison', response_model=c.ComparisonResponse)
def comparison(request: Request, run_id: str):
    store = request.app.state.worker.store
    from .chat_comparison import saved_comparison
    run = store.get(run_id, measure=False, recover_placed=False)
    if run.kind != 'chat_tuning' or run.archived:
        raise invalid()
    return saved_comparison(store, run)[0]
