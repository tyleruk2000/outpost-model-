"""Start, claim or stop a private saved training capture."""

from fastapi import APIRouter, Request

from modellab.inspect.model_debugger_job_types import CaptureStart, CaptureStatus, CaptureTicket, ChosenCaptureStart
from modellab.inspect.model_debugger_jobs import CaptureJobs
from modellab.inspect.model_state_routes import ModelStateRoute

router = APIRouter(prefix="/api/model-debugger", route_class=ModelStateRoute)


def _jobs(request: Request) -> CaptureJobs:
    return request.app.state.debugger_jobs


@router.post("/start", status_code=202, response_model_exclude_none=True)
async def start_capture(body: CaptureStart, request: Request) -> CaptureStatus:
    # Reserve the single inspection slot synchronously before background work.
    return _jobs(request).start(body)


@router.post("/status")
def capture_status(body: CaptureTicket, request: Request) -> CaptureStatus:
    return _jobs(request).status(body)


@router.post("/start-window", status_code=202, response_model_exclude_none=True)
async def start_window_capture(body: ChosenCaptureStart, request: Request) -> CaptureStatus:
    return _jobs(request).start(body)


@router.post("/cancel", response_model_exclude_none=True)
async def cancel_capture(body: CaptureTicket, request: Request) -> CaptureStatus:
    return _jobs(request).cancel(body)
