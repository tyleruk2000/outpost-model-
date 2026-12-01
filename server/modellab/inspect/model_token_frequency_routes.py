"""Start, inspect, claim or stop one exact saved token count."""
from fastapi import APIRouter, Request

from modellab.inspect.model_state_routes import ModelStateRoute
from modellab.inspect.model_token_frequency_jobs import FrequencyJobs
from modellab.inspect.model_token_frequency_types import FrequencyResult, FrequencyStart, FrequencyStatus, FrequencyTicket

router = APIRouter(prefix="/api/model-token-frequencies", route_class=ModelStateRoute)


def _jobs(request: Request) -> FrequencyJobs:
    return request.app.state.token_frequency_jobs


@router.post("/start", status_code=202, response_model_exclude_none=True)
async def start_frequency_job(body: FrequencyStart, request: Request) -> FrequencyStatus:
    """Reserve the input reader before background counting starts."""
    return _jobs(request).start(body)


@router.post("/status", response_model_exclude_none=True)
def frequency_job_status(body: FrequencyTicket, request: Request) -> FrequencyStatus:
    """Tell the waiting view about progress without opening saved data."""
    return _jobs(request).status(body)


@router.post("/cancel", response_model_exclude_none=True)
async def cancel_frequency_job(body: FrequencyTicket, request: Request) -> FrequencyStatus:
    """Stop a count or prevent a pending claim from publishing."""
    return _jobs(request).cancel(body)


@router.post("/result")
def claim_frequency_job(body: FrequencyTicket, request: Request) -> FrequencyResult:
    """Verify the saved split again before returning the complete claim once."""
    return _jobs(request).result(body)
