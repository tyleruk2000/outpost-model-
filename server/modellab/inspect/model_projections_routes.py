"""Explicit start, verification and export for saved embedding maps."""

from collections.abc import Callable
from typing import TypeVar

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from modellab.inspect.model_projections_jobs import ProjectionClaimFailure, ProjectionJobs
from modellab.inspect.model_projections_records import (
    CancelProjection, ProjectionClaim, ProjectionProgress, ProjectionStart, ProjectionStatus, TokenEvidence,
    TokenRequest, VerifiedProjection,
)
from modellab.inspect.model_state_routes import ModelStateRoute

router = APIRouter(prefix="/api/model-projections", route_class=ModelStateRoute)
T = TypeVar("T")


def _jobs(request: Request) -> ProjectionJobs:
    return request.app.state.projection_jobs


def _claim_reply(operation: Callable[[], T]) -> T | JSONResponse:
    try:
        return operation()
    except ProjectionClaimFailure as error:
        return JSONResponse({"error": error.problem.model_dump(mode="json")}, status_code=error.status)


@router.post("/start", status_code=202, response_model_exclude_none=True)
async def start_projection(body: ProjectionStart, request: Request) -> ProjectionProgress:
    return _jobs(request).start(body)


@router.post("/status", response_model=ProjectionStatus)
def projection_status(body: ProjectionClaim, request: Request) -> ProjectionStatus | Response:
    reply = _claim_reply(lambda: _jobs(request).status(body))
    return Response(reply, media_type="application/json") if isinstance(reply, bytes) else reply


@router.post("/verify", response_model=VerifiedProjection)
def verify_projection(body: ProjectionClaim, request: Request) -> VerifiedProjection | JSONResponse:
    return _claim_reply(lambda: _jobs(request).verify(body))


@router.post("/token", response_model=TokenEvidence)
def projection_token(body: TokenRequest, request: Request) -> TokenEvidence | JSONResponse:
    return _claim_reply(lambda: _jobs(request).token(body))


@router.post("/export")
def export_projection(body: ProjectionClaim, request: Request) -> Response:
    return _claim_reply(lambda: Response(
        _jobs(request).export(body), media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="saved-embedding-coordinates.json"'},
    ))


@router.post("/cancel", response_model_exclude_none=True)
def cancel_projection(body: CancelProjection, request: Request) -> ProjectionProgress:
    return _jobs(request).cancel(body)
