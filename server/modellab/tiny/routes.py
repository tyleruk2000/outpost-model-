"""Bounded local requests for Tiny model laboratory."""
from typing import Annotated, Literal

from fastapi import APIRouter, Path, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from modellab.errors import LabError
from modellab.tiny import service

router = APIRouter(prefix="/api/tiny-laboratory")


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    confirm_private: bool = False


class Initialise(Body):
    request_id: str = Field(pattern="^[a-f0-9]{32}$")
    horizon: int = Field(default=32, ge=1, le=128)
    dataset_id: str | None = Field(default=None, pattern="^[a-f0-9]{12}$")
    tokeniser_id: str | None = Field(default=None, pattern="^[a-f0-9]{12}$")
    recipe_tokeniser: Literal["char", "word"] = "char"


class Advance(Body):
    request_id: str = Field(pattern="^[a-f0-9]{32}$")
    revision: str = Field(pattern="^[a-f0-9]{64}$")
    count: int = Field(default=1, ge=1, le=128)
    capture: bool = False


def reply(call, *args):
    headers = {"Cache-Control": "no-store"}
    try:
        return JSONResponse(call(*args), headers=headers)
    except LabError as error:
        return JSONResponse({"error": {"code": error.code, "message": error.message, "hint": error.hint}},
                            status_code=error.status, headers=headers)


@router.get("/runs")
def runs(request: Request):
    return reply(service.list_runs, request.app.state.worker)


@router.post("/runs")
def initialise(request: Request, body: Initialise):
    return reply(service.initialise, request.app.state.worker, body.request_id, body.horizon,
                 body.dataset_id, body.tokeniser_id, body.confirm_private, body.recipe_tokeniser)


@router.get("/runs/{run_id}")
def run(request: Request, run_id: str):
    return reply(service.detail, request.app.state.worker, run_id)


@router.post("/runs/{run_id}/advance")
def advance(request: Request, run_id: str, body: Advance):
    return reply(service.advance, request.app.state.worker, run_id, body.request_id, body.revision,
                 body.count, body.capture, body.confirm_private)


@router.post("/runs/{run_id}/steps/{step}")
def read(request: Request, run_id: str, step: Annotated[int, Path(ge=0, le=128)], body: Body):
    return reply(service.evidence, request.app.state.worker, run_id, step, body.confirm_private)


class Prediction(Body):
    trace_step: int = Field(ge=1, le=128)
    step: int = Field(ge=0, le=128)
    revision: str = Field(pattern="^[a-f0-9]{64}$")


@router.post("/runs/{run_id}/prediction")
def predict(request: Request, run_id: str, body: Prediction):
    return reply(service.predict, request.app.state.worker, run_id, body.trace_step, body.step, body.revision, body.confirm_private)


class SavedValues(Body):
    revision: str = Field(pattern="^[a-f0-9]{64}$")


@router.post("/runs/{run_id}/steps/{step}/weights")
def weights(request: Request, run_id: str, step: Annotated[int, Path(ge=0, le=128)], body: SavedValues):
    return reply(service.saved_values, request.app.state.worker, run_id, step, body.revision, body.confirm_private)
