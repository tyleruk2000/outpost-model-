"""`/api/learn-lookup`: the lesson's notes, questions and recipe; runs and saved records.

Nothing here contacts anything outside the lab. Opening the overview trains nothing;
only a POST to `/runs`, made when the person presses Run, starts training.
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from . import lesson
from .runs import ARMS, MAX_LISTED, MAX_SEED, AFTER, BEFORE, STAGES, LearnLookupRuns, load, qwen_status, saved_runs
from dataclasses import asdict

router = APIRouter(prefix="/api/learn-lookup")


def _runs(request: Request) -> LearnLookupRuns:
    return request.app.state.learn_lookup_runs


@router.get("")
def overview(request: Request):
    """The notes, questions, recipe and arms, the saved comparisons and any run in progress. No training."""
    runs = _runs(request)
    listed, total = saved_runs(request.app.state.data_dir, MAX_LISTED)
    return {"collection": lesson.collection(),
            "snapshots": {"1": lesson.snapshot(1), "2": lesson.snapshot(2)},
            "questions": lesson.questions(), "kinds": list(lesson.KINDS),
            "recipe": asdict(runs.recipe), "arms": ARMS, "before": list(BEFORE), "after": list(AFTER),
            "stages": list(STAGES), "runs": listed, "runs_total": total, "active": runs.active(),
            "qwen": qwen_status(request.app.state.data_dir, runs.chat_runs())}


class StartRun(BaseModel):
    """Which seed draws the models' first weights and their training windows (the practice text stays the same)."""

    model_config = ConfigDict(extra="forbid")
    seed: StrictInt = Field(default=0, ge=0, le=MAX_SEED)


@router.post("/runs")
def start(request: Request, body: StartRun | None = None):
    """Start one comparison: train the small models, ask every question, save the record."""
    return JSONResponse(_runs(request).start(seed=(body or StartRun()).seed), status_code=202)


@router.post("/qwen-runs")
def start_qwen(request: Request, body: StartRun | None = None):
    """Start the Qwen arms: one sandboxed child answers with the float Qwen3-0.6B base, trains
    adapters on the notes and asks every question; the record is saved like the small models'."""
    return JSONResponse(_runs(request).start_qwen(seed=(body or StartRun()).seed), status_code=202)


@router.get("/jobs/{job_id}")
def job(job_id: str, request: Request):
    """A comparison's state and stage."""
    return _runs(request).status(job_id)


@router.delete("/jobs/{job_id}")
def stop(job_id: str, request: Request):
    """Ask a running comparison to stop. Nothing is saved."""
    return _runs(request).stop(job_id)


@router.get("/runs/{run_id}")
def saved(run_id: str, request: Request):
    """One saved comparison, exactly as recorded."""
    return load(request.app.state.data_dir, run_id)
