"""`/api/learn-lookup`: the lesson's notes, questions and recipe; runs and saved records.

Nothing here contacts anything outside the lab. Opening the overview trains nothing;
only a POST to `/runs`, made when the person presses Run, starts training.
"""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import lesson
from .runs import ARMS, MAX_LISTED, AFTER, BEFORE, STAGES, LearnLookupRuns, load, qwen_status, saved_runs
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
            "qwen": qwen_status(request.app.state.data_dir)}


@router.post("/runs")
def start(request: Request):
    """Start one comparison: train the small models, ask every question, save the record."""
    return JSONResponse(_runs(request).start(), status_code=202)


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
