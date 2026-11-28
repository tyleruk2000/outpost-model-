"""HTTP routes for training runs: list, start, watch, pause, resume, stop and continue."""

from dataclasses import asdict

from fastapi import APIRouter, Request
from pydantic import BaseModel

from modellab.errors import LabError
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker, check_can_train

router = APIRouter()


class NewRun(BaseModel):
    """What to train: a run of model kind `kind` with its settings."""

    kind: str
    config: dict


def _store(request: Request) -> RunStore:
    return request.app.state.worker.store


def _worker(request: Request) -> TrainingWorker:
    return request.app.state.worker


def _run(request: Request, run_id: str) -> dict:
    """The stored run as JSON, with its status, latest step and checkpoint steps."""
    return asdict(_store(request).get(run_id))


@router.get("/api/runs")
def runs(request: Request) -> list[dict]:
    """Every run, newest first."""
    return [asdict(run) for run in _store(request).list()]


@router.post("/api/runs")
def new_run(body: NewRun, request: Request) -> dict:
    """Check the settings, store the run and start training it.

    Everything is checked before the run's directory is made, so a refused run leaves
    nothing behind.
    """
    worker = _worker(request)
    # Refused before the inputs load, which can take a while for a big dataset.
    worker.check_idle()
    inputs = check_can_train(request.app.state.data_dir, body.kind, body.config)
    run = worker.store.create(body.kind, body.config)
    try:
        worker.start(run.id, inputs=inputs)
    except LabError as error:
        # Another run started between the check above and now. Say why this one did not.
        worker.store.set_status(run.id, "failed", {"code": error.code, "message": error.message, "hint": error.hint})
        raise
    return _run(request, run.id)


@router.get("/api/runs/{run_id}")
def run(run_id: str, request: Request) -> dict:
    """One run: its settings, status, latest step, error and checkpoint steps."""
    return _run(request, run_id)


@router.get("/api/runs/{run_id}/metrics")
def metrics(run_id: str, request: Request) -> dict:
    """Every `run.step` row as `steps` and every `run.eval` row as `evals`, in order."""
    rows = _store(request).read_metrics(run_id)
    return {
        "steps": [row for row in rows if row.get("type") == "run.step"],
        "evals": [row for row in rows if row.get("type") == "run.eval"],
    }


def _require_active(request: Request, run_id: str) -> TrainingWorker:
    """The worker, if `run_id` exists and is the run it is training; else `run_not_active`."""
    run = _store(request).get(run_id)  # raises run_not_found
    worker = _worker(request)
    if worker.active_run_id != run_id:
        raise LabError(
            "run_not_active",
            f"The run {run_id} is not training (it is {run.status}).",
            "Pause, resume and stop apply to the run that is training now.",
            status=409,
        )
    return worker


@router.post("/api/runs/{run_id}/pause")
def pause(run_id: str, request: Request) -> dict:
    """Pause the run after the step it is on."""
    _require_active(request, run_id).pause()
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/resume")
def resume(run_id: str, request: Request) -> dict:
    """Let a paused run carry on."""
    _require_active(request, run_id).resume()
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/stop")
def stop(run_id: str, request: Request) -> dict:
    """Ask the run to save and stop; it is "stopped" once it has (watch for `run.status`)."""
    _require_active(request, run_id).stop()
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/continue")
def carry_on(run_id: str, request: Request) -> dict:
    """Carry an interrupted, stopped or failed run on from its last checkpoint."""
    _store(request).get(run_id)  # raises run_not_found
    _worker(request).start(run_id, resume=True)
    return _run(request, run_id)
