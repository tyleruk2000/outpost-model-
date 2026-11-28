"""HTTP routes for training runs: list, start, watch, pause, resume, stop, continue and delete."""

from dataclasses import asdict

from fastapi import APIRouter, Request
from pydantic import BaseModel

from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker, check_can_train

router = APIRouter()


class NewRun(BaseModel):
    """What to train: a run of model kind `kind` with its settings."""

    kind: str
    config: dict


class CarryOn(BaseModel):
    """Where to carry a run on from: its latest full checkpoint, the only step allowed."""

    step: int | None = None  # None: the latest full checkpoint


def _store(request: Request) -> RunStore:
    """The app's run store, which reads and writes the runs' files."""
    return request.app.state.worker.store


def _worker(request: Request) -> TrainingWorker:
    """The app's training worker, which runs one training run at a time."""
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
    # Checked again, with the run's creation, under the worker's lock: a second
    # request that loaded its inputs meanwhile is refused before it makes a run.
    run = worker.create_and_start(body.kind, body.config, inputs)
    return asdict(run)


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


@router.post("/api/runs/{run_id}/pause")
def pause(run_id: str, request: Request) -> dict:
    """Pause the run after the step it is on."""
    _worker(request).pause(run_id)
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/resume")
def resume(run_id: str, request: Request) -> dict:
    """Let a paused run carry on."""
    _worker(request).resume(run_id)
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/stop")
def stop(run_id: str, request: Request) -> dict:
    """Ask the run to save and stop; it is "stopped" once it has (watch for `run.status`)."""
    _worker(request).stop(run_id)
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/continue")
def carry_on(run_id: str, request: Request, body: CarryOn | None = None) -> dict:
    """Carry an interrupted, stopped or failed run on from its last full checkpoint.

    A snapshot step is refused with `needs_full_checkpoint`: it has no optimiser state.
    """
    _store(request).get(run_id)  # raises run_not_found
    _worker(request).start(run_id, resume=True, step=body.step if body else None)
    return _run(request, run_id)


@router.delete("/api/runs/{run_id}")
def delete_run(run_id: str, request: Request) -> dict:
    """Delete the run's folder (`runs/<id>/` under the data folder, and nothing else).

    Refused with `run_in_progress` while the run trains.
    """
    _worker(request).delete(run_id)
    return {"id": run_id, "deleted": True}


@router.delete("/api/runs/{run_id}/snapshots")
def delete_snapshots(run_id: str, request: Request) -> dict:
    """Delete the run's snapshots and keep its checkpoints; returns the run as it now is."""
    _worker(request).delete_snapshots(run_id)
    return _run(request, run_id)
