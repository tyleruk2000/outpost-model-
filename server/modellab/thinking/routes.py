"""`/api/thinking`: the questions, a connection to local Ollama, runs and saved records.

Nothing here contacts Ollama except Connect and a run, each started by the person.
"""

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import steps
from .questions import questions
from .runs import LISTED, MAX_LISTED, SETTINGS, ThinkingRuns, load, saved_runs
from .steps_runs import StepsRuns
from .steps_runs import load as steps_load
from .steps_runs import recorded as steps_recorded
from .steps_runs import saved_runs as steps_saved
from .template import MARKS, mark_lines, render_prompt

router = APIRouter(prefix="/api/thinking")
Tag = Annotated[str, Field(min_length=3, max_length=256)]


class RunRequest(BaseModel):
    """One question, one installed model at its observed digest, thinking on or off."""
    model_config = ConfigDict(extra="forbid")
    question_id: str = Field(min_length=1, max_length=32, pattern="^[a-z-]+$")
    model: Tag
    digest: str = Field(pattern=r"^(?:sha256:)?[a-f0-9]{64}$")
    think: bool


def _runs(request: Request) -> ThinkingRuns:
    return request.app.state.thinking_runs


@router.get("")
def overview(request: Request, runs: Annotated[int, Query(ge=1, le=MAX_LISTED)] = LISTED):
    """The fixed questions and settings, the newest `runs` saved runs and any run in progress. No model call."""
    listed, total = saved_runs(request.app.state.data_dir, runs)
    return {"questions": questions(), "settings": SETTINGS, "runs": listed, "runs_total": total,
            "active": _runs(request).active(),
            "marks": {name: meaning for name, (_, meaning) in MARKS.items()}}


def _model_view(model: dict) -> dict:
    template = model.get("template")
    example = [{"role": "user", "content": "<question>"}]
    return {**model, "thinking": "thinking" in model.get("capabilities", ()),
            "template_lines": mark_lines(template) if template is not None else None,
            "renders": render_prompt(model.get("template_sha256"), example, True) is not None}


@router.post("/connect")
def connect(request: Request):
    """Ask the configured local Ollama for its version and installed models, with templates."""
    provider = request.app.state.knowledge_ollama
    found = request.app.state.knowledge.inspect(lambda check_stop: provider.discover(check_stop=check_stop))
    return {**found, "models": [_model_view(model) for model in found["models"]]}


@router.post("/runs")
def start(body: RunRequest, request: Request):
    """Start one run. The reply streams into the job; the record is saved when it ends."""
    job = _runs(request).start(request.app.state.knowledge_ollama, body.question_id, body.model,
                               body.digest, body.think)
    return JSONResponse(job, status_code=202)


@router.get("/jobs/{job_id}")
def job(job_id: str, request: Request):
    """A run's state and the text that has arrived so far."""
    return _runs(request).status(job_id)


@router.delete("/jobs/{job_id}")
def stop(job_id: str, request: Request):
    """Ask a running job to stop. The text that arrived is saved."""
    return _runs(request).stop(job_id)


@router.get("/runs/{run_id}")
def saved(run_id: str, request: Request):
    """One saved run, exactly as recorded."""
    return load(request.app.state.data_dir, run_id)


# ---- the worked-steps exercise: the lab's own Tiny GPT trained three ways (steps.py) ----

class StepsRequest(BaseModel):
    """How many seeds (each trains all three forms) and how many updates per model."""
    model_config = ConfigDict(extra="forbid")
    seeds: int = Field(ge=1, le=steps.MAX_SEEDS)
    steps: int


def _steps(request: Request) -> StepsRuns:
    return request.app.state.thinking_steps


@router.get("/steps")
def steps_overview(request: Request):
    """The exercise's fixed settings, the three forms on one example, the recorded result, saved runs. Trains nothing."""
    listed, total = steps_saved(request.app.state.data_dir)
    train, checked = steps.split()
    return {"settings": steps.train_settings(), "step_choices": list(steps.STEP_CHOICES), "max_seeds": steps.MAX_SEEDS,
            "eval_every": steps.EVAL_EVERY, "trained_problems": len(train), "held_pairs": steps.HELD_PAIRS,
            "checked": len(checked), "examples": {form: steps.line(47, 38, form) for form in steps.FORMS},
            "recorded": steps_recorded(), "runs": listed, "runs_total": total, "active": _steps(request).active()}


@router.post("/steps/runs")
def steps_start(body: StepsRequest, request: Request):
    """Start training on this computer's CPU. Contacts nothing outside the lab."""
    return JSONResponse(_steps(request).start(body.seeds, body.steps), status_code=202)


@router.get("/steps/jobs/{job_id}")
def steps_job(job_id: str, request: Request):
    """A training job's progress: the form and seed training now and every check so far."""
    return _steps(request).status(job_id)


@router.delete("/steps/jobs/{job_id}")
def steps_stop(job_id: str, request: Request):
    """Stop at the next update. A stopped run is not saved."""
    return _steps(request).stop(job_id)


@router.get("/steps/runs/{run_id}")
def steps_saved_run(run_id: str, request: Request):
    """One saved run, exactly as recorded."""
    return steps_load(request.app.state.data_dir, run_id)
