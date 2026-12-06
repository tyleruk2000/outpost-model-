"""`/api/thinking`: the questions, a connection to local Ollama, runs and saved records.

Nothing here contacts Ollama except Connect and a run, each started by the person.
"""

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .questions import questions
from .runs import LISTED, MAX_LISTED, SETTINGS, ThinkingRuns, load, saved_runs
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
