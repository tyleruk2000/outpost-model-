"""`/api/agents`: the fixed tasks, tools and patterns; runs the person starts; saved evidence.

Nothing here contacts Ollama except Connect and Start, each pressed by the person.
Reading a saved run, its raw calls or its context view reads only local files.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from . import browser, browser_runs, durable, tasks, tools, workflows
from .runner import END_REASONS, MAX_CALLS, NUM_PREDICT, PATTERNS, react_prompt
from .service import CONTEXT_CHOICES, LISTED, MAX_BUDGET, MAX_REPEATS, AgentsLab
from .team import JUDGE_RUBRIC, MAX_WORKERS

router = APIRouter(prefix="/api/agents")


class StartRequest(BaseModel):
    """One batch: a pattern (or the team) on a task, with one installed model, repeated."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["pattern", "team", "workflow", "browser", "mcp"]
    task_id: str = Field(default="three-questions", min_length=1, max_length=40, pattern="^[a-z-]+$")
    pattern: Literal["fixed", "tool_loop", "react", "plan_execute",
                     "single", "chain", "routing", "sections", "votes", "evaluator", "approval", "durable",
                     "script", "agent", "code_mode", "both"] | None = None
    # Left out only by a browser task's fixed script, which calls no model; the service refuses it otherwise.
    model: str | None = Field(default=None, min_length=3, max_length=256)
    digest: str | None = Field(default=None, pattern=r"^(?:sha256:)?[a-f0-9]{64}$")
    judge_model: str | None = Field(default=None, min_length=3, max_length=256)
    repeats: int = Field(ge=1, le=MAX_REPEATS)
    num_ctx: int
    budget: int = Field(ge=1, le=max(MAX_BUDGET, browser_runs.MAX_STEPS))
    overflow: Literal["refuse", "cut"]
    votes: int = 3
    rounds: int = Field(default=3, ge=1, le=workflows.MAX_ROUNDS)
    fault: bool = False
    interrupt_at: Literal["extract", "formula", "write", "key", "effect"] | None = None
    keep: Literal["all", "last"] = "all"
    warn: bool = True
    several: Literal["first", "in_order"] = "first"
    # An MCP run's server: the practice records, or this lab's own while its MCP server is switched on.
    source: Literal["practice", "lab"] = "practice"


class Resume(BaseModel):
    """Resume an interrupted durable run from its journal, or start a copy again without it."""
    model_config = ConfigDict(extra="forbid")
    journal: bool


class Decision(BaseModel):
    """The person's answer at an approval point."""
    model_config = ConfigDict(extra="forbid")
    approve: bool


def _lab(request: Request) -> AgentsLab:
    return request.app.state.agents


@router.get("")
def overview(request: Request, runs: Annotated[int, Query(ge=1, le=500)] = LISTED):
    """Tasks, tools, patterns, limits and saved runs. Reads local files only; no model call."""
    listed, total = _lab(request).runs(runs)
    return {
        "tasks": [{**t, "rule": tasks.describe_rule(t["check"])} for t in tasks.tasks()],
        "team_task": tasks.team_task(), "tools": tools.definitions(), "verdicts": tools.VERDICTS,
        "patterns": PATTERNS, "end_reasons": END_REASONS, "react_prompt": react_prompt(), "judge_rubric": JUDGE_RUBRIC,
        "limits": {"repeats": MAX_REPEATS, "budget": MAX_BUDGET, "context_choices": list(CONTEXT_CHOICES), "num_predict": NUM_PREDICT,
                   "max_calls": MAX_CALLS, "max_workers": MAX_WORKERS, "max_parallel": workflows.MAX_PARALLEL,
                   "vote_choices": list(workflows.VOTE_CHOICES), "max_rounds": workflows.MAX_ROUNDS,
                   "note_chars": workflows.MAX_NOTE_CHARS, "interrupt_points": list(durable.POINTS)},
        "workflows": workflows.WORKFLOWS, "workflow_tasks": workflows.all_tasks(), "routes": workflows.routes(),
        "router_prompt": workflows.router_prompt(),
        "notes": tools.notes()["notes"], "private_keys": sorted(tools.notes()["private"]), "files": list(tools.files()),
        "browser": {"tasks": browser_runs.tasks(), "tools": browser.TOOLS, "patterns": browser_runs.PATTERNS,
                    "system": browser_runs.SYSTEM, "warning": browser_runs.WARNING, "left_out": browser_runs.LEFT_OUT,
                    "site": browser.site_map(),
                    "starts": {a: browser.read_page(a, browser.new_state()).public()
                               for a in dict.fromkeys(t.get("start", "/") for t in browser_runs.tasks())},
                    "limits": {"max_steps": browser_runs.MAX_STEPS, "default_steps": browser_runs.DEFAULT_STEPS,
                               "max_text": browser.MAX_TEXT}},
        "runs": listed, "runs_total": total, "active": _lab(request).progress(),
    }


@router.post("/connect")
def connect(request: Request):
    """Ask the local Ollama for its installed models and whether each lists tool calling."""
    return _lab(request).client.models()


@router.post("/runs")
def start(body: StartRequest, request: Request):
    """Start a batch in the background. Returns at once with its progress."""
    return JSONResponse(_lab(request).start(**body.model_dump()), status_code=202)


@router.get("/active")
def active(request: Request):
    return {"active": _lab(request).progress()}


@router.delete("/active")
def stop(request: Request):
    """Ask the batch to stop. A call already sent finishes; nothing new is sent."""
    return {"active": _lab(request).stop()}


@router.get("/runs/{run_id}")
def record(run_id: str, request: Request):
    """One saved run, exactly as recorded: calls, steps, answer and check."""
    return _lab(request).record(run_id)


@router.post("/runs/{run_id}/approval")
def approval(run_id: str, body: Decision, request: Request):
    """Approve or reject the action a workflow run is waiting on. Never runs it twice."""
    return _lab(request).decide(run_id, body.approve)


@router.post("/runs/{run_id}/resume")
def resume(run_id: str, body: Resume, request: Request):
    """Resume an interrupted durable run. Contacts Ollama to confirm the model, then runs in the background."""
    return JSONResponse(_lab(request).resume(run_id, body.journal), status_code=202)


@router.get("/runs/{run_id}/notes")
def notes(run_id: str, request: Request):
    """A durable run's notes file and scratch notes file, read back line by line."""
    return _lab(request).notes(run_id)


@router.get("/runs/{run_id}/note")
def note(run_id: str, request: Request):
    """The line an approved run wrote to its own notes file, read back from the file."""
    return {"text": _lab(request).note(run_id)}


@router.get("/runs/{run_id}/calls/{number}/context")
def context(run_id: str, number: int, request: Request):
    """What was in the context of one saved call, from its saved request bytes."""
    return _lab(request).context(run_id, number)


@router.get("/runs/{run_id}/calls/{number}/{side}")
def raw(run_id: str, number: int, side: Literal["request", "response"], request: Request):
    """The exact bytes sent to Ollama, or received from it, for one call."""
    return Response(_lab(request).raw(run_id, number, side), media_type="application/json")
