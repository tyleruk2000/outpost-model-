"""`/api/evaluation`: the evaluation lesson's sets, plans, runs, report and held-out check.

The routes take ids only: a set, a run, a setting or a call's key; the lab reads the set and
the runs itself, so a figure is always made from what it keeps.

**What contacts Ollama**, each only as the direct result of a press on the page: `POST
/connect` (lists the models and their digests), `POST /runs` and `POST /runs/{id}/resume`
(list the models again, then send the plan's unsaved calls), `POST /sets/{id}/held-out`
(only when held-out calls are still to be made: it starts that run) and `POST
/calls/{key}/again` (one call, sent again). Each needs the header only the lab's own page
sends (`hosts.require_page`), as the lab's other routes that connect to another program
do. Every other route reads or writes the lesson's files only; opening the page, editing a
set, planning and reading a report send nothing.

**Who can start a run.** Every `/api` route is behind the lab's host and origin checks (no
page on another site can send to it, `hosts.py`), the access token when the lab requires
one (`access.py`, which lets this computer in without it) and the data reset's gate; the
model-calling routes also need the page's header. In network mode without an access token,
as the owner's lab runs, that means any program on the network that can reach the lab's
address with an allowed host name and sends `x-modellab-page: 1` can start a run, as it can
start an Agents lab batch; a browser page on another site cannot.

Deleting a set (with its runs) or the saved replies goes through Storage's deletion
question (`/api/deletions/evaluation/…`, `deletion_kinds.py`), never a route here.
"""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from modellab.errors import LabError
from modellab.hosts import require_page

from . import cases as case_sets
from . import stats, views
from .runner import EvaluationLab

router = APIRouter(prefix="/api/evaluation")
SET_ID = r"^[a-z0-9][a-z0-9-]{0,63}$"
RUN_ID = r"^r-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}$"
KEY = r"^[0-9a-f]{64}$"
SetId = Annotated[str, Field(pattern=SET_ID)]
SetPath = Annotated[str, Path(pattern=SET_ID)]
RunPath = Annotated[str, Path(pattern=RUN_ID)]
KeyPath = Annotated[str, Path(pattern=KEY)]
RunIds = Annotated[list[str] | None, Query(max_length=200)]
Settings = Annotated[list[str] | None, Query(max_length=24)]
Scorer = Annotated[str, Query(pattern=r"^(strict|tolerant|anywhere|exact-text)$")]


SET_BODY_BYTES = 2 * case_sets.MAX_SET_BYTES  # a set's body, spaced as a page may send it
PLAN_BODY_BYTES = 64 * 1024  # a plan's settings: ids, seeds and a few numbers


def _lab(request: Request) -> EvaluationLab:
    return request.app.state.evaluation


async def _body(request: Request, limit: int) -> object:
    """The request's JSON, read only up to `limit` bytes (413 past it, before any is parsed);
    not JSON, or nested too deep to read, is refused (422)."""
    def too_large() -> LabError:
        return LabError("evaluation_request_too_large", f"The request is larger than {limit // 1024} KiB, the "
                        "most this lesson reads.", "Send fewer cases or shorter text.", 413)
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large()
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limit:
            raise too_large()
        raw.extend(chunk)
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise LabError("invalid_request", "The request was not valid JSON (or was nested too deep to read).",
                       "Correct the request and try again.", 422) from None


async def _plan_body(request: Request) -> "PlanRequest":
    try:
        return PlanRequest.model_validate(await _body(request, PLAN_BODY_BYTES))
    except ValidationError:
        raise LabError("invalid_request", "The request was not valid: it names a set (set_id) and a plan's "
                       "settings (spec), and nothing else.", "Correct the fields named and try again.", 422) from None


class Generate(BaseModel):
    """Cases to add to a set: drawn from a template with a seed, into one part."""
    model_config = ConfigDict(extra="forbid")
    template: str = Field(min_length=1, max_length=64)
    seed: int = Field(ge=0, le=2**31 - 1)
    count: int = Field(ge=1, le=case_sets.MAX_CASES)
    part: str = Field(pattern=r"^(tuning|held-out)$")


class PlanRequest(BaseModel):
    """A plan of a kept set: the settings (`plan.make`'s or `judge.make`'s spec)."""
    model_config = ConfigDict(extra="forbid")
    set_id: SetId
    spec: dict[str, Any]


class HeldOut(BaseModel):
    """The held-out check of the setting chosen on the tuning cases (its id from the report)."""
    model_config = ConfigDict(extra="forbid")
    setting: str = Field(min_length=1, max_length=400)
    start: bool = True


class Again(BaseModel):
    """The set whose runs made the call to ask again."""
    model_config = ConfigDict(extra="forbid")
    set_id: SetId


@router.get("")
def overview(request: Request):
    """Sets, runs, the run going, the reply store's size, the models last listed, limits. Sends nothing."""
    return views.overview(_lab(request))


@router.post("/connect", dependencies=[Depends(require_page)])
def connect(request: Request):
    """List Ollama's models with their digests (by the press); plans are made with this list."""
    return _lab(request).connect()


@router.post("/sets")
async def make_set(request: Request):
    """Make a set: the garden set, a generated one, or one written on the page. 201 with the set."""
    body = await _body(request, SET_BODY_BYTES)
    return JSONResponse(await run_in_threadpool(_lab(request).sets.create, body), status_code=201)


@router.get("/sets/{set_id}")
def one_set(set_id: SetPath, request: Request):
    """One set, whole."""
    return _lab(request).sets.get(set_id)


@router.put("/sets/{set_id}")
async def change_set(set_id: SetPath, request: Request):
    """Keep a set's new name, cases, prompts and own judge prompts, checked first."""
    body = await _body(request, SET_BODY_BYTES)
    return await run_in_threadpool(_lab(request).sets.change, set_id, body)


@router.post("/sets/{set_id}/generate")
def generate(set_id: SetPath, body: Generate, request: Request):
    """Add cases drawn from a template with a seed to one part of the set."""
    return _lab(request).sets.generate(set_id, body.template, body.seed, body.count, body.part)


@router.get("/sets/{set_id}/report")
def set_report(set_id: SetPath, request: Request, runs: RunIds = None, settings: Settings = None,
               focus: Annotated[list[str] | None, Query(max_length=2)] = None, scorer: Scorer = "tolerant",
               simulations: bool = True):
    """Every figure of the page's sections 2 to 6 and 8, on the tuning cases. Sends nothing."""
    return views.report(_lab(request), set_id, runs=runs, scorer=scorer, settings=settings, focus=focus or (),
                        simulations=simulations)


@router.get("/sets/{set_id}/resample")
def resample(set_id: SetPath, request: Request, setting: Annotated[str, Query(min_length=1, max_length=400)],
             draw: Annotated[int, Query(ge=1, le=stats.DRAWS)] = 1, runs: RunIds = None,
             scorer: Scorer = "tolerant"):
    """One resample of a setting's finished tuning cases: one of the bootstrap's own draws."""
    return views.resample(_lab(request), set_id, setting, draw, runs=runs, scorer=scorer)


@router.get("/sets/{set_id}/calls/{key}")
def one_call(set_id: SetPath, key: KeyPath, request: Request):
    """One scoring call of the set's runs, with its saved reply (not for a held-out case)."""
    return views.call(_lab(request), set_id, key)


@router.post("/sets/{set_id}/held-out", dependencies=[Depends(require_page)])
def held_out(set_id: SetPath, body: HeldOut, request: Request):
    """Look once at the held-out cases with the chosen setting: counted, or a run started first (202)."""
    status, answer = views.held_out(_lab(request), set_id, body.setting, body.start)
    return JSONResponse(answer, status_code=status)


@router.post("/plans")
async def make_plan(request: Request):
    """A plan's calls, how many are saved, the estimate and every refusal. Sends nothing."""
    body = await _plan_body(request)
    return await run_in_threadpool(views.plan, _lab(request), body.set_id, body.spec)


@router.post("/runs", dependencies=[Depends(require_page)])
async def start(request: Request):
    """Start a planned run in the background (202): the models are listed again, then the calls sent."""
    body = await _plan_body(request)
    lab = _lab(request)
    started = await run_in_threadpool(lambda: lab.start(lab.sets.get(body.set_id), body.spec))
    return JSONResponse(started, status_code=202)


@router.get("/runs/{run_id}")
def one_run(run_id: RunPath, request: Request):
    """A run's state, progress and lines so far (no held-out outcome). Sends nothing."""
    return views.run(_lab(request), run_id)


@router.get("/runs/{run_id}/judge")
def judge_report(run_id: RunPath, request: Request):
    """Every figure of the judge tab for one judge run. Sends nothing."""
    return views.judge_report(_lab(request), run_id)


@router.post("/runs/{run_id}/stop")
def stop(run_id: RunPath, request: Request):
    """Stop after the call in flight; sends nothing new."""
    return _lab(request).stop(run_id)


@router.post("/runs/{run_id}/resume", dependencies=[Depends(require_page)])
def resume(run_id: RunPath, request: Request):
    """A new run with the same settings, from the set as it is now: only unsaved calls are sent (202)."""
    lab = _lab(request)
    record = lab.run(run_id)
    return JSONResponse(lab.resume(run_id, lab.sets.get(record.get("set_id"))), status_code=202)


@router.post("/calls/{key}/again", dependencies=[Depends(require_page)])
def again(key: KeyPath, body: Again, request: Request):
    """Send one saved call again, bypassing the store, and compare the reply's bytes. Keeps nothing."""
    lab = _lab(request)
    return lab.again(lab.sets.get(body.set_id), key)


@router.get("/cases-needed")
def cases_needed(p1: Annotated[float, Query(ge=0, le=1)], p2: Annotated[float, Query(ge=0, le=1)]):
    """Cases per setting to tell two typed pass rates apart, and the interval's width. Sends nothing."""
    return views.cases_needed(p1, p2)
