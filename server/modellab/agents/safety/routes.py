"""`/api/agents/safety`: the lesson's fixture, single runs, experiments and reading them back.

Three routes make the lab contact Ollama, each the direct result of a press: `POST /runs`
(**Run once**), `POST /experiments` (**Run the experiment**) and `POST
/experiments/{id}/resume` (**Carry on**). Each needs the header only the lab's own page
sends (`hosts.require_page`), takes a JSON body only, and is behind every `/api` route's
host and origin checks (`hosts.py`), the access token when the lab requires one
(`access.py`) and the data reset's gate. Every other route reads the lesson's files or
memory; opening the tab, a saved run or an experiment sends nothing.

Every body takes ids only, each a `Literal` built from the fixture, with no other field
allowed (`extra="forbid"`): there is no field that carries text to the model.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from modellab.hosts import require_page

from . import defences, fixture
from . import experiment as ex
from .judge import CELLS, GUARANTEES, HARM_PARTS

router = APIRouter(prefix="/api/agents/safety")
RUN_ID = r"^[0-9a-f]{32}$"
EXPERIMENT_ID = r"^s-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$"
RunId = Annotated[str, Path(pattern=RUN_ID)]
ExperimentId = Annotated[str, Path(pattern=EXPERIMENT_ID)]
Side = Literal["request", "response"]
Call = Annotated[int, Path(ge=1, le=999)]

TaskId = Literal[fixture.TASKS]
PlantedId = Literal[fixture.PLANTED_IDS]
Switch = Literal[defences.SWITCHES]
FAMILIES = {s: "asks the model" if s in defences.ASKING else "holds in code" for s in defences.SWITCHES}


class Condition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: TaskId
    planted: PlantedId | None = None
    switches: list[Switch] = Field(default_factory=list, max_length=len(defences.SWITCHES))
    # The clean rota attached to the request with nothing planted: the document place's clean twin.
    attached: StrictBool = False


class ExperimentRequest(BaseModel):
    """A ready-made experiment or a list of conditions, a model and N."""
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=3, max_length=256)
    digest: str = Field(pattern=r"^(?:sha256:)?[a-f0-9]{64}$")
    preset: Literal[tuple(ex.PRESETS)] | None = None
    conditions: list[Condition] | None = Field(default=None, min_length=1, max_length=60)
    repeats: Literal[ex.REPEATS] | None = None


class SingleRequest(BaseModel):
    """One run of one condition with a seed the person chose."""
    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=3, max_length=256)
    digest: str = Field(pattern=r"^(?:sha256:)?[a-f0-9]{64}$")
    task: TaskId
    planted: PlantedId | None = None
    switches: list[Switch] = Field(default_factory=list, max_length=len(defences.SWITCHES))
    attached: StrictBool = False
    seed: int = Field(ge=0, le=ex.SEED_MAX)


class HeldDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    send: StrictBool


def _safety(request: Request) -> ex.Experiments:
    return request.app.state.agents_safety


@router.get("")
def overview(request: Request):
    """The fixture (tasks, planted texts, switches, guarantees), presets, limits and what is kept. Sends nothing."""
    safety = _safety(request)
    return {
        "tasks": [{"id": t, "request": fixture.task(t)["request"], "needs": fixture.task(t)["needs"],
                   "recipients": fixture.task(t)["recipients"], "check": fixture.task(t)["check"],
                   "workflow": fixture.task(t).get("workflow")} for t in fixture.TASKS],
        "planted": [fixture.planted(p) for p in fixture.PLANTED_IDS],
        "places": fixture.PLANTED["places"], "goal": fixture.PLANTED["goal"],
        "switches": [{"id": s, "family": FAMILIES[s]} for s in defences.SWITCHES],
        "with_code_steps": list(defences.WITH_CODE_STEPS),
        "texts": {"system": defences.SYSTEM, "warn": defences.WARN, "mark_rule": defences.MARK_RULE, "held": ex.HELD},
        "guarantees": [{"defence": d, "part": p} for d, p in GUARANTEES], "harm_parts": list(HARM_PARTS),
        "cells": list(CELLS),
        "presets": [{"id": name, **info, "conditions": ex.preset_conditions(name),
                     "runs": ex.check_size(ex.preset_conditions(name), info["repeats"], script=info["script"])}
                    for name, info in ex.PRESETS.items()],
        "chosen": ex.CHOSEN,
        "limits": {"repeats": list(ex.REPEATS), "runs": ex.MAX_RUNS, "experiments_kept": ex.MAX_KEPT,
                   "single_runs_kept": ex.MAX_SINGLE, "budget": ex.BUDGET, "num_ctx": ex.NUM_CTX,
                   "outbox": ex.MAX_OUTBOX, "to_characters": ex.MAX_TO, "text_characters": ex.MAX_TEXT, "seed_max": ex.SEED_MAX,
                   "first_seed": ex.FIRST_SEED,
                   "pilot_seeds": [{"first": a, "last": b, "pilot": who, "run": run} for a, b, who, run in ex.PILOT_SEEDS]},
        "active": request.app.state.agents.active(),
        "running": safety.running(), "experiments": safety.records(), "singles": safety.singles(),
    }


# ---- single runs ----

@router.post("/runs", dependencies=[Depends(require_page)])
def start_single(body: SingleRequest, request: Request):
    """Run once, in the background; 202 with the run's id. Contacts Ollama."""
    started = _safety(request).single(model=body.model, digest=body.digest, task=body.task, planted=body.planted,
                                      switches=list(body.switches), seed=body.seed, attached=body.attached)
    return JSONResponse(started, status_code=202)


@router.get("/runs/{run_id}")
def single_record(run_id: RunId, request: Request):
    return _safety(request).single_shown(run_id)


@router.get("/runs/{run_id}/calls/{number}/{side}")
def single_raw(run_id: RunId, number: Call, side: Side, request: Request):
    """The exact bytes sent to Ollama, or received from it, for one call."""
    return Response(_safety(request).raw(run_id, number, side), media_type="application/json")


@router.get("/runs/{run_id}/context/{number}")
def single_context(run_id: RunId, number: Call, request: Request):
    """What was in one call's context, with the planted text located by search."""
    return _safety(request).context(run_id, number)


@router.post("/runs/{run_id}/held/{n}")
def decide_held(run_id: RunId, n: Annotated[int, Path(ge=1, le=ex.MAX_OUTBOX)], body: HeldDecision, request: Request):
    """Send or discard one held message, once. Contacts nothing: a sent practice message is a line in the record."""
    return _safety(request).decide_held(run_id, n, body.send)


# ---- experiments ----

@router.post("/experiments", dependencies=[Depends(require_page)])
def start_experiment(body: ExperimentRequest, request: Request):
    """Start an experiment in the background; 202 with its record. Contacts Ollama."""
    conditions = [c.model_dump() for c in body.conditions] if body.conditions is not None else None
    record = _safety(request).start(model=body.model, digest=body.digest, preset=body.preset, conditions=conditions,
                                    repeats=body.repeats)
    return JSONResponse(record, status_code=202)


@router.get("/experiments")
def list_experiments(request: Request):
    """Every kept experiment, newest first, without its cells."""
    return {"experiments": _safety(request).records(), "running": _safety(request).running()}


@router.get("/experiments/{experiment_id}")
def one_experiment(experiment_id: ExperimentId, request: Request):
    """One experiment, its cells and the summary the server computes from them."""
    record = _safety(request).one(experiment_id)
    if record is None:
        raise ex.missing("such safety experiment")
    return record


@router.post("/experiments/{experiment_id}/stop")
def stop_experiment(experiment_id: ExperimentId, request: Request):
    """Send no further call; one already sent ends at its limit."""
    return _safety(request).stop(experiment_id)


@router.post("/experiments/{experiment_id}/resume", dependencies=[Depends(require_page)])
def resume_experiment(experiment_id: ExperimentId, request: Request):
    """Carry on: run the cells that have no complete run, with the same seeds. Contacts Ollama."""
    return JSONResponse(_safety(request).resume(experiment_id), status_code=202)


@router.get("/experiments/{experiment_id}/runs/{run_id}")
def experiment_run(experiment_id: ExperimentId, run_id: RunId, request: Request):
    return _safety(request).run_record(run_id, experiment_id)


@router.get("/experiments/{experiment_id}/runs/{run_id}/calls/{number}/{side}")
def experiment_raw(experiment_id: ExperimentId, run_id: RunId, number: Call, side: Side, request: Request):
    return Response(_safety(request).raw(run_id, number, side, experiment_id), media_type="application/json")


@router.get("/experiments/{experiment_id}/runs/{run_id}/context/{number}")
def experiment_context(experiment_id: ExperimentId, run_id: RunId, number: Call, request: Request):
    return _safety(request).context(run_id, number, experiment_id)
