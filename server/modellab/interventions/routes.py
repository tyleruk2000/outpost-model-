"""The "Swap one activation" lesson's routes: check a pair, search for one, the map job, saved maps.

Every route reads one exact saved GPT step through the microscope's saved-state slot
(`checkpoint.evaluation_admission`), so a second reading is refused with
`model_state_busy` while one runs. Nothing here contacts anything outside the lab or
starts a process: `POST /start` starts one thread (`jobs.py`). A map is saved only by
`POST /save`, and deleted from Storage (the `intervention-map` deletion kind).
"""

from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.catalogue.owner import run_in_threadpool
from modellab.inspect.model_state_routes import ModelStateRoute
from modellab.interventions import job, pairs, records
from modellab.interventions.job import InterventionRequest
from modellab.interventions.jobs import InterventionJobs

MAX_PROMPT_CHARACTERS = 4_000  # far more than 32 tokens of any tokeniser the lab fits
MAX_ANSWER_CHARACTERS = 256


class InterventionRoute(ModelStateRoute):
    """The saved-state routes' handling, with room for two prompts."""

    body_limit = 64 * 1024
    limit_message = "The patching request exceeds 64 KiB."
    limit_hint = "Shorten the prompts and try again."


router = APIRouter(prefix="/api/interventions", route_class=InterventionRoute)
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]
Prompt = Annotated[str, Field(min_length=1, max_length=MAX_PROMPT_CHARACTERS)]
Answer = Annotated[str, Field(max_length=MAX_ANSWER_CHARACTERS)]
Ticket = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{32}$")]


class Saved(BaseModel):
    """One exact saved step: the run, the step, its revision, and the privacy confirmation."""

    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: RunId
    step: int = Field(ge=0)
    expected_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    confirm_private: bool = False


class Pair(Saved):
    """Two prompts and, optionally, the two answers (empty: the model's top token)."""

    clean: Prompt
    corrupted: Prompt
    clean_answer: Answer | None = None
    corrupted_answer: Answer | None = None


class Start(Pair):
    """A map: the pair, and up to two residual (layer, position) cells for the reverse patch."""

    # Bounded here; more than two are refused by the calculation with a plain message.
    # Each cell is [layer, position] (a strict model takes a JSON list, not a tuple).
    reverse_cells: list[Annotated[list[int], Field(min_length=2, max_length=2)]] | None = Field(
        default=None, max_length=8)


class Search(Saved):
    """The clean prompt to search one-token changes of."""

    clean: Prompt


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ticket: Ticket


def _jobs(request: Request) -> InterventionJobs:
    return request.app.state.interventions


def _request(body: Saved, mode: str, **fields) -> InterventionRequest:
    data = body.model_dump()
    cells = data.pop("reverse_cells", None)
    return InterventionRequest(mode=mode, reverse_cells=None if cells is None else tuple(map(tuple, cells)),
                               **{"corrupted": data.pop("corrupted", data["clean"]), **data, **fields})


@router.get("/overview")
def overview(request: Request):
    """The lesson's limits, what is kept, and whether a map is running."""
    return {
        "limits": {"min_positions": pairs.MIN_POSITIONS, "max_positions": pairs.MAX_POSITIONS,
                   "told_apart": pairs.TOLD_APART, "many_changes": pairs.MANY_CHANGES,
                   "max_runs": job.MAX_PATCHED_RUNS, "max_multiply_adds": job.MAX_MACS,
                   "max_archive_bytes": job.MAX_ARCHIVE_BYTES, "deadline_seconds": _jobs(request).deadline,
                   "check_deadline_seconds": _jobs(request).check_deadline, "ready_seconds": _jobs(request).ttl,
                   "differs": job.DIFFERS, "does_not_matter": job.DOES_NOT_MATTER,
                   "max_reverse_cells": job.MAX_REVERSE_CELLS, "max_prompt_characters": MAX_PROMPT_CHARACTERS},
        "kept": records.kept(request.app.state.data_dir),
        "busy": _jobs(request).occupied,
    }


@router.post("/check")
async def check(body: Pair, request: Request):
    """The pair checks: two forward passes, every check with its numbers, and what a map would run."""
    return await run_in_threadpool(_jobs(request).run_now, _request(body, "check"))


@router.post("/suggest")
async def suggest(body: Search, request: Request):
    """Search one-token changes of the clean prompt for a corrupted prompt the model tells apart."""
    return await run_in_threadpool(_jobs(request).run_now, _request(body, "suggest"))


@router.post("/start", status_code=202)
async def start(body: Start, request: Request):
    """Start one map in the background; returns its status with the ticket."""
    return _jobs(request).start(_request(body, "patch"))


@router.post("/status")
def status(body: Claim, request: Request):
    """The job's state and progress, its map once ready, its saved record once saved."""
    return _jobs(request).status(body.ticket)


@router.post("/cancel")
def cancel(body: Claim, request: Request):
    """Stop the map at its next check; nothing it made is kept."""
    return _jobs(request).cancel(body.ticket)


@router.post("/save")
def save(body: Claim, request: Request):
    """Save the finished map as a record; returns its summary."""
    return _jobs(request).save(body.ticket)


@router.get("/records")
def saved_maps(request: Request):
    """Every saved map's summary, newest first, and what they keep against the bounds."""
    data_dir = request.app.state.data_dir
    return {"maps": records.list_maps(data_dir), "kept": records.kept(data_dir)}


@router.get("/records/{map_id}")
def saved_map(map_id: str, request: Request, confirm_private: bool = False):
    """One saved map, whole."""
    return records.read(request.app.state.data_dir, map_id, confirm_private=confirm_private)
