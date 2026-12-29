"""`/api/narrow`: the narrow-model lesson's overview, baselines, runs and reference arm.

Nothing here contacts anything outside the lab, except the reference arm's two routes that
the page's own buttons send (`require_page`): listing the local Ollama's models, and asking
one of them to correct the development slips, through the lab's loopback-only client.

The routes take ids the server made and settings checked against strict models: no route
value names a file (a run's id must match the server's own form before any folder is
opened). Every refusal is in the lab's shape (`code`, `message`, `hint`). Deleting a run
goes through Storage's deletion question (`/api/deletions/narrow-run/…`), never a route
here.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.hosts import require_page

from .jobs import MAX_TYPED, NarrowLab

router = APIRouter(prefix="/api/narrow")
RUN_ID = r"^nr-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}$"
RunPath = Annotated[str, Path(pattern=RUN_ID)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Run(Strict):
    """A run's settings; each left out takes the lesson's default (the frozen candidate, 3 seeds, both splits)."""

    candidate: Annotated[str, Field(min_length=1, max_length=64)] | None = None
    steps: int | None = None
    seeds: int | None = None
    splits: list[Literal["new", "known"]] | None = None


class Score(Strict):
    """Score the development cases, or read the authored test (a second read needs a reason)."""

    part: Literal["dev", "test"]
    reason: Annotated[str, Field(min_length=1, max_length=1000)] | None = None


class Typed(Strict):
    """One typed word for every arm of a run to answer."""

    word: Annotated[str, Field(min_length=1, max_length=MAX_TYPED)]


class Measure(Strict):
    """Measure one of the two prompted local models on the development slips (the first `limit`, or all)."""

    model: Annotated[str, Field(min_length=1, max_length=64)]  # one of `reference.MODELS`, checked there
    limit: int | None = None


def _lab(request: Request) -> NarrowLab:
    return request.app.state.narrow


def _given(body: BaseModel) -> dict:
    return {key: value for key, value in body.model_dump().items() if value is not None}


@router.get("")
def overview(request: Request) -> dict:
    """The word list, the split, the kinds of slip, the lines, the candidates, the authored test's counts, the look
    count, the limits and what is going."""
    return _lab(request).overview()


@router.get("/baselines")
def baselines(request: Request) -> dict:
    """The rule and the counted model on the development cases, case by case."""
    return _lab(request).baselines()


@router.get("/runs")
def runs(request: Request) -> list[dict]:
    """Every run, newest first; damaged ones listed as damaged."""
    return _lab(request).runs()


@router.post("/runs", status_code=202)
def start(body: Run, request: Request) -> dict:
    """Train a run in the background."""
    return _lab(request).start(_given(body))


@router.get("/runs/{run_id}")
def get_run(run_id: RunPath, request: Request) -> dict:
    """One run's record, progress, development scores, test counts and test reads."""
    return _lab(request).get(run_id)


@router.post("/runs/{run_id}/stop")
def stop(run_id: RunPath, request: Request) -> dict:
    """Stop the run between updates; the seed in flight is kept as stopped."""
    return _lab(request).stop(run_id)


@router.post("/runs/{run_id}/score")
def score(run_id: RunPath, body: Score, request: Request) -> dict:
    """Score the development cases again, or read the authored test once (counted in the lab-wide look count)."""
    return _lab(request).score(run_id, _given(body))


@router.post("/runs/{run_id}/answer")
def answer(run_id: RunPath, body: Typed, request: Request) -> dict:
    """Every arm's offer for one typed word; nothing is kept."""
    return _lab(request).answer(run_id, body.word)


@router.get("/reference")
def reference(request: Request) -> dict:
    """The prompted reference arm: its prompt, the models last listed, the measurement going and the latest of each
    model. Contacts nothing."""
    return _lab(request).reference.view()


@router.post("/reference/connect", dependencies=[Depends(require_page)])
def reference_connect(request: Request) -> dict:
    """List the models the local Ollama holds now (by the person's press)."""
    return _lab(request).reference.connect()


@router.post("/reference/runs", status_code=202, dependencies=[Depends(require_page)])
def reference_start(body: Measure, request: Request) -> dict:
    """Ask the chosen local model to correct each development slip, one call a slip, in the background."""
    return _lab(request).reference.start(_given(body))


@router.post("/reference/stop")
def reference_stop(request: Request) -> dict:
    """Stop the measurement between calls; the calls answered are kept."""
    return _lab(request).reference.stop()
