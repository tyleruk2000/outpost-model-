"""The Model tree screen's routes: grow a tree, follow and stop the job, list and open saved trees."""

from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.model_tree import build

router = APIRouter(prefix="/api/model-tree")
TreeId = Annotated[str, Field(pattern=build.ID_PATTERN)]


class Grow(BaseModel):
    """Which finished fine-tune to grow from, the adapter's rank and learning rate."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    run_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    rank: Literal[1, 2, 4, 8] = build.DEFAULT_RANK
    # None: the fine-tune's own learning rate, so only the method differs.
    learning_rate: float | None = Field(default=None, ge=build.MIN_RATE, le=build.MAX_RATE)
    confirm_private: bool = False


@router.get("/limits")
def limits():
    """The choices the screen offers and the bounds it shows."""
    return {"ranks": list(build.RANKS), "default_rank": build.DEFAULT_RANK, "min_learning_rate": build.MIN_RATE,
            "max_learning_rate": build.MAX_RATE, "merge_tolerance": build.MERGE_TOLERANCE}


@router.post("/grow")
def grow(body: Grow, request: Request):
    """Start growing a tree from a finished native fine-tune; returns the job's ID."""
    return {"job_id": request.app.state.model_tree.grow(body.model_dump())}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    """The job's state and progress, with the saved tree's ID once it has finished."""
    return request.app.state.model_tree.status(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, request: Request):
    """Ask the running job to stop at its next check; nothing it made is kept."""
    return request.app.state.model_tree.status(job_id, cancel=True)


@router.get("/trees")
def trees(request: Request):
    """Every saved tree's summary, newest first."""
    return build.list_trees(request.app.state.data_dir)


@router.get("/trees/{tree_id}")
def tree(tree_id: str, request: Request, confirm_private: bool = False):
    """One saved tree with every node's measurements and the evidence."""
    return build.read_tree(request.app.state.data_dir, tree_id, confirm_private)
