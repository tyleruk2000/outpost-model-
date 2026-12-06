"""The Classic models screen's routes: start a fit or a clustering, follow it, stop it, read run timings."""
from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.classic import boosting, kmeans, service

router = APIRouter(prefix="/api/classic")
CatalogueId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]


class Body(BaseModel):
    """Refuse unknown fields, wrong types and non-finite numbers."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Reference(Body):
    """A saved GPT step to score on the same held-back positions."""

    run_id: CatalogueId
    step: int = Field(ge=0)


class Fit(Body):
    """Which saved count model's inputs to use, and the boosting settings."""

    model_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    reference: Reference | None = None
    # Half scikit-learn's default of 100 trees: enough for the held-back curve to show
    # its shape, while every round's trees are still sent to the screen.
    boost_rounds: int = Field(default=50, ge=1, le=boosting.MAX_ROUNDS)
    # scikit-learn's default max_depth for GradientBoostingClassifier.
    boost_depth: int = Field(default=3, ge=1, le=boosting.MAX_DEPTH)


class Clusters(Body):
    """Which saved GPT step's embedding rows to group, into how many clusters."""

    run_id: CatalogueId
    step: int = Field(ge=0)
    # Few enough groups that each one's list of pieces can be read on one screen.
    k: int = Field(default=4, ge=2, le=service.MAX_CHOSEN_K)


@router.get("/limits")
def limits():
    """The bounds the screen shows beside its controls."""
    return {"max_train_rows": service.MAX_TRAIN_ROWS, "held_rows": service.TARGETS,
            "max_rounds": boosting.MAX_ROUNDS, "max_boost_depth": boosting.MAX_DEPTH,
            "learning_rate": boosting.LEARNING_RATE, "max_tree_depth": service.tree.MAX_DEPTH,
            "max_k": service.MAX_CHOSEN_K, "curve_max_k": kmeans.MAX_K, "max_cluster_rows": service.MAX_CLUSTER_ROWS,
            "min_timing_runs": service.MIN_TIMING_RUNS}


@router.post("/fit")
def fit(body: Fit, request: Request):
    """Start building the table and fitting all three models; returns the job's ID."""
    return {"job_id": request.app.state.classic.fit(body.model_dump())}


@router.post("/clusters")
def clusters(body: Clusters, request: Request):
    """Start k-means on a saved GPT step's embedding rows; returns the job's ID."""
    return {"job_id": request.app.state.classic.clusters(body.model_dump())}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    """The job's state and progress, with its result once it has finished."""
    return request.app.state.classic.status(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, request: Request):
    """Ask the running job to stop at its next check."""
    return request.app.state.classic.status(job_id, cancel=True)


@router.get("/timings")
def timings(request: Request):
    """Measured milliseconds per training step for every saved GPT run, with a fit when there are enough."""
    return service.timing_runs(request.app.state.data_dir)
