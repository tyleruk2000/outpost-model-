"""HTTP routes for datasets."""

from dataclasses import asdict

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from modellab.config import REPO_ROOT
from modellab.datasets.store import create_dataset, get_dataset, list_datasets

router = APIRouter()

DEFAULT_SOURCE = REPO_ROOT.parent / "outpost" / "docs"


class NewDataset(BaseModel):
    name: str = Field(min_length=1)
    source_dir: str | None = None


@router.get("/api/datasets")
def datasets(request: Request) -> list[dict]:
    return [asdict(info) for info in list_datasets(request.app.state.data_dir)]


@router.post("/api/datasets")
def new_dataset(body: NewDataset, request: Request) -> dict:
    return asdict(create_dataset(request.app.state.data_dir, body.name, body.source_dir))


# Registered before `/api/datasets/{dataset_id}` so "default-source" is not taken as an id.
@router.get("/api/datasets/default-source")
def default_source() -> dict:
    return {"path": str(DEFAULT_SOURCE), "exists": DEFAULT_SOURCE.is_dir()}


@router.get("/api/datasets/{dataset_id}")
def dataset(dataset_id: str, request: Request) -> dict:
    return asdict(get_dataset(request.app.state.data_dir, dataset_id))
