"""HTTP routes for datasets and uploads."""

from dataclasses import asdict

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from modellab.config import REPO_ROOT
from modellab.datasets.sources import PUBLIC_TEXTS, Source
from modellab.datasets.uploads import receive_upload
from modellab.datasets.store import create_dataset, list_datasets, read_dataset

router = APIRouter()

DEFAULT_SOURCE = REPO_ROOT.parent / "outpost" / "docs"


class NewDataset(BaseModel):
    """A dataset to make: from `sources` in order, or (the older form) from the folder
    `source_dir`, or the built-in sample when neither is given."""

    name: str = Field(min_length=1)
    sources: list[Source] | None = Field(default=None, min_length=1)
    source_dir: str | None = None


@router.get("/api/datasets")
def datasets(request: Request) -> list[dict]:
    """Every dataset, newest first, including any still building or that failed."""
    return [asdict(info) for info in list_datasets(request.app.state.data_dir)]


@router.post("/api/datasets")
def new_dataset(body: NewDataset, request: Request) -> dict:
    """Make a dataset; one that downloads something comes back "building" and finishes
    in the background (`dataset.progress`, then `dataset.ready` or `dataset.failed`)."""
    state = request.app.state
    return asdict(create_dataset(state.data_dir, body.name, body.source_dir, body.sources, state.bus))


@router.post("/api/uploads")
async def upload(request: Request) -> dict:
    """Store one file sent as multipart form data, for a dataset's `upload` source."""
    headers = request.headers
    info = await receive_upload(
        request.app.state.data_dir, headers.get("content-type", ""), headers.get("content-length"), request.stream()
    )
    return {"id": info.id, "name": info.name, "bytes": info.bytes}


# Registered before `/api/datasets/{dataset_id}` so these names are not taken as ids.
@router.get("/api/datasets/default-source")
def default_source() -> dict:
    return {"path": str(DEFAULT_SOURCE), "exists": DEFAULT_SOURCE.is_dir()}


@router.get("/api/datasets/public-texts")
def public_texts() -> list[dict]:
    """The well-known public texts a dataset can download (nothing is fetched to list them)."""
    return [dict(entry) for entry in PUBLIC_TEXTS]


@router.get("/api/datasets/{dataset_id}")
def dataset(dataset_id: str, request: Request) -> dict:
    return asdict(read_dataset(request.app.state.data_dir, dataset_id))
