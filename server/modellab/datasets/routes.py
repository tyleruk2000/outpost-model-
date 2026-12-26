"""HTTP routes for datasets, uploads and the Hugging Face Hub."""

from dataclasses import asdict
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from modellab.catalogue.owner import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator, BaseModel, Field, ValidationError, model_validator

from modellab.config import REPO_ROOT
from modellab.datasets import hub, notes_snapshots, one_format, outpost_mcp_routes, pages, pipeline, received_mark, search, spark
from modellab.datasets.builds import cancel_dataset, retry_dataset
from modellab.datasets.cleaning import LABELS, CleaningStep
from modellab.datasets.sources import MAX_BYTES, PUBLIC_TEXTS, Source
from modellab.datasets.store import (
    Processor,
    convert_dataset,
    create_dataset,
    list_datasets,
    read_dataset,
    remove_old_files,
    split_sample,
)
from modellab.datasets.uploads import receive_upload
from modellab.errors import LabError
from modellab.hosts import require_page
from modellab.text_limits import DATASET_NAME, within_bytes

router = APIRouter()
router.include_router(outpost_mcp_routes.router)
router.include_router(notes_snapshots.router)
router.include_router(one_format.router)

DEFAULT_SOURCE = REPO_ROOT.parent / "outpost" / "docs"


def _shown(data_dir, info) -> dict:
    """The dataset as the browser reads it: its stored record and `received_from`, the
    mark of a dataset a control lab sent to this machine or None (`received_mark.py`)."""
    return {**asdict(info), "received_from": received_mark.mark(data_dir, info.id)}


def _dataset_name(name: str) -> str:
    if not within_bytes(name, DATASET_NAME.bytes):
        raise ValueError(f"Keep the name to {DATASET_NAME.bytes} UTF-8 bytes.")
    return name


class NewDataset(BaseModel):
    """A dataset to make: from `sources` in order, or (the older form) from the folder
    `source_dir`, or the built-in sample when neither is given."""

    # At most DATASET_NAME (`text_limits.py`): its characters, and its bytes.
    name: Annotated[str, Field(min_length=1, max_length=DATASET_NAME.characters),
                    AfterValidator(_dataset_name)]
    sources: list[Source] | None = Field(default=None, min_length=1)
    source_dir: str | None = None
    private: bool = Field(default=False, strict=True)
    # The cleaning steps to apply, in order (`cleaning.py`); none unless asked for.
    cleaning: list[CleaningStep] | None = Field(default=None, max_length=len(LABELS))
    processor: Processor = "python"


@router.get("/api/datasets")
def datasets(request: Request) -> list[dict]:
    """Every dataset, newest first, including any still building or that failed."""
    return [_dataset_details(request.app.state.data_dir, info, documents=False) for info in list_datasets(request.app.state.data_dir)]


# The most a request to make a dataset may hold: pasted text up to its limit, and room
# for the rest of the request around it.
BODY_LIMIT = MAX_BYTES + 1_000_000


def _too_large() -> LabError:
    return LabError(
        "request_too_large",
        f"The request is larger than the limit of {BODY_LIMIT // 1_000_000} MB.",
        "Paste less text, or upload it as a file.",
        status=413,
    )


@router.post("/api/datasets")
async def new_dataset(request: Request) -> dict:
    """Make a dataset; a small one comes back "ready", any other "building", finishing in
    the background (`dataset.progress`, then `dataset.ready` or `dataset.failed`).

    The body is read here, not by FastAPI, so its size is limited as it arrives.
    """
    length = request.headers.get("content-length", "")
    if length.isdecimal() and int(length) > BODY_LIMIT:
        raise _too_large()
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > BODY_LIMIT:
            raise _too_large()
    # A body must say it is JSON; an empty one is the usual 422 for a missing body.
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if body and media_type != "application/json" and not media_type.endswith("+json"):
        raise LabError(
            "unsupported_media_type",
            f"A new dataset is described in JSON, not {media_type or 'a body of no stated type'}.",
            "Send the request with Content-Type: application/json.",
            status=415,
        )
    try:
        parsed = NewDataset.model_validate_json(bytes(body))
    except ValidationError as error:
        # The same 422 FastAPI gives for a body it reads itself.
        raise RequestValidationError([{**problem, "loc": ("body", *problem["loc"])} for problem in error.errors()]) from None
    state = request.app.state
    # A small request waits for the reader child, away from the event loop.
    made = await run_in_threadpool(
        create_dataset,
        state.data_dir,
        parsed.name,
        parsed.source_dir,
        parsed.sources,
        state.bus,
        parsed.cleaning,
        private=(parsed.private if "private" in parsed.model_fields_set else
                 any(source.type == "outpost_mcp" for source in parsed.sources or [])),
        processor=parsed.processor,
    )
    return _shown(state.data_dir, made)


@router.post("/api/uploads")
async def upload(request: Request) -> dict:
    """Store one file sent as multipart form data, for a dataset's `upload` source."""
    headers = request.headers
    info = await receive_upload(
        request.app.state.data_dir, headers.get("content-type", ""), headers.get("content-length"), request.stream()
    )
    return {"id": info.id, "name": info.name, "bytes": info.bytes}


class ArchiveSelection(BaseModel):
    """Only explicitly chosen ZIP members become dataset sources."""
    model_config = {"extra": "forbid"}
    members: list[Annotated[str, Field(min_length=1, max_length=65535)]] = Field(min_length=1, max_length=2048)


@router.get("/api/uploads/{upload_id}/archive")
def archive_preview(upload_id: str, request: Request, response: Response) -> dict:
    """Preview the directory of a local ZIP without creating a dataset."""
    from modellab.datasets.archive_uploads import preview_archive
    response.headers["Cache-Control"] = "no-store"
    return preview_archive(request.app.state.data_dir, upload_id)


@router.post("/api/uploads/{upload_id}/archive")
async def archive_import(upload_id: str, request: Request, response: Response) -> dict:
    """Bound selection JSON before decoding, then copy chosen local ZIP members."""
    from modellab.datasets.archive_uploads import import_archive
    # A 1 MiB ZIP directory may need six JSON bytes per character after escaping.
    limit = 6 * 1024**2
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limit:
            raise LabError("archive_selection_too_large", "The ZIP selection request is too large.",
                           "Select fewer files at a time.", status=413)
        raw.extend(chunk)
    try:
        body = ArchiveSelection.model_validate_json(raw)
    except ValidationError as error:
        raise RequestValidationError([{**problem, "loc": ("body", *problem["loc"])} for problem in error.errors()]) from None
    response.headers["Cache-Control"] = "no-store"
    return await run_in_threadpool(import_archive, request.app.state.data_dir, upload_id, body.members)


# Registered before `/api/datasets/{dataset_id}` so these names are not taken as ids.
@router.get("/api/datasets/processors")
def processors() -> dict:
    """Local installation evidence for each dataset processor."""
    return spark.processors()


@router.get("/api/datasets/default-source")
def default_source(request: Request) -> dict:
    from modellab.path_policy import confined_path

    try:
        confined_path(request.app.state.data_dir, DEFAULT_SOURCE)
    except LabError:
        return {"path": "", "exists": False}
    return {"path": str(DEFAULT_SOURCE), "exists": DEFAULT_SOURCE.is_dir()}


@router.get("/api/datasets/public-texts")
def public_texts() -> list[dict]:
    """The well-known public texts a dataset can download (nothing is fetched to list them)."""
    # One over 50 MB is downloaded in the background, once its size is confirmed (`confirmed_bytes`).
    return [{"sha256": None, **entry, "needs_download": entry["bytes"] > MAX_BYTES} for entry in PUBLIC_TEXTS]


def _dataset_details(data_dir, info, *, documents=True):
    from modellab.datasets.linked import availability
    result = _shown(data_dir, info)
    if state := availability(data_dir, info, documents=documents):
        result["source_availability"] = state
    for source in result.get("sources", []):
        source.pop("documents", None)
    return result


@router.get("/api/datasets/{dataset_id}")
def dataset(dataset_id: str, request: Request) -> dict:
    return _dataset_details(request.app.state.data_dir, read_dataset(request.app.state.data_dir, dataset_id))


@router.post("/api/datasets/{dataset_id}/cancel")
def cancel(dataset_id: str, request: Request) -> dict:
    """Stop making a dataset that is building; it becomes "failed" (cancelled)."""
    state = request.app.state
    return _shown(state.data_dir, cancel_dataset(state.data_dir, dataset_id, state.bus))


@router.post("/api/datasets/{dataset_id}/retry")
def retry(dataset_id: str, request: Request) -> dict:
    """Make a failed, cancelled or interrupted dataset again, from what it was asked for."""
    state = request.app.state
    return _shown(state.data_dir, retry_dataset(state.data_dir, dataset_id, state.bus))


class SearchPage(BaseModel):
    file: int = Field(default=0, ge=0, le=99_999)
    group: int = Field(default=0, ge=0, le=2**31 - 1)


class TextSearch(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    split: Literal["train", "val"] = "train"
    cursor: SearchPage = Field(default_factory=SearchPage)
    match_case: bool = False
    exact_cursor: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def _cursor_matches_mode(self):
        if self.match_case and "cursor" in self.model_fields_set:
            raise ValueError("cursor is only available for case-insensitive search")
        if "exact_cursor" in self.model_fields_set and (not self.match_case or self.exact_cursor is None):
            raise ValueError("exact_cursor must be a string and requires match_case to be true")
        return self


@router.get("/api/datasets/{dataset_id}/sample")
def sample(dataset_id: str, request: Request, split: Literal["train", "val"] = "val",
           chars: int = Query(512, ge=1, le=4096)) -> dict:
    """A bounded prefix of the stored split in Unicode characters."""
    return split_sample(request.app.state.data_dir, dataset_id, split, chars)


@router.get("/api/datasets/{dataset_id}/data")
def saved_data(dataset_id: str, request: Request, split: Literal["train", "val"] = "train",
               cursor: str | None = Query(None, max_length=512), with_origin: bool = False) -> dict:
    """The next page of the saved training or validation text, in its original order."""
    return pages.read_page(request.app.state.data_dir, dataset_id, split, cursor, with_origin=with_origin)


@router.post("/api/datasets/{dataset_id}/search")
def search_text(dataset_id: str, body: TextSearch, request: Request) -> dict:
    """Read one part of the stored split, on request. Keep the phrase out of URLs."""
    return search.search(request.app.state.data_dir, dataset_id, body.split, body.query, body.cursor.model_dump(),
                         match_case=body.match_case, exact_cursor=body.exact_cursor)


@router.get("/api/datasets/{dataset_id}/pipeline")
def dataset_pipeline(dataset_id: str, request: Request) -> dict:
    """The dataset's pipeline stage by stage: sources, cleaning, records, token shards
    and the loader, with its own counts and an example from each file format."""
    return pipeline.describe(request.app.state.data_dir, dataset_id)


@router.post("/api/datasets/{dataset_id}/convert")
def convert(dataset_id: str, request: Request) -> dict:
    """Convert a dataset kept as text files to records; its text files are kept. A large
    one converts in the background (`converting` true; `dataset.progress` with stage
    "convert", then `dataset.converted` or `dataset.conversion_failed`)."""
    state = request.app.state
    info, in_background = convert_dataset(state.data_dir, dataset_id, state.bus)
    return {**_shown(state.data_dir, info), "converting": in_background}


@router.delete("/api/datasets/{dataset_id}/old-files")
def old_files(dataset_id: str, request: Request) -> dict:
    """Remove the text files a converted dataset kept, once its records are checked."""
    return _shown(request.app.state.data_dir, remove_old_files(request.app.state.data_dir, dataset_id))


# ---------------------------------------------------------------- the Hugging Face Hub
# Each of these fetches from the Hub, and only because the person searched or opened a
# dataset, so each needs the header only the lab's own page sends (`hosts.require_page`);
# plain functions, so FastAPI runs them off the event loop.


@router.get("/api/hub/datasets", dependencies=[Depends(require_page)])
def hub_search(search: str = Query("", max_length=200), limit: int = Query(20, ge=1, le=hub.SEARCH_LIMIT)) -> dict:
    """Public text datasets on the Hugging Face Hub matching `search`: {results, filtered}."""
    return hub.search(search, limit)


# The id holds a slash ("owner/name"), so the rest of the path is the id; it is checked
# against the Hub's id form before any request is made.
@router.get("/api/hub/datasets/{dataset_id:path}", dependencies=[Depends(require_page)])
def hub_dataset(
    dataset_id: str, config: str | None = Query(None, max_length=200), split: str | None = Query(None, max_length=200)
) -> dict:
    """One dataset on the Hub: its licence, card, configurations, splits and columns, and
    a preview of the first rows of `config`/`split`."""
    return hub.dataset_detail(dataset_id, config, split)
