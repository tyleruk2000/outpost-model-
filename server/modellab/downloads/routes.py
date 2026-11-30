"""HTTP routes for downloads: the lists, the plan, one download's page, and the controls.

A download is only ever started by a dataset build (`datasets/builds.py`), for a source
the person confirmed; these routes show downloads and control them. `POST
/api/downloads/check` asks a server for a file's size, so the person can confirm it
before a dataset is made from it: like everything else the lab fetches, only because
the person asked.
"""

from dataclasses import replace

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from modellab import hardware
from modellab.datasets import fetch as fe
from modellab.datasets.sources import MAX_BYTES, max_dataset_bytes
from modellab.downloads import fetcher
from modellab.downloads.service import (
    MAX_CONCURRENCY,
    MIN_RATE_LIMIT,
    DownloadService,
    unavailable,
)

router = APIRouter()

CHECK_SECONDS = 10.0  # the most `POST /api/downloads/check` waits for a server to start answering


def _service(request: Request) -> DownloadService:
    """The app's download manager; `downloads_unavailable` (503) if it could not start,
    in which case every other part of the lab still works."""
    service = request.app.state.downloads
    if service is None:
        raise request.app.state.downloads_failure or unavailable("it was not started")
    return service


@router.get("/api/downloads")
def downloads(request: Request) -> dict:
    """In progress (queue order), needing attention, and the first page of history."""
    return _service(request).lists()


@router.get("/api/downloads/history")
def history(request: Request, offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=200)) -> dict:
    return _service(request).history(offset, limit)


# Registered before the routes with an id, so "plan" and "settings" are never taken for one.
@router.get("/api/downloads/plan")
def plan(request: Request) -> dict:
    return _service(request).plan()


@router.get("/api/downloads/settings")
def settings(request: Request) -> dict:
    return dict(_service(request).settings)


class SettingsChange(BaseModel):
    """The download settings to change; one left out keeps its value. A speed limit of
    null is no limit."""

    model_config = ConfigDict(extra="forbid")
    download_location_id: str | None = Field(default=None, pattern=r"^(local|[a-f0-9]{32})$")
    concurrency: StrictInt | None = Field(default=None, ge=1, le=MAX_CONCURRENCY)
    rate_limit_bytes_per_second: StrictInt | None = Field(default=None, ge=MIN_RATE_LIMIT)


@router.put("/api/downloads/settings")
def change_settings(body: SettingsChange, request: Request) -> dict:
    changes = {name: getattr(body, name) for name in body.model_fields_set}
    if "concurrency" in changes and changes["concurrency"] is None:
        del changes["concurrency"]  # null is not a number of downloads at once
    if changes.get("download_location_id") is None:
        changes.pop("download_location_id", None)
    return _service(request).update_settings(changes)


@router.post("/api/downloads/pause-all")
def pause_all(request: Request) -> dict:
    return {"paused": _service(request).pause_all()}


@router.post("/api/downloads/resume-all")
def resume_all(request: Request) -> dict:
    return {"resumed": _service(request).resume_all()}


class SizeCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, max_length=2000)


@router.post("/api/downloads/check")
def check_size(body: SizeCheck, request: Request) -> dict:
    """The size of the file at `url`, and whether it can be downloaded here: over the
    50 MB a fetch holds it needs a download, which must fit on the disk with room to
    spare and within the per-dataset cap."""
    service = _service(request)
    fe.check_url(body.url, resolve=False)
    # Asked in the request, so held to a short first-byte time: a server that does not
    # answer in 10 seconds is said so, rather than keeping the page waiting.
    found = fetcher.probe(body.url, replace(service.rules, first_byte_seconds=min(service.rules.first_byte_seconds, CHECK_SECONDS)))
    lid = service.settings.get("download_location_id", "local")
    free = service._destination_free(lid)
    size = found["bytes"]
    cap = max_dataset_bytes()
    return {
        **found,
        "needs_download": size is None or size > MAX_BYTES,
        "fetch_limit_bytes": MAX_BYTES,
        "cap_bytes": cap,
        "over_cap": size is not None and size > cap,
        "free_bytes": free,
        # As a download and a build will judge it: the reserve now (1 GB, or three
        # checkpoints of the run ahead) and what the downloads under way still have to write.
        "reserve_bytes": (reserve := service.reserve()),
        "pending_bytes": (pending := service.pending_bytes(location_id=lid)),
        "fits": None if size is None or free is None else free - pending - size >= reserve,
    }


@router.delete("/api/downloads/set-aside/{record_id}")
def remove_set_aside(record_id: str, request: Request) -> dict:
    """Remove a record set aside at start-up (listed in `GET /api/downloads`, `set_aside`),
    with the download's own `files/<id>/` folder: nothing outside it is touched."""
    _service(request).remove_set_aside(record_id)
    return {"ok": True}


@router.get("/api/downloads/{download_id}")
def detail(download_id: str, request: Request) -> dict:
    return _service(request).detail(download_id)


@router.post("/api/downloads/{download_id}/pause")
def pause(download_id: str, request: Request) -> dict:
    return {"download": _service(request).pause(download_id)}


@router.post("/api/downloads/{download_id}/resume")
def resume(download_id: str, request: Request) -> dict:
    return {"download": _service(request).resume(download_id)}


@router.post("/api/downloads/{download_id}/cancel")
def cancel(download_id: str, request: Request) -> dict:
    return {"download": _service(request).cancel(download_id)}


@router.post("/api/downloads/{download_id}/retry")
def retry(download_id: str, request: Request) -> dict:
    return {"download": _service(request).retry(download_id)}


@router.delete("/api/downloads/{download_id}")
def remove(download_id: str, request: Request) -> dict:
    _service(request).remove(download_id)
    return {"ok": True}
