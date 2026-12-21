"""The Hub lesson's routes, all under `/api/hub-lesson`.

This module holds the passive status route. Each later part of the lesson owns its own
router module (an `APIRouter()` with no prefix, paths such as `/download`) and adds one
`router.include_router(...)` line at the end of this file; `app.py` includes this router
once, so it needs no further change.
"""

from fastapi import APIRouter, Request

from modellab.hub_lesson import catalogue, hub_check

router = APIRouter(prefix="/api/hub-lesson")


@router.get("")
def status(request: Request):
    """The recorded facts and what is on this computer. Starts nothing, reads no file's
    bytes and connects to nothing: opening the page is safe offline."""
    data_dir = request.app.state.data_dir
    return {
        **catalogue.recorded(),
        "model_files": catalogue.files_state(data_dir, "model"),
        "picture": catalogue.files_state(data_dir, "picture"),
        **catalogue.local_tools(),
        "latest_run": catalogue.latest_run(data_dir),
    }


# Each later task's router, one line each (keep every line when merging):
router.include_router(hub_check.router)
