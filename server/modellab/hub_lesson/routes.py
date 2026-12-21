"""The Hub lesson's routes, all under `/api/hub-lesson`.

This module holds the passive status route. Each later part of the lesson owns its own
router module (an `APIRouter()` with no prefix, paths such as `/download`) and adds one
`router.include_router(...)` line at the end of this file; `app.py` includes this router
once, so it needs no further change.
"""

from fastapi import APIRouter, Request

from modellab.hub_lesson import assets, catalogue, hub_check, runs

router = APIRouter(prefix="/api/hub-lesson")


@router.get("")
def status(request: Request):
    """The recorded facts and what is on this computer. Starts nothing, reads no file's
    bytes and connects to nothing: opening the page is safe offline."""
    data_dir = request.app.state.data_dir
    hub_assets = getattr(request.app.state, "hub_assets", None)
    progress = {kind: hub_assets.progress(kind) if hub_assets is not None else {"downloads": [], "error": None}
                for kind in assets.KINDS}
    return {
        **catalogue.recorded(),
        "model_files": assets.files_state(data_dir, "model", hub_assets),
        "picture": assets.files_state(data_dir, "picture", hub_assets),
        # The Downloads entries of each kind's latest press (their progress is on
        # `/api/downloads/<id>`) and why it failed, if it did.
        "file_downloads": {kind: {"downloads": progress[kind]["downloads"], "error": progress[kind]["error"]}
                           for kind in assets.KINDS},
        **catalogue.local_tools(),
        # For step 4's commands: shown to the person on this computer, never logged.
        "paths": assets.paths(data_dir),
        # True only in the lab's Docker container, where the downloads are refused.
        "downloads_off": assets.downloads_off(),
        "latest_run": runs.latest_summary(request.app.state),
    }


# Each later task's router, one line each (keep every line when merging):
router.include_router(hub_check.router)
router.include_router(assets.router)
router.include_router(runs.router)
