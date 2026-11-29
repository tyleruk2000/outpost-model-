"""Space used by the lab's items and the actions on them from the Storage page."""

import logging
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, Request

from modellab.datasets import builds
from modellab.datasets.store import read_dataset
from modellab.datasets.uploads import UPLOAD_INFO, get_upload
from modellab.errors import LabError
from modellab.hardware import folder_bytes
from modellab.storage import archive_status
from modellab.tokenisers.store import get_tokeniser

router = APIRouter()
logger = logging.getLogger(__name__)
_ITEM_ID = re.compile(r"[0-9a-f]{12}")
_METADATA = {"run": "config.json", "dataset": "info.json", "tokeniser": "info.json", "upload": UPLOAD_INFO}
_DELETING = ".deleting-"


def _item_folder(data_dir: Path, kind: str, item_id: str) -> Path:
    """Only a lab id under its own local folder, with its own plain metadata file."""
    root = data_dir / (kind + "s")
    directory = root / item_id
    metadata = [directory / _METADATA[kind]]
    if kind == "run":
        metadata.append(directory / "status.json")
    if (
        not _ITEM_ID.fullmatch(item_id) or root.is_symlink() or directory.is_symlink()
        or any(path.is_symlink() or not path.is_file() for path in metadata)
    ):
        raise LabError(f"{kind}_not_found", f"There is no {kind} with the id {item_id!r}.",
                       "Refresh Storage to see the items on this disk.", status=404)
    return directory


def _storage_item(state, kind: str, item_id: str) -> dict:
    directory = _item_folder(state.data_dir, kind, item_id)
    if kind == "run":
        run = state.worker.store.get(item_id)
        return {
            "type": kind, "id": item_id, "name": "GPT run" if run.kind == "gpt" else f"{run.kind} run",
            "archived": run.archived, "bytes": run.disk_bytes, "archived_bytes": run.archive_bytes,
        }
    if kind == "dataset":
        name = read_dataset(state.data_dir, item_id).name
    elif kind == "tokeniser":
        tokeniser = get_tokeniser(state.data_dir, item_id)
        name = "Character tokeniser" if tokeniser.type == "char" else "Byte-pair tokeniser"
    else:
        name = get_upload(state.data_dir, item_id).name
    return {
        "type": kind, "id": item_id, "name": name if isinstance(name, str) else item_id,
        "archived": False, "bytes": folder_bytes(directory),
    }


def _inventory(state) -> list[dict]:
    items = []
    for kind in _METADATA:
        root = state.data_dir / (kind + "s")
        if root.is_symlink() or not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not _ITEM_ID.fullmatch(entry.name):
                continue
            try:
                items.append(_storage_item(state, kind, entry.name))
            except (LabError, FileNotFoundError):
                # A damaged or just-deleted item does not hide its neighbours.
                continue
    return items


@router.get("/api/storage")
def storage(request: Request) -> dict:
    """Sizes of the local items, the archive's identity check and the latest transfers."""
    state = request.app.state
    disk = shutil.disk_usage(state.data_dir)
    # Once a transfer is reported complete, the inventory must see its new location.
    transfers = state.storage.progress()
    items = _inventory(state)
    run_ids = {item["id"] for item in items if item["type"] == "run"}
    return {
        "data_dir": str(state.data_dir.resolve()), "free_bytes": disk.free, "total_bytes": disk.total,
        "items": items, "archive": archive_status(state.data_dir),
        "transfers": [event for run_id, event in transfers.items() if run_id in run_ids],
    }


def _transfer(request: Request, run_id: str, action: str) -> dict:
    state = request.app.state
    return state.worker.storage_operation(run_id, lambda: state.storage.start(run_id, action))


@router.post("/api/runs/{run_id}/archive", status_code=202)
def archive_run(run_id: str, request: Request) -> dict:
    """Begin copying a stopped run's checkpoints and snapshots to the marked archive."""
    return _transfer(request, run_id, "archive")


@router.post("/api/runs/{run_id}/restore", status_code=202)
def restore_run(run_id: str, request: Request) -> dict:
    """Begin bringing an archived run's saved steps back to the local data folder."""
    return _transfer(request, run_id, "restore")


def _stage_delete(directory: Path) -> Path:
    """Take the item out of the listing before removing the first file inside it."""
    staged = directory.with_name(_DELETING + directory.name)
    try:
        directory.rename(staged)
    except OSError as error:
        raise LabError("delete_failed", f"Could not set {directory.name} aside for deletion.",
                       f"Check that the lab may change files in {directory.parent}.", status=500) from error
    return staged


def _finish_delete(staged: Path) -> None:
    try:
        shutil.rmtree(staged)  # Removes any links inside the folder as links.
    except OSError as error:
        raise LabError("delete_failed", f"Could not finish removing {staged.name}.",
                       f"Check that the lab may remove files in {staged} and restart it.", status=500) from error


def clear_interrupted_deletes(data_dir: Path) -> None:
    """Finish removing tokenisers and uploads that were set aside before a restart."""
    for name in ("uploads", "tokenisers"):
        root = data_dir / name
        if root.is_symlink() or not root.is_dir():
            continue
        for path in root.iterdir():
            if (path.name.startswith(_DELETING) and _ITEM_ID.fullmatch(path.name[len(_DELETING):])
                    and not path.is_symlink() and path.is_dir()):
                try:
                    _finish_delete(path)
                except LabError as error:
                    logger.warning("%s %s", error.message, error.hint)


@router.delete("/api/tokenisers/{tokeniser_id}")
def delete_tokeniser(tokeniser_id: str, request: Request) -> dict:
    """Remove a tokeniser once its training has finished and no run uses it."""
    state = request.app.state

    def stage() -> Path:
        directory = _item_folder(state.data_dir, "tokeniser", tokeniser_id)
        if get_tokeniser(state.data_dir, tokeniser_id).status == "training":
            raise LabError("tokeniser_training", "This tokeniser is still training.",
                           "Wait for training to finish before deleting it.", status=409)
        return _stage_delete(directory)

    staged = state.worker.delete_tokeniser(tokeniser_id, stage)
    _finish_delete(staged)
    return {"id": tokeniser_id, "deleted": True}


@router.delete("/api/uploads/{upload_id}")
def delete_upload(upload_id: str, request: Request) -> dict:
    """Remove the uploaded file. A finished dataset has its own copy."""
    data_dir = request.app.state.data_dir
    with builds.unused_upload(data_dir, upload_id):
        staged = _stage_delete(_item_folder(data_dir, "upload", upload_id))
    _finish_delete(staged)
    return {"id": upload_id, "deleted": True}
