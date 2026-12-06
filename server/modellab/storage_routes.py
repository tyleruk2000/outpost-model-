"""Space used by the lab's items and the actions on them from the Storage page."""

import re
import shutil
from pathlib import Path

from fastapi import APIRouter, Request

from modellab.agents.store import total_bytes as agents_bytes
from modellab.datasets import builds
from modellab.datasets.store import read_dataset
from modellab.datasets.uploads import UPLOAD_INFO, get_upload
from modellab.errors import LabError
from modellab.hardware import folder_bytes
from modellab.outpost_chat.store import total_bytes as outpost_chat_bytes
from modellab.staged_delete import finish_delete, recover_deletes, stage_delete
from modellab.storage import archive_status
from modellab.thinking.runs import disk_bytes as thinking_bytes
from modellab.learn_lookup.runs import disk_bytes as learn_lookup_bytes
from modellab.tokenisers.store import get_tokeniser

router = APIRouter()
_ITEM_ID = re.compile(r"[0-9a-f]{12}")
_METADATA = {"run": "config.json", "dataset": "info.json", "tokeniser": "info.json", "upload": UPLOAD_INFO}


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


# Kinds whose saved steps hold a copy of their corpus text, not only weights: a scratch
# encoder's file keeps `bundle_jsonl` (training/embedding_saved.py) and a MiniLM step
# keeps `input.bundle.jsonl` (examples/embeddings/minilm/saved.py).
_STEPS_HOLD_TEXT = frozenset({"embedding", "minilm"})


def saved_steps_privacy(kind: str, config: dict) -> dict:
    """What Archive would copy: {"private": True, False or None when the run's privacy
    record cannot be read, "saved_steps_hold_text": whether the files hold the text}.
    Archive asks for no confirmation (the owner chose its folder); the Storage page
    states this instead."""
    from modellab.datasets.provenance import private_training_warning

    private: bool | None
    try:
        if kind == "embedding":
            from modellab.training.embedding_input import INPUT_EVIDENCE
            record = config.get(INPUT_EVIDENCE)
            private = record.get("private") if isinstance(record, dict) else None
            private = private if type(private) is bool else None
        elif kind == "minilm":
            from modellab.training.minilm_input import recorded_evidence
            private = recorded_evidence(config)[1].private
        elif kind == "gpt2_lora":
            from modellab.fine_tuning.gpt2_training import recorded_inputs
            private = recorded_inputs(config).effective_private
        elif kind == "chat_tuning":
            private = False  # the fixed authored lesson (kinds/chat_tuning_kind.py)
        else:
            private = private_training_warning(config) is not None
    except (LabError, ValueError, TypeError, KeyError, AttributeError):
        private = None
    return {"private": private, "saved_steps_hold_text": kind in _STEPS_HOLD_TEXT}


def _storage_item(state, kind: str, item_id: str) -> dict:
    directory = _item_folder(state.data_dir, kind, item_id)
    if kind == "run":
        try:
            run = state.worker.store.get(item_id)
        except LabError as error:
            if error.code not in {"archive_files", "placed_weights_changed"}:
                raise
            # An unreadable archive record makes both the file sizes and their location unknown.
            return {"type": kind, "id": item_id, "name": "Run", "bytes": None, "archived": None,
                    "error": {"code": error.code, "message": error.message, "hint": error.hint}}
        return {
            "type": kind, "id": item_id, "name": "GPT run" if run.kind == "gpt" else f"{run.kind} run",
            "archived": run.archived, "bytes": run.disk_bytes, "archived_bytes": run.archive_bytes,
            **saved_steps_privacy(run.kind, run.config),
        }
    if kind == "dataset":
        name = read_dataset(state.data_dir, item_id).name
    elif kind == "tokeniser":
        tokeniser = get_tokeniser(state.data_dir, item_id)
        name = {"char": "Character tokeniser", "bpe": "Byte-pair tokeniser",
                "word": "Whole-word tokeniser"}.get(tokeniser.type, "Tokeniser")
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
    knowledge_bytes = state.knowledge.store.disk_bytes()
    thinking = thinking_bytes(state.data_dir)
    knowledge_bytes = None if knowledge_bytes is None or thinking is None else knowledge_bytes + thinking
    comparisons = learn_lookup_bytes(state.data_dir)
    knowledge_bytes = None if knowledge_bytes is None or comparisons is None else knowledge_bytes + comparisons
    if knowledge_bytes != 0:
        items.append({"type": "knowledge", "id": "knowledge_bases", "name": "Knowledge-base evidence, thinking runs and learn-or-look-up comparisons",
                      "bytes": knowledge_bytes, "archived": False})
    try:
        outpost_bytes = outpost_chat_bytes(state.data_dir)
    except (OSError, LabError):
        outpost_bytes = None
    if outpost_bytes != 0:
        items.append({"type": "outpost_chat", "id": "outpost_chat", "bytes": outpost_bytes, "archived": False,
                      "name": "Outpost case sets and model comparisons"})
    try:
        agent_bytes = agents_bytes(state.data_dir)
    except (OSError, LabError):
        agent_bytes = None
    if agent_bytes != 0:
        items.append({"type": "agents", "id": "agents", "bytes": agent_bytes, "archived": False,
                      "name": "Agents lab runs, journals and notes"})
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
    store = state.worker.store
    run = store.get(run_id, measure=False)
    if run.config.get("checkpoint_location_id", "local") != "local":
        raise LabError("external_run", "This run already keeps its weights on a named location.",
                       "Reconnect its location to read or resume it. Archiving is available for locally saved weights.", 409)

    def transfer():
        if action == "archive" and run.kind == "minilm":
            from modellab.training.minilm_saved import pending_checkpoint

            if pending_checkpoint(store.root / run_id) is not None:
                raise LabError("minilm_checkpoint_pending", "This run has an unfinished checkpoint publication.",
                               "Continue the run to clear the unfinished save before archiving.", status=409)
        return state.storage.start(run_id, action)

    return state.worker.storage_operation(run_id, transfer)


@router.post("/api/runs/{run_id}/archive", status_code=202)
def archive_run(run_id: str, request: Request) -> dict:
    """Begin copying a stopped run's checkpoints and snapshots to the marked archive."""
    return _transfer(request, run_id, "archive")


@router.post("/api/runs/{run_id}/restore", status_code=202)
def restore_run(run_id: str, request: Request) -> dict:
    """Begin bringing an archived run's saved steps back to the local data folder."""
    return _transfer(request, run_id, "restore")


def clear_interrupted_deletes(data_dir: Path) -> None:
    """Recover only deletions the lab recorded before setting an item aside."""
    for collection in ("uploads", "tokenisers"):
        recover_deletes(data_dir / collection)


@router.delete("/api/tokenisers/{tokeniser_id}")
def delete_tokeniser(tokeniser_id: str, request: Request) -> dict:
    """Remove a tokeniser once its training has finished and no run uses it."""
    state = request.app.state

    def stage() -> Path:
        directory = _item_folder(state.data_dir, "tokeniser", tokeniser_id)
        if get_tokeniser(state.data_dir, tokeniser_id).status == "training":
            raise LabError("tokeniser_training", "This tokeniser is still training.",
                           "Wait for training to finish before deleting it.", status=409)
        return stage_delete(directory)

    staged = state.worker.delete_tokeniser(tokeniser_id, stage)
    finish_delete(staged)
    return {"id": tokeniser_id, "deleted": True}


@router.delete("/api/uploads/{upload_id}")
def delete_upload(upload_id: str, request: Request) -> dict:
    """Remove the uploaded file. A finished dataset has its own copy."""
    data_dir = request.app.state.data_dir
    with builds.unused_upload(data_dir, upload_id):
        staged = stage_delete(_item_folder(data_dir, "upload", upload_id))
    finish_delete(staged)
    return {"id": upload_id, "deleted": True}
