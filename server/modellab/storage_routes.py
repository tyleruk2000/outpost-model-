"""Space used by the lab's items and the actions on them from the Storage page."""

import os
import re
import shutil
import stat
from pathlib import Path

from fastapi import APIRouter, Request

from modellab.agents.store import total_bytes as agents_bytes
from modellab.agents.gateway.core import folder_bytes as gateway_bytes
from modellab.agents.safety.store import folder_bytes as safety_bytes
from modellab.datasets import received_mark as dataset_mark
from modellab.datasets.store import read_dataset
from modellab.datasets.uploads import UPLOAD_INFO, get_upload
from modellab.errors import LabError
from modellab.hardware import folder_bytes
from modellab.outpost_chat.store import total_bytes as outpost_chat_bytes
from modellab.staged_delete import recover_deletes
from modellab.storage import archive_status
from modellab.tokenisers import received_mark as tokeniser_mark
from modellab.tokenisers.store import get_tokeniser

router = APIRouter()
_ITEM_ID = re.compile(r"[0-9a-f]{12}")
_METADATA = {"run": "config.json", "dataset": "info.json", "tokeniser": "info.json", "upload": UPLOAD_INFO}


def item_folder(data_dir: Path, kind: str, item_id: str) -> Path:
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
    directory = item_folder(state.data_dir, kind, item_id)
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
    received = None
    if kind == "dataset":
        name = read_dataset(state.data_dir, item_id).name
        received = dataset_mark.mark(state.data_dir, item_id)
    elif kind == "tokeniser":
        tokeniser = get_tokeniser(state.data_dir, item_id)
        name = {"char": "Character tokeniser", "bpe": "Byte-pair tokeniser",
                "word": "Whole-word tokeniser"}.get(tokeniser.type, "Tokeniser")
        received = tokeniser_mark.mark(state.data_dir, item_id)
    else:
        name = get_upload(state.data_dir, item_id).name
    item = {
        "type": kind, "id": item_id, "name": name if isinstance(name, str) else item_id,
        "archived": False, "bytes": folder_bytes(directory),
    }
    if kind in ("dataset", "tokeniser"):
        # The name the control lab that sent it gave itself, "" if it gave none; None if
        # no control lab sent it (or its mark cannot be read: `received_mark.py`).
        item["received_from"] = received["controller_name"] if received is not None else None
    return item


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
    # Snapshots, searches and answer comparisons only. Practice attempts, thinking runs,
    # worked-steps runs and learn-or-look-up comparisons (also under knowledge_bases/) are
    # counted once, in their own catalogues under Other saved records (deletion_kinds.py),
    # where each can be deleted.
    knowledge_bytes = state.knowledge.store.disk_bytes()
    if knowledge_bytes != 0:
        items.append({"type": "knowledge", "id": "knowledge_bases", "name": "Knowledge-base evidence",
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
        # The gateway's files are under agents/ and counted above; their share is given too,
        # so the page can say how much "Delete the gateway's records" frees.
        try:
            gateway = gateway_bytes(state.data_dir)
        except (OSError, LabError):
            gateway = None
        # So are the safety lesson's experiments and runs (agents/safety/), deleted as their own kind.
        try:
            safety = safety_bytes(state.data_dir)
        except (OSError, LabError):
            safety = None
        items.append({"type": "agents", "id": "agents", "bytes": agent_bytes, "archived": False,
                      "name": "Agents lab runs, journals and notes", "gateway_bytes": gateway, "safety_bytes": safety})
    return items


# The top-level folder each kind of item above is kept in.
_FOLDER_OF = {"run": "runs", "dataset": "datasets", "tokeniser": "tokenisers", "upload": "uploads",
              "knowledge": "knowledge_bases", "outpost_chat": "outpost_chat", "agents": "agents"}


def _the_rest(data_dir: Path, items: list[dict]) -> list[dict]:
    """Everything else in the data folder, one row per top-level entry, so these and the
    stored items add up to the data folder once (the Storage page's "Where the space
    goes"): each entry is measured without following a link (a link
    counts as itself), less what the rows above already count from it (a run's archived
    bytes are outside the data folder, so only its local part). Embedding corpora, saved
    n-gram models, model trees, notes, downloads and settings are here, named as "Delete
    lab data" names them (`reset_data.COLLECTIONS`)."""
    from modellab.reset_data import COLLECTIONS

    counted: dict[str, int] = {}
    for item in items:
        if item.get("bytes") is not None and item["type"] in _FOLDER_OF:
            local = item["bytes"] - (item.get("archived_bytes") or 0 if item.get("archived") else 0)
            counted[_FOLDER_OF[item["type"]]] = counted.get(_FOLDER_OF[item["type"]], 0) + local
    rest = []
    try:
        entries = sorted(os.scandir(data_dir), key=lambda entry: entry.name)
    except OSError:
        return rest
    for entry in entries:
        try:
            size = folder_bytes(Path(entry.path)) if entry.is_dir(follow_symlinks=False) else entry.stat(follow_symlinks=False).st_size
        except FileNotFoundError:
            continue
        # A size that changed between the two readings (a run saving) is never negative.
        left = max(0, size - counted.get(entry.name, 0))
        if left == 0:
            continue
        if entry.name in counted:
            name = f"Other files in the {entry.name} folder"
        else:
            name = COLLECTIONS.get(entry.name, f"Other lab files: {entry.name}")
        row = {"type": "other", "id": entry.name, "name": name, "bytes": left, "archived": False}
        if entry.name == CHAT_JOBS and entry.is_dir(follow_symlinks=False):
            row["save_copies_bytes"] = _chat_save_copies(Path(entry.path))
        rest.append(row)
    return rest


CHAT_JOBS = "chat-tuning-jobs"


def _chat_save_copies(jobs: Path) -> int:
    """Bytes of the copies of saves the chat children left in their job folders.

    The training child writes each save to `<job>/output/step-N.safetensors`
    (examples/standard_tools/chat_tuning/worker.py) and the lab copies it into the run
    (tuning/chat_run.py, `publish`). A continued run and each comparison arm get a copy
    of the save they start from as `<job>/restore.safetensors` (tuning/chat_process.py,
    tuning/chat_evaluation.py). Nothing removes these copies (lab-w70); the files that
    write and would remove them are source-locked, so Storage says what the folder holds
    instead. Each file is measured without following a link, as `folder_bytes` measures
    the whole folder."""
    total = 0
    try:
        jobs_entries = list(os.scandir(jobs))
    except OSError:
        return 0
    for job in jobs_entries:
        if not job.is_dir(follow_symlinks=False):
            continue
        found = [Path(job.path) / "restore.safetensors"]
        output = Path(job.path) / "output"
        try:
            if output.is_dir() and not output.is_symlink():
                found += [Path(save.path) for save in os.scandir(output) if save.name.endswith(".safetensors")]
        except OSError:  # removed while it was read
            pass
        for path in found:
            try:
                mode = path.lstat()
            except OSError:
                continue
            if stat.S_ISREG(mode.st_mode):
                total += mode.st_size
    return total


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
        "items": items, "rest": _the_rest(state.data_dir, items), "archive": archive_status(state.data_dir),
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
