"""Train tokenisers from datasets and keep them under `<data>/tokenisers/<id>/`.

Each tokeniser directory holds `info.json` (a `TokeniserInfo`) and, once training has
finished, `tokeniser.json` (what the tokeniser's `to_json` returned). A tokeniser is
listed as soon as its `info.json` exists; its status says whether it can be used yet.

A character tokeniser is trained before the request is answered. A byte-pair tokeniser
takes seconds or more, so it is trained in a background thread: it is listed as
"training" at once, reports progress on the event bus, and becomes "ready" or "failed".
"""

import json
import logging
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, TypedDict

from modellab.datasets.store import get_dataset, load_split
from modellab.errors import LabError
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.bpe import BYTE_COUNT, DEFAULT_VOCAB_SIZE, BPETokeniser, Merge, check_vocab_size
from modellab.tokenisers.char import CharTokeniser

logger = logging.getLogger(__name__)

TokeniserType = Literal["char", "bpe"]
Status = Literal["ready", "training", "failed"]

# How to rebuild each type from its `tokeniser.json`.
TOKENISER_CLASSES: dict[str, type[Tokeniser]] = {"char": CharTokeniser, "bpe": BPETokeniser}

# A progress event after every this many merges: often enough for a smooth progress
# bar, rarely enough not to flood the browser with events.
PROGRESS_EVERY = 16

_ID_PATTERN = re.compile(r"[0-9a-f]{12}")


class Publisher(Protocol):
    """Anything with the event bus's `publish`."""

    def publish(self, event: dict) -> None:
        """Deliver `event` to whoever is listening; may be called from any thread."""
        ...


class ErrorInfo(TypedDict):
    """Why a tokeniser failed, in the same shape as a `LabError` sent to the browser."""

    code: str
    message: str
    hint: str | None


@dataclass
class TokeniserInfo:
    """A tokeniser's description: what it was trained on and whether it is ready to use."""

    id: str
    type: str
    dataset_id: str
    vocab_size: int
    status: Status
    created_at: str
    error: ErrorInfo | None = None  # why training failed, when the status is "failed"


def _tokenisers_dir(data_dir: Path) -> Path:
    """The folder that holds every tokeniser's own folder."""
    return Path(data_dir) / "tokenisers"


def _write_json(path: Path, value: dict) -> None:
    """Write through a temporary file and rename it into place, so a reader never sees half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _save_trained(data_dir: Path, bus: Publisher, info: TokeniserInfo, tokeniser: Tokeniser) -> TokeniserInfo:
    """Store a finished tokeniser, mark it ready and announce it.

    The tokeniser file is written before `info.json` says "ready", so a tokeniser that
    is listed as ready can always be loaded. A type that trains in the background
    writes its `info.json` as "training" first and calls this when it is done.
    """
    directory = _tokenisers_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "tokeniser.json", tokeniser.to_json())
    info = replace(info, vocab_size=tokeniser.vocab_size, status="ready")
    _write_json(directory / "info.json", asdict(info))
    bus.publish({"type": "tokeniser.ready", "tokeniser_id": info.id})
    return info


def _new_info(type: str, dataset_id: str, vocab_size: int) -> TokeniserInfo:
    """The description of a tokeniser about to be trained, with a fresh id."""
    return TokeniserInfo(
        id=uuid.uuid4().hex[:12],
        type=type,
        dataset_id=dataset_id,
        vocab_size=vocab_size,
        status="training",  # `_save_trained` marks it ready as it stores it
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _mark_failed(data_dir: Path, info: TokeniserInfo, error: ErrorInfo) -> TokeniserInfo:
    """Record that a tokeniser cannot be used, and why."""
    info = replace(info, status="failed", error=error)
    _write_json(_tokenisers_dir(data_dir) / info.id / "info.json", asdict(info))
    return info


def _train_bpe(data_dir: Path, bus: Publisher, info: TokeniserInfo, text: str) -> None:
    """Train a byte-pair tokeniser and store it; runs in its own thread.

    Whatever goes wrong, the tokeniser ends up "ready" or "failed", never left as
    "training" with no thread working on it.
    """
    total = info.vocab_size - BYTE_COUNT

    def report_progress(merge: Merge) -> None:
        done = merge["index"] + 1
        if done % PROGRESS_EVERY == 0:
            bus.publish({"type": "tokeniser.progress", "tokeniser_id": info.id, "done": done, "total": total})

    try:
        tokeniser = BPETokeniser.train(text, info.vocab_size, on_merge=report_progress)
        _save_trained(data_dir, bus, info, tokeniser)
    except Exception as error:
        # There is no request to send this error back on, so it is stored with the
        # tokeniser for the browser to show, and logged in full for whoever runs the lab.
        logger.exception("Training tokeniser %s failed", info.id)
        if isinstance(error, LabError):
            reason: ErrorInfo = {"code": error.code, "message": error.message, "hint": error.hint}
        else:
            reason = {
                "code": "training_failed",
                "message": f"Training the byte-pair tokeniser failed: {error}",
                "hint": "Try making it again; if it fails again, the lab's log has the details.",
            }
        _mark_failed(data_dir, info, reason)
        bus.publish({"type": "tokeniser.failed", "tokeniser_id": info.id})


def create_tokeniser(
    data_dir: Path,
    bus: Publisher,
    dataset_id: str,
    type: TokeniserType,
    vocab_size: int | None,
) -> TokeniserInfo:
    """Train a new tokeniser of `type` on the training split of a dataset.

    Only the training split is used, so validation text stays unseen: characters that
    appear only there show up as unknown tokens, as they would in a new prompt.
    `vocab_size` is the size to train a byte-pair tokeniser to (1,024 if None); a
    character tokeniser ignores it, since its size is the number of distinct characters.
    A byte-pair tokeniser is returned while still "training"; watch for its
    `tokeniser.ready` or `tokeniser.failed` event.
    """
    if type not in TOKENISER_CLASSES:
        raise LabError(
            "bad_tokeniser_type",
            f"There is no tokeniser of type {type!r}.",
            "Choose the character or the byte-pair tokeniser.",
        )
    if type == "bpe":
        vocab_size = DEFAULT_VOCAB_SIZE if vocab_size is None else vocab_size
        check_vocab_size(vocab_size)  # refuse a bad size now, not later in the thread
    get_dataset(data_dir, dataset_id)  # raises dataset_not_found
    text = load_split(data_dir, dataset_id, "train")

    if type == "char":
        # A character tokeniser trains in a moment, so it is trained here, before replying.
        tokeniser = CharTokeniser.train(text)
        return _save_trained(data_dir, bus, _new_info(type, dataset_id, tokeniser.vocab_size), tokeniser)

    # List the tokeniser as "training" before the thread starts, so it is visible at once.
    info = _new_info(type, dataset_id, vocab_size)
    directory = _tokenisers_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=True)
    _write_json(directory / "info.json", asdict(info))
    # A daemon thread does not keep the server running when it is asked to stop; a
    # tokeniser left "training" that way is marked failed the next time the lab starts.
    thread = threading.Thread(target=_train_bpe, args=(data_dir, bus, info, text), name=f"tokeniser-{info.id}", daemon=True)
    thread.start()
    return info


def fail_interrupted_training(data_dir: Path) -> None:
    """Mark as failed every tokeniser still "training", for use when the lab starts.

    No thread survives a restart, so a tokeniser that was training when the lab stopped
    would otherwise stay "training" for ever.
    """
    for info in list_tokenisers(data_dir):
        if info.status == "training":
            _mark_failed(
                data_dir,
                info,
                {
                    "code": "training_interrupted",
                    "message": "Training was interrupted because the lab stopped before it finished.",
                    "hint": "Make the tokeniser again.",
                },
            )


def _tokeniser_dir(data_dir: Path, tokeniser_id: str) -> Path:
    """The directory of an existing tokeniser; ids that are not ours never reach the filesystem."""
    path = _tokenisers_dir(data_dir) / tokeniser_id
    if not _ID_PATTERN.fullmatch(tokeniser_id) or not (path / "info.json").is_file():
        raise LabError(
            "tokeniser_not_found",
            f"There is no tokeniser with the id {tokeniser_id!r}.",
            "Choose a tokeniser from the list, or make a new one.",
            status=404,
        )
    return path


def _read_info(directory: Path) -> TokeniserInfo:
    """The `info.json` in `directory`; raises OSError, ValueError or TypeError if it is damaged."""
    return TokeniserInfo(**json.loads((directory / "info.json").read_text(encoding="utf-8")))


def _unreadable(data_dir: Path, tokeniser_id: str, name: str, error: Exception) -> LabError:
    """The error for a tokeniser whose `name` file is damaged: which one, and what to do."""
    return LabError(
        "tokeniser_unreadable",
        f"Tokeniser {tokeniser_id}'s {name} cannot be read ({type(error).__name__}), so it cannot be used.",
        f"Delete the folder tokenisers/{tokeniser_id} from the data folder ({Path(data_dir)}) and make it again.",
        status=500,
    )


def get_tokeniser(data_dir: Path, tokeniser_id: str) -> TokeniserInfo:
    """The description of the tokeniser with this id; raises `tokeniser_not_found` if
    there is none and `tokeniser_unreadable` if its info.json is damaged."""
    directory = _tokeniser_dir(data_dir, tokeniser_id)
    try:
        return _read_info(directory)
    except (OSError, ValueError, TypeError) as error:
        raise _unreadable(data_dir, tokeniser_id, "info.json", error) from error


def list_tokenisers(data_dir: Path) -> list[TokeniserInfo]:
    """Every tokeniser, newest first; one whose `info.json` cannot be read is left out."""
    tokenisers = _tokenisers_dir(data_dir)
    if not tokenisers.is_dir():
        return []
    found = []
    for path in tokenisers.iterdir():
        if not (_ID_PATTERN.fullmatch(path.name) and (path / "info.json").is_file()):
            continue
        try:
            found.append(_read_info(path))
        except (OSError, ValueError, TypeError):
            # A damaged file (cut short, edited by hand) should not hide every other
            # tokeniser, so it is skipped and logged instead of failing the whole list.
            logger.warning("Skipping tokeniser %s: its info.json cannot be read", path.name, exc_info=True)
    # Sorting on the id as well keeps tokenisers made in the same second in a fixed order.
    return sorted(found, key=lambda info: (info.created_at, info.id), reverse=True)


def load_tokeniser(data_dir: Path, tokeniser_id: str) -> Tokeniser:
    """The trained tokeniser with this id, ready to encode and decode."""
    info = get_tokeniser(data_dir, tokeniser_id)
    if info.status != "ready":
        raise LabError(
            "tokeniser_not_ready",
            f"The tokeniser {tokeniser_id!r} is {info.status}, so it cannot be used.",
            "Wait for training to finish, or make a new tokeniser.",
            status=409,
        )
    tokeniser_class = TOKENISER_CLASSES.get(info.type)
    if tokeniser_class is None:
        raise LabError(
            "tokeniser_unsupported",
            f"The tokeniser {tokeniser_id!r} is of type {info.type!r}, which this lab cannot load.",
            "Make a new tokeniser of a type the lab offers.",
        )
    try:
        data = json.loads((_tokeniser_dir(data_dir, tokeniser_id) / "tokeniser.json").read_text(encoding="utf-8"))
        return tokeniser_class.from_json(data)
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise _unreadable(data_dir, tokeniser_id, "tokeniser.json", error) from error
