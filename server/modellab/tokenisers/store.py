"""Train tokenisers from datasets and keep them under `<data>/tokenisers/<id>/`.

Each tokeniser directory holds `info.json` (a `TokeniserInfo`) and, once training has
finished, `tokeniser.json` (what the tokeniser's `to_json` returned). A tokeniser is
listed as soon as its `info.json` exists; its status says whether it can be used yet.

Whole-word and small character tokenisers finish fitting before the request returns.
A byte-pair tokeniser takes seconds or more, so it is trained in a child process
(`bpe_process.py`), watched by a background thread. It is listed as "training" at
once, reports progress on the event bus, and becomes "ready" or "failed".
"""

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from multiprocessing.context import SpawnProcess
from pathlib import Path
from queue import Empty
from typing import Literal, Protocol, TypedDict

from modellab.catalogue import owner as catalogue_owner
from modellab.datasets.store import DatasetInfo, using_dataset
from modellab.downloads.safefs import write_atomic, write_json_atomic
from modellab.errors import LabError
from modellab.tokenisers import bpe_process, fitting_input, word
from modellab.tokenisers.base import Tokeniser, TokeniserType
from modellab.tokenisers.bpe import BYTE_COUNT, DEFAULT_VOCAB_SIZE, MAX_VOCAB_SIZE, BPETokeniser, check_vocab_size
from modellab.tokenisers.char import CharTokeniser

logger = logging.getLogger(__name__)

Status = Literal["ready", "training", "failed"]

# How to rebuild each type from its `tokeniser.json`.
TOKENISER_CLASSES: dict[str, type[Tokeniser]] = {"char": CharTokeniser, "bpe": BPETokeniser, "word": word.WordTokeniser}

# A progress event after every this many merges: often enough for a smooth progress
# bar, rarely enough not to flood the browser with events.
PROGRESS_EVERY = 16
# A byte-pair tokeniser learns its merges from at most this much of the training split
# (characters, from the start): the most any dataset held before downloads (a 50 MB
# source). Learning merges is plain Python that counts every chunk of its text, so a
# larger text would take far longer and more memory for much the same merges.
BPE_TRAIN_CHARS = 50_000_000
# Bound whole-word fitting work and the number of distinct pieces counted in a request.
WORD_TRAIN_CHARS = 1_000_000
# A character tokeniser of a training split up to this many characters is trained in the
# request (a moment); a larger one on a thread of its own, reported as a byte-pair one is
# (`tokeniser.ready` or `tokeniser.failed`), since reading 20 GB takes minutes.
CHAR_IN_REQUEST_CHARS = 50_000_000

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
    fitting_input: dict | None = None


def _tokenisers_dir(data_dir: Path) -> Path:
    """The folder that holds every tokeniser's own folder."""
    return Path(data_dir) / "tokenisers"


def _stored_info(info: TokeniserInfo) -> dict:
    data = asdict(info)
    if info.fitting_input is None:
        del data["fitting_input"]
    return data


def _save_trained(data_dir: Path, bus: Publisher, info: TokeniserInfo, tokeniser: Tokeniser,
                  fitting: dict, *, active=None) -> TokeniserInfo:
    """Store a finished tokeniser, mark it ready and announce it.

    The tokeniser file is written before `info.json` says "ready", so a tokeniser that
    is listed as ready can always be loaded. A type that trains in the background
    writes its `info.json` as "training" first and calls this when it is done.
    """
    directory = _tokenisers_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=True)
    rules = directory / "tokeniser.json"
    raw = json.dumps(tokeniser.to_json(), indent=2).encode("utf-8")
    manifest = fitting_input.FittingInput(**fitting, tokeniser_sha256=hashlib.sha256(raw).hexdigest())
    write_atomic(rules, raw)
    info = replace(info, vocab_size=tokeniser.vocab_size, status="ready", fitting_input=manifest.model_dump())
    # The ready marker commits its receipt and exact rule digest together.
    with _children_lock:
        if active is not None and not active():
            rules.unlink(missing_ok=True)
            raise InterruptedError
        write_json_atomic(directory / "info.json", _stored_info(info))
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
    info = replace(info, status="failed", error=error, fitting_input=None)
    write_json_atomic(_tokenisers_dir(data_dir) / info.id / "info.json", _stored_info(info))
    return info


# The trainer the child runs; tests replace it with a module-level function of their own.
BPE_TRAIN: bpe_process.Train = bpe_process._train

# Children training right now, by tokeniser id, with the data folder each writes to, so
# stopping an app ends its own children (`stop_training`).
_children: dict[str, tuple[Path, SpawnProcess]] = {}
_children_lock = threading.Lock()
# Character tokenisers training on a thread of their own (a large dataset), by id, with
# the data folder and the flag that stops them. The tasks list reads this too.
_char_training: dict[str, tuple[Path, threading.Event]] = {}


def training_ids(data_dir: Path) -> tuple[list[str], set[str]]:
    """The ids of the tokenisers of `data_dir` training now: byte-pair (in a child) and
    character (on a thread)."""
    with _children_lock:
        bpe = [tokeniser_id for tokeniser_id, (folder, _) in _children.items() if Path(folder) == data_dir]
        chars = {tokeniser_id for tokeniser_id, (folder, _) in _char_training.items() if Path(folder) == data_dir}
        return bpe, chars

# How often the watcher looks up from the queue to see whether the child has died.
_WATCH_SECONDS = 0.25


def _failure(error: ErrorInfo | None, exitcode: int | None, stopped: bool) -> ErrorInfo:
    """Why training ended without a tokeniser, in the shape the browser shows."""
    if error is not None:
        return error
    if stopped:
        return {
            "code": "training_interrupted",
            "message": "Training was interrupted because the lab stopped before it finished.",
            "hint": "Make the tokeniser again.",
        }
    return {
        "code": "training_failed",
        "message": f"The process training the byte-pair tokeniser stopped unexpectedly (exit code {exitcode}).",
        "hint": "Try making it again; if it fails again, the lab's log has the details. "
        "A very large dataset can run the machine out of memory.",
    }


def _watch_bpe(data_dir: Path, bus: Publisher, info: TokeniserInfo, process: SpawnProcess, queue, fitting: dict) -> None:
    """Relay a training child's messages until it is done; runs on its own thread.

    Progress becomes `tokeniser.progress` events; the result is stored here, in the
    parent, with the same atomic save as every other tokeniser. Whatever happens (an
    error, the child dying, the lab stopping) the tokeniser ends up "ready" or "failed".
    """
    total = info.vocab_size - BYTE_COUNT
    error: ErrorInfo | None = None
    try:
        while True:
            try:
                message = queue.get(timeout=_WATCH_SECONDS)
            except Empty:
                if process.is_alive():
                    continue
                # Dead: one last look, for a message sent just before it exited.
                try:
                    message = queue.get(timeout=_WATCH_SECONDS)
                except Empty:
                    break
            kind = message[0]
            if kind == "progress":
                bus.publish({"type": "tokeniser.progress", "tokeniser_id": info.id, "done": message[1], "total": total})
                continue
            if kind == "ready":
                _save_trained(data_dir, bus, info, BPETokeniser.from_json(message[1]), fitting,
                              active=lambda: _children.get(info.id) == (Path(data_dir), process))
                return
            if kind == "lab_error":
                error = {"code": message[1], "message": message[2], "hint": message[3]}
            else:
                error = {
                    "code": "training_failed",
                    "message": f"Training the byte-pair tokeniser failed: {message[1]}",
                    "hint": "Try making it again; if it fails again, the lab's log has the details.",
                }
            break
    except InterruptedError:
        pass
    except Exception as unexpected:
        logger.exception("Watching tokeniser %s's training failed", info.id)
        error = {
            "code": "training_failed",
            "message": f"Training the byte-pair tokeniser failed ({type(unexpected).__name__}).",
            "hint": "Try making it again; if it fails again, the lab's log has the details.",
        }
    finally:
        process.join(timeout=5)
        catalogue_owner.retain_child(process)
        with _children_lock:
            stopped = _children.pop(info.id, None) is None  # `stop_training` took it out
        queue.close()
    reason = _failure(error, process.exitcode, stopped)
    # There is no request to send this error back on, so it is stored with the
    # tokeniser for the browser to show, and logged for whoever runs the lab.
    logger.error("Training tokeniser %s failed: %s", info.id, reason["message"])
    _mark_failed(data_dir, info, reason)
    bus.publish({"type": "tokeniser.failed", "tokeniser_id": info.id})


def stop_training(data_dir: Path, timeout: float = 2.0) -> None:
    """End every byte-pair training child working for `data_dir`: the lab is stopping.

    Their tokenisers are marked failed ("interrupted") by their watchers, or, if the
    lab is gone before a watcher gets to it, the next time the lab starts.
    """
    with _children_lock:
        ours = [(tokeniser_id, process) for tokeniser_id, (owner, process) in _children.items() if owner == Path(data_dir)]
        for tokeniser_id, _ in ours:
            del _children[tokeniser_id]
        for tokeniser_id, (owner, stop) in list(_char_training.items()):
            if owner == Path(data_dir):
                stop.set()  # ends at its next piece; marked failed by it, or at the next start
    for _, process in ours:
        process.terminate()
    for _, process in ours:
        process.join(timeout)
        if process.is_alive():
            process.kill()


def create_tokeniser(
    data_dir: Path,
    bus: Publisher,
    dataset_id: str,
    type: TokeniserType,
    vocab_size: int | None,
) -> TokeniserInfo:
    """Train a new tokeniser of `type` on the training split of a dataset.

    Only the training split is used, so validation text stays unseen. Whole-word fitting
    counts complete pieces in a bounded training prefix and keeps at most `vocab_size` IDs.
    `vocab_size` is the size to train a byte-pair tokeniser to (1,024 if None); a
    character tokeniser ignores it, since its size is the number of distinct characters.
    A byte-pair tokeniser is returned while still "training"; watch for its
    `tokeniser.ready` or `tokeniser.failed` event.
    """
    if type not in TOKENISER_CLASSES:
        raise LabError(
            "bad_tokeniser_type",
            f"There is no tokeniser of type {type!r}.",
            "Choose the character, whole-word or byte-pair tokeniser.",
        )
    if type == "bpe":
        vocab_size = DEFAULT_VOCAB_SIZE if vocab_size is None else vocab_size
        check_vocab_size(vocab_size)  # refuse a bad size now, not later in the thread
    elif type == "word":
        vocab_size = word.DEFAULT_VOCAB_SIZE if vocab_size is None else vocab_size
        word.check_vocab_size(vocab_size)
    with using_dataset(data_dir, dataset_id) as dataset:
        return _train_on_dataset(data_dir, bus, dataset, type, vocab_size)


def _train_on_dataset(data_dir: Path, bus: Publisher, dataset: DatasetInfo, kind: TokeniserType, vocab_size: int | None) -> TokeniserInfo:
    dataset_id = dataset.id

    if kind == "char" and dataset.train_chars <= CHAR_IN_REQUEST_CHARS:
        return _fit_characters(data_dir, bus, dataset, _new_info(kind, dataset_id, 0))
    if kind == "word":
        captured = fitting_input.capture(data_dir, dataset, kind, WORD_TRAIN_CHARS, fit=True)
        tokeniser, end = word.WordTokeniser.fit_with_boundary(captured.text, vocab_size, max_chars=WORD_TRAIN_CHARS)
        fitting = fitting_input.receipt(dataset, kind, WORD_TRAIN_CHARS, vocab_size, captured, word_end=end)
        return _save_trained(data_dir, bus, _new_info(kind, dataset_id, tokeniser.vocab_size), tokeniser, fitting)

    captured = fitting_input.capture(data_dir, dataset, kind, BPE_TRAIN_CHARS, fit=True) if kind == "bpe" else None
    # A background character tokeniser's size is only known once the split is read.
    info = _new_info(kind, dataset_id, vocab_size if kind == "bpe" else 0)
    directory = _tokenisers_dir(data_dir) / info.id
    directory.mkdir(parents=True, exist_ok=True)
    write_json_atomic(directory / "info.json", _stored_info(info))
    try:
        if captured is None:
            stop = threading.Event()
            trainer = threading.Thread(target=_train_chars, args=(data_dir, bus, info, stop), name=f"tokeniser-{info.id}", daemon=True)
            with _children_lock:
                catalogue_owner.start_thread(trainer, host=catalogue_owner.current(data_dir))
                _char_training[info.id] = (Path(data_dir), stop)
        else:
            fitting = fitting_input.receipt(dataset, kind, BPE_TRAIN_CHARS, vocab_size, captured)
            _start_watched_bpe(data_dir, bus, info, captured.text, fitting)
    except Exception as error:
        logger.exception("Could not start training tokeniser %s", info.id)
        failed = _mark_failed(data_dir, info, {
            "code": "tokeniser_start_failed", "message": f"The lab could not start training the tokeniser ({type(error).__name__}).",
            "hint": "Check the lab's log and try making the tokeniser again.",
        })
        bus.publish({"type": "tokeniser.failed", "tokeniser_id": info.id})
        return failed
    return info


def _start_watched_bpe(data_dir: Path, bus: Publisher, info: TokeniserInfo, text: str, fitting: dict) -> None:
    process, queue = bpe_process.start(text, info.vocab_size, PROGRESS_EVERY, BPE_TRAIN)
    try:
        watcher = threading.Thread(target=_watch_bpe, args=(data_dir, bus, info, process, queue, fitting), name=f"tokeniser-{info.id}", daemon=True)
        with _children_lock:
            catalogue_owner.start_thread(watcher, host=catalogue_owner.current(data_dir))
            _children[info.id] = (Path(data_dir), process)
    except BaseException:
        bpe_process.abandon_start(process, queue)
        raise


def _fit_characters(data_dir, bus, dataset, info, stop=None) -> TokeniserInfo:
    captured = fitting_input.capture(data_dir, dataset, "char", None, fit=True,
                                      should_stop=stop.is_set if stop else lambda: False)
    tokeniser = CharTokeniser(sorted(captured.characters))
    fitting = fitting_input.receipt(dataset, "char", None, None, captured)
    return _save_trained(data_dir, bus, info, tokeniser, fitting, active=(lambda: not stop.is_set()) if stop else None)


def _train_chars(data_dir: Path, bus: Publisher, info: TokeniserInfo, stop: threading.Event) -> None:
    """Train a character tokeniser of a large split on its own thread, saying how it ended."""
    try:
        if stop.is_set():
            raise InterruptedError
        with using_dataset(data_dir, info.dataset_id) as dataset:
            _fit_characters(data_dir, bus, dataset, info, stop)
    except Exception as error:  # kept on the tokeniser for the person to see
        stopped = isinstance(error, InterruptedError)
        _mark_failed(data_dir, info, {
            "code": "tokeniser_interrupted" if stopped else "tokeniser_failed",
            "message": "Training was interrupted because the lab stopped." if stopped else f"Training failed ({type(error).__name__}).",
            "hint": "Train it again." if stopped else "Try again; if it fails again, the lab's log has the details.",
        })  # fmt: skip
        if not stopped:
            logger.exception("Training character tokeniser %s failed", info.id)
        bus.publish({"type": "tokeniser.failed", "tokeniser_id": info.id})
    finally:
        with _children_lock:
            _char_training.pop(info.id, None)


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


def tokeniser_dir(data_dir: Path, tokeniser_id: str) -> Path:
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
    from modellab.catalogue import runtime as catalogue_runtime

    if catalogue_runtime.reading(data_dir):
        try:
            if not _ID_PATTERN.fullmatch(tokeniser_id):
                raise FileNotFoundError(tokeniser_id)
            with catalogue_runtime.reader_folder(data_dir, "tokenisers", tokeniser_id) as folder:
                raw = catalogue_runtime.read_record(folder, "info.json", 4 * 1024**2)
                return TokeniserInfo(**raw)
        except FileNotFoundError as error:
            raise LabError("tokeniser_not_found", f"There is no tokeniser with the id {tokeniser_id!r}.",
                           "Choose a tokeniser from the list, or make a new one.", status=404) from error
        except (OSError, ValueError, TypeError) as error:
            raise _unreadable(data_dir, tokeniser_id, "info.json", error) from error
    directory = tokeniser_dir(data_dir, tokeniser_id)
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
    return read_ready_tokeniser(data_dir, tokeniser_id).tokeniser


@dataclass(frozen=True)
class ReadyTokeniser:
    """A trained tokeniser and the exact bytes from which it was constructed."""

    id: str
    raw: bytes
    sha256: str
    tokeniser: Tokeniser


def tokeniser_from_bytes(raw: bytes) -> Tokeniser:
    """Decode a saved tokeniser without opening a mutable catalogue path."""
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("type") not in TOKENISER_CLASSES:
        raise ValueError("Unknown saved tokeniser type.")
    return TOKENISER_CLASSES[data["type"]].from_json(data)


def _raw_tokeniser(data_dir: Path, tokeniser_id: str) -> bytes:
    from modellab.catalogue import runtime as catalogue_runtime

    try:
        with catalogue_runtime.reader_folder(data_dir, "tokenisers", tokeniser_id) as folder:
            if folder is not None:
                return catalogue_runtime.read_bytes(folder, "tokeniser.json")
        return (tokeniser_dir(data_dir, tokeniser_id) / "tokeniser.json").read_bytes()
    except OSError as error:
        raise _unreadable(data_dir, tokeniser_id, "tokeniser.json", error) from error


def tokeniser_sha256(data_dir: Path, tokeniser_id: str, *, max_bytes: int | None = None) -> str:
    """The digest of the current catalogue bytes, for checking a preparation is still current."""
    if max_bytes is None:
        return hashlib.sha256(_raw_tokeniser(data_dir, tokeniser_id)).hexdigest()
    from modellab.downloads.safefs import Folder
    try:
        with Folder.at(data_dir) as root, root.folder("tokenisers") as collection, collection.folder(tokeniser_id) as folder:
            with folder.open("tokeniser.json", "rb") as file:
                raw = file.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError("The tokeniser JSON exceeds the lesson's size limit.")
        return hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError) as error:
        raise _unreadable(data_dir, tokeniser_id, "tokeniser.json", error) from error


def read_ready_tokeniser(data_dir: Path, tokeniser_id: str) -> ReadyTokeniser:
    """Read once so cache selection, encoding, training and saving agree."""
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
        raw = _raw_tokeniser(data_dir, tokeniser_id)
        tokeniser = tokeniser_from_bytes(raw)
        if not isinstance(tokeniser, tokeniser_class) or tokeniser.vocab_size != info.vocab_size:
            raise ValueError("The tokeniser differs from its catalogue description.")
        return ReadyTokeniser(tokeniser_id, raw, hashlib.sha256(raw).hexdigest(), tokeniser)
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise _unreadable(data_dir, tokeniser_id, "tokeniser.json", error) from error


# ---------------------------------------------------------------- a tokeniser a control lab sent

RECEIVED_BYTES = 8 * 1024**2
"""The largest `tokeniser.json` a machine accepts from a control lab."""
RECEIVED_CHARS = 0x110000
"""A character tokeniser lists each character once, so at most every code point."""
RECEIVED_TOKEN_BYTES = 64 * 1024
RECEIVED_VOCAB_BYTES = 16 * 1024**2
"""A byte-pair merge joins two earlier tokens, so a file of a few kilobytes could name
tokens of exponential length; each token and all of them together are held to these."""
BPE_MAX_MERGES = MAX_VOCAB_SIZE - BYTE_COUNT
_RECEIVING_PREFIX = ".receiving-"
_receiving = threading.Lock()


def _no_constant(name: str):
    raise ValueError("not a finite number")


def _no_duplicate_keys(pairs: list) -> dict:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("a key appears twice")
    return dict(pairs)


def _whole(value, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def checked_tokeniser(raw: bytes) -> Tokeniser:
    """The tokeniser in `raw`, a `tokeniser.json` from outside this lab, checked strictly
    before the lab's own reader (`tokeniser_from_bytes`) builds it; `ValueError` if it is
    not exactly what this lab's `to_json` writes for one of its types, within bounds.

    Nothing in it runs: it is JSON, read for lists of characters, merges or pieces.
    """
    if type(raw) is not bytes or len(raw) > RECEIVED_BYTES:
        raise ValueError("The tokeniser file is too large.")
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_no_constant, object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, RecursionError) as error:
        raise ValueError("The tokeniser file is not JSON.") from error
    if type(data) is not dict or type(data.get("type")) is not str:
        raise ValueError("The tokeniser file names no type.")
    kind = data["type"]
    if kind == "char":
        chars = data.get("chars")
        if (data.keys() != {"type", "chars"} or type(chars) is not list or not 1 <= len(chars) <= RECEIVED_CHARS
                or any(type(char) is not str or len(char) != 1 or 0xD800 <= ord(char) <= 0xDFFF for char in chars)
                or len(set(chars)) != len(chars)):
            raise ValueError("The character list is not one each of distinct characters.")
    elif kind == "bpe":
        merges = data.get("merges")
        if data.keys() != {"type", "merges"} or type(merges) is not list or len(merges) > BPE_MAX_MERGES:
            raise ValueError("The byte-pair merges are not a list of the allowed length.")
        lengths = [1] * BYTE_COUNT
        total = BYTE_COUNT
        pairs = set()
        for index, merge in enumerate(merges):
            if (type(merge) is not dict or merge.keys() != {"left", "right", "count"}
                    or not _whole(merge["left"], 0, BYTE_COUNT + index - 1)
                    or not _whole(merge["right"], 0, BYTE_COUNT + index - 1)
                    or not _whole(merge["count"], 0, 2**63 - 1)):
                raise ValueError("A merge does not join two earlier tokens.")
            pair = (merge["left"], merge["right"])
            if pair in pairs:  # training merges every place a pair occurs, so never learns it twice
                raise ValueError("A pair of tokens is merged twice.")
            pairs.add(pair)
            length = lengths[merge["left"]] + lengths[merge["right"]]
            total += length
            if length > RECEIVED_TOKEN_BYTES or total > RECEIVED_VOCAB_BYTES:
                raise ValueError("A merge makes a token longer than this lab allows.")
            lengths.append(length)
    elif kind == "word":
        if data.keys() != {"type", "pieces"}:
            raise ValueError("The whole-word tokeniser has other fields.")
    else:
        raise ValueError("Unknown tokeniser type.")
    tokeniser = tokeniser_from_bytes(raw)  # the lab's own reader (the whole-word one checks each piece)
    if not isinstance(tokeniser, TOKENISER_CLASSES[kind]):
        raise ValueError("The tokeniser is not of the type it names.")
    return tokeniser


def _remove_staging(staging: Path) -> None:
    """Remove a received tokeniser's hidden folder: only the two files this lab writes."""
    if staging.is_symlink() or not staging.is_dir():
        staging.unlink(missing_ok=True)
        return
    for name in ("tokeniser.json", "info.json", "received.json", ".tokeniser.json.tmp", ".info.json.tmp",
                 ".received.json.tmp"):
        (staging / name).unlink(missing_ok=True)
    try:
        staging.rmdir()
    except OSError:
        logger.warning("Keeping %s: it holds files this lab did not write", staging)


def receive_tokeniser(data_dir: Path, raw: bytes, *, dataset_id: str, mark: dict,
                      before_keeping=lambda: None) -> TokeniserInfo:
    """Fleet only (`fleet/peer_receive.py`): keep a tokeniser a control lab sent, fitted
    on the ready dataset `dataset_id`, as a ready tokeniser of this lab, marked with
    `mark` (`received_mark.py`).

    `raw` is checked and loaded with `checked_tokeniser` first; its type and vocabulary
    size come from the loaded file, never from the sender. A ready tokeniser with the same
    bytes on the same dataset is returned instead of a copy, unchanged and unmarked
    whoever made it. Otherwise `before_keeping` is called (it raises the refusal when the
    machine keeps no more received tokenisers) and the tokeniser, its mark and its
    `info.json` are written into a hidden folder and renamed into place, so it is listed
    only once complete and never without its mark. All of this holds one lock, so two
    tokenisers received at once are counted one after the other. Raises `ValueError` for
    a file that does not load or a mark that is not whole, and the dataset's own errors
    (`dataset_not_found`, `dataset_not_ready`) if it is not ready here.
    """
    from modellab.tokenisers import received_mark

    marked = received_mark.encoded(mark)
    tokeniser = checked_tokeniser(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with _receiving, using_dataset(data_dir, dataset_id):  # kept from deletion until it is used
        for info in list_tokenisers(data_dir):
            if info.status == "ready" and info.dataset_id == dataset_id:
                try:
                    if tokeniser_sha256(data_dir, info.id) == digest:
                        return info
                except LabError:
                    continue
        before_keeping()
        info = TokeniserInfo(id=uuid.uuid4().hex[:12], type=tokeniser.type, dataset_id=dataset_id,
                             vocab_size=tokeniser.vocab_size, status="ready",
                             created_at=datetime.now(UTC).isoformat(timespec="seconds"))
        tokenisers = _tokenisers_dir(data_dir)
        tokenisers.mkdir(parents=True, exist_ok=True)
        staging = tokenisers / f"{_RECEIVING_PREFIX}{info.id}"
        staging.mkdir(mode=0o700)
        try:
            write_atomic(staging / "tokeniser.json", raw)
            write_atomic(staging / received_mark.MARK_FILE, marked)  # before info.json: never listed unmarked
            write_json_atomic(staging / "info.json", _stored_info(info))
            os.rename(staging, tokenisers / info.id)
        except BaseException:
            _remove_staging(staging)
            raise
    return info


def clear_receiving(data_dir: Path) -> None:
    """For when the lab starts: remove a received tokeniser's hidden folder left by a
    write cut short (it was never listed)."""
    tokenisers = _tokenisers_dir(data_dir)
    if not tokenisers.is_dir():
        return
    for path in tokenisers.iterdir():
        if path.name.startswith(_RECEIVING_PREFIX) and _ID_PATTERN.fullmatch(path.name.removeprefix(_RECEIVING_PREFIX)):
            _remove_staging(path)
