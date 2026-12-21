"""The mark on a dataset a control lab sent to this machine: `datasets/<id>/received.json`.

`{"controller", "controller_name", "at", "train", "validation"}`: the control lab's fleet
identity and name, when it arrived, and the split text hashes the control lab announced
(`fleet/peer_receive.py`). Only `builds.build_received_export` writes it, into the new
dataset's folder before its `info.json`, so a received dataset is never listed without
it. It lives beside `info.json`, never in it: `DatasetInfo` is stored whole and the
source-locked GPT-2 preparation admits a dataset only if its `info.json` equals
`asdict(DatasetInfo)`, so a new field there would refuse every dataset already stored
(`tests/test_dataset_record_shape.py`).

What depends on it: the Datasets screen's "Received from …" (the dataset routes add it to
what they return as `received_from`), the retry refusal (`builds.retry_dataset`), and the
machine's own rules for the control lab that sent it (`peer_receive`: the hash check
once built, `GET datasets/{id}` only for its sender, the tokeniser fitted on its sender's
dataset). Being a file in the dataset's folder, it goes with the dataset when it is
deleted, is counted in its Storage size and is cleared with Datasets by Delete lab data.
An export never carries it (the export writes only the manifest and the records), so an
imported dataset is never marked; and a person cannot set it through any route.

A short-lived version of the lab (21 December 2026, between the fleet's merge and this
module) kept the mark as `info.json`'s key `received_from` instead. `DatasetInfo` ignores
that key when it reads one (`store.DatasetInfo.__init__` accepts and drops it), and
`mark` here still honours a mark kept that way, read-only: such a dataset stays
protected as received. Nothing rewrites those files.
"""

import json
import os
import re
from pathlib import Path

from modellab.downloads.safefs import Folder

MARK_FILE = "received.json"
MARK_LIMIT = 4096
"""Far larger than any mark this module writes; a bigger file is not one of ours."""
INFO_LIMIT = 64 * 1024**2
"""The most of an `info.json` read to look for a mark kept the short-lived way."""
KEYS = ("controller", "controller_name", "at", "train", "validation")
_ID = re.compile(r"[0-9a-f]{12}")
_IDENTITY = re.compile(r"[0-9a-f]{32}")
_HASH = re.compile(r"[0-9a-f]{64}")
_UNREADABLE = object()


def valid(mark: object) -> bool:
    """Whether `mark` is exactly a mark this lab writes."""
    return (type(mark) is dict and tuple(sorted(mark)) == tuple(sorted(KEYS))
            and all(type(mark[key]) is str for key in KEYS)
            and _IDENTITY.fullmatch(mark["controller"]) is not None and len(mark["controller_name"]) <= 80
            and 0 < len(mark["at"]) <= 64
            and _HASH.fullmatch(mark["train"]) is not None and _HASH.fullmatch(mark["validation"]) is not None)


def write_mark(directory: Path, mark: dict) -> None:
    """Keep `mark` in the new dataset folder `directory`, durably, before its `info.json`."""
    if not valid(mark):
        raise ValueError("not a received mark")
    with Folder.registered(directory.parent.parent.resolve() / directory.parent.name / directory.name) as folder:
        folder.write(MARK_FILE, json.dumps({key: mark[key] for key in KEYS}, indent=2).encode(), durable=True,
                     strict=True)


def _read(folder, name: str, limit: int):
    """The file `name`'s bytes, None if there is none, `_UNREADABLE` if it is too large
    or not a plain file."""
    from modellab import retention_runtime

    try:
        if folder is None:
            return None
        if isinstance(folder, Folder):
            with folder.open(name, "rb") as stream:
                if os.fstat(stream.fileno()).st_size > limit:
                    return _UNREADABLE
                return stream.read(limit + 1)
        return retention_runtime.read_bytes(folder, name, limit)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return _UNREADABLE


def _stored(data_dir: Path, dataset_id: str):
    """(the bytes of `received.json`, the `received_from` value of `info.json`), each as
    `_read` gives it; the second only when the first is absent."""
    from modellab import retention_runtime

    if _ID.fullmatch(dataset_id) is None:
        return None, None
    try:
        if retention_runtime.reading(data_dir):
            opened = retention_runtime.reader_folder(data_dir, "datasets", dataset_id)
        else:
            opened = Folder.registered(Path(data_dir).resolve() / "datasets" / dataset_id)
        with opened as folder:
            raw = _read(folder, MARK_FILE, MARK_LIMIT)
            if raw is not None:
                return raw, None
            info = _read(folder, "info.json", INFO_LIMIT)
    except FileNotFoundError:
        return None, None
    except OSError:
        return _UNREADABLE, None
    if info is None or info is _UNREADABLE:
        return None, info
    try:
        stored = json.loads(info)
    except (ValueError, RecursionError):
        return None, _UNREADABLE
    return None, stored.get("received_from") if type(stored) is dict else None


def state(data_dir: Path, dataset_id: str) -> tuple[bool, dict | None]:
    """(whether the dataset was received, its mark if that is readable and whole).

    A mark that is there but unreadable still says "received" (so the retry refusal and
    the hash check hold) and gives no mark (so no control lab is taken as its sender).
    """
    raw, legacy = _stored(data_dir, dataset_id)
    if raw is not None:
        if raw is _UNREADABLE:
            return True, None
        try:
            mark = json.loads(raw)
        except (ValueError, RecursionError):
            return True, None
        return True, mark if valid(mark) else None
    if legacy is None:
        return False, None
    if legacy is _UNREADABLE:  # an info.json that cannot be read: the dataset's own readers refuse it
        return False, None
    return True, legacy if valid(legacy) else None


def mark(data_dir: Path, dataset_id: str) -> dict | None:
    """The dataset's received mark, or None if it was not received (or its mark is unreadable)."""
    return state(data_dir, dataset_id)[1]


def is_received(data_dir: Path, dataset_id: str) -> bool:
    """Whether a control lab sent the dataset, readable mark or not."""
    return state(data_dir, dataset_id)[0]
