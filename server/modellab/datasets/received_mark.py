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
dataset, and the count of received datasets per control lab and in all,
`peer_receive.MAX_RECEIVED_DATASETS_PER_LAB` and `MAX_RECEIVED_DATASETS`). Being a file in the dataset's folder, it goes with the dataset when it is
deleted, is counted in its Storage size and is cleared with Datasets by Delete lab data.
An export never carries it (the export writes only the manifest and the records), so an
imported dataset is never marked; and a person cannot set it through any route.

A short-lived version of the lab (21 December 2026, between the fleet's merge and this
module, never deployed) kept the mark as `info.json`'s key `received_from` instead. That
key is ignored entirely: `DatasetInfo` drops it when it reads one
(`store.DatasetInfo.__init__`), and nothing here reads it. Honouring it would let
anything that can put a file into a dataset folder name a control lab of its choosing as
the sender, which would then get the dataset's status and, with hashes that differ from
the text, its deletion by the hash check (`peer_receive.settle`). Nothing rewrites those
files.
"""

import json
import os
import re
from pathlib import Path

from modellab.downloads.safefs import Folder

MARK_FILE = "received.json"
MARK_LIMIT = 4096
"""Far larger than any mark this module writes; a bigger file is not one of ours."""
KEYS = ("controller", "controller_name", "at", "train", "validation")
_ID = re.compile(r"[0-9a-f]{12}")
_IDENTITY = re.compile(r"[0-9a-f]{32}")
_HASH = re.compile(r"[0-9a-f]{64}")
UNREADABLE = object()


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


def read_bounded(folder, name: str, limit: int):
    """The file `name`'s bytes, None if there is none, `UNREADABLE` if it is too large
    or not a plain file."""
    from modellab.catalogue import runtime as catalogue_runtime

    try:
        if folder is None:
            return None
        if isinstance(folder, Folder):
            with folder.open(name, "rb") as stream:
                if os.fstat(stream.fileno()).st_size > limit:
                    return UNREADABLE
                return stream.read(limit + 1)
        return catalogue_runtime.read_bytes(folder, name, limit)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return UNREADABLE


def _stored(data_dir: Path, dataset_id: str):
    """The bytes of `received.json` as `read_bounded` gives them (None if there is none)."""
    from modellab.catalogue import runtime as catalogue_runtime

    if _ID.fullmatch(dataset_id) is None:
        return None
    folder = Path(data_dir).resolve() / "datasets" / dataset_id
    try:
        if catalogue_runtime.reading(data_dir):
            opened = catalogue_runtime.reader_folder(data_dir, "datasets", dataset_id)
        else:
            opened = Folder.registered(folder)
        with opened as held:
            return read_bounded(held, MARK_FILE, MARK_LIMIT)
    except FileNotFoundError:
        return None
    except OSError:
        if folder.is_symlink():
            # A dataset folder that is a link was not made by this lab (the deletion
            # refuses it as not ours), and the fleet's build writes its mark only into a
            # folder it has just made: no control lab sent it.
            return None
        return UNREADABLE


def state(data_dir: Path, dataset_id: str) -> tuple[bool, dict | None]:
    """(whether the dataset was received, its mark if that is readable and whole).

    A mark that is there but unreadable still says "received" (so the retry refusal
    holds) and gives no mark (so no control lab is taken as its sender, and the hash
    check, which needs the announced hashes, deletes nothing).
    """
    raw = _stored(data_dir, dataset_id)
    if raw is None:
        return False, None
    if raw is UNREADABLE:
        return True, None
    try:
        mark = json.loads(raw)
    except (ValueError, RecursionError):
        return True, None
    return True, mark if valid(mark) else None


def mark(data_dir: Path, dataset_id: str) -> dict | None:
    """The dataset's received mark, or None if it was not received (or its mark is unreadable)."""
    return state(data_dir, dataset_id)[1]


def is_received(data_dir: Path, dataset_id: str) -> bool:
    """Whether a control lab sent the dataset, readable mark or not."""
    return state(data_dir, dataset_id)[0]


def counts(data_dir: Path) -> tuple[dict[str, int], int]:
    """({control lab identity: received datasets it sent}, received datasets in all).

    Every dataset folder with a mark counts in all, readable or not; one counts for a
    control lab only when its mark is whole and names that lab (`peer_receive.announce`).
    """
    folder = Path(data_dir) / "datasets"
    if folder.is_symlink() or not folder.is_dir():
        return {}, 0
    by_lab: dict[str, int] = {}
    total = 0
    for path in folder.iterdir():
        if _ID.fullmatch(path.name) is None:
            continue
        received, found = state(data_dir, path.name)
        if not received:
            continue
        total += 1
        if found is not None:
            by_lab[found["controller"]] = by_lab.get(found["controller"], 0) + 1
    return by_lab, total
