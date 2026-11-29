"""Datasets kept under `<data>/datasets/<id>/`: reading, listing and deleting them.

Each dataset directory holds `info.json` (a `DatasetInfo`), `train.txt` and `val.txt`,
`sources/` with a copy of each uploaded, pasted or downloaded file it was made from
(see `sources.py` for the kinds of source), and `encoded/`, its splits as token ids
(`encoded.py`). Source folders are only ever read. How a dataset is made, in the
request or in the background, is in `builds.py`; only a "ready" dataset can be used
(`get_dataset`).
"""

import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from modellab.errors import LabError

SAMPLE_PATH = Path(__file__).with_name("sample.txt")
SEPARATOR = "\n\n"
VALIDATION_FRACTION = 0.1
PREVIEW_CHARS = 500
_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
_DELETING_PREFIX = ".deleting-"  # a dataset being deleted is renamed to this first

Status = Literal["ready", "building", "failed"]


@dataclass
class DatasetInfo:
    """What a dataset holds: its sources, its files, what was skipped and why, the size of
    each split and counts over its text.

    Datasets made before sources existed have no `sources` or `stats` (empty and None).
    """

    id: str
    name: str
    source_dir: str | None  # the first folder it was read from, if any
    files: list[dict]  # {"path", "chars", "source": index into `sources`}
    skipped: list[dict]  # {"path", "reason", "source"}
    train_chars: int
    val_chars: int
    created_at: str
    preview: str
    # {"type", "label", "files", "chars"}; a download adds "url", "final_url", "fetched_at",
    # "content_type" and "bytes", and a public text its "public_id", "licence" and "origin";
    # a Hub source has its provenance from `hub.gather` ("hub_id", "revision", "config",
    # "split", "columns", "rows", "rows_total", "taken", "licence", "fetched_at", ...)
    sources: list[dict] = field(default_factory=list)
    stats: dict | None = None  # `sources.TextStats` of the text read
    status: Status = "ready"
    error: dict | None = None  # {"code", "message", "hint"} when the status is "failed"


def _datasets_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "datasets"


def _write_json(path: Path, value: dict) -> None:
    """Write through a temporary file and rename it into place, so a reader never sees half a file."""
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


# [excerpt: dataset_split]
def split_texts(texts: list[str]) -> tuple[str, str]:
    """Hold back the last 10% of each file for validation; join each side with a blank line.

    Splitting every file, rather than holding back whole files, means validation text
    comes from the same documents as training text, but from passages the model has
    not seen. Taking the end of each file keeps both parts as continuous prose.
    """
    train_parts, val_parts = [], []
    for text in texts:
        cut = len(text) - int(len(text) * VALIDATION_FRACTION)
        train_parts.append(text[:cut])
        val_parts.append(text[cut:])
    return SEPARATOR.join(train_parts), SEPARATOR.join(val_parts)
# [/excerpt]


def _remove_folder(path: Path, what: str) -> None:
    """Delete the folder at `path` with everything in it, unlinking (not following) a
    link, whether `path` itself or anything inside it; `delete_failed` if it cannot."""
    try:
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)  # removes links inside as links, without going into them
    except OSError as error:
        raise LabError(
            "delete_failed",
            f"Could not remove {error.filename or path} while deleting {what}: {error.strerror or error}.",
            f"Check that the lab may change files in {path.parent}, then delete it again.",
            status=500,
        ) from error


def create_dataset(
    data_dir: Path,
    name: str,
    source_dir: str | None = None,
    sources: list | None = None,
    bus=None,
) -> DatasetInfo:
    """Make a dataset from `sources` (see `sources.Source`), or, without them, from the
    text files under `source_dir` (the built-in sample if that is None too).

    A small one (no PDF, no download, at most `builds.IN_REQUEST_BYTES`) is made here and
    returned "ready"; any other is returned "building" and finishes in the background,
    announced on `bus`. Raises at once for a source that cannot be used
    (`source_not_found`, `source_contains_data`, `upload_not_found`,
    `public_text_not_found`, `fetch_failed` for an address that is not allowed) and,
    for a dataset made here, `source_empty`.
    """
    from modellab.datasets import builds  # here: `builds` imports this module

    info = DatasetInfo(
        id=uuid.uuid4().hex[:12],
        name=name,
        source_dir=None,
        files=[],
        skipped=[],
        train_chars=0,
        val_chars=0,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        preview="",
    )
    return builds.create(data_dir, info, source_dir, sources, bus)


def stop_building(data_dir: Path, timeout: float = 2.0) -> None:
    """`builds.stop_building`, under the name `app.py` calls when the lab stops."""
    from modellab.datasets import builds

    builds.stop_building(data_dir, timeout)


def fail_interrupted_builds(data_dir: Path) -> None:
    """`builds.fail_interrupted_builds`, under the name `app.py` calls when the lab starts."""
    from modellab.datasets import builds

    builds.fail_interrupted_builds(data_dir)


def _dataset_dir(data_dir: Path, dataset_id: str) -> Path:
    """The directory of an existing dataset; ids that are not ours never reach the filesystem."""
    path = _datasets_dir(data_dir) / dataset_id
    if not _ID_PATTERN.fullmatch(dataset_id) or not (path / "info.json").is_file():
        raise LabError(
            "dataset_not_found",
            f"There is no dataset with the id {dataset_id!r}.",
            "Choose a dataset from the list, or make a new one.",
            status=404,
        )
    return path


def read_dataset(data_dir: Path, dataset_id: str) -> DatasetInfo:
    """The dataset with this id, whatever its status; raises `dataset_not_found` if there is none."""
    path = _dataset_dir(data_dir, dataset_id) / "info.json"
    try:
        return DatasetInfo(**json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError) as error:
        raise LabError(
            "dataset_unreadable",
            f"Dataset {dataset_id}'s info.json cannot be read ({type(error).__name__}), so it cannot be used.",
            f"Delete the folder datasets/{dataset_id} from the data folder ({Path(data_dir)}) and make it again.",
            status=500,
        ) from error


def get_dataset(data_dir: Path, dataset_id: str) -> DatasetInfo:
    """The dataset with this id, ready to use; raises `dataset_not_found` if there is
    none and `dataset_not_ready` while it is still building or if it failed.

    Everything that reads a dataset's text (tokenisers, runs, the encoded cache) asks
    here first, so none reads one that is not complete.
    """
    info = read_dataset(data_dir, dataset_id)
    if info.status != "ready":
        reason = "is still downloading" if info.status == "building" else "could not be made"
        raise LabError(
            "dataset_not_ready",
            f"The dataset {info.name!r} {reason}, so it cannot be used.",
            "Wait for it to finish." if info.status == "building" else "Retry it, or delete it and make it again.",
            status=409,
        )
    return info


def list_datasets(data_dir: Path) -> list[DatasetInfo]:
    """Every dataset, whatever its status, newest first."""
    datasets = _datasets_dir(data_dir)
    if not datasets.is_dir():
        return []
    found = []
    for path in datasets.iterdir():
        if not (_ID_PATTERN.fullmatch(path.name) and (path / "info.json").is_file()):
            continue
        # One damaged or unreadable info.json must not hide every other dataset.
        try:
            found.append(read_dataset(data_dir, path.name))
        except LabError:
            continue
    return sorted(found, key=lambda info: info.created_at, reverse=True)


def load_split(data_dir: Path, dataset_id: str, split: Literal["train", "val"]) -> str:
    """The training or validation text of a ready dataset, exactly as stored."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    get_dataset(data_dir, dataset_id)  # raises dataset_not_ready
    return (_dataset_dir(data_dir, dataset_id) / f"{split}.txt").read_bytes().decode("utf-8")


def _users(data_dir: Path, dataset_id: str) -> list[str]:
    """What uses the dataset: tokenisers trained on it and runs that train on it."""
    # Here: both of these read datasets through this module.
    from modellab.tokenisers.store import list_tokenisers
    from modellab.training.runs import RunStore

    users = [f"tokeniser {info.id}" for info in list_tokenisers(data_dir) if info.dataset_id == dataset_id]
    users += [f"run {run.id}" for run in RunStore(data_dir).list() if run.config.get("dataset_id") == dataset_id]
    return users


def delete_dataset(data_dir: Path, dataset_id: str) -> None:
    """Remove the dataset's folder, `datasets/<dataset_id>/` (its splits, its copies of
    uploaded, pasted and downloaded files and its encoded cache), and nothing else.

    Refused with `dataset_building` (409) while it is being made (cancel it first) and
    with `dataset_in_use` (409) while a tokeniser or run uses it. The folders it was read
    from are never touched. As with runs, the folder is renamed to a hidden name first,
    so a removal cut short never leaves a dataset listed with half its files.
    """
    from modellab.datasets import builds

    with builds._builds_lock:  # so a build cannot finish into a folder being deleted
        info = read_dataset(data_dir, dataset_id)
        directory = _dataset_dir(data_dir, dataset_id)
        if info.status == "building":
            raise LabError(
                "dataset_building",
                f"The dataset {info.name!r} is still being made, so it cannot be deleted yet.",
                "Cancel it first, then delete it.",
                status=409,
            )
        users = _users(data_dir, dataset_id)
        if users:
            shown = ", ".join(users[:5]) + (f" and {len(users) - 5} more" if len(users) > 5 else "")
            raise LabError(
                "dataset_in_use",
                f"The dataset {info.name!r} is used by {shown}, so it cannot be deleted.",
                "Delete what uses it first.",
                status=409,
            )
        if directory.is_symlink():
            _remove_folder(directory, f"the dataset {dataset_id}")
            return
        staged = _datasets_dir(data_dir) / f"{_DELETING_PREFIX}{dataset_id}-{uuid.uuid4().hex[:8]}"
        try:
            os.rename(directory, staged)
        except OSError as error:
            raise LabError(
                "delete_failed",
                f"Could not move the dataset {dataset_id}'s folder aside to delete it: {error.strerror or error}.",
                f"Check that the lab may change files in {_datasets_dir(data_dir)}, then delete it again.",
                status=500,
            ) from error
    _remove_folder(staged, f"the dataset {dataset_id}")
