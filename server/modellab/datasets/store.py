"""Build datasets from a folder of text and keep them under `<data>/datasets/<id>/`.

Each dataset directory holds `info.json` (a `DatasetInfo`), `train.txt` and `val.txt`.
The source folder is only ever read.
"""

import json
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from modellab.errors import LabError

SAMPLE_PATH = Path(__file__).with_name("sample.txt")
TEXT_SUFFIXES = {".md", ".txt"}
SEPARATOR = "\n\n"
VALIDATION_FRACTION = 0.1
PREVIEW_CHARS = 500
_ID_PATTERN = re.compile(r"[0-9a-f]{12}")


@dataclass
class DatasetInfo:
    """What a dataset holds: its files, what was skipped and why, and the size of each split."""

    id: str
    name: str
    source_dir: str | None
    files: list[dict]
    skipped: list[dict]
    train_chars: int
    val_chars: int
    created_at: str
    preview: str


def _datasets_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "datasets"


def _find_text_files(source: Path) -> list[tuple[str, Path]]:
    """Every `.md` and `.txt` file under `source`, as (relative path, path), sorted by path."""
    found = [
        (path.relative_to(source).as_posix(), path)
        for path in source.rglob("*")
        if path.suffix.lower() in TEXT_SUFFIXES and path.is_file()
    ]
    return sorted(found)


def _read_texts(files: list[tuple[str, Path]]) -> tuple[list[tuple[str, str]], list[dict]]:
    """Decode each file as UTF-8, exactly as written; return (texts, skipped)."""
    texts, skipped = [], []
    for relative, path in files:
        # Bytes, then decode: reading in text mode would rewrite "\r\n" line endings.
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            skipped.append({"path": relative, "reason": "Not UTF-8 text."})
            continue
        except OSError as error:
            skipped.append({"path": relative, "reason": f"Could not be read ({error.strerror})."})
            continue
        if not text:
            skipped.append({"path": relative, "reason": "The file is empty."})
            continue
        texts.append((relative, text))
    return texts, skipped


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


def create_dataset(data_dir: Path, name: str, source_dir: str | None) -> DatasetInfo:
    """Read the text files under `source_dir` (or the built-in sample if None) into a new dataset."""
    if source_dir is None:
        files = [("sample.txt", SAMPLE_PATH)]
    else:
        source = Path(source_dir).expanduser().resolve()
        if not source.is_dir():
            raise LabError(
                "source_not_found",
                f"There is no folder at {source_dir}.",
                "Check the path, or use the built-in sample.",
            )
        # The dataset is written under the data directory. A source folder that holds
        # it would be written into and would feed on earlier datasets; one inside it
        # would read the lab's own files (earlier datasets, tokenisers) as new text.
        data = Path(data_dir).resolve()
        if data.is_relative_to(source) or source.is_relative_to(data):
            where = "contains" if data.is_relative_to(source) else "is inside"
            raise LabError(
                "source_contains_data",
                f"The folder {source} {where} the lab's own data folder ({data}), "
                "so the dataset would read or write the lab's own files.",
                "Pick a folder that neither holds the data folder nor is inside it, "
                "or set MODELLAB_DATA to a data folder somewhere else.",
            )
        source_dir = str(source)
        files = _find_text_files(source)

    texts, skipped = _read_texts(files)
    if not texts:
        raise LabError(
            "source_empty",
            f"No readable .md or .txt files were found in {source_dir}.",
            "Choose a folder that holds Markdown or plain text files saved as UTF-8.",
        )

    train, val = split_texts([text for _, text in texts])
    info = DatasetInfo(
        id=uuid.uuid4().hex[:12],
        name=name,
        source_dir=source_dir,
        files=[{"path": relative, "chars": len(text)} for relative, text in texts],
        skipped=skipped,
        train_chars=len(train),
        val_chars=len(val),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        preview=SEPARATOR.join(text for _, text in texts)[:PREVIEW_CHARS],
    )

    # Write into a hidden directory and rename it into place, so a half-written
    # dataset is never listed.
    datasets = _datasets_dir(data_dir)
    staging = datasets / f".staging-{info.id}"
    staging.mkdir(parents=True)
    try:
        (staging / "train.txt").write_bytes(train.encode("utf-8"))
        (staging / "val.txt").write_bytes(val.encode("utf-8"))
        (staging / "info.json").write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        staging.rename(datasets / info.id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return info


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


def get_dataset(data_dir: Path, dataset_id: str) -> DatasetInfo:
    """The dataset with this id; raises `dataset_not_found` if there is none."""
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


def list_datasets(data_dir: Path) -> list[DatasetInfo]:
    """Every dataset, newest first."""
    datasets = _datasets_dir(data_dir)
    if not datasets.is_dir():
        return []
    found = []
    for path in datasets.iterdir():
        if not (_ID_PATTERN.fullmatch(path.name) and (path / "info.json").is_file()):
            continue
        # One damaged or unreadable info.json must not hide every other dataset.
        try:
            found.append(get_dataset(data_dir, path.name))
        except LabError:
            continue
    return sorted(found, key=lambda info: info.created_at, reverse=True)


def load_split(data_dir: Path, dataset_id: str, split: Literal["train", "val"]) -> str:
    """The training or validation text of a dataset, exactly as stored."""
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', not {split!r}")
    return (_dataset_dir(data_dir, dataset_id) / f"{split}.txt").read_bytes().decode("utf-8")
