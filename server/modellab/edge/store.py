"""Where benches are kept: `<data>/edge/<bench id>/`, each with `bench.json` and its variant files.

A bench is written in a hidden `.making-<id>` folder and renamed to its ID only once
every file and `bench.json` are complete, as the Model tree writes a tree, so a bench
that was stopped or failed leaves nothing behind.
"""

import json
import os
import re
import shutil
from contextlib import contextmanager
from pathlib import Path

from modellab.errors import LabError

FOLDER = "edge"
STAGING_PREFIX = ".making-"
ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def root(data_dir: Path) -> Path:
    return Path(data_dir) / FOLDER


@contextmanager
def staging(data_dir: Path, bench_id: str):
    """A new hidden folder for bench `bench_id`, removed on any failure; `publish` renames it into place."""
    if not ID_PATTERN.fullmatch(bench_id):
        raise ValueError("A bench ID is 32 hexadecimal digits.")
    folder = root(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    making = folder / f"{STAGING_PREFIX}{bench_id}"
    making.mkdir()
    try:
        yield making
    except BaseException:
        shutil.rmtree(making, ignore_errors=True)
        raise


def write_new(path: Path, raw: bytes) -> int:
    """Write a new file (never replacing one), flushed to disk; return its size from `stat`."""
    with open(path, "xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return os.stat(path).st_size


def publish(making: Path, bench: dict) -> Path:
    """Write `bench.json` into the staging folder and rename it to the bench's ID."""
    write_new(making / "bench.json", json.dumps(bench, allow_nan=False, indent=1).encode())
    final = making.parent / bench["id"]
    os.rename(making, final)
    return final


def folder_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.iterdir() if path.is_file())


def list_benches(data_dir: Path) -> list[dict]:
    """Every complete bench's summary, newest first; a folder that is not a whole bench is left out."""
    benches = []
    folder = root(data_dir)
    if folder.is_dir():
        for entry in folder.iterdir():
            if not ID_PATTERN.fullmatch(entry.name) or not entry.is_dir():
                continue
            try:
                bench = json.loads((entry / "bench.json").read_text())
                summary = {key: bench[key] for key in ("id", "made_at")} | {
                    "runs": [{key: run[key] for key in ("run_id", "step", "private")} for run in bench["runs"]],
                    "disk_bytes": folder_bytes(entry)}
            except (OSError, ValueError, KeyError, TypeError):
                continue
            benches.append(summary)
    return sorted(benches, key=lambda bench: bench["made_at"], reverse=True)


def read_bench(data_dir: Path, bench_id: str, *, confirm_private: bool = False) -> dict:
    """One saved bench; one made from private data only with the person's confirmation."""
    missing = LabError("edge_bench_not_found", "That bench is not saved.", "Run the bench again.", status=404)
    if not ID_PATTERN.fullmatch(bench_id):
        raise missing
    try:
        bench = json.loads((root(data_dir) / bench_id / "bench.json").read_text())
    except (OSError, ValueError) as error:
        raise missing from error
    if any(run.get("private") for run in bench.get("runs", [])) and not confirm_private:
        raise LabError("private_training_data", "This bench was made from a run trained on private data.",
                       "Confirm that you want to open it.", status=403)
    return bench
