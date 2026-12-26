"""Where benches are kept: `<data>/edge/<bench id>/`, each with `bench.json` and its variant files.

A bench is written in a hidden `.making-<id>` folder and renamed to its ID only once
every file and `bench.json` are complete, as the Model tree writes a tree, so a bench
that was stopped or failed leaves nothing behind. A lab killed while making one leaves
its `.making-<id>` folder: it is listed as an unfinished bench (`unfinished`), counted
in what the benches keep, and removed from Storage (the `edge-bench` deletion kind) or
by a data reset.

Every file here is read, written, listed and removed through `downloads/safefs.py`, by
descriptor and without following a link, so a link or a hard link put in the edge
folder (a copied or hand-edited data folder) is refused rather than read or written.

How much is kept is bounded: at most `MAX_BENCHES` benches and `MAX_BYTES` bytes of
them, unfinished ones included. A bench that would pass either is refused before it
starts, with what to delete.
"""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError

FOLDER = "edge"
STAGING_PREFIX = ".making-"
RECORD = "bench.json"
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
# The ID the deletion kind gives an unfinished bench (its `.making-<id>` folder).
UNFINISHED_PREFIX = "unfinished-"
# Twenty benches of the largest model the bench takes (32 MiB of 32-bit weights: six
# variants and two more runs' 32-bit files, about 150 MiB) would be 3 GiB, so the bytes
# bound is the one a large model meets first. A Small model's bench is about 7 MB.
MAX_BENCHES = 20
MAX_BYTES = 1024**3
# A `bench.json` holds raw rows only (a Medium bench's is well under 1 MB).
MAX_RECORD_BYTES = 16 * 1024**2


def root(data_dir: Path) -> Path:
    return Path(data_dir) / FOLDER


@contextmanager
def _edge(data_dir: Path, create: bool = False):
    """The edge folder, opened without following a link, or None when there is none."""
    with Folder.at(Path(data_dir)) as data:
        if not create and data.lstat(FOLDER) is None:
            yield None
            return
        with data.folder(FOLDER, create=create) as edge:
            yield edge


class Staging:
    """The hidden folder one bench is written into, held open by descriptor."""

    def __init__(self, edge: Folder, folder: Folder, bench_id: str):
        self.edge, self.folder, self.bench_id = edge, folder, bench_id
        self.name = f"{STAGING_PREFIX}{bench_id}"

    def write(self, name: str, raw: bytes) -> int:
        """Write a new file, flushed to disk; return its size as the file system reports it."""
        with self.folder.open(name, "wb", permissions=0o600) as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        return self.folder.size(name)

    def read(self, name: str) -> bytes:
        """The whole of a file this bench wrote (as the parent reads a variant before its child starts)."""
        raw = self.folder.read(name)
        if raw is None:
            raise UnsafeFile(f"{name} is missing")
        return raw


@contextmanager
def staging(data_dir: Path, bench_id: str):
    """A new hidden folder for bench `bench_id`, removed on any failure; `publish` renames it into place."""
    if not ID_PATTERN.fullmatch(bench_id):
        raise ValueError("A bench ID is 32 hexadecimal digits.")
    with _edge(data_dir, create=True) as edge:
        name = f"{STAGING_PREFIX}{bench_id}"
        edge.mkdir(name)
        try:
            with edge.folder(name) as folder:
                yield Staging(edge, folder, bench_id)
        except BaseException:
            edge.remove_folder(name)
            raise


def publish(making: Staging, bench: dict) -> Path:
    """Write `bench.json` into the staging folder and rename it to the bench's ID (never over another)."""
    making.write(RECORD, json.dumps(bench, allow_nan=False, indent=1).encode())
    making.folder.fsync()
    making.edge.rename_exclusive(making.name, making.edge, bench["id"])
    making.edge.fsync()
    return making.edge.path / bench["id"]


def _folder_bytes(edge: Folder, name: str) -> int | None:
    """The bytes of the plain files in folder `name`, or None when it is not a plain folder of plain files."""
    try:
        with edge.folder(name) as folder:
            total = 0
            for entry in folder.names():
                size = folder.size(entry)
                if size is None:
                    continue
                total += size
            return total
    except OSError:  # UnsafeFile is an OSError: a link or anything but a plain file
        return None


def _read_record(edge: Folder, bench_id: str) -> dict:
    with edge.folder(bench_id) as folder:
        size = folder.size(RECORD)
        if size is None or size > MAX_RECORD_BYTES:
            raise ValueError("no readable bench record")
        bench = json.loads(folder.read(RECORD))
    if not isinstance(bench, dict) or bench.get("id") != bench_id:
        raise ValueError("not this bench's record")
    return bench


def list_benches(data_dir: Path) -> list[dict]:
    """Every complete bench's summary, newest first; a folder that is not a whole bench is left out."""
    benches = []
    with _edge(data_dir) as edge:
        for name in edge.names() if edge is not None else []:
            if not ID_PATTERN.fullmatch(name):
                continue
            try:
                bench = _read_record(edge, name)
                summary = {key: bench[key] for key in ("id", "made_at")} | {
                    "runs": [{key: run[key] for key in ("run_id", "step", "private")} for run in bench["runs"]],
                    "device": bench["settings"]["device"]}
            except (OSError, ValueError, KeyError, TypeError):
                continue
            size = _folder_bytes(edge, name)
            if size is None:
                continue
            benches.append({**summary, "disk_bytes": size})
    return sorted(benches, key=lambda bench: bench["made_at"], reverse=True)


def unfinished(data_dir: Path) -> list[dict]:
    """Each `.making-<id>` folder: a bench being made now, or one a stopped lab left behind."""
    found = []
    with _edge(data_dir) as edge:
        for name in edge.names() if edge is not None else []:
            if not name.startswith(STAGING_PREFIX) or not ID_PATTERN.fullmatch(name[len(STAGING_PREFIX):]):
                continue
            found.append({"id": UNFINISHED_PREFIX + name[len(STAGING_PREFIX):], "folder": name,
                          "disk_bytes": _folder_bytes(edge, name) or 0})
    return found


def kept(data_dir: Path) -> dict:
    """How many benches are kept and their bytes, unfinished ones included, against the bounds."""
    benches, left = list_benches(data_dir), unfinished(data_dir)
    return {"benches": len(benches), "unfinished": len(left),
            "bytes": sum(entry["disk_bytes"] for entry in benches + left),
            "max_benches": MAX_BENCHES, "max_bytes": MAX_BYTES}


def read_bench(data_dir: Path, bench_id: str, *, confirm_private: bool = False) -> dict:
    """One saved bench; one made from private data only with the person's confirmation."""
    missing = LabError("edge_bench_not_found", "That bench is not saved.", "Run the bench again.", status=404)
    if not ID_PATTERN.fullmatch(bench_id):
        raise missing
    try:
        with _edge(data_dir) as edge:
            if edge is None:
                raise missing
            bench = _read_record(edge, bench_id)
    except (OSError, ValueError) as error:
        raise missing from error
    if any(run.get("private") for run in bench.get("runs", [])) and not confirm_private:
        raise LabError("private_training_data", "This bench was made from a run trained on private data.",
                       "Confirm that you want to open it.", status=403)
    return bench
