"""Where the lesson's measurements are kept: `<data>/inference/<record id>/record.json`, one section's record each.

A record is written in a hidden `.making-<id>` folder, made when its job starts, and
renamed to its ID only once `record.json` is complete, as the edge bench writes a bench,
so a section that was stopped or failed leaves nothing behind. A lab killed while a
section runs leaves its `.making-<id>` folder: it is listed as an unfinished record
(`unfinished`), counted in what is kept, and removed from Storage (the
`inference-record` deletion kind) or by a data reset. No job resumes.

Every file here is read, written, listed and removed through `downloads/safefs.py`, by
descriptor and without following a link, so a link or a hard link put in the folder (a
copied or hand-edited data folder) is refused rather than read or written.

How much is kept is bounded: at most `MAX_RECORDS` records and `MAX_BYTES` bytes of them,
unfinished ones included, and `MAX_RECORD_BYTES` a record. A section that would pass the
first two is refused before it starts, naming the oldest record to delete; nothing is
deleted by itself. Records hold numbers and short lists only, never tensors.
"""

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

VERSION = 1
FOLDER = "inference"
STAGING_PREFIX = ".making-"
RECORD = "record.json"
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
RUN_ID_PATTERN = re.compile(r"[0-9a-f]{12}")
# The ID the deletion kind gives an unfinished record (its `.making-<id>` folder).
UNFINISHED_PREFIX = "unfinished-"
# The design's bounds: 40 records and 64 MiB of them.
MAX_RECORDS = 40
MAX_BYTES = 64 * 1024**2
# Twice the largest record measured, rounded up (see the design's phase 4 "as built"
# notes). Section 9 at its caps (32 record cards, 64 tokens each way, "any object") on a
# random Medium model with an 8,192-token vocabulary wrote the largest result: 1,542,882
# bytes as JSON without indentation, measured from the child on the owner's Mac on 28
# December 2026. The record's own fields beside it (settings, prompt, inputs, meanings,
# each reply's checks and the tally) were 3,768 bytes for 2 cards in the fixture, so at
# most about 40 KB at 32: about 1.58 MB in all, twice that 3.2 MB.
MAX_RECORD_BYTES = 3_200_000
NAME = "Inside a reply measurement"


def root(data_dir: Path) -> Path:
    """The folder every record is kept in."""
    return Path(data_dir) / FOLDER


@contextmanager
def _folder(data_dir: Path, create: bool = False):
    """The inference folder, opened without following a link, or None when there is none."""
    with Folder.at(Path(data_dir)) as data:
        if not create and data.lstat(FOLDER) is None:
            yield None
            return
        with data.folder(FOLDER, create=create) as folder:
            yield folder


class Staging:
    """The hidden folder one record is written into, held open by descriptor."""

    def __init__(self, parent: Folder, folder: Folder, record_id: str):
        """`folder` is `parent`'s `.making-<record_id>`."""
        self.parent, self.folder, self.record_id = parent, folder, record_id
        self.name = f"{STAGING_PREFIX}{record_id}"


@contextmanager
def staging(data_dir: Path, record_id: str):
    """A new hidden folder for record `record_id`, removed on any failure; `publish` renames it into place."""
    if not ID_PATTERN.fullmatch(record_id):
        raise ValueError("A record ID is 32 hexadecimal digits.")
    with _folder(data_dir, create=True) as parent:
        name = f"{STAGING_PREFIX}{record_id}"
        parent.mkdir(name)
        try:
            with parent.folder(name) as folder:
                yield Staging(parent, folder, record_id)
        except BaseException:
            parent.remove_folder(name)
            raise


def encode(record: dict) -> bytes:
    """The record as it is written: JSON without indentation (records are read by the page, not by people)."""
    return json.dumps(record, allow_nan=False, separators=(",", ":")).encode()


def too_large(size: int) -> LabError:
    """The refusal for a record of `size` bytes, over `MAX_RECORD_BYTES`."""
    return LabError("inference_record_too_large",
                    f"This measurement's record would be {size:,} bytes, more than the {MAX_RECORD_BYTES:,} a "
                    "record may hold, so it was not kept.", "Choose fewer seeds, replies or tokens.", status=413)


def publish(making: Staging, record: dict) -> Path:
    """Write `record.json` into the staging folder and rename it to the record's ID (never over another)."""
    raw = encode(record)
    if len(raw) > MAX_RECORD_BYTES:
        raise too_large(len(raw))
    with making.folder.open(RECORD, "wb", permissions=0o600) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    making.folder.fsync()
    making.parent.rename_exclusive(making.name, making.parent, record["id"])
    making.parent.fsync()
    return making.parent.path / record["id"]


def _folder_bytes(parent: Folder, name: str) -> int | None:
    """The bytes of the plain files in folder `name`, or None when it is not a plain folder of plain files."""
    try:
        with parent.folder(name) as folder:
            return sum(size for entry in folder.names() if (size := folder.size(entry)) is not None)
    except OSError:  # UnsafeFile is an OSError: a link or anything but a plain file
        return None


def _read(parent: Folder, record_id: str) -> dict:
    with parent.folder(record_id) as folder:
        size = folder.size(RECORD)
        if size is None or size > MAX_RECORD_BYTES:
            raise ValueError("no readable record")
        record = json.loads(folder.read(RECORD))
    if not isinstance(record, dict) or record.get("id") != record_id:
        raise ValueError("not this record")
    return record


def summary(record: dict) -> dict:
    """What a list shows of one record: its section, run, step, device and when it was made."""
    run = record["run"]
    return {"id": record["id"], "section": record["section"], "made_at": record["made_at"],
            "run_id": run["run_id"], "step": run["step"], "private": run["private"], "device": record["device"],
            "threads": record["threads"]}


def list_records(data_dir: Path, *, run_id: str | None = None, step: int | None = None) -> list[dict]:
    """Every complete record's summary, newest first, optionally of one run (and step); a folder that is not a whole record is left out."""
    records = []
    with _folder(data_dir) as parent:
        for name in parent.names() if parent is not None else []:
            if not ID_PATTERN.fullmatch(name):
                continue
            try:
                entry = summary(_read(parent, name))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if (run_id is not None and entry["run_id"] != run_id) or (step is not None and entry["step"] != step):
                continue
            size = _folder_bytes(parent, name)
            if size is None:
                continue
            records.append({**entry, "disk_bytes": size})
    return sorted(records, key=lambda entry: (entry["made_at"], entry["id"]), reverse=True)


def unfinished(data_dir: Path) -> list[dict]:
    """Each `.making-<id>` folder: a section running now, or one a stopped lab left behind."""
    found = []
    with _folder(data_dir) as parent:
        for name in parent.names() if parent is not None else []:
            if not name.startswith(STAGING_PREFIX) or not ID_PATTERN.fullmatch(name[len(STAGING_PREFIX):]):
                continue
            found.append({"id": UNFINISHED_PREFIX + name[len(STAGING_PREFIX):], "folder": name,
                          "disk_bytes": _folder_bytes(parent, name) or 0})
    return found


def kept(data_dir: Path) -> dict:
    """How many records are kept and their bytes, unfinished ones included, against the bounds."""
    records, left = list_records(data_dir), unfinished(data_dir)
    return {"records": len(records), "unfinished": len(left),
            "bytes": sum(entry["disk_bytes"] for entry in records + left), "max_records": MAX_RECORDS,
            "max_bytes": MAX_BYTES, "max_record_bytes": MAX_RECORD_BYTES}


def describe(entry: dict) -> str:
    """One record in words, for Storage and for a refusal that names it."""
    return f"section {entry['section']} of run {entry['run_id']} step {entry['step']} ({entry['device'].upper()})"


def room_problem(data_dir: Path) -> str | None:
    """Why another record would pass the bounds, in words naming the oldest record to delete, or None."""
    count, records = kept(data_dir), list_records(data_dir)
    oldest = f" The oldest is {describe(records[-1])}, made {records[-1]['made_at']}." if records else ""
    if count["records"] + count["unfinished"] >= MAX_RECORDS:
        return f"The lab already keeps {MAX_RECORDS} Inside a reply measurements, the most it keeps.{oldest} " \
               "Delete one in Storage."
    if count["bytes"] + MAX_RECORD_BYTES > MAX_BYTES:
        return (f"The Inside a reply measurements kept could pass {MAX_BYTES // 1024**2} MiB with one more."
                f"{oldest} Delete one in Storage.")
    return None


def read_record(data_dir: Path, record_id: str, *, confirm_private: bool = False) -> dict:
    """One saved record; one made from a run trained on private data only with the person's confirmation."""
    missing = LabError("inference_record_not_found", "That measurement is not saved.", "Measure the section again.",
                       status=404)
    if not ID_PATTERN.fullmatch(record_id):
        raise missing
    try:
        with _folder(data_dir) as parent:
            if parent is None:
                raise missing
            record = _read(parent, record_id)
    except (OSError, ValueError) as error:
        raise missing from error
    if record.get("run", {}).get("private") is not False and not confirm_private:
        raise LabError("private_training_data", "This measurement was made on a run trained on private data.",
                       "Confirm that you want to open it.", status=403)
    return record
