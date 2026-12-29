"""Where a person's narrow-model runs are kept: `<data>/narrow/runs/<id>/`, every file through `safefs`.

A run's folder holds `run.json` (its settings with the word list's and split's SHA-256, the
state, each split and seed's record with its curve, times and load), one
`weights-<split>-seed-<n>.pt` per finished split and seed (the weights only, as PyTorch
saves a state dict; Tiny's numbers are 428,032 bytes as 32-bit floats, refused above
`MAX_WEIGHTS_BYTES`), `dev.json` (every development offer and score), and, once the
authored test is read, `test_reads.json` (each opening, with its reason after the first)
and `test.json` (counts only: no test item's text or outcome is kept here).

Every file is written whole (a temporary name, then a rename, made durable) and nothing
follows a link: a folder or file that is a link is refused, and a link named like a run is
not listed. The id is the server's (`nr-`, the time to the millisecond and six random hex
digits); no route value names a path. A record that cannot be read as one this module
writes is listed by id as damaged and can be deleted in Storage (`narrow-run`).
"""

import io
import json
import re
import secrets
import stat
from datetime import UTC, datetime

import torch

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError

ROOT = ("narrow", "runs")
ID = re.compile(r"nr-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}\Z")
RECORD = "run.json"
DEV = "dev.json"
TEST = "test.json"
TEST_READS = "test_reads.json"
VERSION = 1
MAX_RECORD_BYTES = 2 * 1024 * 1024  # six seeds' curves of 33 points each: tens of KB
MAX_DEV_BYTES = 4 * 1024 * 1024  # every arm's offer for 441 cases: a few hundred KB
MAX_TEST_BYTES = 1024 * 1024
MAX_TEST_READS_BYTES = 64 * 1024
MAX_WEIGHTS_BYTES = 4 * 1024 * 1024  # the design's limit; Tiny's state dict is about 0.45 MB
STATES = ("queued", "training", "stopping", "complete", "stopped", "failed", "left_running")


def new_id() -> str:
    """A new run id: `nr-`, the UTC time to the millisecond and six random hex digits."""
    stamp = datetime.now(UTC)
    return f"nr-{stamp.strftime('%Y%m%d-%H%M%S')}{stamp.microsecond // 1000:03d}-{secrets.token_hex(3)}"


def weights_name(split_name: str, seed: int) -> str:
    return f"weights-{split_name}-seed-{seed}.pt"


def problem(record) -> str | None:
    """What is wrong with a run record, in words, or None when it is one this module writes."""
    if not isinstance(record, dict):
        return "it is not a record"
    if record.get("v") != VERSION:
        return "it is of another version"
    created = record.get("created")
    if not isinstance(created, str):
        return "it has no creation time"
    try:
        datetime.fromisoformat(created)
    except ValueError:
        return "its creation time is not a time"
    if record.get("state") not in STATES:
        return "its state is not one the lab writes"
    if not isinstance(record.get("settings"), dict) or not isinstance(record.get("seeds"), list) \
            or not isinstance(record.get("splits"), list) or not isinstance(record.get("trained"), dict):
        return "a part of it is missing or of the wrong kind"
    return None


def missing() -> LabError:
    return LabError("narrow_run_missing", "There is no such run.", "Refresh the page to see the runs kept now.", 404)


class Damaged(LabError):
    """A run kept in a record the lab cannot read as one (409)."""

    def __init__(self, run_id: str, why: str):
        super().__init__("narrow_run_damaged", f"The run {run_id} is kept in a record the lab cannot read as one "
                         f"({why}).", "Delete it in Storage, or put its files back as they were.", 409)


def _unsafe() -> LabError:
    return LabError("narrow_folder", "The narrow-model lesson's folder in the data folder is not a plain folder (it "
                    "may be a link), so the lab wrote nothing there.", "Remove the link or move it away.", 409)


class RunStore:
    """The runs kept below the data folder, one folder each by id."""

    def __init__(self, data_dir):
        self.data_dir = data_dir

    def folder(self, *parts: str, create: bool = False) -> Folder:
        current = Folder.registered(self.data_dir)
        for name in (*ROOT, *parts):
            try:
                child = current.folder(name, create=create)
            finally:
                current.close()
            current = child
        return current

    def valid(self, run_id) -> bool:
        return isinstance(run_id, str) and ID.fullmatch(run_id) is not None

    def ids(self) -> list[str]:
        """Every run folder's id, sorted: plain folders only."""
        try:
            with self.folder() as root:
                found = []
                for name in root.names():
                    info = root.lstat(name) if ID.fullmatch(name) else None
                    if info is not None and stat.S_ISDIR(info.st_mode):
                        found.append(name)
                return sorted(found)
        except (FileNotFoundError, NotADirectoryError, UnsafeFile):
            return []

    def _read(self, run_id: str, name: str, limit: int) -> bytes | None:
        if not self.valid(run_id):
            return None
        try:
            with self.folder(run_id) as source, source.open(name, "rb") as stream:
                raw = stream.read(limit + 1)
        except (OSError, UnsafeFile):
            return None
        return raw if len(raw) <= limit else None

    def _json(self, run_id: str, name: str, limit: int):
        raw = self._read(run_id, name, limit)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (ValueError, RecursionError, UnicodeDecodeError):
            return None

    def _write(self, run_id: str, name: str, raw: bytes, limit: int) -> None:
        if len(raw) > limit:
            raise ValueError(f"{name} would be {len(raw)} bytes, over its limit of {limit}")
        try:
            with self.folder(run_id, create=True) as target:
                target.write(name, raw, durable=True, strict=True)
        except UnsafeFile:
            raise _unsafe() from None

    @staticmethod
    def encode(value) -> bytes:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def write_record(self, record: dict) -> None:
        self._write(record["id"], RECORD, self.encode(record), MAX_RECORD_BYTES)

    def record(self, run_id) -> dict:
        """The run's record, checked; `missing()` when there is none, `Damaged` when it cannot be read as one."""
        if run_id not in self.ids():
            raise missing()
        value = self._json(run_id, RECORD, MAX_RECORD_BYTES)
        why = problem(value) if value is not None else "it is missing, cut short, too large or nested too deep to read"
        if why is None and value.get("id") != run_id:
            why = "it names another run"
        if why is not None:
            raise Damaged(run_id, why)
        return value

    def records(self) -> list[dict]:
        """Every run, newest first; a damaged one as `{"id", "damaged": True, "error"}`."""
        found = []
        for run_id in reversed(self.ids()):
            try:
                found.append(self.record(run_id))
            except LabError as error:
                if error.status == 404:
                    continue
                found.append({"id": run_id, "damaged": True,
                              "error": {"code": error.code, "message": error.message, "hint": error.hint}})
        return found

    def write_weights(self, run_id: str, split_name: str, seed: int, model: torch.nn.Module) -> int:
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        raw = buffer.getvalue()
        self._write(run_id, weights_name(split_name, seed), raw, MAX_WEIGHTS_BYTES)
        return len(raw)

    def read_weights(self, run_id: str, split_name: str, seed: int) -> dict | None:
        raw = self._read(run_id, weights_name(split_name, seed), MAX_WEIGHTS_BYTES)
        if raw is None:
            return None
        try:
            return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - a damaged file is "not readable", never a 500
            return None

    def write_json(self, run_id: str, name: str, value, limit: int) -> None:
        self._write(run_id, name, self.encode(value), limit)

    def read_json(self, run_id: str, name: str, limit: int):
        return self._json(run_id, name, limit)

    def read_raw(self, run_id: str, name: str, limit: int) -> bytes | None:
        return self._read(run_id, name, limit)

    def write_raw(self, run_id: str, name: str, raw: bytes, limit: int) -> None:
        self._write(run_id, name, raw, limit)

    def bytes_of(self, run_id: str) -> int:
        try:
            with self.folder(run_id) as source:
                return sum(info.st_size for name in source.names() if (info := source.lstat(name)) is not None)
        except (OSError, UnsafeFile):
            return 0
