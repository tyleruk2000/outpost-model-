"""Where a person's students are kept: `<data>/distil/students/<id>/`, every file through `safefs`.

A student's folder holds `student.json` (what was asked for: the set it was trained on,
the candidate setting and the frozen configuration, the arms and seeds planned, the state
and each run's times and load, and each finished arm's record), `rows.jsonl` (the set's
kept lines as they were when the student was made, so a re-run cleaning of the set
changes nothing the student was trained or is scored on; their SHA-256 is in the
configuration), one
`arm-<arm>-seed-<n>.pt` per finished arm and seed (the weights only, as PyTorch saves a
state dict, about 0.43 MB for Tiny and 3.3 MB for Small), and, once it is scored,
`test_reads.json` (each opening of the authored test split for this student,
`evaluate.TestReads`) and `evaluation.json` (every answer and score).

**Written as sets are, not in a `.making-<id>` folder.** A training job saves each arm as
it finishes and a stopped job must be resumable, so the folder is the student's from the
press, and its state is in `student.json` (the same choice phase 2 made for sets). Every
file is written whole: a temporary name, then a rename, made durable. Nothing follows a
link: a folder or file that is a link is refused (`UnsafeFile`), and a link named like a
student is not listed.

**The id is the server's** (`st-`, the time to the millisecond and six random hex
digits); no route value names a path.

**A damaged record never fails a list.** A record that cannot be read as one this module
writes (cut short, nested too deep for the JSON reader, missing its creation time, a time
of the wrong type, an unknown state) is listed by id as damaged, with what is wrong in
words, and can be deleted in Storage (`distil-student`); it cannot be trained, resumed
or scored.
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

ROOT = ("distil", "students")
ID = re.compile(r"st-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}\Z")
RECORD = "student.json"
EVALUATION = "evaluation.json"
TEST_READS = "test_reads.json"
ROWS = "rows.jsonl"
VERSION = 1
MAX_ROWS_BYTES = 16 * 1024 * 1024  # as a set's own `set.jsonl`
MAX_RECORD_BYTES = 1024 * 1024  # a plan, a configuration and nine checks an arm: a few tens of KB
MAX_EVALUATION_BYTES = 8 * 1024 * 1024  # every answer per item for each model: phase 3's final.json is 176 KB
MAX_WEIGHTS_BYTES = 16 * 1024 * 1024  # Small is 3.3 MB as 32-bit numbers
MAX_TEST_READS_BYTES = 256 * 1024
MAX_STUDENTS = 50
MAX_STUDENTS_BYTES = 1024 * 1024 * 1024  # 50 students of four Small arms would be 660 MB
STATES = ("queued", "training", "stopping", "complete", "stopped", "failed", "left_running")
EVALUATION_STATES = ("running", "complete", "failed")


def new_id() -> str:
    """A new student id: `st-`, the UTC time to the millisecond and six random hex digits."""
    stamp = datetime.now(UTC)
    return f"st-{stamp.strftime('%Y%m%d-%H%M%S')}{stamp.microsecond // 1000:03d}-{secrets.token_hex(3)}"


def weights_name(arm: str, seed: int) -> str:
    """The file name of one arm and seed's weights."""
    return f"arm-{arm}-seed-{seed}.pt"


def _text(value) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 64


def problem(record) -> str | None:
    """What is wrong with a student record, in words, or None when it is one this module writes."""
    if not isinstance(record, dict):
        return "it is not a record"
    if record.get("v") != VERSION:
        return "it is of another version"
    if not _text(record.get("created")):
        return "it has no creation time" if "created" not in record else "its creation time is not a time"
    try:
        datetime.fromisoformat(record["created"])
    except ValueError:
        return "its creation time is not a time"
    if record.get("state") not in STATES:
        return "its state is not one the lab writes"
    if not isinstance(record.get("set_id"), str) or not isinstance(record.get("plan"), list) \
            or not isinstance(record.get("settings"), dict) or not isinstance(record.get("configuration"), dict) \
            or not isinstance(record.get("arms"), dict) or not isinstance(record.get("runs"), list):
        return "a part of it is missing or of the wrong kind"
    for entry in record["plan"]:
        if not isinstance(entry, dict) or entry.get("arm") not in ("hard", "soft") \
                or not isinstance(entry.get("seed"), int) or isinstance(entry.get("seed"), bool):
            return "its plan is not one the lab writes"
    return None


class Damaged(LabError):
    """A student kept in a record the lab cannot read as one (409); `why` says what is wrong."""

    def __init__(self, student_id: str, why: str):
        super().__init__("distil_student_damaged", f"The student {student_id} is kept in a record the lab cannot read "
                         f"as one ({why}).", "Delete it in Storage, or put its files back as they were.", 409)
        self.why = why


def missing() -> LabError:
    """The refusal for a student that is not kept (404)."""
    return LabError("distil_student_missing", "There is no such student.", "Refresh the page to see the students kept "
                    "now.", 404)


def _unsafe() -> LabError:
    return LabError("distil_folder", "The distillation lesson's folder in the data folder is not a plain folder (it may "
                    "be a link), so the lab wrote nothing there.", "Remove the link or move it away.", 409)


class StudentStore:
    """The students kept below the data folder, one folder each by id, every file through `safefs`."""

    def __init__(self, data_dir):
        self.data_dir = data_dir

    def folder(self, *parts: str, create: bool = False) -> Folder:
        """Open (and optionally make) a folder below the root, following no link; the caller closes it."""
        current = Folder.registered(self.data_dir)
        for name in (*ROOT, *parts):
            try:
                child = current.folder(name, create=create)
            finally:
                current.close()
            current = child
        return current

    def valid(self, student_id) -> bool:
        """Whether `student_id` is a string in the form of a student's id."""
        return isinstance(student_id, str) and ID.fullmatch(student_id) is not None

    def ids(self) -> list[str]:
        """Every student folder's id, sorted: plain folders only (a link named like one is not a student)."""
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

    # ---- whole files ----

    def _read(self, student_id: str, name: str, limit: int) -> bytes | None:
        if not self.valid(student_id):
            return None
        try:
            with self.folder(student_id) as source, source.open(name, "rb") as stream:
                raw = stream.read(limit + 1)
        except (OSError, UnsafeFile):
            return None
        return raw if len(raw) <= limit else None

    def _json(self, student_id: str, name: str, limit: int):
        raw = self._read(student_id, name, limit)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (ValueError, RecursionError, UnicodeDecodeError):
            return None

    def _write(self, student_id: str, name: str, raw: bytes, limit: int) -> None:
        if len(raw) > limit:
            raise ValueError(f"{name} would be {len(raw)} bytes, over its limit of {limit}")
        try:
            with self.folder(student_id, create=True) as target:
                target.write(name, raw, durable=True, strict=True)
        except UnsafeFile:
            raise _unsafe() from None

    @staticmethod
    def encode(value) -> bytes:
        """`value` as compact JSON in UTF-8."""
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def write_record(self, record: dict) -> None:
        """Write the student's `student.json` whole."""
        self._write(record["id"], RECORD, self.encode(record), MAX_RECORD_BYTES)

    def record(self, student_id) -> dict:
        """The student's record, checked; `missing()` when there is none, `Damaged` when it cannot be read as one."""
        if student_id not in self.ids():
            raise missing()
        value = self._json(student_id, RECORD, MAX_RECORD_BYTES)
        why = problem(value) if value is not None else "it is missing, cut short, too large or nested too deep to read"
        if why is None and value.get("id") != student_id:
            why = "it names another student"
        if why is not None:
            raise Damaged(student_id, why)
        return value

    def records(self) -> list[dict]:
        """Every student, newest first; a damaged one as `{"id", "damaged": True, "error"}`."""
        found = []
        for student_id in reversed(self.ids()):
            try:
                found.append(self.record(student_id))
            except LabError as error:
                if error.status == 404:
                    continue
                found.append({"id": student_id, "damaged": True,
                              "error": {"code": error.code, "message": error.message, "hint": error.hint}})
        return found

    # ---- weights ----

    def write_weights(self, student_id: str, arm: str, seed: int, model: torch.nn.Module) -> int:
        """Save the model's state dict as the arm and seed's weights; returns their size in bytes."""
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        raw = buffer.getvalue()
        self._write(student_id, weights_name(arm, seed), raw, MAX_WEIGHTS_BYTES)
        return len(raw)

    def read_weights(self, student_id: str, arm: str, seed: int) -> dict | None:
        """The arm and seed's state dict, loaded as weights only on the CPU, or None when it cannot be read."""
        raw = self._read(student_id, weights_name(arm, seed), MAX_WEIGHTS_BYTES)
        if raw is None:
            return None
        try:
            return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - a damaged file is "not readable", never a 500
            return None

    # ---- the lines trained on ----

    def write_rows(self, student_id: str, rows: list[dict]) -> None:
        """The set's kept lines as trained on (a re-run cleaning rewrites the set's own copy)."""
        self._write(student_id, ROWS, b"".join(self.encode(row) + b"\n" for row in rows), MAX_ROWS_BYTES)

    def rows(self, student_id: str) -> list[dict] | None:
        """The lines kept with the student, or None when they are missing or cannot be read whole."""
        raw = self._read(student_id, ROWS, MAX_ROWS_BYTES)
        if raw is None:
            return None
        rows = []
        for piece in raw.split(b"\n"):
            if piece:
                try:
                    row = json.loads(piece)
                except (ValueError, RecursionError, UnicodeDecodeError):
                    return None
                if not isinstance(row, dict):
                    return None
                rows.append(row)
        return rows

    # ---- the evaluation and the test reads ----

    def write_evaluation(self, student_id: str, value: dict) -> None:
        """Write the student's `evaluation.json` whole."""
        self._write(student_id, EVALUATION, self.encode(value), MAX_EVALUATION_BYTES)

    def evaluation(self, student_id: str) -> dict | None:
        """The student's scores, or None when there are none or they cannot be read as a record."""
        value = self._json(student_id, EVALUATION, MAX_EVALUATION_BYTES)
        return value if isinstance(value, dict) else None

    def read_test_reads(self, student_id: str) -> bytes | None:
        """The bytes of the student's test reads, or None when there are none or they cannot be read whole."""
        return self._read(student_id, TEST_READS, MAX_TEST_READS_BYTES)

    def has(self, student_id: str, name: str) -> bool:
        """Whether anything at all (a file, a folder, a link) is kept under `name` in the student's folder."""
        if not self.valid(student_id):
            return False
        try:
            with self.folder(student_id) as source:
                return source.lstat(name) is not None
        except (OSError, UnsafeFile):
            return False

    def write_test_reads(self, student_id: str, raw: bytes) -> None:
        """Write the student's `test_reads.json` whole."""
        self._write(student_id, TEST_READS, raw, MAX_TEST_READS_BYTES)

    # ---- sizes ----

    def bytes_of(self, student_id: str) -> int:
        """The bytes of every entry in the student's folder, each as it is; 0 when the folder cannot be read."""
        try:
            with self.folder(student_id) as source:
                # Every entry as it is (a folder or link someone put there counts as itself), so
                # one such entry does not make the whole student count as nothing.
                return sum(info.st_size for name in source.names() if (info := source.lstat(name)) is not None)
        except (OSError, UnsafeFile):
            return 0

    def total_bytes(self) -> int:
        """The bytes of every student kept."""
        return sum(self.bytes_of(student_id) for student_id in self.ids())
