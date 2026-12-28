"""Where a synthetic set is kept: `<data>/distil/sets/<id>/`, every file through `safefs`.

A set's folder holds `plan.json` (the settings, the planned calls' count, the teacher as
Ollama described it at the press, the state and each run's times and load),
`journal.jsonl` (one entry per generation call, `journal.py`), `relabel.jsonl` (one entry
per labelling call), and, once the funnel has run, `funnel.json` (the steps and their
counts) and `set.jsonl` (the kept lines with their labels and split). `plan.json`,
`funnel.json` and `set.jsonl` are written whole (a temporary name, then a rename); the
journals are appended to. Nothing follows a link: a folder or file that is a link is
refused (`UnsafeFile`).

Unlike the students of phase 3, a set is not written in a `.making-<id>` folder and
renamed: a generation job appends to its journals for many minutes and a stopped or
interrupted job must be resumable, so the folder is the set's from its first call, and
its state is in `plan.json`.

Task-free: the root under the data folder is an argument, so another lesson can keep its
own sets with the same code.
"""

import json
import re
import secrets
import stat
from datetime import UTC, datetime

from modellab.downloads.safefs import Folder, UnsafeFile

from .journal import Journal, encode

ROOT = ("distil", "sets")
ID = re.compile(r"s-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}\Z")
MAX_PLAN_BYTES = 256 * 1024
MAX_FUNNEL_BYTES = 8 * 1024 * 1024
MAX_SET_BYTES = 16 * 1024 * 1024


def new_id() -> str:
    """A new set id: `s-`, the UTC time to the millisecond and six random hex digits."""
    stamp = datetime.now(UTC)
    return f"s-{stamp.strftime('%Y%m%d-%H%M%S')}{stamp.microsecond // 1000:03d}-{secrets.token_hex(3)}"


class SetStore:
    """The synthetic sets kept below the data folder, one folder each by id, every file through `safefs`."""

    def __init__(self, data_dir, root: tuple[str, ...] = ROOT):
        self.data_dir = data_dir
        self.root = root

    def folder(self, *parts: str, create: bool = False) -> Folder:
        """Open (and optionally make) a folder below the root, following no link; the caller closes it."""
        current = Folder.registered(self.data_dir)
        for name in (*self.root, *parts):
            try:
                child = current.folder(name, create=create)
            finally:
                current.close()
            current = child
        return current

    def ids(self) -> list[str]:
        """Every set folder's id, sorted: plain folders only (a link named like a set is not one, and is not followed)."""
        try:
            with self.folder() as root:
                return sorted(name for name in root.names() if ID.fullmatch(name)
                              and (info := root.lstat(name)) is not None and stat.S_ISDIR(info.st_mode))
        except (FileNotFoundError, NotADirectoryError, UnsafeFile):
            return []

    def valid(self, set_id) -> bool:
        """Whether `set_id` is a string in the form of a set's id."""
        return isinstance(set_id, str) and ID.fullmatch(set_id) is not None

    # ---- whole files ----

    def write_json(self, set_id: str, name: str, value, *, limit: int) -> None:
        """Write `value` whole as the set's file `name`, making its folder; `ValueError` when over `limit` bytes."""
        raw = encode(value)
        if len(raw) > limit:
            raise ValueError(f"{name} would be {len(raw)} bytes, over its limit of {limit}")
        with self.folder(set_id, create=True) as target:
            target.write(name, raw, durable=True, strict=True)

    def read_json(self, set_id: str, name: str, *, limit: int):
        """The JSON in the set's file `name`, or None when it is missing, over `limit` bytes or not JSON."""
        if not self.valid(set_id):
            return None
        try:
            with self.folder(set_id) as source, source.open(name, "rb") as stream:
                raw = stream.read(limit + 1)
        except (OSError, UnsafeFile):
            return None
        if len(raw) > limit:
            return None
        try:
            return json.loads(raw)
        except (ValueError, RecursionError, UnicodeDecodeError):
            return None

    def write_plan(self, record: dict) -> None:
        """Write the set's `plan.json` whole."""
        self.write_json(record["id"], "plan.json", record, limit=MAX_PLAN_BYTES)

    def read_plan(self, set_id: str) -> dict | None:
        """The set's `plan.json`, or None when it cannot be read or names another set."""
        record = self.read_json(set_id, "plan.json", limit=MAX_PLAN_BYTES)
        return record if isinstance(record, dict) and record.get("id") == set_id else None

    def write_rows(self, set_id: str, name: str, rows: list[dict]) -> None:
        """Write `rows` whole as JSON lines in the set's file `name`; `ValueError` when over `MAX_SET_BYTES`."""
        raw = b"".join(encode(row) + b"\n" for row in rows)
        if len(raw) > MAX_SET_BYTES:
            raise ValueError(f"{name} would be {len(raw)} bytes, over its limit of {MAX_SET_BYTES}")
        with self.folder(set_id, create=True) as target:
            target.write(name, raw, durable=True, strict=True)

    def read_rows(self, set_id: str, name: str) -> list[dict]:
        """The records in the set's JSON lines file `name`, skipping a line that is not one; none when it is missing."""
        if not self.valid(set_id):
            return []
        try:
            with self.folder(set_id) as source, source.open(name, "rb") as stream:
                raw = stream.read(MAX_SET_BYTES)
        except (OSError, UnsafeFile):
            return []
        rows = []
        for piece in raw.split(b"\n"):
            if piece:
                try:
                    row = json.loads(piece)
                except (ValueError, RecursionError, UnicodeDecodeError):
                    continue
                if isinstance(row, dict):
                    rows.append(row)
        return rows

    # ---- journals ----

    def journal(self, set_id: str, name: str, *, max_bytes: int, max_line_bytes: int) -> Journal:
        """The journal `name` in the set's folder, which is made when the journal first opens it."""
        return Journal(lambda: self.folder(set_id, create=True), name, max_bytes=max_bytes,
                       max_line_bytes=max_line_bytes)

    # ---- sizes ----

    def bytes_of(self, set_id: str) -> int:
        """The bytes of the set's plain files; 0 when its folder cannot be read or holds anything else."""
        try:
            with self.folder(set_id) as source:
                return sum(source.size(name) or 0 for name in source.names())
        except (OSError, UnsafeFile):
            return 0

    def total_bytes(self) -> int:
        """The bytes of every set kept."""
        return sum(self.bytes_of(set_id) for set_id in self.ids())
