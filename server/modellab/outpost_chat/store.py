"""Saved case sets and comparison runs, in the lab's data folder under ``outpost_chat/``.

A case set freezes recorded turns: for each, the exact bytes of the request Outpost
sent to Ollama, their SHA-256, the recorded model tag and digest, Outpost's revision
and the request's settings. A run keeps, for every case and model, the exact request
the lab sent and the exact response bytes Ollama returned, beside the summary record.
"""

import base64
import hashlib
import json
import re
from datetime import UTC, datetime

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

ROOT = "outpost_chat"
ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_SET_BYTES = 48 * 1024 * 1024
MAX_RECORD_BYTES = 16 * 1024 * 1024
MAX_CASES = 64


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _missing(what):
    return LabError("outpost_chat_missing", f"This {what} is not saved here.", status=404)


def _damaged(what):
    return LabError("outpost_chat_damaged", f"This saved {what} could not be read.",
                    "It may have been changed outside the lab.", 409)


def folder(data_dir, *parts, create=False) -> Folder:
    """Open (and optionally make) a folder below ``outpost_chat``. The caller closes it."""
    current = Folder.registered(data_dir)
    for name in (ROOT, *parts):
        try:
            child = current.folder(name, create=create)
        finally:
            current.close()
        current = child
    return current


def _check_id(value, what):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise _missing(what)
    return value


def write_json(data_dir, parts, name, record, limit):
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > limit:
        raise LabError("outpost_chat_large", "This record is larger than the lab keeps.", status=413)
    with folder(data_dir, *parts, create=True) as target:
        target.write(name, raw, durable=True, strict=True)


def read_json(data_dir, parts, name, limit, what):
    try:
        with folder(data_dir, *parts) as source, source.open(name, "rb") as stream:
            raw = stream.read(limit + 1)
    except FileNotFoundError:
        raise _missing(what) from None
    except OSError:
        raise _damaged(what) from None
    try:
        if len(raw) > limit:
            raise ValueError
        return json.loads(raw)
    except ValueError:
        raise _damaged(what) from None


def save_set(data_dir, record):
    write_json(data_dir, ("sets",), record["id"] + ".json", record, MAX_SET_BYTES)


def load_set(data_dir, set_id):
    record = read_json(data_dir, ("sets",), _check_id(set_id, "case set") + ".json", MAX_SET_BYTES, "case set")
    try:
        # JSON of the wrong shape (not an object, no cases) is a damaged record, not a crash.
        if not isinstance(record, dict):
            raise TypeError
        for case in record["cases"]:
            raw = base64.b64decode(case["request_base64"])
            if sha256(raw) != case["request_sha256"]:
                raise ValueError
    except (KeyError, TypeError, ValueError):
        raise _damaged("case set") from None
    return record


def set_summary(record):
    return {"id": record["id"], "name": record["name"], "created_at": record["created_at"],
            "case_count": len(record["cases"]), "graded_by_outpost_rule": sum(1 for c in record["cases"] if c["outpost_rule"]),
            "models": sorted({c["recorded_model"] for c in record["cases"]})}


def save_run(data_dir, record):
    write_json(data_dir, ("runs", record["id"]), "record.json", record, MAX_RECORD_BYTES)


def discard_run(data_dir, run_id):
    """Remove what a comparison's first save writes: its record, the temporary file that
    save writes first, then its folder if that leaves it empty; nothing if it is not there.
    Anything else in the folder is kept, and a link in the folder's place is refused, not
    followed (``UnsafeFile``). Only for a comparison that never started, whose first save
    failed (lab-3z9)."""
    name = _check_id(run_id, "comparison")
    try:
        with folder(data_dir, "runs") as runs:
            with runs.folder(name) as target:
                target.unlink("record.json")
                target.unlink(".record.json.tmp")
            runs.remove_folder_if_empty(name)
    except FileNotFoundError:
        return


def save_evidence(data_dir, run_id, name, data: bytes):
    with folder(data_dir, "runs", run_id, create=True) as target:
        target.write(name, data, durable=True, strict=True)


def read_evidence(data_dir, run_id, name, limit):
    try:
        with folder(data_dir, "runs", _check_id(run_id, "comparison")) as source, source.open(name, "rb") as stream:
            return stream.read(limit)
    except FileNotFoundError:
        raise _missing("evidence file") from None


def load_run(data_dir, run_id):
    record = read_json(data_dir, ("runs", _check_id(run_id, "comparison")), "record.json", MAX_RECORD_BYTES, "comparison")
    try:
        grades = read_json(data_dir, ("runs", run_id), "grades.json", 1024 * 1024, "grades")
    except LabError as error:
        if error.code != "outpost_chat_missing":
            raise
        grades = {}
    if not isinstance(record, dict):
        raise _damaged("comparison")
    if not isinstance(grades, dict):
        raise _damaged("grades")
    return {**record, "person_grades": grades}


def save_grades(data_dir, run_id, grades):
    write_json(data_dir, ("runs", _check_id(run_id, "comparison")), "grades.json", grades, 1024 * 1024)


def names(data_dir, *parts):
    try:
        with folder(data_dir, *parts) as source:
            return source.names()
    except FileNotFoundError:
        return []


def _folder_bytes(source: Folder) -> int:
    total = 0
    for entry in source.scan():
        try:
            node = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            # Gone since it was listed, so not there to count: a running comparison saves
            # each file under a temporary name, then renames it into place.
            continue
        if entry.is_dir(follow_symlinks=False):
            with source.folder(entry.name) as child:
                total += _folder_bytes(child)
        else:
            total += node.st_size
    return total


def set_bytes(data_dir, set_id) -> int:
    with folder(data_dir, "sets") as source:
        return source.size(_check_id(set_id, "case set") + ".json") or 0


def run_bytes(data_dir, run_id) -> int:
    try:
        with folder(data_dir, "runs", _check_id(run_id, "comparison")) as source:
            return _folder_bytes(source)
    except FileNotFoundError:
        raise _missing("comparison") from None


def total_bytes(data_dir) -> int:
    """Everything kept under outpost_chat: case sets, comparisons and their evidence."""
    try:
        with folder(data_dir) as source:
            return _folder_bytes(source)
    except FileNotFoundError:
        return 0


# Case sets and comparisons are deleted through the lab's shared preview and confirmation
# (modellab/deletion_evidence_kinds.py), which renames each to a hidden name and removes it.
