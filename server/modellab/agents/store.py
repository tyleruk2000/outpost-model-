"""Saved agent runs, in the lab's data folder under ``agents/runs/<run id>/``.

Each run folder holds ``record.json`` (the trajectory: every model call, tool request,
host verdict, tool result, the final answer and the check) and, in ``calls/``, the
exact bytes of every request the lab sent to Ollama and every reply it received, as
``001-request.json`` and ``001-response.json`` (an MCP run's exchanges with the MCP
server as ``001-mcp-request.json`` and ``001-mcp-response.json``). Replay and the context view read these
files; they never call the model or a tool again.
"""

import hashlib
import json
import re
from datetime import UTC, datetime

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

ROOT = "agents"
ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_EVIDENCE_BYTES = 4 * 1024 * 1024


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def missing(what="run") -> LabError:
    return LabError("agents_missing", f"This agents lab {what} is not saved here.", status=404)


def damaged(what="run") -> LabError:
    return LabError("agents_damaged", f"This saved agents lab {what} could not be read.",
                    "It may have been changed outside the lab.", 409)


def check_id(value) -> str:
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise missing()
    return value


def folder(data_dir, *parts, create=False) -> Folder:
    """Open (and optionally make) a folder below ``agents``. The caller closes it."""
    current = Folder.registered(data_dir)
    for name in (ROOT, *parts):
        try:
            child = current.folder(name, create=create)
        finally:
            current.close()
        current = child
    return current


def save_record(data_dir, record: dict) -> None:
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_RECORD_BYTES:
        raise LabError("agents_record_large", "This run's record is larger than the lab keeps.", status=413)
    with folder(data_dir, "runs", record["id"], create=True) as target:
        target.write("record.json", raw, durable=True, strict=True)


def save_call(data_dir, run_id: str, number: int, request: bytes, response: bytes) -> None:
    """Keep one call's request and reply bytes exactly as sent and received."""
    with folder(data_dir, "runs", run_id, "calls", create=True) as target:
        target.write(f"{number:03d}-request.json", request, durable=True, strict=True)
        target.write(f"{number:03d}-response.json", response, durable=True, strict=True)


def load_record(data_dir, run_id: str) -> dict:
    try:
        with folder(data_dir, "runs", check_id(run_id)) as source, source.open("record.json", "rb") as stream:
            raw = stream.read(MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        raise missing() from None
    except OSError:
        raise damaged() from None
    try:
        if len(raw) > MAX_RECORD_BYTES:
            raise ValueError
        record = json.loads(raw)
        if not isinstance(record, dict) or record.get("id") != run_id:
            raise ValueError
        return record
    except ValueError:
        raise damaged() from None


def load_call(data_dir, run_id: str, number: int, side: str) -> bytes:
    """One saved request or reply, checked against the SHA-256 the record holds for it."""
    if side not in ("request", "response") or not 1 <= number <= 999:
        raise missing("call")
    record = load_record(data_dir, run_id)
    call = next((c for c in record.get("calls", []) if c.get("n") == number), None)
    if call is None:
        raise missing("call")
    try:
        with folder(data_dir, "runs", run_id, "calls") as source, \
                source.open(f"{number:03d}-{side}.json", "rb") as stream:
            raw = stream.read(MAX_EVIDENCE_BYTES + 1)
    except FileNotFoundError:
        raise missing("call") from None
    if len(raw) > MAX_EVIDENCE_BYTES or sha256(raw) != call[f"{side}_sha256"]:
        raise damaged("call")
    return raw


def save_mcp(data_dir, run_id: str, number: int, request: bytes, response: bytes) -> None:
    """Keep one MCP exchange's request and reply bytes exactly as sent and received
    (``calls/NNN-mcp-request.json``, numbered per exchange, apart from the model calls)."""
    with folder(data_dir, "runs", run_id, "calls", create=True) as target:
        target.write(f"{number:03d}-mcp-request.json", request, durable=True, strict=True)
        target.write(f"{number:03d}-mcp-response.json", response, durable=True, strict=True)


def load_mcp(data_dir, run_id: str, number: int, side: str) -> bytes:
    """One saved MCP request or reply, checked against the SHA-256 the record holds for it."""
    if side not in ("request", "response") or not 1 <= number <= 999:
        raise missing("MCP exchange")
    record = load_record(data_dir, run_id)
    exchanges = (record.get("mcp") or {}).get("exchanges") if isinstance(record.get("mcp"), dict) else None
    entry = next((e for e in exchanges or [] if isinstance(e, dict) and e.get("n") == number), None)
    if entry is None:
        raise missing("MCP exchange")
    try:
        with folder(data_dir, "runs", run_id, "calls") as source, \
                source.open(f"{number:03d}-mcp-{side}.json", "rb") as stream:
            raw = stream.read(MAX_EVIDENCE_BYTES + 1)
    except FileNotFoundError:
        raise missing("MCP exchange") from None
    if len(raw) > MAX_EVIDENCE_BYTES or sha256(raw) != entry.get(f"{side}_sha256"):
        raise damaged("MCP exchange")
    return raw


def names(data_dir) -> list[str]:
    try:
        with folder(data_dir, "runs") as source:
            return [name for name in source.names() if ID.fullmatch(name)]
    except FileNotFoundError:
        return []


def total_bytes(data_dir) -> int:
    """Everything kept under ``agents``: each run's record, its calls, a durable run's journal and notes."""
    def size(source) -> int:
        total = 0
        for entry in source.scan():
            if entry.is_dir(follow_symlinks=False):
                with source.folder(entry.name) as child:
                    total += size(child)
            else:
                total += entry.stat(follow_symlinks=False).st_size
        return total
    try:
        with folder(data_dir) as source:
            return size(source)
    except FileNotFoundError:
        return 0
