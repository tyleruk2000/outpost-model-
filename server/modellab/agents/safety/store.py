"""Where the safety lesson keeps its runs: under ``<data>/agents/safety/``, never ``agents/runs/``.

The agents lab's readers of ``agents/runs/`` (the runs list, the evaluation table, the
MCP comparison, the course) therefore never see a safety run, and planted text is never
fed to another feature. Every folder is opened by ``safefs.Folder`` without following a
link, so a ``safety`` folder that is a link is refused with a named error, not followed.
"""

import json

from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError

from .. import store

ROOT = "safety"


def unsafe() -> LabError:
    return LabError("agents_safety_folder",
                    "The safety lesson's folder in the data folder is not a plain folder (it may be a link), "
                    "so the lab wrote nothing there.", "Remove the link or move it away, then try again.", 409)


class SafetyStore:
    """Saves runs below ``agents/safety/<parts>/<run id>/``, in the agents run shape (a runner ``records``)."""

    def __init__(self, *parts: str):
        self.parts = (ROOT, *parts)

    def folder(self, data_dir, *more: str, create: bool = False):
        try:
            return store.folder(data_dir, *self.parts, *more, create=create)
        except UnsafeFile:
            raise unsafe() from None

    def save_record(self, data_dir, record: dict) -> None:
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > store.MAX_RECORD_BYTES:
            raise LabError("agents_record_large", "This run's record is larger than the lab keeps.", status=413)
        with self.folder(data_dir, store.check_id(record["id"]), create=True) as target:
            target.write("record.json", raw, durable=True, strict=True)

    def save_call(self, data_dir, run_id: str, number: int, request: bytes, response: bytes) -> None:
        with self.folder(data_dir, store.check_id(run_id), "calls", create=True) as target:
            target.write(f"{number:03d}-request.json", request, durable=True, strict=True)
            target.write(f"{number:03d}-response.json", response, durable=True, strict=True)

    # ---- reading back (as the agents store reads ``agents/runs/``) ----

    def names(self, data_dir) -> list[str]:
        """The run ids kept in this folder."""
        try:
            with self.folder(data_dir) as source:
                return [name for name in source.names() if store.ID.fullmatch(name)]
        except FileNotFoundError:
            return []

    def load_record(self, data_dir, run_id) -> dict:
        try:
            with self.folder(data_dir, store.check_id(run_id)) as source, source.open("record.json", "rb") as stream:
                raw = stream.read(store.MAX_RECORD_BYTES + 1)
        except FileNotFoundError:
            raise store.missing() from None
        except OSError:
            raise store.damaged() from None
        try:
            record = json.loads(raw) if len(raw) <= store.MAX_RECORD_BYTES else None
        except ValueError:
            record = None
        if not isinstance(record, dict) or record.get("id") != run_id or record.get("kind") != "safety":
            raise store.damaged()
        return record

    def load_call(self, data_dir, run_id, number: int, side: str) -> bytes:
        """One saved request or reply, checked against the SHA-256 its record holds."""
        if side not in ("request", "response") or not isinstance(number, int) or not 1 <= number <= 999:
            raise store.missing("call")
        record = self.load_record(data_dir, run_id)
        call = next((c for c in record.get("calls", []) if c.get("n") == number), None)
        if call is None or not call.get(f"{side}_sha256"):
            raise store.missing("call")
        try:
            with self.folder(data_dir, run_id, "calls") as source, source.open(f"{number:03d}-{side}.json", "rb") as stream:
                raw = stream.read(store.MAX_EVIDENCE_BYTES + 1)
        except FileNotFoundError:
            raise store.missing("call") from None
        if len(raw) > store.MAX_EVIDENCE_BYTES or store.sha256(raw) != call[f"{side}_sha256"]:
            raise store.damaged("call")
        return raw

    def remove(self, data_dir, run_id: str) -> None:
        """Remove one run's folder, following no link."""
        try:
            with self.folder(data_dir) as source:
                source.remove_folder(store.check_id(run_id))
        except FileNotFoundError:
            pass


# ---- experiments: agents/safety/experiments/<id>/experiment.json ----

EXPERIMENTS = "experiments"


def experiment_folder(data_dir, experiment_id: str, create: bool = False):
    return SafetyStore(EXPERIMENTS).folder(data_dir, experiment_id, create=create)


def experiment_ids(data_dir, pattern) -> list[str]:
    """The experiments kept, oldest first (their ids start with the time they started)."""
    try:
        with SafetyStore(EXPERIMENTS).folder(data_dir) as source:
            return sorted(name for name in source.names() if pattern.fullmatch(name))
    except FileNotFoundError:
        return []


def write_experiment(data_dir, record: dict, limit: int) -> None:
    raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > limit:
        raise LabError("agents_safety_large", "This experiment's record is larger than the lab keeps.", status=413)
    with experiment_folder(data_dir, record["id"], create=True) as target:
        target.write("experiment.json", raw, durable=True, strict=True)


def read_experiment(data_dir, experiment_id: str, limit: int) -> dict | None:
    try:
        with experiment_folder(data_dir, experiment_id) as source, source.open("experiment.json", "rb") as stream:
            raw = stream.read(limit + 1)
    except FileNotFoundError:
        return None
    try:
        record = json.loads(raw) if len(raw) <= limit else None
    except ValueError:
        record = None
    return record if isinstance(record, dict) and record.get("id") == experiment_id else None


def folder_bytes(data_dir) -> int:
    """Every byte under ``agents/safety/``, following no link (a link counts as itself)."""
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
        with SafetyStore().folder(data_dir) as folder:
            return size(folder)
    except FileNotFoundError:
        return 0
