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
