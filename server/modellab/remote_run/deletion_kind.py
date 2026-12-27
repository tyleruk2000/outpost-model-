"""Exports for Workers AI as a deletable kind (`remote-run-export`), registered with
`modellab.deletion` by `deletion_kinds.py` (lab-4gh.10, phase 2).

One deletion removes one export folder, `remote-run/exports/<id>/` (its two files and its
report), readable or damaged. It deletes nothing on Cloudflare: a fine-tune deployed from
the export stays on the account, and its deploy record stays in the lab, where Delete on
Workers AI removes it (Train, Run elsewhere). No export is deleted while one is being written.
"""
from contextlib import contextmanager

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError

from . import export

NOUN = "export for Workers AI"


def _unknown(item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {NOUN} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _name(report: dict) -> str:
    source = report.get("source") or {}
    words = source.get("name") or source.get("kind") or "an adapter"
    step = source.get("step")
    return f"Export for Workers AI: {words} {source.get('id', '')}" + (f", step {step}" if step is not None else "")


def _listing(state, item_id: str) -> list[Item]:
    """Any export folder, readable or not: one whose report is damaged still counts against
    the exports' room (`export.usage`), so it must be deletable too."""
    if not export.ID.fullmatch(item_id) or item_id not in export.folder_ids(state.data_dir):
        raise _unknown(item_id)
    report = next((report for report in export.list_exports(state.data_dir) if report["id"] == item_id), None)
    name = _name(report) if report is not None else f"Export for Workers AI {item_id} (its report cannot be read)"
    return [Item(NOUN, item_id, name, (*export.ROOT, item_id))]


def _working(state, item_id: str) -> str | None:
    return "An export for Workers AI is being written" if export.writing() else None


@contextmanager
def _lock(state, item_id: str):
    held = export.holding()
    if not held.acquire(blocking=False):
        raise LabError("deletion_busy", f"An export for Workers AI is being written, so this {NOUN} cannot be deleted now.",
                       "Wait for it to finish, then preview the deletion again.", status=409)
    try:
        yield
    finally:
        held.release()


def _catalogue(state) -> list[dict]:
    from modellab import deletion

    rows = []
    for item_id in export.folder_ids(state.data_dir):
        try:
            item = deletion.measure(state.data_dir, _listing(state, item_id)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("remote-run-export", NOUN, _listing, working=_working, lock=_lock, catalogue=_catalogue,
              staging=(export.ROOT,)))
