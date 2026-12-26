"""Exports for Workers AI as a deletable kind (`remote-run-export`), registered with
`modellab.deletion` by `deletion_kinds.py` (lab-4gh.10, phase 2).

One deletion removes one export folder, `remote-run/exports/<id>/` (its two files and its
report). Nothing was sent anywhere when it was made, so there is nothing outside the lab
to remove. No export is deleted while one is being written.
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
    if not export.ID.fullmatch(item_id):
        raise _unknown(item_id)
    report = next((report for report in export.list_exports(state.data_dir) if report["id"] == item_id), None)
    if report is None:
        raise _unknown(item_id)
    return [Item(NOUN, item_id, _name(report), (*export.ROOT, item_id))]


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
    for report in export.list_exports(state.data_dir):
        try:
            item = deletion.measure(state.data_dir, _listing(state, report["id"])[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("remote-run-export", NOUN, _listing, working=_working, lock=_lock, catalogue=_catalogue,
              staging=(export.ROOT,)))
