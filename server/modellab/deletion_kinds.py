"""The lab's deletable record kinds, registered with `modellab.deletion`.

Each kind says what one deletion removes, what still uses it and what may be working
on it; `modellab.deletion` does the preview, the token, the checks and the removal.
"""

import re

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError

_HEX32 = re.compile(r"[0-9a-f]{32}")


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


# ---------------------------------------------------------------- knowledge practice attempts
# knowledge_bases/practice/<id>.json (knowledge/practice_routes.py). An answer attempt keeps
# its own copy of the search it answered, so no saved record points at another attempt.

def _practice_listing(state, item_id: str) -> list[Item]:
    from modellab.knowledge.practice_routes import saved_attempts

    if not _HEX32.fullmatch(item_id):
        raise _unknown("practice attempt", item_id)
    row = next((row for row in saved_attempts(state.knowledge.data_dir) if row["id"] == item_id), None)
    if row is None:
        raise _unknown("practice attempt", item_id)
    words = {"search": "Practice search", "answers": "Practice answers"}.get(row["kind"], "Practice attempt (damaged)")
    name = f"{words} for “{row['question']}”" if row["question"] else words
    return [Item("practice attempt", item_id, name, ("knowledge_bases", "practice", item_id + ".json"))]


def _practice_working(state, item_id: str) -> str | None:
    return "The knowledge-base lab is working (a practice search or answer may be reading it)" if state.knowledge.busy() else None


register(Kind("practice-attempt", "practice attempt", _practice_listing, working=_practice_working))


# ---------------------------------------------------------------- temporary uploads
# uploads/<id>/ (datasets/uploads.py). A finished dataset keeps its own copy, so no saved
# record depends on an upload; a dataset being made from one holds it (builds.unused_upload).

def _upload_in_use(state, upload_id: str) -> str | None:
    from modellab.datasets import builds

    try:
        with builds.unused_upload(state.data_dir, upload_id):
            return None
    except LabError:
        return "A dataset is being made from this upload"


def _upload_listing(state, upload_id: str) -> list[Item]:
    from modellab.datasets.uploads import get_upload

    try:
        info = get_upload(state.data_dir, upload_id)
    except LabError:
        raise _unknown("temporary upload", upload_id) from None
    return [Item("temporary upload", upload_id, f"Temporary upload “{info.name}”", ("uploads", upload_id))]


def _upload_catalogue(state) -> list[dict]:
    from modellab import deletion
    from modellab.datasets.uploads import UPLOAD_KEEP, _ID_PATTERN, get_upload

    root = state.data_dir / "uploads"
    rows = []
    for path in sorted(root.iterdir()) if root.is_dir() and not root.is_symlink() else []:
        if not _ID_PATTERN.fullmatch(path.name):
            continue
        try:
            info = get_upload(state.data_dir, path.name)
            measured = deletion.measure(state.data_dir, Item("temporary upload", path.name, info.name, ("uploads", path.name)))
        except LabError:
            continue
        if measured is None:
            continue
        rows.append({"id": path.name, "name": info.name, "bytes": measured.bytes, "created_at": info.created_at,
                     "last_used_at": info.last_used_at, "keep_hours": int(UPLOAD_KEEP.total_seconds() // 3600),
                     "in_use": _upload_in_use(state, path.name)})
    return sorted(rows, key=lambda row: row["last_used_at"], reverse=True)


def _upload_lock(state, upload_id: str):
    # Refuses (409 upload_in_use) and holds off new builds while the upload is removed.
    from modellab.datasets import builds

    return builds.unused_upload(state.data_dir, upload_id)


register(Kind("upload", "temporary upload", _upload_listing, working=_upload_in_use, lock=_upload_lock,
              catalogue=_upload_catalogue))
