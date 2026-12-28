"""Saved patching maps: `<data>/interventions/<id>.json`, written only when the person saves one.

A map is the finished job's reply with the lesson's identity around it (`version` 1, as
the design's "The saved map" lists): who made it and when, the exact saved step, and
whether that run was trained on private data. Each file is written whole through
`downloads/safefs.py` (by descriptor, following no link, renamed into place) with a
content digest, as `thinking/steps_runs.py` writes its runs, so a reader sees a whole
record or none. A stopped or failed job never reaches this module, so it leaves nothing.

How much is kept is bounded: at most `MAX_RECORDS` maps and `MAX_BYTES` bytes of them. A
save that would pass either is refused with what to delete. Maps are deleted from
Storage (the `intervention-map` deletion kind) or by a data reset.
"""

import json
import re
import threading
from datetime import UTC, datetime
from uuid import uuid4

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.knowledge.types import canonical_bytes, content_digest

VERSION = 1
FOLDER = "interventions"
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
# The largest map the lesson's limits allow (Medium, 32 positions, 1,870 runs) made an
# 88,233-byte reply on 28 December 2026 (whole-word tokeniser); its token pieces can be
# up to 256 bytes each, so 256 KiB leaves room. 100 such maps are 25 MiB.
MAX_RECORD_BYTES = 256 * 1024
MAX_RECORDS = 100
MAX_BYTES = MAX_RECORDS * MAX_RECORD_BYTES
# Held while a map is saved and while one is deleted, so the bounds are checked against
# what is on disk (`deletion_kinds.py` takes it for a deletion).
lock = threading.Lock()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _missing() -> LabError:
    return LabError("intervention_map_not_found", "That patching map is not saved.",
                    "Patch again, then save the map.", status=404)


def _damaged() -> LabError:
    return LabError("intervention_map_damaged", "This saved patching map could not be verified.",
                    "Delete it from Storage and patch again.", status=409)


def _store(data_dir, *, create: bool = False) -> Folder:
    with Folder.registered(data_dir) as root:
        return root.folder(FOLDER, create=create)


def _sizes(folder: Folder) -> dict[str, int]:
    """Each saved map's ID and bytes; anything that is not a plain file (a link) is left out."""
    found = {}
    for name in folder.names():
        if not (name.endswith(".json") and ID_PATTERN.fullmatch(name[:-5])):
            continue
        try:
            size = folder.size(name)
        except OSError:  # UnsafeFile is an OSError: a link or anything but a plain file
            continue
        if size is not None:
            found[name[:-5]] = size
    return found


def kept(data_dir) -> dict:
    """How many maps are kept and their bytes, against the bounds."""
    try:
        with _store(data_dir) as folder:
            sizes = _sizes(folder)
    except FileNotFoundError:
        sizes = {}
    return {"maps": len(sizes), "bytes": sum(sizes.values()), "max_maps": MAX_RECORDS, "max_bytes": MAX_BYTES,
            "max_map_bytes": MAX_RECORD_BYTES}


def save(data_dir, result: dict, *, private: bool) -> dict:
    """Write one finished map as a new record; return its summary."""
    record = {"version": VERSION, "id": uuid4().hex, "made_at": _now(), "private": private, **result}
    record["source"] = {**record["source"], "private": private}
    saved = {**record, "digest": content_digest(record)}
    raw = canonical_bytes(saved)
    if len(raw) > MAX_RECORD_BYTES:
        raise LabError("intervention_map_too_large",
                       f"This map is {len(raw):,} bytes; a saved map can be at most {MAX_RECORD_BYTES // 1024} KiB.",
                       "Use a shorter pair or a smaller saved model.", status=413)
    with lock:
        now = kept(data_dir)
        if now["maps"] >= MAX_RECORDS or now["bytes"] + len(raw) > MAX_BYTES:
            raise LabError("intervention_maps_full",
                           f"{now['maps']} patching maps are saved, {now['bytes']:,} bytes; the lab keeps at most "
                           f"{MAX_RECORDS} maps and {MAX_BYTES // 1024**2} MiB of them.",
                           "Delete saved maps on Storage, then save this one.", status=409)
        with _store(data_dir, create=True) as folder:
            folder.write(record["id"] + ".json", raw, durable=True, strict=True)
    return summary(saved, len(raw))


def load(data_dir, map_id: str) -> dict:
    """One saved map, its digest checked."""
    if not ID_PATTERN.fullmatch(map_id):
        raise _missing()
    try:
        with _store(data_dir) as folder, folder.open(map_id + ".json", "rb") as stream:
            raw = stream.read(MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        raise _missing() from None
    except OSError:
        raise _damaged() from None
    try:
        record = json.loads(raw)
        digest = record.pop("digest")
        if (len(raw) > MAX_RECORD_BYTES or record.get("version") != VERSION or record.get("id") != map_id
                or content_digest(record) != digest):
            raise _damaged()
    except (ValueError, TypeError, KeyError, AttributeError):
        raise _damaged() from None
    return {**record, "digest": digest}


def read(data_dir, map_id: str, *, confirm_private: bool = False) -> dict:
    """One saved map; one made from a run trained on private data only with the person's confirmation."""
    record = load(data_dir, map_id)
    if record.get("private") is not False and not confirm_private:
        raise LabError("private_training_data", "This map was made from a run trained on private data.",
                       "Confirm that you want to open it.", status=403)
    return record


def summary(record: dict, size: int) -> dict:
    """What a list shows: when, which step, the two prompts' token counts and the margin gap."""
    source = record["source"]
    return {"id": record["id"], "made_at": record["made_at"], "private": record["private"],
            "run_id": source["run_id"], "step": source["step"], "format": source["format"],
            "positions": len(record["prompts"]["clean"]["ids"]), "gap": record["margins"]["gap"],
            "disk_bytes": size}


def list_maps(data_dir) -> list[dict]:
    """Every saved map's summary, newest first; a damaged record is left out (Storage still lists it)."""
    try:
        with _store(data_dir) as folder:
            names = _sizes(folder)
    except FileNotFoundError:
        return []
    found = []
    for map_id, size in names.items():
        try:
            found.append(summary(load(data_dir, map_id), size))
        except (LabError, KeyError, TypeError):
            continue
    return sorted(found, key=lambda row: row["made_at"], reverse=True)
