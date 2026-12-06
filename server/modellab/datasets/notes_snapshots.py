"""Personal notes from a Notion export, kept as numbered, unchanging snapshots.

Notion's help page (notion.com/help/export-your-content, read 6 December 2026) says
its "Markdown & CSV" export is a ZIP holding a Markdown file for each page and a CSV
file for each full-page database, with sub-pages only when "Include subpages" is on,
in nested folders. It does not say how files are named. When a file or folder name ends
in a space and 32 hexadecimal characters, this module reads those characters as the
page's id; a name without them has no known id (None) and is matched by its path. Any
other file is an attachment: listed, not read. An export is a copy made at one moment,
not a live link: editing Notion later changes nothing here.

The person names a collection ("Station notes") and imports an export into it. Each
import that differs from the last becomes the next snapshot (1, 2, 3, ...), written once
under `<data>/notes/<collection id>/snapshots/<n>/` and never rewritten, so a dataset
made from snapshot 1 can always be traced back to exactly that text. The text of each
readable page is kept once, by its SHA-256, in `blobs/`, and shared by the snapshots
that hold it. Comparing two snapshots matches pages by their Notion id when both names
carry one (so a renamed page is "renamed", not "removed" and "added"), else by path.

The ZIP is read by the same bounded reader as books and ZIP uploads
(`formats.checked_archive`, `member_chunks`): unsafe names, special files, too many
entries, too much expansion and damaged checksums are refused before anything is kept.
Nothing is extracted to a path the archive names; the lab chooses every file name.
"""

import csv
import difflib
import hashlib
import json
import re
import shutil
import uuid
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path, PurePosixPath
from threading import Lock

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets.extract import Unreadable, decode_text
from modellab.datasets.formats import MAX_INPUT, checked_archive, member_chunks
from modellab.datasets.sources import resolve_inside, safe_file_name
from modellab.datasets.uploads import UPLOAD_INFO, UploadInfo, use_upload
from modellab.errors import LabError

router = APIRouter()
_LOCK = Lock()  # one snapshot is numbered and written (or deleted) at a time
LOCK = _LOCK
HIGHEST = "highest-number"  # the highest snapshot number given, kept when that snapshot is deleted
_COLLECTION_ID = re.compile(r"[0-9a-f]{12}")
# A name ending in a space and 32 hexadecimal characters: read as (title, page id).
_NOTION_NAME = re.compile(r"^(?P<title>.*?) (?P<id>[0-9a-f]{32})$")
PAGE_SUFFIXES = {".md", ".markdown", ".txt"}
DATABASE_SUFFIXES = {".csv"}
MAX_DIFF_LINES = 400  # lines of a changed page's comparison returned at most


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _root(data_dir: Path) -> Path:
    return Path(data_dir) / "notes"


def _split_name(stem: str) -> tuple[str, str | None]:
    """A Notion file or folder name as (title, page id); the id is None when absent."""
    found = _NOTION_NAME.match(stem)
    return (found["title"], found["id"]) if found else (stem, None)


# [excerpt: notes_snapshot_entry]
def describe_member(path: str, data: bytes) -> tuple[dict, str | None]:
    """One file of the export as a snapshot entry, and its text (None for an attachment
    or a file that is not UTF-8). The title, id and parents come from the names Notion
    gave the file and its folders; nothing is guessed when a name carries no id."""
    pure = PurePosixPath(path)
    title, notion_id = _split_name(pure.stem)
    parents = [_split_name(part)[0] for part in pure.parts[:-1]]
    suffix = pure.suffix.lower()
    entry = {"path": path, "title": title, "notion_id": notion_id, "parents": parents, "bytes": len(data),
             "sha256": hashlib.sha256(data).hexdigest(), "kind": "attachment", "text_sha256": None,
             "chars": None, "rows": None, "reason": None}
    if suffix not in PAGE_SUFFIXES | DATABASE_SUFFIXES:
        entry["reason"] = "An attachment: kept out of the text; its contents are not read."
        return entry, None
    try:
        text = decode_text(data).removeprefix("﻿")
    except Unreadable as error:
        entry.update(kind="unreadable", reason=str(error))
        return entry, None
    entry.update(kind="page" if suffix in PAGE_SUFFIXES else "database", chars=len(text),
                 text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
    if entry["kind"] == "database":
        # A database is a table: each row is one entry, the first row names its properties.
        try:
            entry["rows"] = max(0, sum(1 for row in csv.reader(StringIO(text, newline="")) if row) - 1)
        except csv.Error:
            entry.update(kind="unreadable", reason="The database CSV is damaged.", text_sha256=None, chars=None)
            return entry, None
    return entry, text
# [/excerpt: notes_snapshot_entry]


def _read_export(data_dir: Path, upload_id: str) -> tuple[str, str, list[tuple[dict, str | None]]]:
    info, path = use_upload(data_dir, upload_id)
    with path.open("rb") as source:
        data = source.read(MAX_INPUT + 1)
    try:
        with checked_archive(data) as archive:
            members = []
            for item in archive.infolist():
                if item.is_dir() or any(part.startswith(".") or part == "__MACOSX" for part in PurePosixPath(item.filename).parts):
                    continue
                members.append(describe_member(item.filename, b"".join(member_chunks(archive, item))))
    except Unreadable as error:
        raise LabError("invalid_notes_export", f"The export could not be read: {error}",
                       "Export the pages again as Markdown & CSV, or choose a smaller part of the workspace.") from None
    if not members:
        raise LabError("invalid_notes_export", "The export holds no files.", "Choose the ZIP that Notion exported.")
    return info.name, hashlib.sha256(data).hexdigest(), members


def _write_once(path: Path, data: bytes) -> None:
    """Write a new file under a temporary name and rename it into place; never replace one."""
    if path.exists():
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    temporary.write_bytes(data)
    temporary.rename(path)


def _collections(data_dir: Path) -> list[dict]:
    root = _root(data_dir)
    found = []
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if _COLLECTION_ID.fullmatch(folder.name) and (folder / "collection.json").is_file():
            record = json.loads((folder / "collection.json").read_text(encoding="utf-8"))
            record["snapshots"] = _numbers(folder)
            found.append(record)
    return found


def _numbers(folder: Path) -> list[int]:
    snapshots = folder / "snapshots"
    return sorted(int(item.name) for item in snapshots.iterdir() if item.name.isdigit()) if snapshots.is_dir() else []


def highest_number(folder: Path) -> int:
    """The highest snapshot number this collection has ever given: the larger of the
    snapshots there now and the number recorded in `HIGHEST`, so a deleted newest
    snapshot's number is never given to a later import."""
    try:
        recorded = int((folder / HIGHEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        recorded = 0
    return max([recorded, *_numbers(folder)])


def record_highest_number(folder: Path) -> None:
    """Write `highest_number` down (replacing the old record whole). Called under `LOCK`."""
    temporary = folder / f".{HIGHEST}.{uuid.uuid4().hex}"
    temporary.write_text(str(highest_number(folder)), encoding="utf-8")
    temporary.replace(folder / HIGHEST)


def _collection_folder(data_dir: Path, collection_id: str) -> Path:
    folder = _root(data_dir) / collection_id
    if not _COLLECTION_ID.fullmatch(collection_id) or not (folder / "collection.json").is_file():
        raise LabError("notes_not_found", "There is no notes collection with this id.", "Choose one from the list.", status=404)
    return folder


def read_snapshot(data_dir: Path, collection_id: str, number: int) -> dict:
    """One snapshot's manifest; 404 when it does not exist."""
    path = _collection_folder(data_dir, collection_id) / "snapshots" / str(number) / "snapshot.json"
    if not path.is_file():
        raise LabError("notes_not_found", f"This collection has no snapshot {number}.", "Choose one from the list.", status=404)
    return json.loads(path.read_text(encoding="utf-8"))


def _blob_text(folder: Path, sha: str | None) -> str:
    return (folder / "blobs" / sha).read_text(encoding="utf-8") if sha else ""


# [excerpt: notes_snapshot_diff]
def compare(folder: Path, older: dict, newer: dict) -> list[dict]:
    """What changed from one snapshot to the next, file by file.

    A file is matched by its page id and file type (a page's `.md` and a database's
    `.csv` can carry the same id) when both snapshots have one for it, otherwise by
    its path. Matched files are "unchanged", "changed" (different bytes, same place) or
    "renamed" (same id, different path; its text may also differ). The rest are "added"
    or "removed". For a page or database whose text differs, `lines` lists the lines
    removed and added (difflib, at most `MAX_DIFF_LINES`)."""
    def key(page):
        if page["notion_id"]:
            return ("id", page["notion_id"], PurePosixPath(page["path"]).suffix.lower())
        return ("path", page["path"])

    before = {key(page): page for page in older["pages"]}
    changes = []
    for page in newer["pages"]:
        old = before.pop(key(page), None)
        if old is None:
            changes.append({"status": "added", "title": page["title"], "path": page["path"], "kind": page["kind"], "lines": []})
            continue
        moved = old["path"] != page["path"]
        status = "renamed" if moved else ("unchanged" if old["sha256"] == page["sha256"] else "changed")
        lines = []
        if old["text_sha256"] != page["text_sha256"] and (old["text_sha256"] or page["text_sha256"]):
            diff = difflib.ndiff(_blob_text(folder, old["text_sha256"]).splitlines(), _blob_text(folder, page["text_sha256"]).splitlines())
            lines = [{"op": "removed" if line[0] == "-" else "added", "text": line[2:]} for line in diff if line[:1] in "-+"]
        changes.append({"status": status, "title": page["title"], "path": page["path"], "kind": page["kind"],
                        "previous_path": old["path"] if moved else None, "lines": lines[:MAX_DIFF_LINES],
                        "lines_cut": len(lines) > MAX_DIFF_LINES})
    changes += [{"status": "removed", "title": page["title"], "path": page["path"], "kind": page["kind"], "lines": []}
                for page in before.values()]
    return changes
# [/excerpt: notes_snapshot_diff]


def _counts(pages: list[dict]) -> dict:
    return {kind: sum(1 for page in pages if page["kind"] == kind) for kind in ("page", "database", "attachment", "unreadable")}


def take_snapshot(data_dir: Path, upload_id: str, collection: str) -> tuple[dict, bool]:
    """Record an export as the next snapshot of `collection` (made if new). Returns the
    snapshot and whether it is new: an export identical, file for file, to the latest
    snapshot makes none and returns that one with `unchanged`."""
    zip_name, zip_sha, members = _read_export(data_dir, upload_id)
    pages = [entry for entry, _ in members]
    with _LOCK:
        existing = next((c for c in _collections(data_dir) if c["name"].casefold() == collection.casefold()), None)
        if existing is None:
            collection_id = uuid.uuid4().hex[:12]
            folder = _root(data_dir) / collection_id
            folder.mkdir(parents=True)
            (folder / "snapshots").mkdir()
            (folder / "blobs").mkdir()
            _write_once(folder / "collection.json", json.dumps({"id": collection_id, "name": collection, "created_at": _now()}).encode())
            previous = None
        else:
            collection_id = existing["id"]
            folder = _root(data_dir) / collection_id
            previous = read_snapshot(data_dir, collection_id, existing["snapshots"][-1]) if existing["snapshots"] else None
        # Compared as sets: the same files listed in another order in the ZIP are the same export.
        if previous is not None and sorted((p["path"], p["sha256"]) for p in previous["pages"]) == sorted((p["path"], p["sha256"]) for p in pages):
            return {**previous, "unchanged": True, "changes": None}, False
        for entry, text in members:
            if text is not None:
                _write_once(folder / "blobs" / entry["text_sha256"], text.encode("utf-8"))
        number = highest_number(folder) + 1
        snapshot = {"collection_id": collection_id, "collection": collection, "number": number,
                    "previous": previous["number"] if previous else None, "made_at": _now(), "zip_name": zip_name,
                    "zip_sha256": zip_sha, "pages": pages, "counts": _counts(pages)}
        staging = folder / "snapshots" / f".staging-{uuid.uuid4().hex}"
        staging.mkdir()
        (staging / "snapshot.json").write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
        staging.rename(folder / "snapshots" / str(number))
        record_highest_number(folder)
    changes = compare(folder, previous, snapshot) if previous else None
    return {**snapshot, "unchanged": False, "changes": changes}, True


def snapshot_uploads(data_dir: Path, collection_id: str, number: int, paths: list[str]) -> dict:
    """Copy chosen pages of a snapshot into ordinary uploads, so a dataset can be made from
    exactly that snapshot's text. The upload records "<collection>, snapshot <n>" as its
    archive name and the page's path in the export, and the dataset keeps both."""
    snapshot = read_snapshot(data_dir, collection_id, number)
    folder = _collection_folder(data_dir, collection_id)
    by_path = {page["path"]: page for page in snapshot["pages"]}
    if len(set(paths)) != len(paths) or any(by_path.get(path, {}).get("text_sha256") is None for path in paths):
        raise LabError("invalid_notes_selection", "Choose pages or databases of this snapshot, once each; attachments have no text.",
                       "Refresh the snapshot and choose again.")
    label = f"{snapshot['collection']}, snapshot {number}"
    root = Path(data_dir) / "uploads"
    root.mkdir(exist_ok=True)
    made, receipts = [], []
    try:
        for path in paths:
            page = by_path[path]
            upload_id = uuid.uuid4().hex[:12]
            staging = root / f".staging-{upload_id}"
            staging.mkdir()
            made.append(staging)
            name = safe_file_name(PurePosixPath(path).name)
            shutil.copyfile(folder / "blobs" / page["text_sha256"], resolve_inside(staging, name))
            now = _now()
            receipt = UploadInfo(upload_id, name, (staging / name).stat().st_size, now, now, archive_name=label, archive_path=path)
            (staging / UPLOAD_INFO).write_text(json.dumps(receipt.__dict__), encoding="utf-8")
            receipts.append(receipt)
        for staging, receipt in zip(made, receipts, strict=True):
            staging.rename(root / receipt.id)
            made[made.index(staging)] = root / receipt.id
    except BaseException:
        for directory in made:
            shutil.rmtree(directory, ignore_errors=True)
        raise
    return {"uploads": [{"id": r.id, "name": r.name, "bytes": r.bytes, "archive_name": r.archive_name,
                         "archive_path": r.archive_path} for r in receipts]}


class NewSnapshot(BaseModel):
    """An uploaded export ZIP and the collection it is a snapshot of."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    upload_id: str = Field(pattern=r"^[0-9a-f]{12}$")
    collection: str = Field(min_length=1, max_length=100)


class SnapshotPages(BaseModel):
    """Paths of pages in one snapshot."""
    model_config = ConfigDict(extra="forbid")
    paths: list[str] = Field(min_length=1, max_length=2048)


@router.get("/api/notes")
def list_notes(request: Request) -> dict:
    """Every notes collection and its snapshot numbers."""
    return {"collections": _collections(request.app.state.data_dir)}


@router.post("/api/notes/snapshots", status_code=201)
async def new_snapshot(body: NewSnapshot, request: Request):
    """Record an uploaded export as the next snapshot; 200 with the latest when nothing changed."""
    from fastapi.responses import JSONResponse

    snapshot, new = await run_in_threadpool(take_snapshot, request.app.state.data_dir, body.upload_id, body.collection)
    return JSONResponse(snapshot, status_code=201 if new else 200)


@router.get("/api/notes/{collection_id}/snapshots/{number}")
def get_snapshot(collection_id: str, number: int, request: Request) -> dict:
    """One snapshot's manifest: every file of the export, with its title, id, parents and hashes."""
    return read_snapshot(request.app.state.data_dir, collection_id, number)


@router.get("/api/notes/{collection_id}/diff")
def diff(collection_id: str, older: int, newer: int, request: Request) -> dict:
    """What changed between two snapshots of one collection."""
    data_dir = request.app.state.data_dir
    first, second = read_snapshot(data_dir, collection_id, older), read_snapshot(data_dir, collection_id, newer)
    return {"older": older, "newer": newer, "changes": compare(_collection_folder(data_dir, collection_id), first, second)}


@router.post("/api/notes/{collection_id}/snapshots/{number}/uploads")
def pages_as_uploads(collection_id: str, number: int, body: SnapshotPages, request: Request) -> dict:
    """Chosen pages of one snapshot as uploads, ready to add to a dataset."""
    return snapshot_uploads(request.app.state.data_dir, collection_id, number, body.paths)
