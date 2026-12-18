"""Deleting what the lab made: preview exactly what goes, then delete exactly that.

One protocol for the lab's records (ticket lab-hhq.4), in two requests:

1. **Preview.** A kind of record lists the items one deletion would remove (`Item`):
   each one's place inside the lab's data folder, its files and bytes measured now
   without following any link, and what still uses it. Nothing is changed. The preview
   carries a token: an HMAC-SHA256, keyed with a secret this process chose when it
   started, of what was asked for (the scope), the whole listing and the time it was
   issued. The token is not stored anywhere; it proves only that this lab, in this run,
   showed exactly this listing less than `TOKEN_SECONDS` ago.
2. **Confirm.** The page sends the token back. Under one lock the kind lists again; the
   deletion goes ahead only when nothing is working on the item, the token is genuine and
   young enough, the new listing is identical to the one the token was made from (same
   items, files, bytes, file identities and users) and nothing uses any item. Each item
   is then renamed to a hidden name in its own folder, so a removal cut short never
   leaves a half-deleted record listed, and removed without following links.

A removal cut short (the lab stopped between the rename and the emptying) leaves a
`.deleting-confirmed-<32 hex>` entry. Only `remove` makes that name, and only after the
checks above passed, so the lab empties exactly those names in the folders the
registered kinds remove from (`Kind.staging`), following no link (`sweep`): at start-up
(`finish_interrupted`, called by `app.create_app`), and again at the start of every
confirmation, under the same lock as every removal. It is the one deletion nobody
previews again, so it is held to what a confirmed deletion had already renamed for
removal. The preview itself changes nothing, as the retention plan asks of every
preview ("Read-only preview never performs recovery or deletion. Startup may reconcile
an already authorised single intent": docs/superpowers/plans/2026-12-01-checkpoint-retention.md).

A kind whose own removal also reaches outside the data folder (a run's copy in the archive
folder, its weights on a named location) names that in words (`Kind.elsewhere`); the words
are shown with the listing and bound by the token, though nothing outside is measured.

Two removals keep their own stricter
protocols and do not use this module: "Delete lab data" (`reset_data.py`: a preview whose
token expires, a typed confirmation, the whole data folder's known contents) and
retention's removal of saved steps (`training/retention_*`: enrolment, preview, check,
proposal, apply and settle, reviewed under lab-g3c.11).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError

# Ten minutes: long enough to read a long listing, short enough that a preview left open
# in another tab cannot be confirmed much later. A restart also ends every token.
TOKEN_SECONDS = 600
_SECRET = secrets.token_bytes(32)
# One lock for every confirmation made through this module, so two confirmations never
# remove from the lab's folders at once. A kind may add its own feature lock as well.
_LOCK = threading.RLock()
# The name `remove` gives a record before emptying it; `sweep` empties only this name.
STAGED = re.compile(r"\.deleting-confirmed-[0-9a-f]{32}")


# ---------------------------------------------------------------- the token


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _mac(scope: str, issued: int, listing: Any) -> str:
    message = _canonical({"scope": scope, "issued": issued, "listing": listing})
    return hmac.new(_SECRET, message, hashlib.sha256).hexdigest()


def issue(scope: str, listing: Any, *, now: float | None = None) -> str:
    """A token for this exact listing of this scope, as "<issued seconds>.<HMAC>"."""
    issued = int(time.time() if now is None else now)
    return f"{issued}.{_mac(scope, issued, listing)}"


def check(scope: str, listing: Any, token: str, stale: LabError, *, now: float | None = None) -> None:
    """Raise `stale` unless `token` was issued by `issue` for this scope and this exact
    listing, less than `TOKEN_SECONDS` ago."""
    issued_text, dot, mac = str(token).partition(".")
    if not dot or not issued_text.isdigit() or len(issued_text) > 12:
        raise stale
    issued = int(issued_text)
    age = (time.time() if now is None else now) - issued
    if not 0 <= age <= TOKEN_SECONDS or not hmac.compare_digest(mac, _mac(scope, issued, listing)):
        raise stale


# ---------------------------------------------------------------- what goes


@dataclass(frozen=True)
class Item:
    """One thing a deletion removes: a file or folder inside the lab's data folder.

    `path` is its place under the data folder, one plain name per part (never `..`, a
    separator or an absolute path). `used_by` names, in words, every saved record that
    still points at it; while it names anything the deletion is refused. `measure`
    fills `files`, `bytes` and `fingerprint` (the identity of every entry under it)."""
    kind: str
    id: str
    name: str
    path: tuple[str, ...]
    used_by: tuple[str, ...] = ()
    files: int = 0
    bytes: int = 0
    fingerprint: str = field(default="", repr=False)

    def public(self) -> dict:
        """What the page shows: everything but the fingerprint, which only the token binds."""
        return {"kind": self.kind, "id": self.id, "name": self.name, "path": "/".join(self.path),
                "files": self.files, "bytes": self.bytes, "used_by": list(self.used_by)}


def _not_ours(item: Item, why: str) -> LabError:
    return LabError("deletion_not_ours", f"{item.name} cannot be deleted: {why}.",
                    "The lab deletes only plain files and folders it made inside its data folder. Check this one yourself.",
                    status=409)


def _open_parent(root: Folder, item: Item) -> Folder:
    """The folder holding the item, opened one plain name at a time, refusing any link."""
    if not item.path or any(part in ("", ".", "..") or "/" in part or "\\" in part for part in item.path):
        raise _not_ours(item, "its place is not inside the lab's data folder")
    current = root.folder(item.path[0]) if len(item.path) > 1 else None
    try:
        for part in item.path[1:-1]:
            child = current.folder(part)
            current.close()
            current = child
    except BaseException:
        if current is not None:
            current.close()
        raise
    return current


def _walk(folder: Folder, prefix: str, entries: list) -> None:
    """Every entry under an opened folder, by name, following no link: a link is one
    entry of its own size and its target is never read."""
    for entry in sorted(folder.scan(), key=lambda e: e.name):
        try:
            info = entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            # Gone since it was listed (a file saved under a temporary name, then renamed
            # into place), so not there to count. A changed listing still changes the token.
            continue
        relative = f"{prefix}/{entry.name}"
        entries.append((relative, stat.S_IFMT(info.st_mode), info.st_ino, info.st_size, info.st_mtime_ns))
        if stat.S_ISDIR(info.st_mode):
            try:
                with folder.folder(entry.name) as inner:
                    _walk(inner, relative, entries)
            except FileNotFoundError:
                continue


def measure(data_dir: Path, item: Item) -> Item | None:
    """The item with its files, bytes and fingerprint measured now; None if it is gone.

    Refused when the item itself is a link or a special file, or when a folder on the
    way to it is a link: the lab never follows a link out of its data folder."""
    try:
        with Folder.at(data_dir) as root:
            parent = _open_parent(root, item)
            with parent if parent is not None else nullcontext(root) as holder:
                name = item.path[-1]
                found = holder.lstat(name)
                if found is None:
                    return None
                entries = [(name, stat.S_IFMT(found.st_mode), found.st_ino, found.st_size, found.st_mtime_ns)]
                if stat.S_ISLNK(found.st_mode):
                    raise _not_ours(item, "it is a link")
                if stat.S_ISDIR(found.st_mode):
                    with holder.folder(name) as inner:
                        _walk(inner, name, entries)
                elif not stat.S_ISREG(found.st_mode):
                    raise _not_ours(item, "it is not a plain file or folder")
    except FileNotFoundError:
        return None
    except UnsafeFile:
        raise _not_ours(item, "a folder on the way to it is a link or a file") from None
    files = sum(1 for entry in entries if entry[1] != stat.S_IFDIR)
    size = sum(entry[3] for entry in entries if entry[1] != stat.S_IFDIR)
    fingerprint = hashlib.sha256(_canonical(entries)).hexdigest()
    return replace(item, files=files, bytes=size, fingerprint=fingerprint)


def _listing(items: list[Item]) -> list:
    return [[*item.public().values(), item.fingerprint] for item in items]


def remove(data_dir: Path, items: list[Item]) -> None:
    """Remove each item, in order. Each is first renamed to `.deleting-confirmed-<random>` in its
    own folder (refusing to replace anything there), then removed without following a
    link: a link inside an item is removed as a link, its target is left alone."""
    with Folder.at(data_dir) as root:
        for item in items:
            parent = _open_parent(root, item)
            with parent if parent is not None else nullcontext(root) as holder:
                staged = f".deleting-confirmed-{uuid.uuid4().hex}"
                holder.rename_exclusive(item.path[-1], holder, staged)
                holder.fsync(strict=True)
                holder.remove_folder(staged)
                holder.fsync(strict=True)


def _expand(root: Folder, place: tuple[str, ...]) -> list[tuple[str, ...]]:
    """A staging place with each `*` part replaced by every plain folder there (no link,
    no hidden name), so a kind whose records sit one folder deeper per owner (a notes
    collection, a run) can name them all."""
    if "*" not in place:
        return [place]
    star = place.index("*")
    try:
        holder = _open_parent(root, Item("staging", "", "", (*place[:star], "-"))) if star else None
    except (FileNotFoundError, NotADirectoryError, UnsafeFile, LabError):
        return []
    found = []
    with holder if holder is not None else nullcontext(root) as opened:
        for name in opened.names():
            info = opened.lstat(name)
            if not name.startswith(".") and info is not None and stat.S_ISDIR(info.st_mode):
                found.extend(_expand(root, (*place[:star], name, *place[star + 1:])))
    return found


def sweep(data_dir: Path) -> list[str]:
    """Empty the entries a confirmed removal renamed and was cut short before emptying:
    names matching `STAGED` exactly, in the folders the registered kinds remove from
    (a `*` part stands for each plain folder there), each a plain file or folder (a link
    is left alone). Returns their places. Called
    under `_LOCK`, so a removal in progress is never swept from under itself."""
    finished = []
    try:
        root = Folder.at(data_dir)
    except (FileNotFoundError, UnsafeFile):
        return finished
    with root:
        places = sorted({found for kind in KINDS.values() for place in kind.staging for found in _expand(root, place)})
        for place in places:
            try:
                # The same walk as an item's parent: one plain name at a time, no link.
                holder = _open_parent(root, Item("staging", "", "", (*place, "-")))
            except (FileNotFoundError, NotADirectoryError, UnsafeFile, LabError):
                continue
            with holder:
                for name in holder.names():
                    found = STAGED.fullmatch(name) and holder.lstat(name)
                    if found and (stat.S_ISDIR(found.st_mode) or stat.S_ISREG(found.st_mode)):
                        holder.remove_folder(name)
                        finished.append("/".join((*place, name)))
                holder.fsync()
    return finished


# ---------------------------------------------------------------- kinds of record


def _no_work(state: Any, item_id: str) -> str | None:
    return None


@dataclass(frozen=True)
class Kind:
    """One kind of deletable record, registered with `register`.

    - `listing(state, item_id)` returns the items one deletion of `item_id` removes, in
      the order to remove them (what depends on the record first), with `used_by` filled
      in from the lab's provenance records. It raises a 404 `LabError` for an unknown id.
    - `working(state, item_id)` says what is working on it now, as a clause that starts
      a sentence ("A search is reading it"), or None.
    - `lock(state, item_id)` is a feature lock held while the listing is re-read and
      removed, so the feature cannot start using the record in between.
    - `catalogue(state)` optionally lists the records of this kind, for pages that have
      no list of their own.
    - `removed(state, items)` optionally runs after the files are gone (to tell the page).
    - `delete(state, item_id, items)` optionally removes the items in place of `remove`, for a
      kind that already has its own receipted removal (the tokenisers' `staged_delete`,
      finished at start-up). It runs at the same point: under the same locks, after the
      same checks, on exactly the listing the token was checked against. It may return a
      dict of facts about the removal for the page (a recorder capture's
      `cleanup_pending`), which the confirmation adds to its answer.
    - `elsewhere(state, item_id)` optionally says, in words, what the deletion also
      removes outside the lab's data folder (a run's copy in the archive folder, its
      weights on a named location). Only a kind with its own `delete` can name anything
      there. The words are shown with the preview and bound by its token, so a change to
      them makes the preview stale; a deletion whose only files are outside the data
      folder is still previewed and confirmed.
    - `staging` names every folder (under the data folder) its items are removed from,
      so `sweep` can finish a removal there that was cut short; a `*` part stands for
      every plain folder at that level (`("notes", "*", "snapshots")`).
    """
    name: str
    noun: str
    listing: Callable[[Any, str], list[Item]]
    working: Callable[[Any, str], str | None] = _no_work
    lock: Callable[[Any, str], AbstractContextManager] | None = None
    catalogue: Callable[[Any], list[dict]] | None = None
    removed: Callable[[Any, list[Item]], None] | None = None
    staging: tuple[tuple[str, ...], ...] = ()
    delete: Callable[[Any, str, list[Item]], dict | None] | None = None
    elsewhere: Callable[[Any, str], list[str]] | None = None


KINDS: dict[str, Kind] = {}


def register(kind: Kind) -> Kind:
    """Make `kind` deletable through `/api/deletions/<name>/…`."""
    KINDS[kind.name] = kind
    return kind


def _kind(name: str) -> Kind:
    # The built-in kinds register themselves when their module is imported.
    from modellab import deletion_kinds  # noqa: F401
    try:
        return KINDS[name]
    except KeyError:
        raise LabError("deletion_unknown_kind", f"The lab has no deletable record kind {name!r}.", status=404) from None


def _measured(state: Any, kind: Kind, item_id: str) -> tuple[list[Item], list[str]]:
    """What one deletion removes inside the data folder, measured now, and outside it, in words."""
    found = []
    for item in kind.listing(state, item_id):
        measured = measure(state.data_dir, item)
        if measured is not None:
            found.append(measured)
    outside = [str(words) for words in kind.elsewhere(state, item_id)] if kind.elsewhere else []
    if not found and not outside:
        raise LabError("deletion_not_found", f"There is no {kind.noun} {item_id!r} to delete.",
                       "Refresh the page to see what is saved now.", status=404)
    return found, outside


def _bound(items: list[Item], outside: list[str]) -> list:
    """What a token is made from: the listing and, when there is any, what goes outside."""
    return _listing(items) + ([["elsewhere", *outside]] if outside else [])


def finish_interrupted(data_dir: Path) -> list[str]:
    """At start-up: finish every confirmed removal a stopped lab cut short (`sweep`, under
    the lock), with every built-in kind registered. Returns their places."""
    from modellab import deletion_kinds  # noqa: F401

    with _LOCK:
        return sweep(Path(data_dir))


def preview(state: Any, name: str, item_id: str) -> dict:
    """List what deleting `item_id` would remove, with sizes and users, and a token.
    Changes nothing."""
    kind = _kind(name)
    items, outside = _measured(state, kind, item_id)
    working = kind.working(state, item_id)
    users = sorted({user for item in items for user in item.used_by})
    return {"kind": name, "id": item_id, "noun": kind.noun, "items": [item.public() for item in items],
            "files": sum(item.files for item in items), "bytes": sum(item.bytes for item in items),
            "elsewhere": outside, "used_by": users, "working": working, "blocked": bool(users or working),
            "token": issue(f"{name}/{item_id}", _bound(items, outside)), "expires_in": TOKEN_SECONDS}


def _stale(kind: Kind) -> LabError:
    return LabError("deletion_preview_stale", f"What this {kind.noun} holds has changed since the preview, or the preview is too old.",
                    "Preview the deletion again and confirm what it lists.", status=409)


def confirm(state: Any, name: str, item_id: str, token: str) -> dict:
    """Delete exactly what the preview with this token listed, or nothing."""
    kind = _kind(name)
    with _LOCK, (kind.lock(state, item_id) if kind.lock else nullcontext()):
        finished = sweep(state.data_dir)
        working = kind.working(state, item_id)
        if working:
            raise LabError("deletion_busy", f"{working}, so this {kind.noun} cannot be deleted now.",
                           "Wait for that to finish, then preview the deletion again.", status=409)
        items, outside = _measured(state, kind, item_id)
        check(f"{name}/{item_id}", _bound(items, outside), token, _stale(kind))
        users = sorted({user for item in items for user in item.used_by})
        if users:
            raise LabError("deletion_in_use", f"This {kind.noun} is evidence that {', '.join(users)} depends on.",
                           "Delete what uses it first, or keep it.", status=409)
        facts = None
        if kind.delete is not None:
            facts = kind.delete(state, item_id, items)
        else:
            remove(state.data_dir, items)
    if kind.removed is not None:
        kind.removed(state, items)
    return {**(facts if isinstance(facts, dict) else {}), "deleted": [item.public() for item in items],
            "files": sum(item.files for item in items), "bytes": sum(item.bytes for item in items),
            "elsewhere": outside, "finished": finished}


# ---------------------------------------------------------------- routes

router = APIRouter(prefix="/api/deletions")


class Confirmation(BaseModel):
    """The token of the preview the person saw."""
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=200)


@router.get("/{name}")
def list_kind(name: str, request: Request) -> list[dict]:
    """The saved records of a kind that has no list elsewhere, with their sizes."""
    kind = _kind(name)
    if kind.catalogue is None:
        raise LabError("deletion_no_catalogue", f"The {kind.noun} records are listed on their own page.", status=404)
    return kind.catalogue(request.app.state)


@router.get("/{name}/{item_id}")
def preview_route(name: str, item_id: str, request: Request) -> dict:
    """Preview a deletion: what goes, its files and bytes, what uses it. Changes nothing."""
    return preview(request.app.state, name, item_id)


@router.post("/{name}/{item_id}")
def confirm_route(name: str, item_id: str, body: Confirmation, request: Request) -> dict:
    """Delete exactly what the preview listed, after checking it again."""
    return confirm(request.app.state, name, item_id, body.token)

