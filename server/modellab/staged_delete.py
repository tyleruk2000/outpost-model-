"""Recover an authorised item deletion using the identity recorded before its rename."""

import json
import logging
import os
import re
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from modellab.downloads.safefs import BY_DESCRIPTOR, Folder
from modellab.errors import LabError

logger = logging.getLogger(__name__)
_ID = re.compile(r"[0-9a-f]{12}")
_STAGE = re.compile(r"\.deleting-([0-9a-f]{12})-[0-9a-f]{32}")
_LOCKS = {name: threading.RLock() for name in ("uploads", "tokenisers", "runs")}


@contextmanager
def _collection(path: Path):
    # The settings route may trigger recovery while a worker stages or finishes a delete.
    # The same lock covers the receipt scan, its validation and the mutations it authorises.
    with _LOCKS[path.name], Folder.at(path.parent) as data, data.folder(path.name) as root:
        if not BY_DESCRIPTOR:
            raise OSError("Directory descriptors are required for staged deletion")
        yield root


def _failure(path: Path, detail: str, status: int = 409) -> LabError:
    return LabError("delete_failed", f"Could not finish deleting {path.name}: {detail}",
                    f"Check the files and permissions in {path.parent}, then try again.", status=status)


def _bound(parent: Folder, name: str, opened: os.stat_result) -> None:
    current = parent.lstat(name)
    if current is None or not os.path.samestat(current, opened):
        raise _failure(parent.path / name, "the approved directory has changed")


def _receipt(root: Folder, name: str, private: os.stat_result, item: os.stat_result) -> dict:
    return {"format": "modellab-delete-2", "collection": root.path.name, "staging": name,
            "directory": [private.st_dev, private.st_ino], "item": [item.st_dev, item.st_ino]}


def stage_delete(directory: Path, *, expected: os.stat_result | None = None) -> Path:
    """Set the item aside in a new private directory, on the same filesystem as its source."""
    item_id = directory.name
    if not _ID.fullmatch(item_id):
        raise _failure(directory, "unrecognised item id")
    legacy = f".deleting-{item_id}"
    name = f"{legacy}-{uuid.uuid4().hex}"
    receipt = name + ".json"
    try:
        with _collection(directory.parent) as root, root.folder(item_id) as source:
            info = source.stat()
            if expected is not None and not os.path.samestat(expected, info):
                raise _failure(directory, "the approved directory has changed")
            if root.lstat(legacy) is not None or root.lstat(legacy + ".json") is not None:
                raise _failure(directory, "an entry already occupies the deletion destination")
            # mkdir reserves a private destination even on filesystems without exclusive rename.
            root.mkdir(name)
            with root.folder(name) as private:
                private_info = private.stat()
                record = _receipt(root, name, private_info, info)
                with root.open(receipt, "xb") as handle:
                    handle.write(json.dumps(record).encode())
                    handle.flush()
                    os.fsync(handle.fileno())
                root.fsync(strict=True)
                _bound(root, name, private_info)
                _bound(root, item_id, info)
                if private.names():
                    raise _failure(directory, "the private deletion directory is occupied")
                root.rename_into_private(item_id, private, "item")
                private.fsync(strict=True)
                root.fsync(strict=True)
        return directory.with_name(name)
    except OSError as error:
        raise _failure(directory, str(error), 409 if isinstance(error, FileExistsError) else 500) from error


def _identity(value) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(type(n) is int and n >= 0 for n in value)


def _mark_empty(receipt) -> None:
    # A missing directory is only evidence of a completed rmdir after this durable entry.
    receipt.seek(0, os.SEEK_END)
    receipt.write(b"\nempty")
    receipt.flush()
    os.fsync(receipt.fileno())


def _finish(root: Folder, name: str) -> bool:
    """Use the journal for this operation only. Leave it in place on any ambiguity."""
    match = _STAGE.fullmatch(name)
    path = root.path / name
    if not match:
        raise _failure(path, "unrecognised staging name")
    receipt = name + ".json"
    try:
        handle = root.open(receipt, "r+b")
    except FileNotFoundError:
        # Recovery may already have completed this operation. Each new delete has a fresh name.
        if root.lstat(name) is None:
            return False
        raise _failure(path, "the deletion receipt is missing")
    with handle:
        raw = handle.read(513)
        if len(raw) > 512:
            raise _failure(path, "the deletion receipt is larger than expected")
        header, separator, end = raw.partition(b"\n")
        if separator and end != b"empty":
            raise _failure(path, "the deletion receipt is incomplete")
        empty = bool(separator)
        record = json.loads(header)
        if (not isinstance(record, dict) or set(record) != {"format", "collection", "staging", "directory", "item"}
                or record["format"] != "modellab-delete-2" or record["collection"] != root.path.name
                or record["staging"] != name or not _identity(record["directory"]) or not _identity(record["item"])):
            raise _failure(path, "the deletion receipt cannot be verified")
        try:
            private = root.folder(name)
        except FileNotFoundError:
            if not empty:
                raise _failure(path, "the staging directory disappeared before cleanup was verified")
            private = None
        if private is not None:
            with private:
                wrapper = private.stat()
                if [wrapper.st_dev, wrapper.st_ino] != record["directory"] or set(private.names()) - {"item"}:
                    raise _failure(path, "the private directory does not match its deletion receipt")
                try:
                    payload = private.folder("item")
                except FileNotFoundError:
                    # Before the rename the visible source must still match its receipt.
                    original = root.lstat(match[1])
                    if not empty and (original is None or [original.st_dev, original.st_ino] != record["item"]):
                        raise _failure(path, "the item disappeared before cleanup was verified")
                    payload = None
                if payload is not None:
                    with payload:
                        opened = payload.stat()
                        if record != _receipt(root, name, wrapper, opened):
                            raise _failure(path, "the item does not match its deletion receipt")
                        # Every recursive removal is relative to the verified open item. The item
                        # name is used again only to remove its empty directory after rechecking it.
                        children = payload.names()
                        if empty and children:
                            raise _failure(path, "files appeared after the item was emptied")
                        for child in children:
                            payload.remove_folder(child)
                        payload.fsync(strict=True)
                        _bound(private, "item", opened)
                        _bound(root, name, wrapper)
                        if not empty:
                            _mark_empty(handle)
                        private.rmdir("item")
                        if payload.stat().st_nlink:
                            raise _failure(path, "the item changed while its empty directory was removed")
                elif not empty:
                    _mark_empty(handle)
                private.fsync(strict=True)
                _bound(root, name, wrapper)
                root.rmdir(name)
                if private.stat().st_nlink:
                    raise _failure(path, "the staging directory changed while it was removed")
        root.fsync(strict=True)
        _bound(root, receipt, os.fstat(handle.fileno()))
        root.unlink(receipt)
        root.fsync(strict=True)
        return private is not None


def finish_delete(staged: Path) -> None:
    """Finish this specific deletion, including when recovery has already finished it."""
    try:
        with _collection(staged.parent) as root:
            _finish(root, staged.name)
    except (OSError, ValueError) as error:
        raise _failure(staged, str(error), 500) from error


def recover_deletes(root: Path) -> list[Path]:
    """Finish receipted deletions. Preserve unrecognised and unverified staging folders."""
    removed = []
    try:
        with _collection(root) as collection:
            for filename in collection.names():
                name = filename.removesuffix(".json")
                if name == filename or not _STAGE.fullmatch(name):
                    continue
                try:
                    if _finish(collection, name):
                        removed.append(root / name)
                except (LabError, OSError, ValueError) as error:
                    logger.warning("Could not recover deletion %s: %s", root / name, error)
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("Could not check interrupted deletions in %s: %s", root, error)
    return removed
