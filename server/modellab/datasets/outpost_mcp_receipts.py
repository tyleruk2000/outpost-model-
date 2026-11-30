"""Immutable copies of previewed Outpost replies, accounted for as local uploads."""
import hashlib
import json
import os
import re
import threading
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets import outpost_mcp as mcp
from modellab.datasets.uploads import UPLOAD_INFO, UploadInfo
from modellab.downloads.safefs import Folder
from modellab.errors import LabError

SIDECAR = ".outpost-mcp.json"
QUOTA_COUNT = 128
QUOTA_BYTES = 8 * 1024 * 1024
_publication = threading.Lock()


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    endpoint: str
    passage_id: int = Field(ge=1, le=mcp.MAX_ID)
    heading: str
    captured_at: str
    bytes: int = Field(ge=1, le=mcp.REPLY_BYTES)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    nonce: str = Field(pattern=r"^[a-f0-9]{32}$")

    def provenance(self):
        return self.model_dump(exclude={"nonce"})

    def identifier(self):
        # Binds the receipt ID to both the source metadata and its byte digest.
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]


def _unavailable():
    return LabError("outpost_receipt_unavailable", "The saved Outpost preview is missing or has changed.",
                    "Read the passage again and add its new preview.", 409)


def _file_bytes(directory, name, limit):
    with directory.open(name, "rb") as file:
        if os.fstat(file.fileno()).st_size > limit:
            raise _unavailable()
        data = file.read(limit + 1)
    if len(data) > limit:
        raise _unavailable()
    return data


def read(data_dir, receipt_id, *, touch=False):
    """Verify the pinned local source record and bytes before each use."""
    if not re.fullmatch("[a-f0-9]{12}", receipt_id):
        raise _unavailable()
    try:
        with (Folder.at(Path(data_dir)) as lab, lab.folder("uploads") as root,
              root.folder(receipt_id) as directory):
            receipt = Receipt.model_validate_json(_file_bytes(directory, SIDECAR, 32 * 1024))
            upload = UploadInfo(**json.loads(_file_bytes(directory, UPLOAD_INFO, 4096)))
            if (upload.id != receipt_id or upload.name != f"passage-{receipt.passage_id}.txt"
                    or upload.bytes != receipt.bytes or receipt.identifier() != receipt_id
                    or mcp.endpoint(receipt.endpoint) != receipt.endpoint):
                raise _unavailable()
            captured = datetime.fromisoformat(receipt.captured_at)
            if captured.tzinfo != UTC or receipt.captured_at != upload.created_at:
                raise _unavailable()
            data = _file_bytes(directory, upload.name, mcp.REPLY_BYTES)
            if (len(data) != receipt.bytes or hashlib.sha256(data).hexdigest() != receipt.sha256
                    or mcp.passage_heading(data.decode("utf-8"), receipt.passage_id) != receipt.heading):
                raise _unavailable()
            if touch:
                # Concurrent dataset builds may use the same receipt.
                upload.last_used_at = datetime.now(UTC).isoformat()
                temp = f".{uuid.uuid4().hex}.tmp"
                try:
                    with directory.open(temp, "xb", permissions=0o600) as output:
                        output.write(json.dumps(asdict(upload)).encode())
                    directory.rename(temp, UPLOAD_INFO)
                finally:
                    directory.unlink(temp)
    except (OSError, TypeError, ValueError, LabError, RecursionError):
        raise _unavailable() from None
    return receipt, data


def _check_quota(root, added):
    count = total = 0
    with root.scan() as entries:
        for entry in entries:
            if not re.fullmatch("[a-f0-9]{12}", entry.name) or not entry.is_dir(follow_symlinks=False):
                continue
            try:
                with root.folder(entry.name) as directory:
                    if directory.lstat(SIDECAR) is None:
                        continue
                    count += 1
                    with directory.scan() as files:
                        total += sum(file.stat(follow_symlinks=False).st_size for file in files
                                     if re.fullmatch(r"passage-[0-9]+\.txt", file.name))
            except FileNotFoundError:
                continue  # Storage deleted the receipt during the count.
    if count >= QUOTA_COUNT or total + added > QUOTA_BYTES:
        raise LabError("outpost_preview_quota", "The lab’s saved Outpost previews have reached their limit.",
                       "Remove unused passage uploads in Storage, then read this passage again.", 409)


def _same_entry(parent, name, identity):
    current = parent.lstat(name)
    return current is not None and os.path.samestat(current, identity)


def _retire_empty(parent, name, identity, opened=None):
    """Claim a directory under a private name and remove it only if still ours and empty."""
    if not _same_entry(parent, name, identity) or (opened is not None and opened.names()):
        return
    retired = f".rollback-{uuid.uuid4().hex}"
    try:
        parent.rename_exclusive(name, parent, retired)
    except FileNotFoundError:
        return
    if not _same_entry(parent, retired, identity):
        parent.rename_exclusive(retired, parent, name)
        return
    try:
        if opened is None:
            parent.rmdir(retired)  # acquisition failed before we obtained a descriptor
        elif not parent.rmdir_opened(retired, opened):
            raise OSError("The preview directory changed during cleanup.")
    except OSError:
        if _same_entry(parent, retired, identity):
            parent.rename_exclusive(retired, parent, name)
        raise
    parent.fsync()


def _new_directory(parent, name):
    """Create and pin a fresh private directory. Clean up a failed open as well."""
    parent.mkdir(name)
    identity = parent.lstat(name)
    if identity is None:
        raise FileNotFoundError(name)
    try:
        opened = parent.folder(name)
    except OSError:
        _retire_empty(parent, name, identity)
        raise
    if not os.path.samestat(identity, opened.stat()):
        opened.close()
        raise OSError("The new preview directory changed before it could be opened.")
    return opened


def _discard_child(directory, name, identity, private):
    """Move the entry into private staging, then verify what actually moved."""
    if not _same_entry(directory, name, identity):
        return
    try:
        directory.rename_exclusive(name, private, name)
    except FileNotFoundError:
        return
    if _same_entry(private, name, identity):
        private.unlink(name)
    else:
        # A different file arrived between the check and the claim. Restore it
        # without overwriting anything that has since appeared in its place.
        private.rename_exclusive(name, directory, name)


def _rollback(root, name, directory, outputs):
    """Clear the exact inodes we wrote, even if their names now point elsewhere."""
    sync_error = None
    for output in outputs.values():
        try:
            os.ftruncate(output.fileno(), 0)
            os.fsync(output.fileno())
        except OSError as error:
            # Still attempt the other files and claim-and-remove cleanup.
            sync_error = error
    private_name = f".discard-{uuid.uuid4().hex}"
    with _new_directory(root, private_name) as private:
        try:
            for child, output in outputs.items():
                _discard_child(directory, child, os.fstat(output.fileno()), private)
            directory.fsync()
        finally:
            _retire_empty(root, private_name, private.stat(), private)
    _retire_empty(root, name, directory.stat(), directory)
    if sync_error is not None:
        raise sync_error


def save(data_dir, address, passage_id, text):
    """Publish a complete receipt under the same quota lock as other preview writers."""
    from modellab.datasets.builds import _check_room

    data = text.encode("utf-8")
    now = datetime.now(UTC).isoformat(timespec="microseconds")
    receipt = Receipt(endpoint=address, passage_id=passage_id, heading=mcp.passage_heading(text, passage_id),
                      captured_at=now, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), nonce=uuid.uuid4().hex)
    identifier = receipt.identifier()
    upload = UploadInfo(identifier, f"passage-{passage_id}.txt", len(data), now, now)
    staging = f".staging-{identifier}"
    with _publication, Folder.at(Path(data_dir)) as lab, lab.folder("uploads", create=True) as root:
        _check_quota(root, len(data))
        meta = receipt.model_dump_json().encode()
        info = json.dumps(asdict(upload)).encode()
        _check_room(data_dir, 0, len(data) + len(meta) + len(info), 0, "")
        with _new_directory(root, staging) as directory, ExitStack() as handles:
            location = staging
            outputs = {}
            try:
                for name, payload in ((upload.name, data), (SIDECAR, meta), (UPLOAD_INFO, info)):
                    output = handles.enter_context(directory.open(name, "xb", permissions=0o600))
                    outputs[name] = output
                    # Write directly to the pinned descriptor. A buffered close
                    # after rollback must never write these bytes back.
                    if os.write(output.fileno(), payload) != len(payload):
                        raise OSError("The preview file was only partly written.")
                    os.fsync(output.fileno())
                directory.fsync(strict=True)
                root.rename_exclusive(staging, root, identifier)
                location = identifier
                root.fsync(strict=True)
            except BaseException:
                _rollback(root, location, directory, outputs)
                raise
    return {"receipt_id": identifier, "text": text, **receipt.provenance()}
