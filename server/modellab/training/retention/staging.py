"""Move one explicitly authorised authored file into a private retirement directory.

The caller owns the managed Host, worker and storage mutation guards. This module
checks descriptor versions and a durable staged receipt. Its private directory is
writable only to the service's own operating-system credentials. Another process
with those same credentials or administrative access is outside that guarantee.
"""
import ctypes
import errno
import json
import os
import re
import stat
import sys
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache

from modellab.catalogue import admission as catalogue_admission, runtime as catalogue_runtime
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.training.loop import step_file_version

_WEIGHTS = "weights"
_RECEIPT = "staged.json"
_DIGEST = re.compile(r"[a-f0-9]{64}")
_NAME = re.compile(r"\.retire-[a-f0-9]{32}")


def _unavailable():
    return LabError("retention_staging_unavailable", "This storage cannot verify private retirement staging.",
                    "Use a supported local filesystem with exclusive rename and durable directory writes.", status=409)


def storage_full(where="The run's storage"):
    """The storage said no space was left before the saved file moved.

    `where` names what is full: the run's storage (its staging folder is made there)
    or the lab's data folder (the removal's record is written there).
    """
    return LabError("retention_storage_full", f"{where} is full, so the saved file was left in place.",
                    "Free some space there, then preview again.", status=507)


def no_room(error):
    """A real "no space left" (or quota) from the storage, as opposed to storage that cannot do the job."""
    return isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT)


def _changed():
    return LabError("retention_staging_changed", "The exact saved file or its private staging changed.",
                    "Check the saved files and resolve this operation before retiring another file.", status=409)


def _identity(node):
    return node.st_dev, node.st_ino


def _version(node):
    return step_file_version(node) if node is not None else None


@lru_cache(maxsize=1)
def _darwin_acl_api():
    library = ctypes.CDLL(None, use_errno=True)
    read, free = library.acl_get_fd_np, library.acl_free
    read.argtypes, read.restype = (ctypes.c_int, ctypes.c_int), ctypes.c_void_p
    free.argtypes, free.restype = (ctypes.c_void_p,), ctypes.c_int
    return read, free


def _no_extended_acl(descriptor):
    try:
        if sys.platform == "darwin":
            read, free = _darwin_acl_api()
            ctypes.set_errno(0)
            acl = read(descriptor, 0x100)  # ACL_TYPE_EXTENDED from sys/acl.h
            if acl:
                free(acl)
                return False
            return ctypes.get_errno() == errno.ENOENT
        if sys.platform == "linux":
            return not {"system.posix_acl_access", "system.posix_acl_default"}.intersection(os.listxattr(descriptor))
    except (AttributeError, OSError, TypeError):
        pass
    return False


def _owned_node(node):
    return node.st_uid == os.geteuid() and node.st_mode & 0o022 == 0


def _owned_directory(folder):
    node = folder.stat()
    return stat.S_ISDIR(node.st_mode) and _owned_node(node) and _no_extended_acl(folder._fd)


def _sync(folder):
    if folder._fd is None:
        raise _unavailable()
    os.fsync(folder._fd)


def _checked_file(folder, name, stream, expected=None):
    original = os.fstat(stream.fileno())
    entry = folder.lstat(name)
    version = _version(original)
    if (entry is None or any(not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or not _owned_node(node)
                             for node in (original, entry)) or not _no_extended_acl(stream.fileno())
            or _version(entry) != version or expected is not None and expected != version):
        raise _changed()
    return version


@contextmanager
def _probe_file(folder, name, *other_names):
    with folder.open(name, "xb", permissions=0o600) as file:
        node = os.fstat(file.fileno())
        try:
            yield file
        finally:
            for leaf in (name, *other_names):
                current = folder.lstat(leaf)
                if current is not None and os.path.samestat(current, node) and current.st_nlink == 1:
                    folder.unlink(leaf)


def _probe(folder):
    """Require durable exclusive rename on the actual mounted destination."""
    with _probe_file(folder, "probe-first", "probe-occupied", "probe-moved") as source:
        source.write(b"exclusive retirement staging")
        source.flush()
        os.fsync(source.fileno())
        first = _checked_file(folder, "probe-first", source)
        with _probe_file(folder, "probe-occupied") as target:
            target.flush()
            os.fsync(target.fileno())
            occupied = _checked_file(folder, "probe-occupied", target)
            try:
                folder.rename_exclusive("probe-first", folder, "probe-occupied")
            except OSError as error:
                if error.errno != errno.EEXIST:
                    raise
            else:
                raise _unavailable()
            _checked_file(folder, "probe-first", source, first)
            _checked_file(folder, "probe-occupied", target, occupied)
            folder.rename_exclusive("probe-first", folder, "probe-moved")
            if _checked_file(folder, "probe-moved", source)[:4] != first[:4]:
                raise _unavailable()
    _sync(folder)


@dataclass(frozen=True)
class StagedProof:
    """The exact staged file version and durable receipt for the authorised intent."""

    authority_sha256: str
    version: tuple[int, ...]
    receipt: tuple[int, ...]


@dataclass(frozen=True)
class Stage:
    """Descriptor bindings for a single private staging directory."""

    payload: Folder
    parent: Folder
    folder: Folder
    name: str
    identity: tuple[int, int]

    @classmethod
    @contextmanager
    def create(cls, payload, *, parent=None):
        """Create and check a fresh private directory on the actual payload volume."""
        if parent is None:
            parent = payload
        try:
            catalogue_admission.require_local(payload)
            parent_node = parent.stat()
            if (parent_node.st_dev != payload.stat().st_dev
                    or not _owned_directory(parent) or not _owned_directory(payload)):
                raise _unavailable()
            _sync(payload)
            name = ".retire-" + uuid.uuid4().hex
            parent.mkdir(name)
            folder = parent.folder(name)
        except (OSError, catalogue_admission.AdmissionUnavailable) as error:
            raise (storage_full() if no_room(error) else _unavailable()) from error
        with folder:
            stage = cls(payload, parent, folder, name, _identity(folder.stat()))
            try:
                stage.check()
                _probe(folder)
                stage.check()
                _sync(parent)
            except (LabError, OSError) as error:
                with suppress(LabError, OSError):
                    stage.discard_empty()
                if isinstance(error, LabError):
                    raise
                raise (storage_full() if no_room(error) else _unavailable()) from error
            # Failure after staging leaves the exact evidence for the active intent.
            yield stage

    @classmethod
    @contextmanager
    def reopen(cls, payload, name, identity, *, parent=None):
        """Open and verify the one recorded staging directory for interrupted work."""
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise _changed()
        if parent is None:
            parent = payload
        try:
            catalogue_admission.require_local(payload)
            folder = parent.folder(name)
        except (OSError, catalogue_admission.AdmissionUnavailable) as error:
            raise _unavailable() from error
        with folder:
            stage = cls(payload, parent, folder, name, identity)
            stage.check()
            yield stage

    def check(self):
        """Require the same service-owned private directory on the payload device."""
        opened = self.folder.stat()
        candidate = self.parent.lstat(self.name)
        parent = self.parent.stat()
        if (candidate is None or self.identity != _identity(opened) or self.identity != _identity(candidate)
                or opened.st_dev != self.payload.stat().st_dev or opened.st_dev != parent.st_dev
                or any(not _owned_directory(folder) for folder in (self.parent, self.folder, self.payload))
                or any(stat.S_IMODE(node.st_mode) != 0o700 for node in (candidate, opened))):
            raise _changed()

    def _return_displaced(self, source):
        # Preserve the actual inode, including an unexpected link, without opening its target.
        with suppress(LabError, OSError):
            self.check()
            self.folder.rename_exclusive(_WEIGHTS, self.payload, source)
            _sync(self.payload)
            _sync(self.folder)

    def move(self, source, original, expected, *, check_authority=lambda: None, check_protections=lambda: None):
        """Stage the canonical leaf and compare the actual moved inode to the pinned source."""
        check_authority()
        self.check()
        _checked_file(self.payload, source, original, expected)
        # Lease expiry does not need the transfer lock. Sample it after filesystem I/O.
        check_protections()
        self.payload.rename_exclusive(source, self.folder, _WEIGHTS)
        try:
            self.check()
            version = _checked_file(self.folder, _WEIGHTS, original)
            if version[:4] != expected[:4] or self.payload.lstat(source) is not None:
                raise _changed()
        except LabError:
            self._return_displaced(source)
            raise
        _sync(self.folder)
        _sync(self.payload)
        return _checked_file(self.folder, _WEIGHTS, original, version)

    def _proof_bytes(self, version, authority_sha256):
        if not isinstance(authority_sha256, str) or not _DIGEST.fullmatch(authority_sha256):
            raise _changed()
        return json.dumps({"version": 1, "stage": self.identity, "saved_version": version,
                           "authority_sha256": authority_sha256}, sort_keys=True).encode("utf-8")

    def record(self, version, authority_sha256):
        """Durably bind the staged version to the registered one-file intent."""
        self.check()
        with self.folder.open(_WEIGHTS, "rb") as weights:
            _checked_file(self.folder, _WEIGHTS, weights, version)
            raw = self._proof_bytes(version, authority_sha256)
            temporary = "receipt-" + uuid.uuid4().hex
            with self.folder.open(temporary, "xb", permissions=0o600) as record:
                record.write(raw)
                record.flush()
                os.fsync(record.fileno())
                before = _checked_file(self.folder, temporary, record)
                self.folder.rename_exclusive(temporary, self.folder, _RECEIPT)
                written = _checked_file(self.folder, _RECEIPT, record)
                if before[:4] != written[:4]:
                    raise _changed()
                _sync(self.folder)
                self.check()
                _checked_file(self.folder, _WEIGHTS, weights, version)
                _checked_file(self.folder, _RECEIPT, record, written)
        return StagedProof(authority_sha256, version, written)

    def remove(self, version, receipt=None, *, check_authority=lambda: None, check_protections=lambda: None):
        """Unlink only the exact staged inode authorised by its unchanged durable receipt."""
        self.check()
        if not isinstance(receipt, StagedProof) or receipt.version != version:
            raise _changed()
        with self.folder.open(_WEIGHTS, "rb") as weights, self.folder.open(_RECEIPT, "rb") as record:
            raw = catalogue_runtime.read_bytes(self.folder, _RECEIPT, 4096)
            if raw != self._proof_bytes(version, receipt.authority_sha256):
                raise _changed()
            check_authority()
            self.check()
            _checked_file(self.folder, _RECEIPT, record, receipt.receipt)
            _checked_file(self.folder, _WEIGHTS, weights, version)
            check_protections()
            self.folder.unlink(_WEIGHTS)
            _sync(self.folder)


    def restore(self, source, expected):
        """Put the staged file back under its original name. Removes nothing.

        Only when the stage holds exactly that one file, nothing is at `source`, and
        the staged file's device, inode, length and modification time are still
        `expected` (a rename changes only its change time). The rename is exclusive,
        so it can never replace anything. Any difference refuses and keeps it all.
        Returns the restored file's version, with its new change time.
        """
        self.check()
        with self.folder.scan() as entries:
            if [entry.name for entry in entries] != [_WEIGHTS]:
                raise _changed()
        if self.payload.lstat(source) is not None:
            raise _changed()
        with self.folder.open(_WEIGHTS, "rb") as weights:
            if _checked_file(self.folder, _WEIGHTS, weights)[:4] != tuple(expected[:4]):
                raise _changed()
            self.check()
            self.folder.rename_exclusive(_WEIGHTS, self.payload, source)
            _sync(self.payload)
            _sync(self.folder)
            restored = _checked_file(self.payload, source, weights)
            if restored[:4] != tuple(expected[:4]):
                raise _changed()
        return restored

    def observe_receipt(self, authority_sha256):
        """Read the durable version from an existing stage after an interruption."""
        self.check()
        if self.folder.lstat(_RECEIPT) is None:
            return None
        with self.folder.open(_RECEIPT, "rb") as opened:
            receipt = _checked_file(self.folder, _RECEIPT, opened)
            raw = catalogue_runtime.read_bytes(self.folder, _RECEIPT, 4096)
            try:
                parsed = json.loads(raw)
                version = tuple(parsed["saved_version"])
                if (len(version) != 5 or any(type(value) is not int for value in version)
                        or raw != self._proof_bytes(version, authority_sha256)):
                    raise _changed()
            except (ValueError, KeyError, TypeError, RecursionError) as error:
                raise _changed() from error
            _sync(self.folder)
            self.check()
            _checked_file(self.folder, _RECEIPT, opened, receipt)
        return StagedProof(authority_sha256, version, receipt)

    def staged_version(self):
        """Read the exact saved version held in this checked stage, if present."""
        self.check()
        if self.folder.lstat(_WEIGHTS) is None:
            return None
        with self.folder.open(_WEIGHTS, "rb") as opened:
            return _checked_file(self.folder, _WEIGHTS, opened)

    def finish(self, receipt):
        """Remove only the verified empty stage and its own recorded receipt."""
        self.check()
        with self.folder.scan() as entries:
            if any(entry.name != _RECEIPT for entry in entries):
                raise _changed()
        with self.folder.open(_RECEIPT, "rb") as opened:
            _checked_file(self.folder, _RECEIPT, opened, receipt.receipt)
            self.folder.unlink(_RECEIPT)
        _sync(self.folder)
        self.discard_empty()

    def discard_empty(self):
        """Remove the held stage only when it contains no entry."""
        self.check()
        with self.folder.scan() as entries:
            if next(entries, None) is not None:
                raise _changed()
        if not self.parent.rmdir_opened(self.name, self.folder):
            raise _changed()
        _sync(self.parent)
