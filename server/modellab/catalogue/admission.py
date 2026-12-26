"""Admission to one local catalogue shared by cooperating processes on one host.

Explicitly enrol once, then acquire an owner or independent reader before using
the catalogue. An exclusive context only excludes other readers. All checkpoint
decisions, storage operations and higher-level shutdown barriers belong to the
caller. Arbitrary same-user edits, copied catalogues, NFS and SMB are outside
the protocol. Enrolment never repairs an incomplete or changed domain.
"""

import os
import stat
import sys
import threading
import weakref
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Self

from modellab.downloads.safefs import Folder

_DIRECTORY = ".retention-admission"
_ENROLMENT = ".retention-enrolment"
_OWNER = "host-owner"
_READERS = "external-readers"


class AdmissionBusy(RuntimeError):
    """A cooperating holder already has a conflicting lease."""


class AdmissionUnavailable(RuntimeError):
    """Missing capability, incomplete enrolment, changed anchor or closed handle."""


def require_local(root: Folder) -> None:
    """Refuse (`AdmissionUnavailable`) unless file locks work here and `root` is on a supported
    local filesystem: a local APFS or HFS volume on macOS; ext2 to ext4, XFS, Btrfs or tmpfs on Linux."""
    try:
        from fcntl import flock
    except ImportError as error:
        raise AdmissionUnavailable("Catalogue locking is unavailable") from error
    if not callable(flock) or not hasattr(os, "register_at_fork"):
        raise AdmissionUnavailable("Catalogue locking requires fork-safe descriptors")
    device = root.stat().st_dev
    if sys.platform == "darwin":
        import psutil

        for mount in psutil.disk_partitions(all=True):
            if mount.fstype in {"apfs", "hfs"} and "local" in mount.opts.split(","):
                try:
                    disk = os.stat(mount.device, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISBLK(disk.st_mode) and disk.st_rdev == device:
                    return
    elif sys.platform == "linux":
        # mountinfo identifies the superblock by major:minor. An unrecognised
        # filesystem (including an overlay with unknown backing storage) refuses.
        number = f"{os.major(device)}:{os.minor(device)}"
        with open("/proc/self/mountinfo", "rb") as mounts:
            for line in mounts:
                mount, _, info = line.partition(b" - ")
                if mount.split()[2] == number.encode() and info.split()[0] in {
                    b"ext2", b"ext3", b"ext4", b"xfs", b"btrfs", b"tmpfs",
                }:
                    return
    raise AdmissionUnavailable("Catalogue requires a supported local filesystem")


# Serialise short descriptor transactions with fork. The set is solely a list
# of descriptors to close in a child. No participant shares a cached OS lock.
_guard = threading.RLock()
_live: set[ExitStack] = set()


def _after_fork() -> None:
    try:
        for stack in _live:
            stack.close()  # close copies only; never explicitly unlock a flock
        _live.clear()
    finally:
        _guard.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_guard.acquire, after_in_parent=_guard.release, after_in_child=_after_fork)


@contextmanager
def _transaction():
    with _guard, ExitStack() as stack:
        try:
            yield stack
        except OSError as error:
            raise AdmissionUnavailable(f"Catalogue admission unavailable: {error}") from error


@dataclass
class _Domain:
    root: Folder
    metadata: Folder
    host: BinaryIO
    readers: BinaryIO
    enrolment: BinaryIO

    def identities(self) -> tuple[tuple[int, int], ...]:
        nodes = (self.root.stat(), self.metadata.stat(), os.fstat(self.host.fileno()),
                 os.fstat(self.readers.fileno()), os.fstat(self.enrolment.fileno()))
        if any(node.st_dev != nodes[0].st_dev for node in nodes):
            raise AdmissionUnavailable("Coordination files must share the catalogue filesystem")
        return tuple((node.st_dev, node.st_ino) for node in nodes)

    def check(self) -> None:
        identities = self.identities()
        with Folder.anchored(self.root.path) as named:
            entries = (named.stat(), named.lstat(_DIRECTORY),
                       self.metadata.lstat(_OWNER), self.metadata.lstat(_READERS),
                       named.lstat(_ENROLMENT))
        for entry, identity in zip(entries, identities, strict=True):
            if entry is None or identity != (entry.st_dev, entry.st_ino):
                raise AdmissionUnavailable("Catalogue admission anchor changed")
        if any(entry.st_nlink != 1 for entry in entries[2:]):
            raise AdmissionUnavailable("Coordination file has another link")

    def seal(self) -> bytes:
        return ("modellab-admission-v2 " + " ".join(
            f"{device}:{inode}" for device, inode in self.identities()
        ) + "\n").encode("ascii")


def _open(root: Path, stack: ExitStack, *, enrol: bool = False) -> _Domain:
    catalogue = stack.enter_context(Folder.anchored(root))
    require_local(catalogue)
    # Only the exclusive creator of the independent root record can make the
    # lock directory. Losing either name alone cannot trigger a second election.
    record = None
    if enrol and catalogue.lstat(_DIRECTORY) is None:
        try:
            record = stack.enter_context(catalogue.open(_ENROLMENT, "xb", permissions=0o600))
        except FileExistsError:
            pass
    creating = record is not None
    if creating:
        catalogue.mkdir(_DIRECTORY)
    else:
        record = stack.enter_context(catalogue.open(_ENROLMENT, "rb"))
    metadata = stack.enter_context(catalogue.folder(_DIRECTORY))
    if metadata.stat().st_dev != catalogue.stat().st_dev:
        raise AdmissionUnavailable("Coordination directory is on another filesystem")
    mode = "xb" if creating else "rb"
    host = stack.enter_context(metadata.open(_OWNER, mode, permissions=0o600))
    readers = stack.enter_context(metadata.open(_READERS, mode, permissions=0o600))
    domain = _Domain(catalogue, metadata, host, readers, record)
    domain.check()
    seal = domain.seal()
    if creating:
        metadata.fsync(strict=True)
        catalogue.fsync(strict=True)
        record.write(seal)
        record.flush()
        os.fsync(record.fileno())
    elif os.pread(record.fileno(), len(seal) + 1, 0) != seal:
        raise AdmissionUnavailable("Incomplete or changed catalogue admission files")
    return domain


def enrol(root: Path) -> None:
    """Create the root record and permanent locks, or verify the existing enrolment."""
    with _transaction() as stack:
        _open(root, stack, enrol=True)


def _lock(file: BinaryIO, *, exclusive: bool) -> None:
    import fcntl

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    try:
        fcntl.flock(file, mode | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise AdmissionBusy("Conflicting catalogue admission") from error


def _release(stack: ExitStack) -> None:
    with _guard:
        stack.close()
        _live.discard(stack)


class Lease:
    """One held admission (owner or reader), released when it closes or is collected."""

    def __init__(self, domain: _Domain, stack: ExitStack):
        self._domain = domain
        self._pid = os.getpid()
        self._depth = 0
        held = stack.pop_all()
        _live.add(held)
        self._release = weakref.finalize(self, _release, held)

    def _check(self) -> None:
        if self._pid != os.getpid() or not self._release.alive:
            raise AdmissionUnavailable("Closed or inherited catalogue admission")
        self._domain.check()

    def close(self) -> None:
        with _guard:
            self._release()

    def __enter__(self) -> Self:
        with _transaction():
            self._check()
            self._depth += 1
            return self

    def __exit__(self, *exc) -> None:
        with _guard:
            self._depth -= 1
            if self._depth == 0:
                self.close()


class Owner(Lease):
    def exclusive(self) -> Lease:
        """Try once. A granted scope retains host ownership until it closes."""
        with _transaction() as stack:
            self._check()
            domain = _open(self._domain.root.path, stack)
            if domain.identities() != self._domain.identities():
                raise AdmissionUnavailable("Catalogue admission anchor changed")
            _lock(domain.readers, exclusive=True)
            domain.check()
            stack.callback(os.close, os.dup(self._domain.host.fileno()))
            return Lease(domain, stack)


def owner(root: Path) -> Owner:
    """Elect one writable owner, including among independent callers in one PID."""
    with _transaction() as stack:
        domain = _open(root, stack)
        _lock(domain.host, exclusive=True)
        domain.check()
        return Owner(domain, stack)


def reader(root: Path) -> Lease:
    """Acquire an independent read lease before the first catalogue lookup."""
    with _transaction() as stack:
        domain = _open(root, stack)
        _lock(domain.readers, exclusive=False)
        domain.check()
        return Lease(domain, stack)
