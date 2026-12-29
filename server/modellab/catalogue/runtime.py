"""Cooperating access to explicitly enrolled catalogues, without automatic enrolment."""
import json
import os
import sys
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

from modellab.catalogue import admission
from modellab.errors import LabError

_scopes = threading.local()


def root_name(data_dir):
    """The data folder as an absolute path, with macOS's /tmp and /var named by their /private targets."""
    root = Path(data_dir).absolute()
    if sys.platform == "darwin" and len(root.parts) > 1 and root.parts[1] in ("tmp", "var"):
        alias = Path("/") / root.parts[1]
        canonical = Path("/private") / root.parts[1]
        if alias.is_symlink() and alias.resolve() == canonical:
            return canonical.joinpath(*root.parts[2:])
    return root


def enrolled(root: Path) -> bool:
    """Either permanent name requires verified admission, including incomplete enrolment."""
    for name in (".retention-enrolment", ".retention-admission"):
        try:
            (root / name).lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise unavailable() from error
        return True
    return False


def unavailable():
    """The lab's error (`retention_unavailable`) when the catalogue's coordination files cannot be used.

    Seen when the drive holding an enrolled data folder goes away while the lab runs (it stays
    refused after the drive is back, until the lab is started again), and at start-up on a copy
    of an enrolled data folder, whose enrolment record names the original's files.
    """
    return LabError("retention_unavailable",
                    "The lab cannot use its data folder's enrolment for saved-file limits: the folder or its enrolment files are missing or changed.",
                    "If the drive holding the data folder was disconnected, reconnect it and start the lab again (a lab still running must be stopped first). "
                    "If the data folder is a copy or a restored backup, follow \"A copied or restored data folder\" in the Saved-file limits guide.",
                    status=409)


def admit(root, acquire):
    """`acquire(root)`, with admission's busy and unavailable refusals given as the lab's errors."""
    try:
        return acquire(root)
    except admission.AdmissionBusy as error:
        raise LabError("retention_busy", "The managed catalogue is busy.",
                       "Wait for the current operation to finish and try again.", status=409) from error
    except admission.AdmissionUnavailable as error:
        raise unavailable() from error


@dataclass(frozen=True)
class _Reader:
    root: Path
    lease: admission.Lease

    def check(self):
        try:
            self.lease._check()
        except (admission.AdmissionUnavailable, OSError) as error:
            raise unavailable() from error

    def identity(self):
        self.check()
        return self.lease._domain.identities()[0]


def _reader(root):
    return next((scope for scope in reversed(getattr(_scopes, "readers", ())) if scope.root == root), None)


def reader_identity(data_dir):
    """Return the current verified catalogue identity when using an external lease."""
    scope = _reader(root_name(data_dir))
    return scope.identity() if scope is not None else None


def reading(data_dir):
    """Check whether the operation is bound to a managed external reader."""
    return reader_identity(data_dir) is not None


def read_bytes(folder, name, limit=None):
    """Read unchanged regular bytes from an open catalogue directory."""
    def version(node):
        return None if node is None else (node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns)

    with folder.open(name, "rb") as stream:
        before = os.fstat(stream.fileno())
        if limit is not None and before.st_size > limit:
            raise ValueError("The saved catalogue record exceeds its size limit")
        raw = stream.read(before.st_size + 1)
        if (len(raw) != before.st_size or version(os.fstat(stream.fileno())) != version(before)
                or version(folder.lstat(name)) != version(before)):
            raise ValueError("The saved catalogue record changed while it was read")
        return raw


def read_record(folder, name, limit):
    """Decode one bounded record from an open catalogue directory."""
    return json.loads(read_bytes(folder, name, limit))


@contextmanager
def reader_folder(data_dir, *parts):
    """Open catalogue children relative to the active lease's actual directory."""
    scope = _reader(root_name(data_dir))
    if scope is None:
        yield None
        return
    scope.check()
    folder = scope.lease._domain.root
    with ExitStack() as children:
        for part in parts:
            folder = children.enter_context(folder.folder(part))
        yield folder


@contextmanager
def source_folder(data_dir, *parts):
    """Use the actual catalogue of an external reader or an active host operation."""
    from modellab.catalogue.owner import current

    if _reader(root_name(data_dir)) is not None:
        with reader_folder(data_dir, *parts) as opened:
            yield opened
    elif host := current(data_dir):
        with host.folder(*parts) as opened:
            yield opened
    else:
        yield None


def source_identity(data_dir):
    """Identify the physical catalogue of a current bounded saved-source read."""
    with source_folder(data_dir) as opened:
        if opened is not None:
            node = opened.stat()
            return node.st_dev, node.st_ino
    return None


@contextmanager
def external_read(data_dir, *, host_owned=False):
    """Hold a shared lease from before source selection through final validation."""
    root = root_name(data_dir)
    current = _reader(root)
    if current is not None:
        current.check()
        yield
        current.check()
        return
    if host_owned:
        from modellab.catalogue.owner import current as current_host

        if host := current_host(data_dir):
            host.verify()
            yield
            host.verify()
            return
    if not enrolled(root):
        yield
        return
    # Admission itself walks the supplied path without following user links.
    lease = admit(root, admission.reader)
    scope = _Reader(root, lease)
    previous = getattr(_scopes, "readers", ())
    try:
        _scopes.readers = (*previous, scope)
        scope.check()
        yield
        scope.check()
    finally:
        _scopes.readers = previous
        lease.close()


def lab_read(method):
    """One external Lab call owns the shared lease across selection, all reads and validation."""
    @wraps(method)
    def read(lab, *args, **kwargs):
        if lab._worker is not None:
            if lab._host is not None:
                with lab._host.active():
                    return method(lab, *args, **kwargs)
            return method(lab, *args, **kwargs)
        with external_read(lab.data_dir):
            return method(lab, *args, **kwargs)
    return read


def hold_mappings(data_dir, source):
    """Hold a separate lease for a managed token source until its real maps are gone."""
    root = root_name(data_dir)
    current = _reader(root)
    if current is not None:
        identity = current.identity()
        if source.catalogue_identity != identity:
            raise unavailable()
        if not source.mapped:
            return
        lease = admit(root, admission.reader)
        try:
            scope = _Reader(root, lease)
            if scope.identity() != identity:
                raise unavailable()
            source.protect_mapped_reads(scope.check, lease.close)
        except BaseException:
            lease.close()
            raise
