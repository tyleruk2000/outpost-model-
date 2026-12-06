"""Archive of settled own-Qwen preparations, outside the prior-job guard's walk.

The shared guard (``chat_ownership.assert_jobs_settled``) walks
``data_dir/qwen-prepare-work`` with a bounded budget. A settled operation never
changes again, so keeping it there only spends that budget; enough of them would
make the guard refuse every heavy job for ever. Once an operation is settled it
is moved, as one directory, to ``data_dir/qwen-prepare-archive``, which the guard
does not walk and "Delete lab data" removes.

Callers hold the heavy prepare lease, so no ledger writer, launcher or other
archive runs meanwhile in this process. Order, for one operation:

1. Inspect it in place with the guard's own reader; only a settled operation
   (or, when asked, a queued one that no live job will run) continues.
2. Empty each child's ``input/``, ``model/`` and ``cache/`` (the staged rows, the
   tokeniser copy and the child's caches). The folders themselves stay, so the
   ledger reader's launch-plan checks still hold; ``startup.json`` keeps the
   digest of every staged file and ``output/`` keeps what the child wrote.
3. Inspect again, then rename the operation folder into the archive
   (exclusive rename: an existing archive entry is never replaced) and sync both
   parents.
4. Check the archived folder is the same directory and still inspects the same.
   If not, it is renamed back where the guard sees it (and, being changed,
   refuses it). If even that cannot be confirmed, ``ArchiveUnconfirmed`` is
   raised and the caller keeps its lease.

A crash at any step leaves a state the guard already handles: before the rename
the operation is settled in place (emptying the three folders does not change
what the ledger reader checks), and the next sweep finishes the job; the rename
is atomic, so afterwards it is wholly in the archive and needs nothing more.
Nothing here launches, signals or reads private rows.
"""
import os
from pathlib import Path
import stat
from uuid import UUID

from modellab.downloads.safefs import Folder
from . import qwen_admission as admission
from .gpt2_assets import HeldDirectory, stamp

ARCHIVE_NAME = 'qwen-prepare-archive'
SETTLED = frozenset(('settled_without_composite', 'reconciled', 'composite'))
SCRUBBED = ('input', 'model', 'cache')
MAX_SCRUB_ENTRIES = 65536
MAX_SCRUB_DEPTH = 32


class ArchiveUnconfirmed(RuntimeError):
    """An operation may be in the archive without a confirmed settled state."""


def _require(condition):
    if not condition:
        raise ValueError('invalid_qwen_archive')


def _uuid(value):
    try:
        return type(value) is str and str(UUID(value)) == value
    except ValueError:
        return False


def _budget():
    from modellab.tuning.chat_ownership import _Budget
    return _Budget()


def _private_root(data, name, *, create):
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=data.fd)
            os.fsync(data.fd)
        except FileExistsError:
            pass
    folder = HeldDirectory(data.path / name)
    try:
        node = os.fstat(folder.fd)
        _require(node.st_uid == os.getuid() and stat.S_IMODE(node.st_mode) == 0o700)
        return folder
    except BaseException:
        folder.close()
        raise


def _empty(fd, depth, count):
    """Remove everything inside the held directory, following no link."""
    _require(depth <= MAX_SCRUB_DEPTH)
    for name in os.listdir(fd):
        count[0] += 1
        _require(count[0] <= MAX_SCRUB_ENTRIES)
        node = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(node.st_mode):
            inner = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            try:
                _require(stamp(os.fstat(inner))[:2] == stamp(node)[:2])
                os.fchmod(inner, 0o700)
                _empty(inner, depth + 1, count)
            finally:
                os.close(inner)
            os.rmdir(name, dir_fd=fd)
        else:
            os.unlink(name, dir_fd=fd)
    os.fsync(fd)


def scrub(operation):
    """Empty input/, model/ and cache/ of each child of a held operation folder."""
    count = [0]
    for child in sorted(os.listdir(operation.fd)):
        if not child.startswith('qwen-worker-'):
            continue
        with HeldDirectory(operation.path / child) as held:
            for name in SCRUBBED:
                try:
                    node = os.stat(name, dir_fd=held.fd, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                _require(stat.S_ISDIR(node.st_mode) and node.st_uid == os.getuid())
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=held.fd)
                try:
                    _require(stamp(os.fstat(fd))[:2] == stamp(node)[:2])
                    _empty(fd, 0, count)
                finally:
                    os.close(fd)
            held.recheck()


def archive_operation(data_dir, operation_id, *, allow_queued=False):
    """Move one settled operation out of qwen-prepare-work. Returns its state.

    Raises ValueError (nothing moved, or moved back) for anything not settled or
    changed meanwhile, and ArchiveUnconfirmed when a move back failed.
    """
    _require(_uuid(operation_id))
    data_path = Path(os.path.realpath(data_dir))
    with HeldDirectory(data_path) as data, _private_root(data, admission.ROOT_NAME, create=False) as work, \
            _private_root(data, ARCHIVE_NAME, create=True) as kept:
        _require(os.fstat(work.fd).st_dev == os.fstat(kept.fd).st_dev)
        source = work.path / operation_id
        with HeldDirectory(source) as operation:
            identity = stamp(os.fstat(operation.fd))[:2]
            state = admission.inspect_operation(source, _budget())
            _require(state in SETTLED or (allow_queued and state == 'queued'))
            scrub(operation)
            _require(admission.inspect_operation(source, _budget()) == state)
            operation.recheck()
            work.recheck()
            kept.recheck()
            Folder(work.path, work.fd).rename_exclusive(operation_id, Folder(kept.path, kept.fd), operation_id)
            try:
                os.fsync(kept.fd)
                os.fsync(work.fd)
                node = os.stat(operation_id, dir_fd=kept.fd, follow_symlinks=False)
                _require(stamp(node)[:2] == identity and stamp(os.fstat(operation.fd))[:2] == identity)
                _require(admission.inspect_operation(kept.path / operation_id, _budget()) == state)
            except BaseException:
                # Put it back where the guard sees it; never hide an unconfirmed one.
                try:
                    Folder(kept.path, kept.fd).rename_exclusive(operation_id, Folder(work.path, work.fd), operation_id)
                    os.fsync(work.fd)
                    os.fsync(kept.fd)
                except BaseException as error:
                    raise ArchiveUnconfirmed('Qwen preparation archive move is unconfirmed') from error
                raise
            return state


def sweep(data_dir, *, live):
    """Archive every settled operation, and every queued one no live job owns.

    Called under the heavy prepare lease. ``live`` names the operations a job in
    this process may still run or settle; they are never touched. An operation
    that does not inspect as settled stays where the guard sees it.
    """
    work = Path(os.path.realpath(data_dir)) / admission.ROOT_NAME
    try:
        names = sorted(os.listdir(work))
    except FileNotFoundError:
        return []
    _require(len(names) <= admission.MAX_OPERATIONS)
    moved = []
    for name in names:
        if not _uuid(name) or name in live:
            continue
        try:
            moved.append((name, archive_operation(data_dir, name, allow_queued=True)))
        except ArchiveUnconfirmed:
            raise
        except (OSError, ValueError, KeyError, RuntimeError):
            continue
    return moved
