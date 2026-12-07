"""Archive of settled own-Qwen preparations, outside the prior-job guard's walk.

The shared guard (``chat_ownership.assert_jobs_settled``) walks
``data_dir/qwen-prepare-work`` with a bounded budget. A settled operation never
changes again, so keeping it there only spends that budget; enough of them would
make the guard refuse every heavy job for ever. Once an operation is settled it
is moved, as one directory, to ``data_dir/qwen-prepare-archive``, which the guard
does not walk and "Delete lab data" removes.

Callers hold the heavy prepare lease, so no ledger writer, launcher or other
archive runs meanwhile in this process, and the job service's folder lock
(``qwen_jobs.LOCK_NAME``), so no other lab process uses qwen-prepare-work.
Order, for one operation:

1. Inspect it in place with the guard's own reader; only a settled operation
   (or, for the job that owns it, its own queued one) continues.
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
import re
import stat
from uuid import UUID

from modellab.downloads.safefs import Folder
from . import qwen_admission as admission
from .gpt2_assets import HeldDirectory, stamp

ARCHIVE_NAME = 'qwen-prepare-archive'


def archive_name(root):
    """The archive beside a kind's work folder: qwen-train-work -> qwen-train-archive."""
    _require(root in admission.ROOTS)
    return root[:-len('-work')] + '-archive'
SETTLED = frozenset(('settled_without_composite', 'reconciled', 'composite'))
SCRUBBED = ('input', 'model', 'cache')
MAX_SCRUB_ENTRIES = 65536
MAX_SCRUB_DEPTH = 32
STAGING = re.compile('\\.staging-[0-9a-f]{32}')
TEMPORARY = re.compile('\\.ledger-[0-9a-f]{32}')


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


def archive_operation(data_dir, operation_id, *, allow_queued=False, root=admission.ROOT_NAME):
    """Move one settled operation out of qwen-prepare-work. Returns its state.

    Raises ValueError (nothing moved, or moved back) for anything not settled or
    changed meanwhile, and ArchiveUnconfirmed when a move back failed.
    """
    _require(_uuid(operation_id))
    data_path = Path(os.path.realpath(data_dir))
    with HeldDirectory(data_path) as data, _private_root(data, root, create=False) as work, \
            _private_root(data, archive_name(root), create=True) as kept:
        _require(os.fstat(work.fd).st_dev == os.fstat(kept.fd).st_dev)
        source = work.path / operation_id
        with HeldDirectory(source) as operation:
            identity = stamp(os.fstat(operation.fd))[:2]
            state = admission.inspect_operation(source, _budget(), root)
            # Queued is only ever archived by the job that owns it (its own
            # thread, after it failed before a composite); never by a sweep.
            _require(state in SETTLED or (allow_queued and state == 'queued'))
            scrub(operation)
            _require(admission.inspect_operation(source, _budget(), root) == state)
            operation.recheck()
            work.recheck()
            kept.recheck()
            Folder(work.path, work.fd).rename_exclusive(operation_id, Folder(kept.path, kept.fd), operation_id)
            try:
                os.fsync(kept.fd)
                os.fsync(work.fd)
                node = os.stat(operation_id, dir_fd=kept.fd, follow_symlinks=False)
                _require(stamp(node)[:2] == identity and stamp(os.fstat(operation.fd))[:2] == identity)
                _require(admission.inspect_operation(kept.path / operation_id, _budget(), root) == state)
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


def sweep(data_dir, *, live, root=admission.ROOT_NAME):
    """Archive every settled operation; never a queued one (fix check B).

    Called under the heavy prepare lease by a job service holding the folder
    lock. ``live`` names the operations a job in this process may still run or
    settle; they are never touched. A queued operation may belong to a job
    that has not yet taken its lease (in this or, without the folder lock,
    another process), so it stays where the guard sees it: queued is a
    permitted no-owner state. Anything not settled stays too.
    """
    work = Path(os.path.realpath(data_dir)) / root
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
            moved.append((name, archive_operation(data_dir, name, root=root)))
        except ArchiveUnconfirmed:
            raise
        except (OSError, ValueError, KeyError, RuntimeError):
            continue
    return moved


def archive_dead_queued(worker, *, live, require_lock, root=admission.ROOT_NAME):
    """At job-service start: archive queued operations no job here owns.

    Runs only while ``require_lock()`` confirms this process still holds the
    job service's exclusive folder lock (``qwen_jobs.LOCK_NAME``), checked
    before anything is read and again before each move; with it held no other
    lab process uses qwen-prepare-work. ``live()`` names every operation a job
    in this process may still run or settle (added before its operation is
    published, removed only once its job has ended) and is read again after
    each operation is seen, so an operation published meanwhile is never
    taken. Like ``reconcile`` it runs under the worker's condition and only
    when this process holds no heavy lease, queued run, staging folder or
    admitted binding, so no lease is taken meanwhile.

    A queued operation outside all of those has no live owner: its job died
    with an earlier process, or failed before taking its lease. It never
    launched anything (queued is exactly operation.json and queued.json). Each
    one is archived by ``archive_operation`` under the same checks as before:
    inspected as queued in place, scrubbed, inspected again, renamed
    exclusively and checked after the move. Returns what was moved, or None
    when this process holds work that rules it out. ArchiveUnconfirmed is
    raised to the caller; anything else leaves that operation where it is.
    """
    require_lock()
    with worker._changed:
        if worker._busy():
            return None
        with admission._LOCK:
            if admission._STAGING or any(item.binding.worker is worker for item in admission._ADMITTED.values()):
                return None
        work = Path(os.path.realpath(worker.data_dir)) / root
        try:
            names = sorted(os.listdir(work))
        except FileNotFoundError:
            return []
        _require(len(names) <= admission.MAX_OPERATIONS + 64)
        moved = []
        for name in names:
            if not _uuid(name) or name in live():
                continue
            try:
                if admission.inspect_operation(work / name, _budget(), root) != 'queued':
                    continue
                require_lock()
                if name in live():
                    continue
                moved.append((name, archive_operation(worker.data_dir, name, allow_queued=True, root=root)))
            except ArchiveUnconfirmed:
                raise
            except (OSError, ValueError, KeyError):
                continue
        return moved


# Crash reconciliation (review S3) ---------------------------------------------

#
# Three shapes can only be left by a crash and provably never had an owner,
# because no claim was durable when they were made:
#
# * a ``.staging-*`` folder in qwen-prepare-work holding only operation.json,
#   queued.json and temporary records: it was never published;
# * a ``.ledger-*`` temporary record beside a queued or closed admission with
#   no constructor record: the rename that would publish it never happened;
# * a closed admission with no constructor record: the composite claim (which
#   precedes every child folder, binding and launch marker) never became
#   durable. It gets ``reconciled-without-composite.json``.
#
# Reconciliation runs only while this process holds no heavy lease, no queued
# run and no registered admission, under the worker's condition so no lease can
# be issued meanwhile; publish_operation's live staging folders are skipped.
# Every other shape stays refused for manual inspection.


def _plain_record(fd, name):
    node = os.stat(name, dir_fd=fd, follow_symlinks=False)
    return (stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and node.st_uid == os.getuid()
            and node.st_size <= admission.MAX_RECORD_BYTES)


def _remove_staging(root, name):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root.fd)
    try:
        node = os.fstat(fd)
        if node.st_uid != os.getuid():
            return False
        entries = os.listdir(fd)
        if len(entries) > 8 or any(not (entry in (admission.OPERATION, admission.QUEUED)
                                        or TEMPORARY.fullmatch(entry)) for entry in entries):
            return False
        if not all(_plain_record(fd, entry) for entry in entries):
            return False
        for entry in entries:
            os.unlink(entry, dir_fd=fd)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=root.fd)
    os.fsync(root.fd)
    return True


def _operation_record(fd, name):
    from .qwen_constructor import validate_operation
    from .qwen_ledger_io import decode
    from .qwen_contracts import canonical
    record = os.open(admission.OPERATION, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        node = os.fstat(record)
        _require(stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and node.st_uid == os.getuid()
                 and stat.S_IMODE(node.st_mode) == 0o400 and 0 < node.st_size <= admission.MAX_RECORD_BYTES)
        raw = os.pread(record, admission.MAX_RECORD_BYTES + 1, 0)
        _require(len(raw) == node.st_size)
    finally:
        os.close(record)
    operation = validate_operation(decode(raw))
    _require(canonical(operation) == raw and operation['operation_id'] == name)
    return operation


def _reconcile_operation(root, name):
    from .qwen_ledger_io import LedgerFiles
    done = []
    base = {admission.OPERATION, admission.QUEUED}
    with HeldDirectory(root.path / name) as held:
        node = os.fstat(held.fd)
        if node.st_uid != os.getuid() or stat.S_IMODE(node.st_mode) != 0o700:
            return done
        entries = set(os.listdir(held.fd))
        temporary = {entry for entry in entries if TEMPORARY.fullmatch(entry)}
        rest = entries - temporary
        if len(entries) > 16 or rest not in (base, base | {admission.CLOSED}):
            return done
        if rest == base and not temporary:
            return done
        if not all(_plain_record(held.fd, entry) for entry in temporary):
            return done
        operation = _operation_record(held.fd, name)
        with LedgerFiles(held.path, operation) as store:
            _require(store.names() == entries)
            records = {entry: store.read(entry) for entry in rest - {admission.OPERATION}}
            state = admission.validate_wrappers(records, operation, composite=False)
            _require(state in ('queued', 'admission_closed'))
            for entry in sorted(temporary):
                os.unlink(entry, dir_fd=held.fd)
            if temporary:
                os.fsync(held.fd)
                done.append((name, 'removed_temporary'))
            if state == 'admission_closed':
                value = admission.reconciled_record(operation, records[admission.QUEUED],
                                                    records[admission.CLOSED])
                store.write(admission.RECONCILED, value)
                _require(store.names() == rest | {admission.RECONCILED})
                done.append((name, 'reconciled_without_composite'))
        held.recheck()
    return done


def reconcile(worker, root=admission.ROOT_NAME):
    """Clear crash debris that provably never had an owner. Returns what was
    done, or None when this process holds work that rules it out."""
    with worker._changed:
        if worker._busy():
            return None
        with admission._LOCK:
            staging = set(admission._STAGING)
            if any(item.binding.worker is worker for item in admission._ADMITTED.values()):
                return None
        data_path = Path(os.path.realpath(worker.data_dir))
        try:
            node = os.stat(data_path / root, follow_symlinks=False)
        except FileNotFoundError:
            return []
        _require(stat.S_ISDIR(node.st_mode))
        done = []
        with HeldDirectory(data_path) as data, _private_root(data, root, create=False) as root:
            names = sorted(os.listdir(root.fd))
            _require(len(names) <= admission.MAX_OPERATIONS + 64)
            for name in names:
                try:
                    if STAGING.fullmatch(name):
                        if name not in staging and _remove_staging(root, name):
                            done.append((name, 'removed_staging'))
                    elif _uuid(name):
                        done.extend(_reconcile_operation(root, name))
                except (OSError, ValueError, KeyError):
                    # Anything unexpected stays exactly where the guard refuses it.
                    continue
            root.recheck()
        return done
