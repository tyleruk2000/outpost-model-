"""The staged own-Qwen preparation store (3b5) and its completed-terminal join.

A preparation body stages its record here, beside (never inside)
``qwen-prepare-work``, *before* the composite terminal is written. A staged
record is data only: it is never reported completed by itself. ``read_joined``
reports ``completed`` only when the operation's ledger, read with the guard's
own strict reader (``qwen_ledger_io.read_ledger``, admission records required),
ends in a completed composite terminal whose ``preparation_revision`` is the
staged record's revision. A crash after staging but before the terminal leaves
``staged_without_terminal``: interrupted and unavailable.

The job service archives a settled operation straight after its terminal, so
the join looks in ``qwen-prepare-archive`` first and then ``qwen-prepare-work``
(both at once refuses). The archive keeps every ledger record the reader needs.

A joined preparation is evidence, never permission: whoever shows its rows must
first take current access to the examples (``qwen_data.ExamplesService.read``)
and check the record against them (``qwen_preparation.require_start_data``).
"""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
from uuid import UUID, uuid4

from .gpt2_assets import HeldDirectory
from .qwen_contracts import canonical, digest
from .qwen_preparation import MAX_COMBINED_BYTES

ROOT_NAME = 'qwen-preparations'
RECORD = 'preparation.json'
STAGED = 'staged.json'
KIND = 'qwen_examples_preparation_staged'
MAX_STAGED_BYTES = 4096
MAX_ENTRIES = 1024
# The identity fields a record must share with the operation that made it.
BOUND = ('examples_revision', 'permission_revision', 'source_revision', 'guard_revision', 'effective_private')
STATES = ('completed', 'staged_without_terminal', 'absent')


@dataclass(frozen=True)
class Store:
    """One staged-record store: its folder, staged kind and the ledger folders it joins."""
    root: str
    kind: str
    ledgers: tuple


PREPARATIONS = Store(ROOT_NAME, KIND, ('qwen-prepare-archive', 'qwen-prepare-work'))
# Own-example training runs (qwen_training), joined with the training ledger.
TRAINING = Store('qwen-training-runs', 'qwen_examples_training_staged', ('qwen-train-archive', 'qwen-train-work'))


def _require(condition):
    if not condition:
        raise ValueError('invalid_qwen_preparation_store')


def _uuid(value):
    try:
        return type(value) is str and str(UUID(value)) == value
    except ValueError:
        return False


def _self_revision(record):
    return digest({k: v for k, v in record.items() if k != 'revision'})


def _check_record(operation, record):
    _require(type(record) is dict and type(record.get('identity')) is dict and type(record.get('revision')) is str)
    _require(record['revision'] == _self_revision(record))
    _require(all(record['identity'].get(k) == operation[k] for k in BOUND))


def _write_new(folder_fd, name, raw):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder_fd)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            _require(written > 0)
            view = view[written:]
        os.fchmod(fd, 0o400)
        os.fsync(fd)
    finally:
        os.close(fd)


def _root(data_dir, *, create, store=PREPARATIONS):
    data = HeldDirectory(data_dir)
    try:
        if create:
            try:
                os.mkdir(store.root, 0o700, dir_fd=data.fd)
                os.fsync(data.fd)
            except FileExistsError:
                pass
        try:
            node = os.stat(store.root, dir_fd=data.fd, follow_symlinks=False)
        except FileNotFoundError:
            return None
        _require(stat.S_ISDIR(node.st_mode) and node.st_uid == os.getuid() and stat.S_IMODE(node.st_mode) == 0o700)
        data.recheck()
    finally:
        data.close()
    return HeldDirectory(Path(data_dir) / store.root)


def stage(data_dir, operation, record, check=lambda: None, store=PREPARATIONS):
    """Publish this operation's record, unavailable, by exclusive folder rename.

    Returns the record's revision for the composite terminal. Refuses a record
    whose revision or identity does not match, and never replaces a staged one.
    """
    from modellab.downloads.safefs import Folder
    from .qwen_constructor import validate_operation
    operation = validate_operation(operation)
    _check_record(operation, record)
    raw = canonical(record)
    _require(len(raw) <= MAX_COMBINED_BYTES)
    staged = dict(version=1, kind=store.kind, operation_id=operation['operation_id'],
                  operation_revision=digest(operation), preparation_revision=record['revision'],
                  preparation_sha256=hashlib.sha256(raw).hexdigest(), preparation_bytes=len(raw))
    check()
    root = _root(data_dir, create=True, store=store)
    try:
        _require(operation['operation_id'] not in os.listdir(root.fd))
        temporary = '.staging-' + uuid4().hex
        os.mkdir(temporary, 0o700, dir_fd=root.fd)
        made = HeldDirectory(Path(root.path) / temporary)
        try:
            _write_new(made.fd, RECORD, raw)
            _write_new(made.fd, STAGED, canonical(staged))
            os.fsync(made.fd)
            made.recheck()
        finally:
            made.close()
        check()
        root.recheck()
        with Folder(root.path, os.dup(root.fd)) as source, Folder(root.path, os.dup(root.fd)) as target:
            source.rename_exclusive(temporary, target, operation['operation_id'])
        os.fsync(root.fd)
        root.recheck()
    finally:
        root.close()
    return record['revision']


def _read_plain(folder_fd, name, limit):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder_fd)
    try:
        node = os.fstat(fd)
        _require(stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and node.st_uid == os.getuid()
                 and stat.S_IMODE(node.st_mode) == 0o400 and 0 < node.st_size <= limit)
        raw = os.pread(fd, limit + 1, 0)
        _require(len(raw) == node.st_size)
        named = os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
        _require((named.st_dev, named.st_ino) == (node.st_dev, node.st_ino))
        return raw
    finally:
        os.close(fd)


def _read_staged(root, operation_id, store=PREPARATIONS):
    """The staged pair, checked against itself; None when nothing is staged."""
    from .qwen_ledger_io import decode
    try:
        node = os.stat(operation_id, dir_fd=root.fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    _require(stat.S_ISDIR(node.st_mode) and node.st_uid == os.getuid() and stat.S_IMODE(node.st_mode) == 0o700)
    with HeldDirectory(Path(root.path) / operation_id) as folder:
        _require(sorted(os.listdir(folder.fd)) == [RECORD, STAGED])
        staged = decode(_read_plain(folder.fd, STAGED, MAX_STAGED_BYTES))
        _require(set(staged) == {'version', 'kind', 'operation_id', 'operation_revision', 'preparation_revision',
                                 'preparation_sha256', 'preparation_bytes'}
                 and staged['version'] == 1 and staged['kind'] == store.kind and staged['operation_id'] == operation_id
                 and type(staged['preparation_bytes']) is int and 0 < staged['preparation_bytes'] <= MAX_COMBINED_BYTES)
        raw = _read_plain(folder.fd, RECORD, MAX_COMBINED_BYTES)
        _require(len(raw) == staged['preparation_bytes'] and hashlib.sha256(raw).hexdigest() == staged['preparation_sha256'])
        record = decode(raw)
        _require(record.get('revision') == staged['preparation_revision'] == _self_revision(record))
        folder.recheck()
        _require(sorted(os.listdir(folder.fd)) == [RECORD, STAGED])
    return staged, record


def _ledger_folder(data_dir, operation_id, store=PREPARATIONS):
    """Where the operation's ledger is now: the archive, else the work folder."""
    found = []
    for name in store.ledgers:
        path = Path(data_dir) / name / operation_id
        try:
            node = os.lstat(path)
        except FileNotFoundError:
            continue
        _require(stat.S_ISDIR(node.st_mode))
        found.append(path)
    _require(len(found) <= 1)
    return found[0] if found else None


def _operation(path):
    from .qwen_constructor import validate_operation
    from .qwen_ledger_io import decode
    with HeldDirectory(path) as folder:
        return validate_operation(decode(_read_plain(folder.fd, 'operation.json', 8192)))


@dataclass(frozen=True)
class Joined:
    """``record`` and ``operation`` are set only when ``state`` is completed."""
    operation_id: str
    state: str
    preparation_revision: str | None = None
    record: dict | None = None
    operation: dict | None = None


def read_joined(data_dir, operation_id, check=lambda: None, store=PREPARATIONS):
    """Join a staged record with its operation's completed terminal.

    ``absent``: nothing staged. ``staged_without_terminal``: staged, but no
    validated completed terminal names it (still running, interrupted, failed,
    or the ledger cannot be read now). ``completed``: the join holds. A staged
    record that is damaged, or any unexpected shape, raises.
    """
    from .qwen_ledger_io import read_ledger
    _require(_uuid(operation_id))
    check()
    root = _root(data_dir, create=False, store=store)
    if root is None:
        return Joined(operation_id, 'absent')
    try:
        found = _read_staged(root, operation_id, store)
    finally:
        root.close()
    if found is None:
        return Joined(operation_id, 'absent')
    staged, record = found
    unjoined = Joined(operation_id, 'staged_without_terminal', staged['preparation_revision'])
    path = _ledger_folder(data_dir, operation_id, store)
    if path is None:
        return unjoined
    try:
        operation = _operation(path)
        _require(operation['operation_id'] == operation_id and digest(operation) == staged['operation_revision'])
        _check_record(operation, record)
        check()
        ledger = read_ledger(path, operation, check, require_admission=True)
    except (ValueError, OSError):
        # Not (yet) a complete, readable ledger: a live job, a crash, or a move
        # in progress. Never completed on that evidence.
        return unjoined
    if ledger['outcome'] != 'completed' or ledger['preparation_revision'] != staged['preparation_revision']:
        return unjoined
    return Joined(operation_id, 'completed', staged['preparation_revision'], record, operation)


def list_staged(data_dir, check=lambda: None, store=PREPARATIONS):
    """Every staged record with its join state; identities only, no row text."""
    root = _root(data_dir, create=False, store=store)
    if root is None:
        return []
    try:
        names = []
        with os.scandir(root.fd) as entries:
            for entry in entries:
                _require(len(names) < MAX_ENTRIES)
                if re.fullmatch(r'\.staging-[0-9a-f]{32}', entry.name):
                    # A crash before the exclusive rename: never published.
                    continue
                if re.fullmatch(r'\.deleting-confirmed-[0-9a-f]{32}', entry.name):
                    # A confirmed deletion cut short (modellab/deletion.py); emptied
                    # at start-up and before the next confirmation.
                    continue
                _require(_uuid(entry.name))
                names.append(entry.name)
    finally:
        root.close()
    result = []
    for name in sorted(names):
        joined = read_joined(data_dir, name, check, store)
        result.append(dict(operation_id=name, state=joined.state, preparation_revision=joined.preparation_revision))
    return result
