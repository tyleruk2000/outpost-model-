"""Own-Qwen admission records, admission hook and prior-job guard walker.

Three strict wrapper records sit beside the accepted constructor ledger in
``data_dir/<work folder>/<operation_id>``, where the work folder is the
operation kind's (``qwen_constructor.KINDS``: ``qwen-prepare-work``,
``qwen-train-work``, ``qwen-evaluate-work``). Record kinds are prefixed with the
operation kind, so preparation records keep their earlier names:

* ``queued.json``: written with ``operation.json`` in a staged directory that is
  published by exclusive rename, after the scheduler issued the pending ticket.
  Exactly these two records are the only no-owner state the guard permits.
* ``admission-closed.json``: written after the heavy prepare lease is held and
  before any composite owner is allocated. From then on, absence of a claim,
  child or process is never evidence of settlement.
* ``no-composite-terminal.json``: the only zero-owner receipt. It consumes the
  scheduler's real sealed ``NoNativeWitness`` and can exist only when no composite
  was ever registered.

* ``reconciled-without-composite.json``: written only by crash reconciliation
  (``qwen_archive.reconcile``) for a closed admission whose claim never became
  durable, so no owner or child can exist.

Nothing here kills, reconciles or deletes anything, launches a process or grants
current permission. The guard reports recorded custody only; an unknown entry,
a missing terminal or a contradiction refuses.
"""
import os
from pathlib import Path
import re
import stat
import threading
from uuid import UUID, uuid4

from .gpt2_assets import HeldDirectory, stamp
from .qwen_contracts import canonical, digest
from .qwen_constructor import KINDS, spec, validate_operation, MAX_RECORD_BYTES

ROOT_NAME = 'qwen-prepare-work'
ROOTS = tuple(item['root'] for item in KINDS.values())
OPERATION = 'operation.json'
QUEUED = 'queued.json'
CLOSED = 'admission-closed.json'
NO_COMPOSITE = 'no-composite-terminal.json'
RECONCILED = 'reconciled-without-composite.json'
WRAPPERS = frozenset((QUEUED, CLOSED, NO_COMPOSITE, RECONCILED))
ISSUER = 'modellab-qwen-prepare-admission-v1'
SCHEDULER_ISSUER = 'modellab-scheduler-custody-v1'
MAX_OPERATIONS = 1024


def require(condition):
    if not condition:
        raise ValueError('invalid_qwen_admission')


def _uuid(value):
    try:
        return type(value) is str and str(UUID(value)) == value
    except ValueError:
        return False


def _same(value, expected):
    require(type(value) is dict and canonical(value) == canonical(expected))
    return value


def root_name(operation):
    """The work folder of an operation's kind."""
    return spec(validate_operation(operation))['root']


def queued_record(operation):
    op = validate_operation(operation)
    return dict(version=1, kind=op['kind'] + '_queued', operation_id=op['operation_id'],
                operation_revision=digest(op), request_revision=op['request_revision'],
                generation=op['generation'], job_id=op['job_id'], issuer=ISSUER)


def closed_record(operation, queued):
    op = validate_operation(operation)
    validate_queued(queued, op)
    return dict(version=1, kind=op['kind'] + '_admission_closed', operation_id=op['operation_id'],
                operation_revision=digest(op), generation=op['generation'], queued_sha256=digest(queued),
                issuer=ISSUER)


def witness_shape(operation):
    """The exact sealed scheduler witness for this operation's ticket identity."""
    op = validate_operation(operation)
    return dict(version=1, kind=spec(op)['ticket'], operation_id=op['operation_id'], record_kind='job',
                record_identity_sha256=op['request_revision'], generation=op['generation'],
                outcome='sealed_without_native_owner', ever_registered=0, registration_closed=True,
                issuer=SCHEDULER_ISSUER)


def no_composite_record(operation, queued, closed, witness):
    op = validate_operation(operation)
    validate_closed(closed, op, queued)
    _same(witness, witness_shape(op))
    return dict(version=1, kind=op['kind'] + '_no_composite', operation_id=op['operation_id'],
                operation_revision=digest(op), request_revision=op['request_revision'],
                generation=op['generation'], queued_sha256=digest(queued), admission_sha256=digest(closed),
                composite_registered=False, witness=witness, issuer=ISSUER)


def reconciled_record(operation, queued, closed):
    """After a crash: a closed admission whose composite claim never became durable.

    No native child can exist without a durable claim (the claim precedes every
    child folder, binding and launch marker in the same folder), and the record
    is written only when no heavy lease or registered admission exists in this
    process (``qwen_archive.reconcile``). It is never a scheduler witness.
    """
    op = validate_operation(operation)
    validate_closed(closed, op, queued)
    return dict(version=1, kind=op['kind'] + '_reconciled', operation_id=op['operation_id'],
                operation_revision=digest(op), request_revision=op['request_revision'],
                generation=op['generation'], queued_sha256=digest(queued), admission_sha256=digest(closed),
                composite_registered=False, reason='no_durable_claim', issuer=ISSUER)


def validate_queued(value, operation):
    return _same(value, queued_record(operation))


def validate_closed(value, operation, queued):
    return _same(value, closed_record(operation, queued))


def validate_no_composite(value, operation, queued, closed):
    require(type(value) is dict)
    return _same(value, no_composite_record(operation, queued, closed, value.get('witness')))


def validate_wrappers(records, operation, *, composite):
    """Validate the admission records present beside a constructor ledger.

    ``composite`` says whether constructor records are present. A queued record is
    always required; a composite needs a closed admission and excludes the
    zero-owner receipt; a zero-owner receipt needs the closed admission.
    """
    require(type(records) is dict and set(records) <= WRAPPERS and QUEUED in records)
    op = validate_operation(operation)
    queued = validate_queued(records[QUEUED], op)
    if CLOSED not in records:
        require(not composite and NO_COMPOSITE not in records)
        return 'queued'
    closed = validate_closed(records[CLOSED], op, queued)
    if RECONCILED in records:
        require(not composite and NO_COMPOSITE not in records)
        _same(records[RECONCILED], reconciled_record(op, queued, closed))
        return 'reconciled'
    if NO_COMPOSITE in records:
        require(not composite)
        validate_no_composite(records[NO_COMPOSITE], op, queued, closed)
        return 'settled_without_composite'
    return 'composite' if composite else 'admission_closed'


def _write_new(folder_fd, name, raw):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=folder_fd)
    try:
        view = memoryview(raw)
        while view:
            written = os.write(fd, view)
            require(written > 0)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def _work_root(data_dir, operation=None):
    """The held, private work root of the operation's kind (preparation's by
    default), created once if absent."""
    name = ROOT_NAME if operation is None else root_name(operation)
    with HeldDirectory(data_dir) as data:
        try:
            os.mkdir(name, 0o700, dir_fd=data.fd)
            os.fsync(data.fd)
        except FileExistsError:
            pass
        data.recheck()
    folder = HeldDirectory(Path(data_dir) / name)
    try:
        node = os.fstat(folder.fd)
        require(node.st_uid == os.getuid() and stat.S_IMODE(node.st_mode) == 0o700)
        return folder
    except BaseException:
        folder.close()
        raise


def publish_operation(data_dir, operation):
    """Publish operation.json and queued.json together, by exclusive rename.

    The caller has already issued the pending ticket whose generation the
    operation names. A failure before the rename removes exactly what it made;
    if that removal cannot be confirmed the staged entry stays and the guard
    refuses it, rather than guessing.
    """
    from modellab.downloads.safefs import Folder
    from .qwen_ledger_io import LedgerFiles
    op = validate_operation(operation)
    raw = canonical(op)
    require(len(raw) <= MAX_RECORD_BYTES)
    with _work_root(data_dir, op) as root:
        names = os.listdir(root.fd)
        require(op['operation_id'] not in names and len(names) < MAX_OPERATIONS)
        staging = '.staging-' + uuid4().hex
        with _LOCK:
            _STAGING.add(staging)
        published = False
        made = None
        try:
            os.mkdir(staging, 0o700, dir_fd=root.fd)
            made = os.stat(staging, dir_fd=root.fd, follow_symlinks=False)
            with HeldDirectory(root.path / staging) as folder:
                require(stamp(os.fstat(folder.fd))[:2] == stamp(made)[:2])
                _write_new(folder.fd, OPERATION, raw)
                os.fsync(folder.fd)
            with LedgerFiles(root.path / staging, op) as store:
                store.write(QUEUED, queued_record(op))
            root.recheck()
            Folder(root.path, root.fd).rename_exclusive(staging, Folder(root.path, root.fd), op['operation_id'])
            published = True
            os.fsync(root.fd)
            root.recheck()
        finally:
            try:
                if not published and made is not None:
                    _remove_staging(root, staging, made)
            finally:
                with _LOCK:
                    _STAGING.discard(staging)
    return Path(data_dir) / root_name(op) / op['operation_id']


def _remove_staging(root, staging, made):
    try:
        node = os.stat(staging, dir_fd=root.fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stamp(node)[:2] != stamp(made)[:2]:
        return
    fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root.fd)
    try:
        for name in os.listdir(fd):
            if name in (OPERATION, QUEUED) or name.startswith('.ledger-'):
                os.unlink(name, dir_fd=fd)
    finally:
        os.close(fd)
    os.rmdir(staging, dir_fd=root.fd)
    os.fsync(root.fd)


class Admission:
    """A heavy-lease-held, durably closed admission on one job thread.

    The job service creates it only after ``admission-closed.json`` is durable.
    Its own ledger handle stays open until the zero-owner receipt or composite
    settlement; close uncertainty is sticky and keeps the admission retained.
    """
    def __init__(self):
        raise TypeError('Use close_admission')

    def close(self):
        if self.cleanup_failed:
            raise RuntimeError('Admission ledger cleanup remains unconfirmed')
        if self.closed:
            return
        try:
            self.store.close()
        except BaseException:
            self.cleanup_failed = True
            raise
        self.closed = True


_LOCK = threading.Lock()
_ADMITTED = {}
# Staging folders publish_operation is writing now; reconciliation skips them.
_STAGING = set()


def close_admission(binding):
    """Write admission-closed.json under the held heavy lease, before any owner.

    Registers the admission for the calling job thread. Only that thread's
    concrete composite and native owner can later satisfy the admission check.
    On failure the registration is withdrawn; the caller must then settle the
    durable state with ``publish_no_composite`` whatever the write's outcome.
    """
    from .qwen_constructor import OperationBinding
    from .qwen_ledger_io import LedgerFiles
    require(type(binding) is OperationBinding)
    binding.recheck()
    op = binding.operation
    require(binding.ticket.ever_registered == 0 and not binding.ticket._sealed)
    path = Path(binding.worker.data_dir) / root_name(op) / op['operation_id']
    admission = Admission.__new__(Admission)
    admission.closed = False
    admission.cleanup_failed = False
    admission.binding = binding
    admission.thread = threading.current_thread()
    admission.retired = False
    admission.store = LedgerFiles.__new__(LedgerFiles)
    registered = False
    try:
        LedgerFiles.__init__(admission.store, path, op)
        require(admission.store.names() == {OPERATION, QUEUED})
        queued = validate_queued(admission.store.read(QUEUED), op)
        closed = closed_record(op, queued)
        admission.queued_sha256 = digest(queued)
        admission.closed_sha256 = digest(closed)
        with _LOCK:
            require(op['operation_id'] not in _ADMITTED and len(_ADMITTED) < MAX_OPERATIONS)
            _ADMITTED[op['operation_id']] = admission
            registered = True
        admission.store.write(CLOSED, closed, check=binding.recheck)
        binding.recheck()
        return admission
    except BaseException:
        with _LOCK:
            if registered and _ADMITTED.get(op['operation_id']) is admission:
                del _ADMITTED[op['operation_id']]
        admission.retired = True
        admission.close()
        raise


def retire_admission(admission):
    """Close and forget a registered admission once its owner work has ended."""
    require(type(admission) is Admission)
    admission.close()
    with _LOCK:
        op_id = admission.binding.operation['operation_id']
        if _ADMITTED.get(op_id) is admission:
            del _ADMITTED[op_id]
    admission.retired = True


def publish_no_composite(binding, witness):
    """Settle a failure before any composite registration, from durable state.

    The witness is the scheduler's real sealed ticket proof that no owner was
    ever registered. A queued-only directory is already a permitted state and
    needs nothing. A closed admission gets the zero-owner receipt. Any other
    inventory (debris from an uncertain write, a claim) refuses.
    """
    from modellab.training.custody import NoNativeWitness
    from .qwen_constructor import OperationBinding
    from .qwen_ledger_io import LedgerFiles
    require(type(binding) is OperationBinding and type(witness) is NoNativeWitness)
    op = binding.operation
    value = witness.record(operation_id=op['operation_id'], kind=spec(op)['ticket'], job_id=op['job_id'],
                           request_digest=op['request_revision'])
    with _LOCK:
        require(op['operation_id'] not in _ADMITTED)
    with LedgerFiles(Path(binding.worker.data_dir) / root_name(op) / op['operation_id'], op) as store:
        names = store.names()
        queued = validate_queued(store.read(QUEUED), op)
        if names == {OPERATION, QUEUED}:
            return None
        require(names == {OPERATION, QUEUED, CLOSED})
        closed = validate_closed(store.read(CLOSED), op, queued)
        record = no_composite_record(op, queued, closed, value)
        store.write(NO_COMPOSITE, record)
        require(store.names() == {OPERATION, QUEUED, CLOSED, NO_COMPOSITE})
        validate_no_composite(store.read(NO_COMPOSITE), op, queued, closed)
        return record


def check_registered_preparation(binding, composite, native):
    """Admission hook for a native owner's constructor; never a caller Boolean.

    Requires the job service's registered admission on this exact thread, the
    durable queued and closed records joined to this operation, the composite
    registered as the ticket's single owner and the native owner retained by
    one of that composite's children.
    """
    from .qwen_constructor import OperationBinding
    from .qwen_custody import CompositeOwner
    from .qwen_process import NativeOwner
    require(type(binding) is OperationBinding and type(composite) is CompositeOwner
            and type(native) is NativeOwner)
    op = binding.operation
    with _LOCK:
        admission = _ADMITTED.get(op['operation_id'])
    require(admission is not None and admission.binding is binding and not admission.closed
            and not admission.retired and admission.thread is threading.current_thread())
    require(composite.binding is binding and composite.registry.get(op['operation_id']) is composite
            and not composite.sealed and composite.claim is not None)
    require(binding.ticket.ever_registered == 1
            and sum(owner is composite for owner, _ in binding.lease._owners) == 1
            and len(binding.lease._owners) == 1)
    child = native.child
    require(child.parent is composite and any(item is child for item in composite.children)
            and native in child.native_owners and not child.launch_attempted)
    queued = composite.store.read(QUEUED)
    closed = composite.store.read(CLOSED)
    validate_closed(closed, op, queued)
    require(digest(queued) == admission.queued_sha256 and digest(closed) == admission.closed_sha256)
    composite.check_active()


def inspect_prepare_work(data_fd, data_dir, budget):
    """Aggregate prior-job check for every own-examples work folder (``ROOTS``),
    sharing the caller's budget.

    ``data_fd`` is the caller's held data root; its path must name the same
    directory. Each operation must be exactly queued, settled without a
    composite, or a complete settled constructor ledger, and its kind must be
    the folder's. Anything else refuses.
    """
    try:
        for name in ROOTS:
            _inspect_prepare_work(data_fd, data_dir, budget, name)
    except (KeyError, IndexError, AttributeError, RuntimeError, UnicodeError) as error:
        # Keep the shared guard's single refusal type for every malformed state.
        raise ValueError('invalid_qwen_admission') from error


def _inspect_prepare_work(data_fd, data_dir, budget, root_folder=ROOT_NAME):
    data = Path(os.path.realpath(data_dir))
    try:
        node = os.stat(root_folder, dir_fd=data_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    require(stat.S_ISDIR(node.st_mode))
    with HeldDirectory(data) as held:
        require(stamp(os.fstat(held.fd))[:2] == stamp(os.fstat(data_fd))[:2])
        with HeldDirectory(data / root_folder) as root:
            observed = os.fstat(root.fd)
            require(stamp(observed)[:2] == stamp(node)[:2] and observed.st_uid == os.getuid()
                    and stat.S_IMODE(observed.st_mode) == 0o700)
            names = []
            with os.scandir(root.fd) as entries:
                for entry in entries:
                    budget.entry()
                    names.append(entry.name)
            for name in sorted(names):
                require(_uuid(name))
                inspect_operation(root.path / name, budget, root_folder)
            current = sorted(os.listdir(root.fd))
            require(current == sorted(names))
            root.recheck()
            held.recheck()


def inspect_operation(path, budget, root_folder=ROOT_NAME):
    """One operation's recorded state: 'queued' or a settled outcome.

    The operation's kind must be the one whose work folder holds it."""
    from .qwen_ledger_io import LedgerFiles, read_ledger, decode
    path = Path(path)
    pinned = HeldDirectory(path)
    try:
        node = os.fstat(pinned.fd)
        require(node.st_uid == os.getuid() and stat.S_IMODE(node.st_mode) == 0o700)
        fd = os.open(OPERATION, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=pinned.fd)
        try:
            before = os.fstat(fd)
            require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1 and before.st_uid == os.getuid()
                    and stat.S_IMODE(before.st_mode) == 0o400 and 0 < before.st_size <= MAX_RECORD_BYTES)
            budget.consume(before.st_size, MAX_RECORD_BYTES)
            raw = os.pread(fd, MAX_RECORD_BYTES + 1, 0)
            require(len(raw) == before.st_size and stamp(os.fstat(fd)) == stamp(before))
            operation = validate_operation(decode(raw))
            require(canonical(operation) == raw and operation['operation_id'] == path.name
                    and root_name(operation) == root_folder)
            with LedgerFiles(path, operation) as files:
                names = files.names()
                wrappers = {}
                for name in sorted(names & WRAPPERS):
                    value = files.read(name)
                    budget.consume(len(canonical(value)), MAX_RECORD_BYTES)
                    wrappers[name] = value
                others = names - WRAPPERS - {OPERATION}
                state = validate_wrappers(wrappers, operation, composite=bool(others))
                if state != 'composite':
                    # read_ledger charges a composite ledger's names itself;
                    # each name is counted exactly once.
                    for _ in names:
                        budget.entry()
                if state == 'queued':
                    require(names == {OPERATION, QUEUED})
                elif state == 'settled_without_composite':
                    require(names == {OPERATION, QUEUED, CLOSED, NO_COMPOSITE})
                elif state == 'reconciled':
                    require(names == {OPERATION, QUEUED, CLOSED, RECONCILED})
                elif state == 'admission_closed':
                    # Closed admission without a composite or zero-owner
                    # receipt: an owner may have been registered. Refuse.
                    require(False)
                else:
                    read_ledger(path, operation, account=budget.consume, entry=budget.entry,
                                require_admission=True)
                require(files.names() == names)
                files.recheck()
            require(stamp(os.fstat(fd)) == stamp(before)
                    and stamp(os.stat(OPERATION, dir_fd=pinned.fd, follow_symlinks=False)) == stamp(before))
            pinned.recheck()
            return state
        finally:
            os.close(fd)
    finally:
        pinned.close()
