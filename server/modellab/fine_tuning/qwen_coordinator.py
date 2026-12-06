"""Own-Qwen preparation roles: staging and one guarded tokeniser child per role.

``run_role`` is the per-role step a preparation body uses inside the registered
composite: allocate the role's child, stage only that role's rows and the eight
original tokeniser files (never ``model.safetensors``) into the child's own
folder, start the sandboxed child, validate its output, and settle the child's
custody before returning. ``preparation_record`` joins both roles' outcomes
into the private preparation record in memory.

Not here (the staged preparation store, 3b5): publishing that record, the
completed-terminal join that makes it available, and the body that sequences
the two roles with that store. Nothing in this module is reachable from the app.
"""
import hashlib
import os
from pathlib import Path
import threading

from .gpt2_assets import HeldDirectory
from .qwen_contracts import canonical, digest
from .qwen_custody import CleanupUnconfirmed
from .qwen_files import TOKENISER_FILES

WAIT_SECONDS = 0.25


def _require(condition):
    if not condition:
        raise ValueError('invalid_qwen_preparation_role')


def role_input(examples, operation, role):
    """This role's rows and receipt from the live reader, joined to the operation."""
    from .qwen_preparation import partition_inputs
    examples.recheck()
    group = 'train' if role == 'prepare-train' else 'heldout'
    rows = partition_inputs(examples.document.rows)[group]
    info = examples.info
    raw = canonical(rows)
    receipt = dict(version=1, operation_id=operation['operation_id'], group=group,
                   examples_revision=info.revision, permission_revision=info.permission_revision,
                   effective_private=info.effective_private, input_sha256=digest(rows), input_bytes=len(raw),
                   rows=[dict(id=row['id'], split=row['split'], source_sha256=digest(row)) for row in rows])
    expected = operation['inputs'][role]
    _require(expected['input_sha256'] == digest(rows) and expected['input_receipt_sha256'] == digest(receipt))
    examples.recheck()
    return receipt, raw


def _write(folder, name, raw):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder.fd)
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


def stage_role(child, examples, asset, staged_inputs=None):
    """Create input/, output/ and model/ in the child's own folder only.

    The model files (the tokeniser files; for the training role also the
    weights) are copied from the checked asset receipt's held handles and must
    match the fixed manifest's sizes and digests exactly. ``staged_inputs`` is
    the training role's ``{name: bytes}`` (receipt, rows, identity), already
    checked against the operation by the caller; preparation derives its own.
    """
    from .qwen_files import role_files
    from modellab.tuning.chat_assets import AssetReceipt, MANIFEST, BLOCK
    _require(type(asset) is AssetReceipt and child.initialised and child.binding_durable
             and not child.launch_attempted and not child.files and child.folder is not None)
    parent = child.parent
    parent.check_active()
    names, model_names = role_files(child.role)
    if staged_inputs is None:
        _require(child.role in ('prepare-train', 'prepare-heldout'))
        receipt, raw = role_input(examples, parent.operation, child.role)
        staged_inputs = {'receipt.json': canonical(receipt), 'rows.json': raw}
    _require(type(staged_inputs) is dict and set(staged_inputs) == set(names)
             and all(type(v) is bytes for v in staged_inputs.values()))
    folder = child.folder
    folder.recheck()
    for name in ('input', 'output', 'model'):
        os.mkdir(name, 0o700, dir_fd=folder.fd)
    os.fsync(folder.fd)
    with HeldDirectory(Path(folder.path) / 'input') as inbox:
        for name in sorted(staged_inputs):
            _write(inbox, name, staged_inputs[name])
        os.fsync(inbox.fd)
    with HeldDirectory(Path(folder.path) / 'model') as model:
        for name in sorted(model_names):
            parent.check_active()
            expected = MANIFEST['files'][name]
            handle = asset.files[name]
            _require(handle.size == expected['bytes'])
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=model.fd)
            try:
                hasher = hashlib.sha256()
                with handle.open() as stream:
                    left = handle.size
                    while left:
                        block = stream.read(min(BLOCK, left))
                        _require(block)
                        hasher.update(block)
                        view = memoryview(block)
                        while view:
                            view = view[os.write(fd, view):]
                        left -= len(block)
                    _require(not stream.read(1))
                _require(hasher.hexdigest() == expected['sha256'])
                os.fchmod(fd, 0o400)
                os.fsync(fd)
            finally:
                os.close(fd)
        os.fsync(model.fd)
        _require(set(os.listdir(model.fd)) == set(model_names))
    folder.recheck()
    parent.check_active()


def settle_child(child, *, wait=WAIT_SECONDS):
    """Drive one child's custody to its durable terminal, launched or not.

    While the supervisor still waits for exit, watchdog or lock confirmation,
    keep waiting: the thread keeps every owned reference meanwhile. Sticky
    failures raise and leave the child retained.
    """
    if child.settled():
        return
    if not child.launch_attempted:
        child.finish_without_launch()
        return
    natives = child.native_owners
    if len(natives) != 1:
        raise CleanupUnconfirmed(child.parent)
    native = natives[0]
    pause = threading.Event()
    while True:
        try:
            native.finish_after_launch()
            break
        except CleanupUnconfirmed:
            if native.cleanup_failed:
                raise
            pause.wait(wait)
    child.finish_after_exit()


def run_role(composite, role, examples, asset, execution_factory, *, staged_inputs=None, observe=None):
    """One role, start to settled terminal. Returns the validated outcomes.

    ``execution_factory(binding)`` issues this role's own checked execution.
    ``observe`` (training only) gets each update's evidence and answers
    whether the person asked to stop. The child is always settled before this
    returns or raises.
    """
    from .qwen_process import open_preparation
    child = composite.begin_child(role)
    outcomes = execution = None
    failure = None
    try:
        stage_role(child, examples, asset, staged_inputs)
        files = child.prepare_files()
        execution = execution_factory(composite.binding)
        native = open_preparation(child, execution, files)
        native.observe = observe
        outcomes = native.run()
    except BaseException as error:
        failure = error
        # A checked execution that no native owner took over is closed here;
        # otherwise its owner closes it as part of the child's teardown.
        if execution is not None and not any(n.execution is execution for n in child.native_owners):
            execution.close()
    settle_child(child)
    if failure is not None:
        raise failure
    _require(child.successful and type(outcomes) is (list if role.startswith('prepare') else dict))
    return outcomes


def preparation_record(examples, operation, outcomes):
    """Join both roles' outcomes into the private preparation record, in memory.

    Uses the accepted pure builder: original row order, every omission kept,
    exact byte/label checks for every admitted row. Publication is 3b5's.
    """
    from .qwen_preparation import FIXED_IDENTITY, build_preparation
    examples.recheck()
    info = examples.info
    identity = dict(FIXED_IDENTITY, examples_revision=info.revision, permission_revision=info.permission_revision,
                    split_revision=info.split_revision, order_revision=info.order_revision,
                    guard_revision=operation['guard_revision'], source_revision=operation['source_revision'],
                    effective_private=info.effective_private)
    record = build_preparation(list(examples.document.rows), outcomes, identity)
    examples.recheck()
    return record
