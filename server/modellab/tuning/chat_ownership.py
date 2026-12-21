"""Conservative evidence of completed managed children, never orphan recovery.

Call under the host's operation exclusion and again at the deletion barrier.
This passive check does not prevent a concurrent launcher: the caller must do so.
Incomplete prelaunch debris deliberately remains unresolved, even if no process
can be seen. Only the existing supervisor's terminal receipt establishes exit.
"""
import json
import os
import re
import stat
from contextlib import contextmanager, ExitStack

from modellab.errors import LabError

MAX_ENTRIES = 4096
MAX_RECEIPT_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
_JOB = re.compile(r'(?:worker|probe|base|tuned)-[A-Za-z0-9_-]+\Z')
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _identity(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


@contextmanager
def _opened(parent, name, *, directory):
    before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(before.st_mode):
        raise ValueError('Unexpected file type')
    fd = os.open(name, _DIR_FLAGS if directory else _FILE_FLAGS, dir_fd=parent)
    try:
        if _identity(before) != _identity(os.fstat(fd)):
            raise ValueError('Entry changed while opening')
        yield fd
        if (_identity(before) != _identity(os.fstat(fd))
                or _identity(before) != _identity(os.stat(name, dir_fd=parent, follow_symlinks=False))):
            raise ValueError('Entry changed while checking')
    finally:
        os.close(fd)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate receipt field')
        result[key] = value
    return result


class _Budget:
    def __init__(self):
        self.entries = 0
        self.bytes = 0

    def entry(self):
        self.entries += 1
        if self.entries > MAX_ENTRIES:
            raise ValueError('Too many managed entries')

    def consume(self, size, limit):
        if size < 0 or size > limit or self.bytes + size > MAX_TOTAL_BYTES:
            raise ValueError('Managed metadata exceeds inspection bound')
        self.bytes += size


def _read_json(parent, name, limit, budget):
    with _opened(parent, name, directory=False) as fd:
        size = os.fstat(fd).st_size
        budget.consume(size, limit)
        data = bytearray()
        while len(data) <= size:
            block = os.read(fd, min(65536, size + 1 - len(data)))
            if not block:
                break
            data.extend(block)
        if len(data) != size:
            raise ValueError('Receipt size changed')
        return json.loads(data, object_pairs_hook=_unique_object,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite metadata')))


def _confirmed_receipt(value):
    if (not isinstance(value, dict) or value.get('child_exit_confirmed') is not True
            or type(value.get('return_code')) is not int):
        raise ValueError('No confirmed child exit')


def _receipt(job, budget):
    _confirmed_receipt(_read_json(job, 'supervisor.json', MAX_RECEIPT_BYTES, budget))


def _entries(folder, budget):
    with os.scandir(folder) as entries:
        for entry in entries:
            budget.entry()
            yield entry.name


def _present(data, name):
    try:
        os.stat(name, dir_fd=data, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


def _chat_jobs(data, budget):
    if not _present(data, 'chat-tuning-jobs'):
        return
    with _opened(data, 'chat-tuning-jobs', directory=True) as root:
        for name in _entries(root, budget):
            if name == 'outside-sentinel':
                with _opened(root, name, directory=False):
                    pass
            elif _JOB.fullmatch(name):
                with _opened(root, name, directory=True) as job:
                    _receipt(job, budget)
            else:
                raise ValueError('Unexpected managed entry')


MAX_JOB_METADATA_BYTES = 65536
_GPT2_JOB = re.compile(r'gpt2-worker-[0-9a-f]{32}\Z')
_GPT2_AUXILIARY = re.compile(r'(?:\.(?:job|run)_[0-9a-f]{32}|outside-sentinel-gpt2-worker-[0-9a-f]{32})\Z')


def validate_gpt2_run_record(value, name):
    """Validate a run attempt identity without claiming its child has settled."""
    from uuid import UUID
    if str(UUID(name)) != name:
        raise ValueError('Unexpected operation directory')
    if (not isinstance(value, dict)
            or set(value) != {'version','kind','run_id','lineage_revision','operation_id','phase'}
            or type(value['version']) is not int or value['version'] != 1 or value['kind'] != 'train'
            or value['operation_id'] != name or not isinstance(value['phase'], str) or value['phase'] not in {'queued','running','settled','interrupted'}
            or not isinstance(value['run_id'],str) or not re.fullmatch('[0-9a-f]{12}',value['run_id'])
            or not isinstance(value['lineage_revision'],str) or not re.fullmatch('[0-9a-f]{64}',value['lineage_revision'])):
        raise ValueError('Invalid run-owned operation identity')


def _gpt2_run_operation(operation, name, budget):
    with _opened(operation, 'run.json', directory=False), ExitStack() as proofs:
        value = _read_json(operation, 'run.json', MAX_JOB_METADATA_BYTES, budget)
        validate_gpt2_run_record(value, name)
        from modellab.fine_tuning.gpt2_run_no_native import NAME,MAX_BYTES,validate_run
        no_native=None
        children = 0
        from modellab.fine_tuning.gpt2_constructor import NAME as CONSTRUCTOR,MAX_BYTES as CONSTRUCTOR_BYTES,validate_ledger
        claimed=False
        constructor_records={};child_records={}
        for entry in _entries(operation,budget):
            if entry == 'run.json':
                continue
            if entry == NAME:
                held=proofs.enter_context(_opened(operation,NAME,directory=False))
                if os.fstat(held).st_nlink!=1:raise ValueError('No-native receipt must be single-link')
                no_native=_read_json(operation,NAME,MAX_BYTES,budget)
                validate_run(no_native,value)
                continue
            if CONSTRUCTOR.fullmatch(entry):
                claimed=True
                held=proofs.enter_context(_opened(operation,entry,directory=False))
                if os.fstat(held).st_nlink!=1:raise ValueError('Constructor receipt must be single-link')
                constructor_records[entry]=_read_json(operation,entry,CONSTRUCTOR_BYTES,budget)
                continue
            if _GPT2_JOB.fullmatch(entry):
                with _opened(operation, entry, directory=True) as child:
                    node=os.fstat(child)
                    present=_present(child,'supervisor.json')
                    receipt=_read_json(child,'supervisor.json',MAX_RECEIPT_BYTES,budget) if present else None
                    if present and not isinstance(receipt,dict):raise ValueError('Malformed supervisor receipt')
                    child_records[entry]=(dict(name=entry,device=node.st_dev,inode=node.st_ino),receipt)
                children += 1
            elif _GPT2_AUXILIARY.fullmatch(entry):
                with _opened(operation, entry, directory=False) as fd:
                    budget.consume(os.fstat(fd).st_size, MAX_JOB_METADATA_BYTES)
            else:
                raise ValueError('Unexpected run-owned operation entry')
        if no_native is not None and (children or claimed):raise ValueError('No-native evidence contradicts child ownership')
        if claimed:validate_ledger(constructor_records,child_records,value,'run')
        else:
            for _,receipt in child_records.values():_confirmed_receipt(receipt)
        if not claimed and not children and no_native is None and value['phase'] != 'queued':
            raise ValueError('No confirmed run-owned native teardown')


def _gpt2_operation(root, name, budget):
    from uuid import UUID
    from modellab.fine_tuning import gpt2_contracts as c

    if str(UUID(name)) != name:
        raise ValueError('Unexpected operation directory')
    with _opened(root, name, directory=True) as operation:
        if _present(operation, 'run.json'):
            if _present(operation, 'job.json'):
                raise ValueError('Ambiguous product operation records')
            _gpt2_run_operation(operation, name, budget)
            return
    with (_opened(root, name, directory=True) as operation,
          _opened(operation, 'job.json', directory=False), ExitStack() as proofs):
        # Keep the operation record anchored until all nested children are checked.
        value = _read_json(operation, 'job.json', MAX_JOB_METADATA_BYTES, budget)
        if not isinstance(value, dict) or set(value) != {'info', 'request', 'source_id', 'effective_private'}:
            raise ValueError('Unexpected operation metadata')
        info = c.JobInfo.model_validate(value['info'])
        request_type = {'scan': c.ScanRequest, 'admit': c.AdmissionRequest, 'prepare': c.PrepareRequest, 'compare': c.CompareRequest}.get(info.kind)
        if request_type is None:
            raise ValueError('Unsupported operation kind')
        request = request_type.model_validate(value['request'])
        if (info.operation_id != name or request.operation_id != name
                or not isinstance(value['source_id'], str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,127}', value['source_id'])
                or (info.kind in {'scan','admit'} and request.source_id != value['source_id'])
                or type(value['effective_private']) is not bool):
            raise ValueError('Operation identity differs')
        from modellab.fine_tuning.gpt2_no_native import NAME,MAX_BYTES,validate
        no_native=None
        children = 0
        from modellab.fine_tuning.gpt2_constructor import NAME as CONSTRUCTOR,MAX_BYTES as CONSTRUCTOR_BYTES,validate_ledger
        claimed=False
        constructor_records={};child_records={}
        for entry in _entries(operation,budget):
            if entry == 'job.json':
                continue
            if entry == NAME:
                held=proofs.enter_context(_opened(operation,NAME,directory=False))
                if os.fstat(held).st_nlink!=1:raise ValueError('No-native receipt must be single-link')
                no_native=_read_json(operation,NAME,MAX_BYTES,budget)
                validate(no_native,value)
                continue
            if CONSTRUCTOR.fullmatch(entry):
                claimed=True
                held=proofs.enter_context(_opened(operation,entry,directory=False))
                if os.fstat(held).st_nlink!=1:raise ValueError('Constructor receipt must be single-link')
                constructor_records[entry]=_read_json(operation,entry,CONSTRUCTOR_BYTES,budget)
                continue
            if _GPT2_JOB.fullmatch(entry):
                with _opened(operation, entry, directory=True) as job:
                    node=os.fstat(job)
                    present=_present(job,'supervisor.json')
                    receipt=_read_json(job,'supervisor.json',MAX_RECEIPT_BYTES,budget) if present else None
                    if present and not isinstance(receipt,dict):raise ValueError('Malformed supervisor receipt')
                    child_records[entry]=(dict(name=entry,device=node.st_dev,inode=node.st_ino),receipt)
                children += 1
            elif _GPT2_AUXILIARY.fullmatch(entry):
                with _opened(operation, entry, directory=False) as fd:
                    budget.consume(os.fstat(fd).st_size, MAX_JOB_METADATA_BYTES)
            else:
                raise ValueError('Unexpected operation entry')
        # Scans never spawn. A queued operation has not acquired its scheduler
        # lease or entered running; every actual child still requires a receipt.
        # Other no-child states lack affirmative evidence of native teardown.
        if no_native is not None and (children or claimed):raise ValueError('No-native evidence contradicts child ownership')
        if claimed:validate_ledger(constructor_records,child_records,value,'job')
        else:
            for _,receipt in child_records.values():_confirmed_receipt(receipt)
        if not claimed and not children and no_native is None and info.kind != 'scan' and info.status != 'queued':
            raise ValueError('No confirmed native operation teardown')


def _gpt2_jobs(data, budget):
    if not _present(data, 'gpt2-work'):
        return
    with _opened(data, 'gpt2-work', directory=True) as root:
        for name in _entries(root, budget):
            _gpt2_operation(root, name, budget)


def _qwen_prepare_jobs(data, data_dir, budget):
    from modellab.fine_tuning.qwen_admission import ROOTS, inspect_prepare_work
    if not any(_present(data, name) for name in ROOTS):
        return
    # Preparation, own-examples training and held-back evaluation folders.
    inspect_prepare_work(data, data_dir, budget)


_EXPORT_JOB = re.compile(r'export-[0-9a-f]{32}\Z')


def _export_jobs(data, budget):
    """Chat model export children (merge, convert, reference check).

    The job folder is made before the child starts, so a folder with no
    confirmed supervisor receipt may still hold a running child: refuse.
    """
    if not _present(data, 'chat-export-jobs'):
        return
    with _opened(data, 'chat-export-jobs', directory=True) as root:
        for name in _entries(root, budget):
            if not _EXPORT_JOB.fullmatch(name):
                raise ValueError('Unexpected managed entry')
            with _opened(root, name, directory=True) as job:
                _receipt(job, budget)


def assert_jobs_settled(data_dir):
    """Check every managed layout, under caller-held launch/reset exclusion.

    This proves recorded child exit, not global process absence or recovery.
    A checked queued GPT-2 or own-Qwen record precedes launch; a checked scan has
    no native work. Neither exemption can hide an actual child without a
    terminal receipt. All layouts share one inspection budget.
    """
    try:
        # The caller owns the physical data root; allow OS /tmp and /var aliases.
        with _opened(None, os.fspath(data_dir), directory=True) as data:
            budget = _Budget()
            _chat_jobs(data, budget)
            _gpt2_jobs(data, budget)
            _qwen_prepare_jobs(data, data_dir, budget)
            _export_jobs(data, budget)
            from modellab.hub_lesson.jobs import inspect_jobs  # the Hub lesson's run folders
            inspect_jobs(data, budget)
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise LabError(
            'chat_ownership_unresolved',
            'A managed model job has no verified record that its child process ended.',
            'No files were deleted. Let active work finish. An interrupted app may leave '
            'ownership unresolved even after its child exits; this check cannot recover it '
            'automatically. Keep the job files for inspection.',
            status=409,
        ) from error
