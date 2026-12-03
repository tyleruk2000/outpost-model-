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
from contextlib import contextmanager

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


def _receipt(job, remaining):
    with _opened(job, 'supervisor.json', directory=False) as fd:
        size = os.fstat(fd).st_size
        if size > min(MAX_RECEIPT_BYTES, remaining):
            raise ValueError('Receipt exceeds inspection bound')
        data = bytearray()
        while len(data) <= size:
            block = os.read(fd, min(65536, size + 1 - len(data)))
            if not block:
                break
            data.extend(block)
        if len(data) != size:
            raise ValueError('Receipt size changed')
        value = json.loads(data, object_pairs_hook=_unique_object)
        if (not isinstance(value, dict) or value.get('child_exit_confirmed') is not True
                or type(value.get('return_code')) is not int):
            raise ValueError('No confirmed child exit')
        return size


def assert_jobs_settled(data_dir):
    """Refuse unresolved child ownership without starting or signalling processes.

    Missing jobs roots and checked terminal receipts (including failed exits) are
    settled. This is evidence for managed jobs only, not global process absence.
    """
    try:
        # The caller owns the physical data root; allow OS /tmp and /var aliases.
        with _opened(None, os.fspath(data_dir), directory=True) as data:
            try:
                os.stat('chat-tuning-jobs', dir_fd=data, follow_symlinks=False)
            except FileNotFoundError:
                return
            with _opened(data, 'chat-tuning-jobs', directory=True) as root:
                total = 0
                count = 0
                with os.scandir(root) as entries:
                    for entry in entries:
                        count += 1
                        if count > MAX_ENTRIES:
                            raise ValueError('Too many managed entries')
                        if entry.name == 'outside-sentinel':
                            with _opened(root, entry.name, directory=False):
                                pass
                        elif _JOB.fullmatch(entry.name):
                            with _opened(root, entry.name, directory=True) as job:
                                total += _receipt(job, MAX_TOTAL_BYTES - total)
                        else:
                            raise ValueError('Unexpected managed entry')
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise LabError(
            'chat_ownership_unresolved',
            'A chat training job has no verified record that its child process ended.',
            'No files were deleted. Let active work finish. An interrupted app may leave '
            'ownership unresolved even after its child exits; this check cannot recover it '
            'automatically. Keep the job files for inspection.',
            status=409,
        ) from error
