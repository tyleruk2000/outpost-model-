"""The chat export's source lock (runtime/chat_export/source-hashes.json).

Names each program the export may start (merge, convert, the file and reference
checks, the guard that fences them, and the reference reader's C source) and the
pinned toolchain record, with each file's SHA-256. ``checked_sources`` is called
before an export child starts: a changed, missing or linked file, or a lock entry
outside the export's own folders, refuses. The identity is the digest of the lock.
"""
import hashlib
import json
from pathlib import Path

from modellab.tuning.chat_lesson_contract import digest

ALLOWED = ('examples/standard_tools/chat_export/', 'runtime/chat_export/')
MAX_FILE_BYTES = 2 * 1024 * 1024


def identity(lock):
    return digest(lock)


def checked_sources(root):
    root = Path(root)
    lock = json.loads((root / 'runtime/chat_export/source-hashes.json').read_bytes())
    if type(lock) is not dict or not 1 <= len(lock) <= 64:
        raise ValueError('invalid export source inventory')
    for relative, sha in lock.items():
        parts = Path(relative).parts
        if (type(relative) is not str or not relative.startswith(ALLOWED) or '..' in parts
                or Path(relative).is_absolute() or type(sha) is not str or len(sha) != 64):
            raise ValueError('invalid export source inventory')
        path = root / relative
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError('export source changed')
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError('export source changed')
    return identity(lock)
