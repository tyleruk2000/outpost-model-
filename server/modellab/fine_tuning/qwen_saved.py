"""Saved own-example Qwen training runs: the record and the adapter saves.

The training body stages its record (``qwen_store.TRAINING``) before the
composite terminal names the record's revision; only that join reports the run
completed. The saves stay where the child wrote them: the job service moves the
settled operation to ``qwen-train-archive`` and empties the staged copies of
the inputs and the weights, keeping each child's ``output`` folder.

``read_save`` reads one save through held folders and checks its SHA-256
against the record. ``reopen`` then reads the file again on its own, as another
program would: the safetensors header, the manifest the child wrote (kind,
step, the run's identity) and the adapter tensor inventory. It does not run the
model; the held-back comparison is what runs the saved adapter.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from .gpt2_assets import HeldDirectory
from . import qwen_store
from .qwen_contracts import canonical, digest

SAVES = ('0', '1', '4', '8', '12')
MAX_STATE_BYTES = 16 * 1024 * 1024
ADAPTER_TENSORS = 112
ADAPTER_ELEMENTS = 1146880


def _require(condition, code='invalid_qwen_saved_run'):
    if not condition:
        raise ValueError(code)


def stage(data_dir, operation, record, check=lambda: None):
    record = dict(record)
    record['revision'] = digest({k: v for k, v in record.items() if k != 'revision'})
    return qwen_store.stage(data_dir, operation, record, check, store=qwen_store.TRAINING)


def read_run(data_dir, operation_id, check=lambda: None):
    return qwen_store.read_joined(data_dir, operation_id, check, store=qwen_store.TRAINING)


def list_runs(data_dir, check=lambda: None):
    return qwen_store.list_staged(data_dir, check, store=qwen_store.TRAINING)


def _output_folder(data_dir, operation_id, child):
    found = []
    for name in qwen_store.TRAINING.ledgers:
        path = Path(data_dir) / name / operation_id / child / 'output'
        try:
            node = os.lstat(path)
        except FileNotFoundError:
            continue
        _require(stat.S_ISDIR(node.st_mode) and node.st_uid == os.getuid())
        found.append(path)
    _require(len(found) == 1, 'saved_adapter_missing')
    return found[0]


def read_save(data_dir, operation_id, step, check=lambda: None):
    """(record, bytes) of one completed run's save, checked against the record."""
    joined = read_run(data_dir, operation_id, check)
    _require(joined.state == 'completed', 'run_not_completed')
    record = joined.record
    _require(type(step) is str and step in record['saves'], 'save_missing')
    expected = record['saves'][step]
    _require(re.fullmatch('qwen-worker-[0-9a-f]{32}', record['child']) is not None)
    with HeldDirectory(_output_folder(data_dir, operation_id, record['child'])) as folder:
        name = f'step-{step}.safetensors'
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder.fd)
        try:
            node = os.fstat(fd)
            _require(stat.S_ISREG(node.st_mode) and node.st_nlink == 1 and node.st_size == expected['bytes']
                     and node.st_size <= MAX_STATE_BYTES)
            raw = os.pread(fd, node.st_size + 1, 0)
        finally:
            os.close(fd)
        folder.recheck()
    _require(len(raw) == expected['bytes'] and hashlib.sha256(raw).hexdigest() == expected['sha256'], 'save_changed')
    return record, raw


def reopen(raw, record, step):
    """Read a save again from its bytes alone; returns what it holds."""
    _require(type(raw) is bytes and 8 < len(raw) <= MAX_STATE_BYTES)
    size = int.from_bytes(raw[:8], 'little')
    _require(0 < size <= 262144 and size + 8 < len(raw))
    header = json.loads(raw[8:8 + size].decode('utf-8'))
    metadata = header.pop('__metadata__')
    manifest = json.loads(metadata['manifest'])
    _require(manifest['kind'] == 'qwen_examples' and manifest['step'] == int(step)
             and canonical(manifest['identity']) == canonical(record['identity']), 'save_identity_changed')
    adapters = {k: v for k, v in header.items() if k.startswith('adapter.')}
    _require(len(adapters) == ADAPTER_TENSORS and all(v['dtype'] == 'F32' for v in adapters.values()))
    elements = sum(math.prod(v['shape']) for v in adapters.values())
    _require(elements == ADAPTER_ELEMENTS)
    moments = sum(1 for k in header if k.startswith('adam.'))
    _require(moments == (0 if step == '0' else 3 * ADAPTER_TENSORS))
    cursor = 0
    for start, end in sorted(tuple(v['data_offsets']) for v in header.values()):
        _require(start == cursor and end > start)
        cursor = end
    _require(cursor == len(raw) - 8 - size)
    return dict(step=int(step), adapter_tensors=len(adapters), adapter_elements=elements,
                optimiser_tensors=moments, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
