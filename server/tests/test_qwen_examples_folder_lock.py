"""One lab process per own-Qwen preparation folder (fix check B).

``_LIVE`` is per process, so the sweep used to treat another lab process's
queued operation as dead and could archive it, and reconcile could remove that
process's staging or temporary records. Now the job service holds an exclusive,
non-blocking lock on ``qwen-prepare-work.lock`` in the data folder for its whole
lifetime, and the sweep never archives a queued operation. Real second
processes hold the lock; nothing is spawned under a sandbox and nothing is
downloaded.
"""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from modellab.fine_tuning import qwen_archive as archive
from modellab.fine_tuning import qwen_jobs
from modellab.tuning import chat_ownership as co
from test_qwen_examples_archive import dead_queued, entries, run
from test_qwen_examples_jobs import examples, jobs, idle  # noqa: F401

TESTS = Path(__file__).resolve().parent
STAGING = '.staging-' + 'e' * 32


def debris(data_dir):
    """Crash debris reconcile would remove if it ran."""
    root = data_dir / 'qwen-prepare-work'
    root.mkdir(mode=0o700, exist_ok=True)
    (root / STAGING).mkdir(mode=0o700)
    return root / STAGING


class Other:
    """A real second process; ``script`` prints one line when ready, then waits."""
    def __init__(self, script, data_dir):
        self.process = subprocess.Popen(
            [sys.executable, '-c', textwrap.dedent(script), str(data_dir)], cwd=str(TESTS),
            env={**os.environ, 'PYTHONPATH': os.pathsep.join([str(TESTS), os.environ.get('PYTHONPATH', '')])},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.line = self.process.stdout.readline().strip()
        assert self.line, self.process.stderr.read()

    def stop(self):
        self.process.stdin.close()
        assert self.process.wait(30) == 0, self.process.stderr.read()


HOLD_LOCK = """
    import fcntl, os, sys
    fd = os.open(os.path.join(sys.argv[1], 'qwen-prepare-work.lock'), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print('held', flush=True)
    sys.stdin.read()
"""


def test_a_service_is_refused_while_another_process_holds_the_folder(examples):
    left = debris(examples.data_dir)
    other = Other(HOLD_LOCK, examples.data_dir)
    try:
        with pytest.raises(qwen_jobs.PreparationFolderBusy, match='Another Model lab process'):
            jobs(examples)
        # Refused before reconciliation: the other process's debris is untouched.
        assert left.is_dir()
    finally:
        other.stop()
    service = jobs(examples)
    assert not left.exists()
    service.close(timeout=1)


def test_a_second_service_in_this_process_is_refused_until_the_first_closes(examples):
    first = jobs(examples)
    left = debris(examples.data_dir)
    with pytest.raises(qwen_jobs.PreparationFolderBusy):
        jobs(examples)
    assert left.is_dir()
    job = run(first, examples)
    assert job.status()['state'] == 'failed'
    first.close(timeout=1)
    with pytest.raises(ValueError):
        run(first, examples)
    second = jobs(examples)
    assert not left.exists()
    second.close(timeout=1)
    idle(examples)


def test_a_replaced_lock_file_stops_admission(examples):
    service = jobs(examples)
    lock = examples.data_dir / 'qwen-prepare-work.lock'
    lock.unlink()
    lock.write_bytes(b'')
    left = debris(examples.data_dir)
    assert service.reconcile() is None
    assert left.is_dir()
    with pytest.raises(qwen_jobs.PreparationFolderBusy):
        run(service, examples)
    service.close(timeout=1)


def test_a_queued_operation_is_never_swept(examples, monkeypatch):
    service = jobs(examples)
    dead = dead_queued(service, examples)
    assert dead not in qwen_jobs.live_operations()
    assert archive.sweep(examples.data_dir, live=frozenset()) == []
    job = run(service, examples)
    assert (examples.data_dir / 'qwen-prepare-work' / dead).is_dir()
    assert (examples.data_dir / 'qwen-prepare-archive' / job.operation_id).is_dir()
    # Queued is a permitted no-owner state: the guard still walks it and passes.
    assert entries(examples.data_dir, monkeypatch) > 0
    service.close(timeout=1)
    idle(examples)


QUEUED_ELSEWHERE = """
    import sys
    from pathlib import Path
    from uuid import uuid4
    from modellab.events import EventBus
    from modellab.fine_tuning.qwen_contracts import ImportRequest, canonical
    from modellab.fine_tuning.qwen_data import ExamplesService
    from modellab.training.runs import RunStore
    from modellab.training.worker import TrainingWorker
    from test_qwen_examples_archive import dead_queued
    from test_qwen_examples_constructor_binding import source_rows
    from test_qwen_examples_jobs import jobs
    data = Path(sys.argv[1])
    worker = TrainingWorker(data, EventBus(), RunStore(data))
    examples = ExamplesService(worker)
    examples.info = examples.import_bytes(b'\\n'.join(canonical(r) for r in source_rows()),
        ImportRequest(display_name='Other', reviewed=True, confirm_private=True, operation_id=str(uuid4())))
    service = jobs(examples)
    print(dead_queued(service, examples), flush=True)
    sys.stdin.read()
    service.close(timeout=1)
    worker.shutdown(timeout=0.01)
"""


def test_another_process_queued_operation_stays_where_this_guard_sees_it(examples, monkeypatch):
    other = Other(QUEUED_ELSEWHERE, examples.data_dir)
    try:
        queued = other.line
        path = examples.data_dir / 'qwen-prepare-work' / queued
        assert path.is_dir()
        with pytest.raises(qwen_jobs.PreparationFolderBusy):
            jobs(examples)
        assert archive.sweep(examples.data_dir, live=frozenset()) == []
        assert path.is_dir() and not (examples.data_dir / 'qwen-prepare-archive' / queued).exists()
        assert entries(examples.data_dir, monkeypatch) > 0
    finally:
        other.stop()
