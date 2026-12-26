"""Settled own-Qwen preparations move out of the prior-job guard's walk (review M2).

Real TrainingWorker, ExamplesService, tickets, heavy leases and job threads on
temporary folders; bodies exercise no-launch custody only. Nothing is spawned.
"""
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_archive as archive
from modellab.fine_tuning import qwen_jobs
from modellab.fine_tuning.qwen_ledger_io import read_ledger
from modellab.tuning import chat_ownership as co
from test_qwen_examples_jobs import examples, jobs, no_launch_body, submit, idle  # noqa: F401


def entries(data_dir, monkeypatch):
    seen = {}
    real = co._Budget
    class Counting(real):
        def __init__(self):
            super().__init__()
            seen['budget'] = self
    monkeypatch.setattr(co, '_Budget', Counting)
    co.assert_jobs_settled(data_dir)
    monkeypatch.setattr(co, '_Budget', real)
    return seen['budget'].entries


def run(service, examples):
    job = submit(service, examples)
    assert job.done.wait(10) and not job.retained
    return job


def operation_of(path):
    return json.loads((Path(path) / 'operation.json').read_bytes())


def test_settled_preparations_leave_the_guard_budget_flat(examples, monkeypatch):
    service = jobs(examples)
    counts = []
    for _ in range(4):
        job = run(service, examples)
        assert job.status()['state'] == 'failed'
        counts.append(entries(examples.data_dir, monkeypatch))
        work = examples.data_dir / 'qwen-prepare-work'
        assert job.operation_id not in os.listdir(work)
        kept = examples.data_dir / 'qwen-prepare-archive' / job.operation_id
        assert {'operation.json', 'queued.json', 'admission-closed.json', 'composite.json',
                'composite-terminal.json', 'prepare-train-terminal.json'} <= set(os.listdir(kept))
        # The archive keeps enough to audit: the ledger still validates there.
        result = read_ledger(kept, operation_of(kept), require_admission=True)
        assert result['outcome'] == 'failed' and result['roles_settled'] == 1
    assert counts == [0, 0, 0, 0]
    idle(examples)
    service.close(timeout=1)


def test_zero_owner_receipt_is_archived_too(examples, monkeypatch):
    service = jobs(examples)
    def refuse(*args):
        raise ValueError('refused before registration')
    monkeypatch.setattr(qwen_jobs, 'create_owner', refuse)
    job = run(service, examples)
    kept = examples.data_dir / 'qwen-prepare-archive' / job.operation_id
    assert set(os.listdir(kept)) == {'operation.json', 'queued.json', 'admission-closed.json',
                                     'no-composite-terminal.json'}
    assert entries(examples.data_dir, monkeypatch) == 0
    idle(examples)


def test_guard_counts_each_operation_entry_once(examples, monkeypatch):
    """Review M2: inspection charged every ledger name twice."""
    service = jobs(examples)
    monkeypatch.setattr(archive, 'archive_operation', lambda *a, **k: None)
    monkeypatch.setattr(archive, 'sweep', lambda *a, **k: None)
    job = run(service, examples)
    path = examples.data_dir / 'qwen-prepare-work' / job.operation_id
    names = os.listdir(path)
    child = [n for n in names if n.startswith('qwen-worker-')]
    assert len(child) == 1
    # One for the operation folder, one per ledger name, one per child entry.
    expected = 1 + len(names) + len(os.listdir(path / child[0]))
    assert entries(examples.data_dir, monkeypatch) == expected
    idle(examples)


def dead_queued(service, examples):
    """A published queued operation whose thread never started."""
    def refuse_start(thread, *, host):
        raise RuntimeError('host refused')
    original = qwen_jobs.catalogue_owner.start_thread
    qwen_jobs.catalogue_owner.start_thread = refuse_start
    try:
        operation_id = str(uuid4())
        with pytest.raises(RuntimeError):
            submit(service, examples, operation_id)
    finally:
        qwen_jobs.catalogue_owner.start_thread = original
    return operation_id


def test_archive_moves_queued_only_when_asked(examples):
    service = jobs(examples)
    operation_id = dead_queued(service, examples)
    path = examples.data_dir / 'qwen-prepare-work' / operation_id
    with pytest.raises(ValueError):
        archive.archive_operation(examples.data_dir, operation_id)
    assert path.is_dir()
    assert archive.archive_operation(examples.data_dir, operation_id, allow_queued=True) == 'queued'
    assert not path.exists()


def test_failed_post_move_check_puts_the_operation_back(examples, monkeypatch):
    service = jobs(examples)
    monkeypatch.setattr(archive, 'archive_operation', lambda *a, **k: None)
    monkeypatch.setattr(archive, 'sweep', lambda *a, **k: None)
    job = run(service, examples)
    monkeypatch.undo()
    real = admission.inspect_operation
    calls = []
    def second_differs(path, budget, *root):
        calls.append(Path(path).parent.name)
        state = real(path, budget, *root)
        if Path(path).parent.name == archive.ARCHIVE_NAME:
            raise ValueError('changed while moving')
        return state
    monkeypatch.setattr(admission, 'inspect_operation', second_differs)
    with pytest.raises(ValueError):
        archive.archive_operation(examples.data_dir, job.operation_id)
    assert calls[-1] == archive.ARCHIVE_NAME
    assert (examples.data_dir / 'qwen-prepare-work' / job.operation_id).is_dir()
    assert not (examples.data_dir / 'qwen-prepare-archive' / job.operation_id).exists()
    monkeypatch.undo()
    co.assert_jobs_settled(examples.data_dir)


def test_crash_before_the_move_leaves_a_settled_record_the_next_job_archives(examples, monkeypatch):
    """A crash at any step before the rename leaves the operation settled in place."""
    service = jobs(examples)
    monkeypatch.setattr(archive, 'archive_operation', lambda *a, **k: None)
    monkeypatch.setattr(archive, 'sweep', lambda *a, **k: None)
    first = run(service, examples)
    monkeypatch.undo()
    co.assert_jobs_settled(examples.data_dir)
    assert (examples.data_dir / 'qwen-prepare-work' / first.operation_id).is_dir()
    second = run(service, examples)
    # The next job's sweep, under its heavy lease, archives the earlier one.
    for job in (first, second):
        assert (examples.data_dir / 'qwen-prepare-archive' / job.operation_id).is_dir()
    assert os.listdir(examples.data_dir / 'qwen-prepare-work') == []
    idle(examples)


def test_sweep_never_moves_a_dead_queued_operation(examples):
    """Fix check B: a queued operation may belong to a job that has not taken
    its lease yet, so only its own job may archive it."""
    service = jobs(examples)
    dead = dead_queued(service, examples)
    assert dead not in qwen_jobs.live_operations()
    job = run(service, examples)
    assert (examples.data_dir / 'qwen-prepare-archive' / job.operation_id).is_dir()
    assert (examples.data_dir / 'qwen-prepare-work' / dead).is_dir()
    idle(examples)


def test_sweep_leaves_a_live_operation(examples, monkeypatch):
    service = jobs(examples)
    dead = dead_queued(service, examples)
    monkeypatch.setattr(qwen_jobs, 'live_operations', lambda: frozenset((dead,)))
    run(service, examples)
    assert (examples.data_dir / 'qwen-prepare-work' / dead).is_dir()
