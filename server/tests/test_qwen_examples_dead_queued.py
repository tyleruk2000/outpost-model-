"""Dead queued own-Qwen operations are archived when the job service starts.

A queued operation whose job died stayed in qwen-prepare-work for ever (the
sweep under the heavy lease never archives queued ones), using up the shared
guard's entry budget. With the one-process folder lock held, a queued
operation that no job in this process owns cannot belong to another live
process, so the service archives it at start. Real TrainingWorker, tickets,
job threads and second processes on temporary folders; nothing is spawned
under a sandbox and nothing is downloaded.
"""
import os

import pytest

from modellab.fine_tuning import qwen_admission as admission
from modellab.fine_tuning import qwen_archive as archive
from modellab.fine_tuning import qwen_jobs
from test_qwen_examples_archive import dead_queued, entries, run
from test_qwen_examples_folder_lock import HOLD_LOCK, Other
from test_qwen_examples_jobs import examples, jobs, idle  # noqa: F401


def work(examples):
    return examples.data_dir / 'qwen-prepare-work'


def kept(examples):
    return examples.data_dir / 'qwen-prepare-archive'


def test_a_new_service_archives_a_queued_operation_whose_job_died(examples, monkeypatch):
    first = jobs(examples)
    dead = dead_queued(first, examples)
    assert dead not in qwen_jobs.live_operations()
    before = entries(examples.data_dir, monkeypatch)
    assert before > 0
    first.close(timeout=1)
    second = jobs(examples)
    assert not (work(examples) / dead).exists()
    assert set(os.listdir(kept(examples) / dead)) == {'operation.json', 'queued.json'}
    assert entries(examples.data_dir, monkeypatch) == 0
    second.close(timeout=1)
    idle(examples)


def test_it_never_runs_without_the_folder_lock(examples):
    first = jobs(examples)
    dead = dead_queued(first, examples)
    first.close(timeout=1)
    other = Other(HOLD_LOCK, examples.data_dir)
    try:
        with pytest.raises(qwen_jobs.PreparationFolderBusy):
            jobs(examples)
        assert (work(examples) / dead).is_dir()

        def not_held():
            raise qwen_jobs.PreparationFolderBusy('not held')
        with pytest.raises(qwen_jobs.PreparationFolderBusy):
            archive.archive_dead_queued(examples.worker, live=frozenset, require_lock=not_held)
        assert (work(examples) / dead).is_dir()
    finally:
        other.stop()


def test_a_replaced_lock_file_stops_it_before_any_move(examples):
    service = jobs(examples)
    dead = dead_queued(service, examples)
    lock = examples.data_dir / 'qwen-prepare-work.lock'
    lock.unlink()
    lock.write_bytes(b'')
    assert service.archive_dead_queued() is None
    assert (work(examples) / dead).is_dir()
    service.close(timeout=1)


def test_the_lock_is_checked_again_before_each_move(examples):
    service = jobs(examples)
    dead = dead_queued(service, examples)
    calls = []

    def lost_after_the_first_check():
        calls.append(1)
        if len(calls) > 1:
            raise qwen_jobs.PreparationFolderBusy('lost')
    with pytest.raises(qwen_jobs.PreparationFolderBusy):
        archive.archive_dead_queued(examples.worker, live=frozenset, require_lock=lost_after_the_first_check)
    assert len(calls) == 2 and (work(examples) / dead).is_dir()
    service.close(timeout=1)


def test_it_never_touches_an_operation_this_process_owns(examples, monkeypatch):
    service = jobs(examples)
    dead = dead_queued(service, examples)
    monkeypatch.setattr(qwen_jobs, 'live_operations', lambda: frozenset((dead,)))
    assert service.archive_dead_queued() == []
    assert (work(examples) / dead).is_dir()
    # Published while the sweep ran: live is read again after the operation is seen.
    seen = []

    def becomes_live():
        seen.append(1)
        return frozenset((dead,)) if len(seen) > 1 else frozenset()
    assert archive.archive_dead_queued(examples.worker, live=becomes_live,
                                       require_lock=service._require_folder) == []
    assert (work(examples) / dead).is_dir()
    monkeypatch.undo()
    service.close(timeout=1)


def test_it_does_nothing_while_this_process_has_staging_or_admitted_work(examples, monkeypatch):
    service = jobs(examples)
    dead = dead_queued(service, examples)
    monkeypatch.setattr(admission, '_STAGING', {'.staging-' + 'a' * 32})
    assert service.archive_dead_queued() is None
    assert (work(examples) / dead).is_dir()
    monkeypatch.undo()
    with examples.worker._changed:
        examples.worker._starting = 'someone'
    try:
        assert service.archive_dead_queued() is None
    finally:
        with examples.worker._changed:
            examples.worker._starting = None
    assert (work(examples) / dead).is_dir()
    assert service.archive_dead_queued() == [(dead, 'queued')]
    service.close(timeout=1)


def test_settled_and_unknown_operations_are_left_to_the_lease_sweep(examples, monkeypatch):
    service = jobs(examples)
    monkeypatch.setattr(archive, 'archive_operation', lambda *a, **k: None)
    monkeypatch.setattr(archive, 'sweep', lambda *a, **k: None)
    settled = run(service, examples)
    monkeypatch.undo()
    assert service.archive_dead_queued() == []
    assert (work(examples) / settled.operation_id).is_dir()
    service.close(timeout=1)
    idle(examples)


def test_an_unconfirmed_move_stops_admission(examples, monkeypatch):
    first = jobs(examples)
    dead_queued(first, examples)
    first.close(timeout=1)

    def unconfirmed(*args, **kwargs):
        raise archive.ArchiveUnconfirmed('move back failed')
    monkeypatch.setattr(archive, 'archive_operation', unconfirmed)
    second = jobs(examples)
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match='unconfirmed'):
        run(second, examples)
    second.close(timeout=1)
