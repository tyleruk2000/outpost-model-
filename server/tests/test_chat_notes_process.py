"""The notes child (examples/standard_tools/chat_notes) under the chat-tuning supervisor.

No model files: these check the supervisor's role, lock, fence and command rules, and
the records the lesson keeps. tests/test_learn_lookup_qwen.py runs the lesson with a fake child.
"""
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from modellab.tuning import chat_process as p
from modellab.tuning import chat_results as r
from modellab.tuning.chat_protocol import decode, encode

ROOT = Path(__file__).resolve().parents[2]


def test_the_protocol_admits_answer_and_learn_and_nothing_else_new():
    for command in ('answer', 'learn'):
        assert decode(encode(command, {}, 1))['command'] == command
    with pytest.raises(ValueError):
        encode('generate', {}, 1)


def test_each_command_has_its_stage_limit():
    limits = p.contract.STAGE_LIMITS
    assert p.stage_seconds('answer') == p.stage_seconds('evaluate') == limits['inference_seconds']
    assert p.stage_seconds('learn') == p.stage_seconds('update') == limits['training_seconds']
    assert p.stage_seconds('open') == limits['load_restore_seconds']


@pytest.mark.parametrize('options', [dict(role='shell'), dict(role='notes', weights=False),
                                     dict(role='notes', restore_file=object())])
def test_an_unknown_role_or_a_notes_child_without_weights_is_refused_before_anything_else(options, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('nothing may run before the role is checked')
    monkeypatch.setattr(p.subprocess, 'check_output', forbidden)
    monkeypatch.setattr(p.subprocess, 'Popen', forbidden)
    with pytest.raises(ValueError, match='role'):
        p.NativeWorker(SimpleNamespace(), **options)


def test_the_notes_child_reads_only_its_own_code_the_code_it_imports_and_the_policy():
    entry, folders = p.ROLES['notes']
    assert entry == 'examples/standard_tools/chat_notes/worker.py'
    assert folders == ('examples/standard_tools/chat_notes', 'examples/standard_tools/chat_tuning', 'runtime/chat_tuning')
    # The lesson's child is as it was.
    assert p.ROLES['lesson'] == ('examples/standard_tools/chat_tuning/worker.py',
                                 ('examples/standard_tools/chat_tuning', 'runtime/chat_tuning'))


def test_the_notes_profile_is_the_same_fence(tmp_path):
    job = tmp_path / 'job'
    reads = [job, *(ROOT / folder for folder in p.ROLES['notes'][1])]
    profile = p.seatbelt_profile(reads, job, executables=[Path('/usr/bin/true')])
    assert '(deny network*)' in profile and '(deny file-write*)' in profile
    assert '(deny process-exec)' in profile and '(allow signal (target self))' in profile
    allowed_writes = profile.split('(allow file-write*', 1)[1]
    assert str(job / 'output') in allowed_writes and str(job / 'cache') in allowed_writes
    assert 'chat_notes"' in profile and 'chat_tuning_device' not in profile


def test_a_child_is_sent_only_its_own_commands(tmp_path):
    worker = object.__new__(p.NativeWorker)
    worker._ensure_lifetime()
    worker.role, worker.closed = 'notes', False
    for command in ('update', 'save', 'restore', 'prepare', 'evaluate'):
        with pytest.raises(ValueError, match='not admitted'):
            worker.command(command, {})
    worker.role = 'lesson'
    for command in ('answer', 'learn'):
        with pytest.raises(ValueError, match='not admitted'):
            worker.command(command, {})


def test_the_notes_lock_matches_the_files_and_names_what_the_child_imports():
    manifest = json.loads((ROOT / p.NOTES_LOCK).read_text())
    assert p.NOTES_IMPORTS <= set(manifest)
    assert {path for path in manifest if path.startswith('examples/standard_tools/chat_notes/')} == {
        str(path.relative_to(ROOT)) for path in (ROOT / 'examples/standard_tools/chat_notes').glob('*.py')}
    assert p.checked_notes_sources() == p.contract.digest(manifest)


@pytest.mark.parametrize('change', ['edited', 'outside', 'missing_import'])
def test_a_changed_or_widened_notes_lock_refuses(tmp_path, monkeypatch, change):
    for relative in ('runtime/chat_tuning', 'runtime/chat_notes', 'examples/standard_tools/chat_tuning',
                     'examples/standard_tools/chat_notes'):
        shutil.copytree(ROOT / relative, tmp_path / relative, ignore=shutil.ignore_patterns('__pycache__'))
    monkeypatch.setattr(p, 'ROOT', tmp_path)
    assert p.checked_notes_sources()
    lock = tmp_path / p.NOTES_LOCK
    manifest = json.loads(lock.read_text())
    if change == 'edited':
        path = tmp_path / 'examples/standard_tools/chat_notes/notes.py'
        path.write_text(path.read_text() + '\n# changed\n')
    elif change == 'outside':
        (tmp_path / 'server').mkdir()
        (tmp_path / 'server/x.py').write_text('')
        manifest['server/x.py'] = hashlib.sha256(b'').hexdigest()
    else:
        manifest.pop('examples/standard_tools/chat_tuning/common.py')
    lock.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        p.checked_notes_sources()


def test_a_running_notes_job_is_counted_by_the_prior_job_guard(tmp_path):
    from modellab.errors import LabError
    from modellab.tuning.chat_ownership import assert_jobs_settled
    jobs = tmp_path / 'chat-tuning-jobs'
    job = jobs / 'worker-notes1'
    job.mkdir(parents=True)
    with pytest.raises(LabError):
        assert_jobs_settled(tmp_path)
    (job / 'supervisor.json').write_text(json.dumps({'child_exit_confirmed': True, 'return_code': 0}))
    assert_jobs_settled(tmp_path)


HEX = 'a' * 64


def answer(**changes):
    return {'rendered_input': '<|im_start|>user\nQ<|im_end|>\n', 'input_tokens': 9, 'output_ids': [1, 2],
            'output': 'Floor 4.', 'output_tokens': 2, 'stopped': 'end_of_turn', 'adapter': None, 'wall_ms': 3.5, **changes}


def learning(**changes):
    return {'recipe': {'updates': 2}, 'seed': 1, 'tokens_seen': 50, 'wall_ms': 9.0,
            'losses': [{'step': 1, 'loss': 2.0, 'grad_norm': 1.0}, {'step': 2, 'loss': 1.0, 'grad_norm': 0.5}],
            'adapter': {'digest': HEX, 'tensors': 2, 'elements': 8, 'float32_bytes': 32}, **changes}


def test_answer_records_are_checked_field_by_field():
    assert r.notes_answer(answer())['output'] == 'Floor 4.'
    assert r.notes_answer(answer(adapter=HEX), adapter=HEX)['adapter'] == HEX
    for bad in (answer(adapter=HEX), answer(output_ids=list(range(49)), output_tokens=49), answer(output_tokens=3),
                answer(stopped='other'), answer(wall_ms=float('nan')), answer(extra=1), answer(input_tokens=0)):
        with pytest.raises(ValueError):
            r.notes_answer(bad)


def test_learning_records_are_checked_field_by_field():
    assert r.notes_learning(learning(), seed=1, updates=2)['tokens_seen'] == 50
    for bad, seed, updates in ((learning(), 2, 2), (learning(), 1, 3),
                               (learning(adapter={'digest': HEX, 'tensors': 2, 'elements': 8, 'float32_bytes': 31}), 1, 2),
                               (learning(losses=[{'step': 2, 'loss': 1.0, 'grad_norm': 1.0}] * 2), 1, 2)):
        with pytest.raises(ValueError):
            r.notes_learning(bad, seed=seed, updates=updates)


def test_open_records_name_the_base_and_its_fixed_settings():
    opened = {'frozen_parameters_digest': HEX, 'parameters': 10, 'template_revision': HEX, 'recipe': {},
              'max_new_tokens': 48, 'open_ms': 1.0, 'device': 'cpu'}
    assert r.notes_opened(opened)['parameters'] == 10
    with pytest.raises(ValueError):
        r.notes_opened({**opened, 'device': 'mps'})
