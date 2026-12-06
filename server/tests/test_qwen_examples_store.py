"""The staged preparation store (3b5) and its completed-terminal join.

A staged preparation is never reported completed by itself: only the join with
a validated ledger whose completed composite terminal names the same revision
makes it available. The ledgers here are synthetic (the constructor contract's
fixture plus the job service's admission records); they exercise the reader,
not native exit provenance.
"""
import json
import os
from pathlib import Path

import pytest

from modellab.fine_tuning import qwen_store as store
from modellab.fine_tuning.qwen_admission import closed_record, queued_record
from modellab.fine_tuning.qwen_contracts import canonical, digest


def record_for(op, **changes):
    identity = dict(examples_revision=op['examples_revision'], permission_revision=op['permission_revision'],
                    source_revision=op['source_revision'], guard_revision=op['guard_revision'],
                    effective_private=op['effective_private'])
    value = dict(version=1, identity=identity, outcomes=[], available=False)
    value.update(changes)
    value['revision'] = digest(value)
    return value


def _write(path, value):
    if path.exists():
        path.chmod(0o600)
    path.write_bytes(canonical(value))
    path.chmod(0o400)


def settled_ledger(data, *, place='qwen-prepare-archive', outcome='completed', revision=None):
    """A complete synthetic ledger, with admission records, at data/<place>/<operation_id>."""
    from test_qwen_examples_ledger_io import _complete_fixture
    scratch = data.parent / ('fixture-' + place)
    scratch.mkdir(mode=0o700)
    root, op = _complete_fixture(scratch)
    queued = queued_record(op)
    _write(root / 'queued.json', queued)
    _write(root / 'admission-closed.json', closed_record(op, queued))
    terminal = json.loads((root / 'composite-terminal.json').read_bytes())
    terminal['outcome'] = outcome
    terminal['preparation_revision'] = revision if outcome == 'completed' else None
    _write(root / 'composite-terminal.json', terminal)
    target = data / place
    target.mkdir(mode=0o700, exist_ok=True)
    os.rename(root, target / op['operation_id'])
    return op


@pytest.fixture
def data(tmp_path):
    path = tmp_path / 'data'
    path.mkdir(mode=0o700)
    return path


def test_a_staged_preparation_alone_is_never_completed(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    assert store.stage(data, op, record) == record['revision']
    joined = store.read_joined(data, op['operation_id'])
    assert joined.state == 'staged_without_terminal' and joined.record is None


def test_completed_terminal_with_the_same_revision_joins(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(data, revision=record['revision'])
    store.stage(data, op, record)
    joined = store.read_joined(data, op['operation_id'])
    assert joined.state == 'completed'
    assert joined.record == record and joined.operation == op


def test_the_join_also_holds_before_the_operation_is_archived(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(data, place='qwen-prepare-work', revision=record['revision'])
    store.stage(data, op, record)
    assert store.read_joined(data, op['operation_id']).state == 'completed'


def test_a_different_revision_or_a_failed_terminal_does_not_join(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(data, revision='f' * 64)
    store.stage(data, op, record)
    assert store.read_joined(data, op['operation_id']).state == 'staged_without_terminal'


def test_failed_terminal_never_joins(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(data, outcome='failed')
    store.stage(data, op, record)
    assert store.read_joined(data, op['operation_id']).state == 'staged_without_terminal'


def test_nothing_staged_is_absent(data):
    from test_qwen_examples_constructor_contract import operation
    assert store.read_joined(data, operation()['operation_id']).state == 'absent'


def test_stage_refuses_a_record_for_another_operation_or_with_a_wrong_revision(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    other = record_for(op)
    other['identity']['source_revision'] = 'e' * 64
    other['revision'] = digest({k: v for k, v in other.items() if k != 'revision'})
    with pytest.raises(ValueError):
        store.stage(data, op, other)
    tampered = record_for(op)
    tampered['available'] = True
    with pytest.raises(ValueError):
        store.stage(data, op, tampered)
    assert not (data / store.ROOT_NAME / op['operation_id']).exists()


def test_stage_never_replaces_an_existing_preparation(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    store.stage(data, op, record_for(op))
    with pytest.raises((ValueError, OSError)):
        store.stage(data, op, record_for(op, outcomes=[1]))
    assert json.loads((data / store.ROOT_NAME / op['operation_id'] / 'preparation.json').read_bytes())['outcomes'] == []


def test_staged_files_are_private_read_only_and_durable_names_only(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    store.stage(data, op, record_for(op))
    folder = data / store.ROOT_NAME / op['operation_id']
    assert sorted(p.name for p in folder.iterdir()) == ['preparation.json', 'staged.json']
    assert oct(folder.stat().st_mode & 0o777) == '0o700'
    for path in folder.iterdir():
        assert oct(path.stat().st_mode & 0o777) == '0o400'
    assert [p.name for p in (data / store.ROOT_NAME).iterdir()] == [op['operation_id']]


@pytest.mark.parametrize('damage', ['bytes', 'extra', 'link'])
def test_a_changed_staged_preparation_refuses(data, damage):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(data, revision=record['revision'])
    store.stage(data, op, record)
    folder = data / store.ROOT_NAME / op['operation_id']
    if damage == 'bytes':
        path = folder / 'preparation.json'
        path.chmod(0o600)
        path.write_bytes(path.read_bytes().replace(b'"outcomes":[]', b'"outcomes":[ ]'))
        path.chmod(0o400)
    elif damage == 'extra':
        folder.chmod(0o700)
        (folder / 'extra.json').write_bytes(b'{}')
    else:
        os.link(folder / 'preparation.json', data / 'second-name')
    with pytest.raises(ValueError):
        store.read_joined(data, op['operation_id'])


def test_listing_reports_each_operation_with_its_join_state(data):
    from test_qwen_examples_constructor_contract import operation
    op = operation()
    record = record_for(op)
    settled_ledger(data, revision=record['revision'])
    store.stage(data, op, record)
    assert store.list_staged(data) == [dict(operation_id=op['operation_id'], state='completed',
                                            preparation_revision=record['revision'])]


def test_listing_without_a_store_is_empty(data):
    assert store.list_staged(data) == []


def test_an_unknown_entry_in_the_store_refuses_the_listing(data):
    (data / store.ROOT_NAME).mkdir(mode=0o700)
    (data / store.ROOT_NAME / 'notes.txt').write_bytes(b'x')
    with pytest.raises(ValueError):
        store.list_staged(data)


def test_an_unpublished_staging_folder_is_never_listed(data):
    (data / store.ROOT_NAME).mkdir(mode=0o700)
    (data / store.ROOT_NAME / ('.staging-' + 'a' * 32)).mkdir(mode=0o700)
    assert store.list_staged(data) == []
