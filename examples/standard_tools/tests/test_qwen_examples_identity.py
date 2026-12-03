"""Identity boundary checks without importing a numerical runtime."""
import importlib
import pytest


def api():
    try: return importlib.import_module('qwen_examples.identity')
    except ModuleNotFoundError: pytest.fail('custom identity not implemented')


def identity():
    return dict(version=1, kind='qwen_examples', device='cpu', effective_private=True,
                optimiser_start='fresh', **{k: 'a'*64 for k in (
                    'asset_revision', 'examples_revision', 'split_revision', 'order_revision',
                    'permission_revision', 'preparation_revision', 'schedule_revision',
                    'tokeniser_revision', 'template_revision', 'objective_revision',
                    'recipe_revision', 'runtime_revision', 'guard_revision', 'source_revision')})


def test_checkpoint_identity_requires_all_custom_bindings_and_cpu():
    m = api(); value = identity()
    assert m.validate_identity(value) == value
    for key in value:
        bad = dict(value); del bad[key]
        with pytest.raises(ValueError): m.validate_identity(bad)
    for changes in ({'device': 'mps'}, {'kind': 'chat_tuning'}, {'effective_private': 1},
                    {'version': True}, {'optimiser_start': 'resume'}, {'source_revision': ''},
                    {'path': '/private/input'}):
        with pytest.raises(ValueError): m.validate_identity({**value, **changes})


def test_cursor_and_schedule_bind_actual_training_order_and_every_row():
    m = api()
    ids = ['b', 'a', 'c', 'd', 'e']
    schedule = ['b', 'a', 'c', 'd', 'e', 'b', 'a', 'c', 'd', 'e', 'b', 'a']
    value = identity()
    from qwen_examples.common import digest
    value['schedule_revision'] = digest(dict(train_order=ids, planned_row_ids=schedule))
    assert m.validate_schedule(ids, value) == schedule
    for bad in (list(reversed(ids)), ['a']*2, ['a']*13, [], ['../path']):
        with pytest.raises(ValueError): m.validate_schedule(bad, value)
    assert m.validate_cursor(4, 4) == 4
    for step, cursor in ((4, 3), (True, 1), (2, 2), (12, 13)):
        with pytest.raises(ValueError): m.validate_cursor(step, cursor)


def test_checkpoint_identity_comparison_rejects_changed_private_floor_and_source():
    m = api(); original = identity()
    assert m.require_identity(original, dict(original)) == original
    for key, change in (('effective_private', False), ('permission_revision', 'b'*64),
                        ('source_revision', 'b'*64), ('preparation_revision', 'b'*64)):
        with pytest.raises(ValueError): m.require_identity(original, {**original, key: change})


def test_input_receipt_cannot_mix_heldout_into_train_or_smuggle_paths():
    m = api()
    value = dict(version=1, operation_id='12345678-1234-4234-8234-123456789abc',
                 group='train', examples_revision='a'*64, permission_revision='b'*64,
                 effective_private=True, input_sha256='c'*64, input_bytes=128,
                 rows=[{'id': 'one', 'split': 'train', 'source_sha256': 'd'*64}])
    assert m.validate_input_receipt(value) == value
    for change in ({'group': 'heldout'}, {'input_bytes': 16*1024*1024+1}, {'path': '/tmp/file'},
                   {'rows': [{'id': 'one', 'split': 'final', 'source_sha256': 'd'*64}]},
                   {'rows': value['rows']*13}, {'effective_private': 0}):
        with pytest.raises(ValueError): m.validate_input_receipt({**value, **change})
    copied = m.validate_input_receipt(value)
    copied['rows'][0]['id'] = 'changed'
    assert value['rows'][0]['id'] == 'one'
