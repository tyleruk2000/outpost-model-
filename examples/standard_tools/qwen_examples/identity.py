"""Pure custom checkpoint bindings; structural checks never grant permission.

The future custodian must derive these from checked receipts and recheck current
access. Matching an historical permission revision does not authorise a read.
"""
import re
from .common import digest, MAX_COMBINED_BYTES
from .protocol import sha

REVISIONS = ('asset_revision', 'examples_revision', 'split_revision', 'order_revision',
             'permission_revision', 'preparation_revision', 'schedule_revision',
             'tokeniser_revision', 'template_revision', 'objective_revision',
             'recipe_revision', 'runtime_revision', 'guard_revision', 'source_revision')
KEYS = frozenset((*REVISIONS, 'version', 'kind', 'device', 'effective_private', 'optimiser_start'))


def validate_identity(value):
    if (type(value) is not dict or set(value) != KEYS
        or type(value['version']) is not int or value['version'] != 1
        or value['kind'] != 'qwen_examples' or value['device'] != 'cpu'
        or value['optimiser_start'] != 'fresh' or type(value['effective_private']) is not bool
        or not all(sha(value[key]) for key in REVISIONS)):
        raise ValueError('invalid_custom_identity')
    return dict(value)


def require_identity(actual, expected):
    actual = validate_identity(actual); expected = validate_identity(expected)
    if actual != expected:
        raise ValueError('custom_identity_changed')
    return actual


def validate_schedule(train_order, identity):
    identity = validate_identity(identity)
    if (type(train_order) is not list or not 1 <= len(train_order) <= 12
        or not all(type(v) is str and re.fullmatch('[a-z][a-z0-9-]{0,47}', v) for v in train_order)
        or len(set(train_order)) != len(train_order)):
        raise ValueError('invalid_training_order')
    planned = [train_order[i % len(train_order)] for i in range(12)]
    if digest(dict(train_order=train_order, planned_row_ids=planned)) != identity['schedule_revision']:
        raise ValueError('custom_schedule_changed')
    return planned


def validate_cursor(step, next_cursor):
    if (type(step) is not int or step not in (0, 1, 4, 8, 12)
        or type(next_cursor) is not int or next_cursor != step):
        raise ValueError('invalid_custom_checkpoint_cursor')
    return step


def validate_input_receipt(value):
    """Validate text-free metadata for one independently owned preparation inbox.

    This is prospective metadata, not a custody or source-approval receipt. Hash
    and byte count must be checked against held files by the future custodian.
    """
    from .protocol import operation
    fields = {'version', 'operation_id', 'group', 'examples_revision',
              'permission_revision', 'effective_private', 'input_sha256', 'input_bytes', 'rows'}
    if (type(value) is not dict or set(value) != fields
        or type(value['version']) is not int or value['version'] != 1
        or not operation(value['operation_id']) or type(value['group']) is not str
        or value['group'] not in ('train', 'heldout')
        or type(value['effective_private']) is not bool
        or not all(sha(value[k]) for k in ('examples_revision', 'permission_revision', 'input_sha256'))
        or type(value['input_bytes']) is not int or not 1 <= value['input_bytes'] <= MAX_COMBINED_BYTES):
        raise ValueError('invalid_custom_input_receipt')
    rows = value['rows']; group = value['group']
    if type(rows) is not list or not 1 <= len(rows) <= (12 if group == 'train' else 255):
        raise ValueError('invalid_custom_input_rows')
    ids = set()
    for row in rows:
        if (type(row) is not dict or set(row) != {'id', 'split', 'source_sha256'}
            or type(row['id']) is not str or re.fullmatch('[a-z][a-z0-9-]{0,47}', row['id']) is None
            or row['id'] in ids or not sha(row['source_sha256'])
            or type(row['split']) is not str
            or row['split'] not in (('train',) if group == 'train' else ('validation', 'final'))):
            raise ValueError('invalid_custom_input_rows')
        ids.add(row['id'])
    return {**value, 'rows': [dict(row) for row in rows]}
