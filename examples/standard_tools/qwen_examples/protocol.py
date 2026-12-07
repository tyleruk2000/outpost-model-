"""Custom Qwen identity-only frames. No paths, user text or approval authority.

Bulk output stays in checked owned files. This module validates wire structure;
command sequencing, file custody and current permission belong to the supervisor.
"""
import json
import re
import uuid

MAX_FRAME = 262144
MAX_REQUEST = 8192
VERSION = 'qwen-examples-v1'
COMMANDS = frozenset(('probe', 'prepare', 'open', 'update', 'save', 'restore', 'generate', 'close'))
# A held-back comparison sends probe, open, one generate per row and close, so with
# sequences up to 128 an arm answers at most 125 rows.
MAX_CASES = 125
ERROR_CODES = frozenset(('invalid_state', 'invalid_input', 'identity_changed',
                         'runtime_unavailable', 'resource_limit', 'stopped', 'worker_failed'))


def _require(condition):
    if not condition:
        raise ValueError('invalid_custom_frame')


def sha(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def operation(value):
    if type(value) is not str:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def integer(lo, hi):
    return lambda v: type(v) is int and lo <= v <= hi


def _step(v):
    return type(v) is int and v in (0, 1, 4, 8, 12)


REQUESTS = {
    'probe': {}, 'close': {}, 'update': {}, 'save': {},
    'prepare': dict(operation_id=operation, input_sha256=sha,
                    group=lambda v: type(v) is str and v in ('train', 'heldout')),
    'open': dict(operation_id=operation, input_sha256=sha,
                 preparation_revision=sha, identity_sha256=sha),
    'restore': dict(step=_step, sha256=sha),
    'generate': dict(index=integer(0, MAX_CASES - 1)),
}
REPLIES = {
    'probe': dict(network_errno=lambda v: type(v) is int and v in (1, 13),
                  outside_read_errno=lambda v: type(v) is int and v in (1, 13),
                  outside_write_errno=lambda v: type(v) is int and v in (1, 13)),
    'prepare': dict(sha256=sha, bytes=integer(1, 8*1024*1024), row_count=integer(1, 256)),
    'open': dict(sha256=sha, bytes=integer(1, MAX_FRAME)),
    'update': dict(sha256=sha, bytes=integer(1, MAX_FRAME), step=integer(1, 12)),
    'save': dict(sha256=sha, bytes=integer(9, 16*1024*1024), step=_step),
    'restore': dict(sha256=sha, bytes=integer(9, 16*1024*1024), step=_step),
    'generate': dict(sha256=sha, bytes=integer(1, MAX_FRAME), index=integer(0, MAX_CASES - 1)),
    'close': dict(sha256=sha, bytes=integer(1, MAX_FRAME)),
}


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result)
        result[key] = value
    return result


def _decode(raw, direction):
    limit = MAX_REQUEST if direction == 'request' else MAX_FRAME
    _require(type(raw) is bytes and 0 < len(raw) <= limit)
    try:
        value = json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs,
                           parse_constant=lambda _: _require(False))
        # Reject unpaired surrogates even in unexpected fields, without echoing data.
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError('invalid_custom_frame') from None
    _require(type(value) is dict and set(value) == {'version', 'direction', 'sequence', 'command', 'payload'})
    _require(value['version'] == VERSION and value['direction'] == direction)
    _require(integer(1, 128)(value['sequence']))
    command = value['command']
    _require(type(command) is str and command in COMMANDS)
    payload = value['payload']
    _require(type(payload) is dict)
    if direction == 'reply' and set(payload) == {'error'}:
        _require(type(payload['error']) is str and payload['error'] in ERROR_CODES)
    else:
        schema = (REQUESTS if direction == 'request' else REPLIES)[command]
        _require(set(payload) == set(schema))
        _require(all(check(payload[key]) for key, check in schema.items()))
    return value


def _encode(command, payload, sequence, direction):
    try:
        raw = json.dumps(dict(version=VERSION, direction=direction, sequence=sequence,
                              command=command, payload=payload), ensure_ascii=False,
                         separators=(',', ':'), allow_nan=False).encode('utf-8') + b'\n'
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError('invalid_custom_frame') from None
    _decode(raw, direction)
    return raw


def decode_request(raw): return _decode(raw, 'request')
def decode_reply(raw): return _decode(raw, 'reply')
def encode_request(command, payload, sequence): return _encode(command, payload, sequence, 'request')
def encode_reply(command, payload, sequence): return _encode(command, payload, sequence, 'reply')
