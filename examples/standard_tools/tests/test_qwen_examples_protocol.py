"""Pure protocol tests; no native packages, tokeniser or child process."""
import importlib
import json
import pytest


def api():
    try:
        return importlib.import_module('qwen_examples.protocol')
    except ModuleNotFoundError:
        pytest.fail('custom protocol not implemented')


D = 'a' * 64
OP = '12345678-1234-4234-8234-123456789abc'


def test_request_is_small_identity_only_and_direction_bound():
    p = api()
    payload = dict(operation_id=OP, input_sha256=D, group='train')
    raw = p.encode_request('prepare', payload, 1)
    assert p.decode_request(raw)['payload'] == payload
    with pytest.raises(ValueError): p.decode_reply(raw)
    for extra in ({'rows': []}, {'path': '/tmp/input'}, {'reference': 'private'}):
        with pytest.raises(ValueError): p.encode_request('prepare', {**payload, **extra}, 1)


@pytest.mark.parametrize('command,payload', [
    ('probe', {}), ('close', {}), ('update', {}), ('save', {}),
    ('restore', {'step': 4, 'sha256': D}),
    ('open', {'operation_id': OP, 'input_sha256': D, 'preparation_revision': D, 'identity_sha256': D}),
])
def test_all_requests_have_strict_fields(command, payload):
    p = api()
    assert p.decode_request(p.encode_request(command, payload, 2))['command'] == command
    with pytest.raises(ValueError): p.encode_request(command, {**payload, 'extra': None}, 2)


@pytest.mark.parametrize('command,payload', [
    ('prepare', {'operation_id': OP, 'input_sha256': D, 'group': 'final'}),
    ('prepare', {'operation_id': '../file', 'input_sha256': D, 'group': 'train'}),
    ('restore', {'step': True, 'sha256': D}),
    ('restore', {'step': 2, 'sha256': D}),
    ('restore', {'step': 4, 'sha256': 'A'*64}),
    ('evaluate', {}),
])
def test_invalid_commands_and_scalar_types_refused(command, payload):
    with pytest.raises(ValueError): api().encode_request(command, payload, 1)


def test_reply_bulk_evidence_is_replaced_by_bounded_receipt():
    p = api()
    reply = {'sha256': D, 'bytes': 500, 'row_count': 3}
    assert p.decode_reply(p.encode_reply('prepare', reply, 1))['payload'] == reply
    for change in ({'bytes': 8*1024*1024+1}, {'row_count': 257}, {'rows': []}, {'bytes': True}):
        with pytest.raises(ValueError): p.encode_reply('prepare', {**reply, **change}, 1)
    with pytest.raises(ValueError): p.decode_request(p.encode_reply('prepare', reply, 1))


def test_parser_rejects_duplicates_nonfinite_wrong_version_and_surrogates():
    p = api()
    valid = p.encode_request('probe', {}, 1)
    for raw in (valid.replace(b'"sequence":1', b'"sequence":1,"sequence":1'),
                valid.replace(b'"sequence":1', b'"sequence":true'),
                valid.replace(b'"payload":{}', b'"payload":{"x":NaN}'),
                valid.replace(b'"payload":{}', b'"payload":{"x":"\\ud800"}'),
                b' '*262145):
        with pytest.raises(ValueError): p.decode_request(raw)
    for seq in (0, 129, True):
        with pytest.raises(ValueError): p.encode_request('probe', {}, seq)


def test_probe_requires_permission_denial_and_errors_never_contain_text():
    p = api()
    value = dict(network_errno=1, outside_read_errno=13, outside_write_errno=1)
    assert p.decode_reply(p.encode_reply('probe', value, 1))['payload'] == value
    with pytest.raises(ValueError): p.encode_reply('probe', {**value, 'network_errno': 2}, 1)
    assert p.decode_reply(p.encode_reply('prepare', {'error': 'stopped'}, 1))['payload'] == {'error': 'stopped'}
    with pytest.raises(ValueError): p.encode_reply('prepare', {'error': 'private source text'}, 1)
    with pytest.raises(ValueError): p.decode_request(b' '*8193)
