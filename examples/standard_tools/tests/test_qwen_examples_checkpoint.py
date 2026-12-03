"""Pure real byte-format checks, not numerical save/restore acceptance."""
import hashlib
import importlib
import json
import struct
import pytest
from test_qwen_examples_identity import identity


def api():
    try: return importlib.import_module('qwen_examples.checkpoint')
    except ModuleNotFoundError: pytest.fail('custom checkpoint implementation missing')


def checkpoint(step=4, mutate=None):
    ident = identity()
    manifest = dict(version=1, kind='qwen_examples', step=step, next_cursor=step,
                    identity=ident, named_shapes={'p': [2]}, evidence=None)
    header = {'__metadata__': {'manifest': json.dumps(manifest)}}
    offset = 0
    for name, dtype, shape, count in [('rng.cpu', 'U8', [4], 4), ('adapter.p', 'F32', [2], 8)] + (
            [('adam.step.p', 'F32', [], 4), ('adam.exp_avg.p', 'F32', [2], 8), ('adam.exp_avg_sq.p', 'F32', [2], 8)] if step else []):
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset+count]); offset += count
    if mutate: mutate(header, manifest)
    raw = json.dumps(header, separators=(',', ':')).encode()
    return struct.pack('<Q', len(raw)) + raw + b'\0'*offset


def test_header_binds_custom_identity_cursor_shapes_and_digest():
    m = api(); raw = checkpoint()
    manifest = m.validate_bytes(raw, 4, {'p': [2]}, identity(), hashlib.sha256(raw).hexdigest(), rng_bytes=4)
    assert manifest['next_cursor'] == 4 and manifest['identity'] == identity()
    with pytest.raises(ValueError): m.validate_bytes(raw, 4, {'p': [2]}, identity(), '0'*64, rng_bytes=4)
    for changed in ({'source_revision': 'b'*64}, {'preparation_revision': 'b'*64}, {'effective_private': False}):
        with pytest.raises(ValueError): m.validate_bytes(raw, 4, {'p': [2]}, {**identity(), **changed}, hashlib.sha256(raw).hexdigest(), rng_bytes=4)


@pytest.mark.parametrize('mutation', [
    lambda h, m: h['adapter.p'].update(dtype='F16'),
    lambda h, m: h['adapter.p'].update(shape=[True, 2]),
    lambda h, m: h['adapter.p'].update(data_offsets=[0, 8]),
    lambda h, m: h['adapter.p'].update(data_offsets=[4, 13]),
    lambda h, m: h.update(extra={'dtype': 'F32', 'shape': [], 'data_offsets': [32,36]}),
    lambda h, m: h.pop('adam.exp_avg.p'),
    lambda h, m: h['__metadata__'].update(extra='not allowed'),
    lambda h, m: h['__metadata__'].update(manifest=json.dumps({**m, 'next_cursor': 3})),
    lambda h, m: h['__metadata__'].update(manifest=json.dumps({**m, 'step': True})),
])
def test_malformed_checkpoint_refused_before_tensor_load(mutation):
    m = api(); raw = checkpoint(mutate=mutation)
    with pytest.raises(ValueError): m.validate_bytes(raw, 4, {'p': [2]}, identity(), hashlib.sha256(raw).hexdigest(), rng_bytes=4)


def test_step_zero_has_no_optimiser_and_saved_cadence_only():
    m = api(); raw = checkpoint(0)
    assert m.validate_bytes(raw, 0, {'p': [2]}, identity(), hashlib.sha256(raw).hexdigest(), rng_bytes=4)['step'] == 0
    for step in (2, True, 13):
        raw = checkpoint(step)
        with pytest.raises(ValueError): m.validate_bytes(raw, step, {'p': [2]}, identity(), hashlib.sha256(raw).hexdigest(), rng_bytes=4)


def test_byte_bounds_duplicate_json_nonfinite_and_trailing_data():
    m = api(); raw = checkpoint()
    for invalid in (b'', raw+b'x', b'\xff'*8+raw, b' '* (16*1024*1024+1)):
        with pytest.raises(ValueError): m.validate_bytes(invalid, 4, {'p':[2]}, identity(), hashlib.sha256(invalid).hexdigest(), rng_bytes=4)
    size = int.from_bytes(raw[:8], 'little')
    header = raw[8:8+size]
    for changed in (header.replace(b'"rng.cpu":', b'"rng.cpu":{},"rng.cpu":'),
                    header.replace(b'"shape":[2]', b'"shape":[NaN]')):
        invalid = struct.pack('<Q', len(changed))+changed+raw[8+size:]
        with pytest.raises(ValueError): m.validate_bytes(invalid, 4, {'p':[2]}, identity(), hashlib.sha256(invalid).hexdigest(), rng_bytes=4)


@pytest.mark.parametrize('encoding', ['utf-16', 'utf-32'])
def test_checkpoint_header_rejects_non_utf8_without_exposing_bytes(encoding):
    m = api(); raw = checkpoint()
    length = int.from_bytes(raw[:8], 'little')
    header = raw[8:8+length].decode('utf-8').encode(encoding)
    invalid = struct.pack('<Q', len(header)) + header + raw[8+length:]
    with pytest.raises(ValueError) as caught:
        m.validate_bytes(invalid, 4, {'p': [2]}, identity(), hashlib.sha256(invalid).hexdigest(), rng_bytes=4)
    assert str(caught.value) == 'invalid_custom_checkpoint'
    assert caught.value.__suppress_context__
