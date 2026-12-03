"""Custom CPU adapter checkpoints, separate from the fixed lesson's authority.

Byte/header validation is dependency-light. Numerical imports are lazy. File
custody, source approval and current permission checks belong to the supervisor;
this module consumes bounded checked bytes and returns bytes for owned publication.
"""
import hashlib
import json
import math
from .common import canonical
from .identity import validate_cursor, validate_identity, require_identity
from .protocol import sha

MAX_STATE_BYTES = 16 * 1024 * 1024
MAX_HEADER_BYTES = 262144
FIELDS = ('step', 'exp_avg', 'exp_avg_sq')


def _require(condition):
    if not condition: raise ValueError('invalid_custom_checkpoint')


def _pairs(items):
    result = {}
    for key, value in items:
        _require(key not in result)
        result[key] = value
    return result


def _json(raw):
    try:
        # Safetensors headers are UTF-8; json.loads(bytes) would also accept
        # UTF-16/32 through automatic encoding detection.
        if type(raw) is bytes:
            raw = raw.decode('utf-8')
        result = json.loads(raw, object_pairs_hook=_pairs,
                            parse_constant=lambda _: _require(False))
        canonical(result)
        return result
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise ValueError('invalid_custom_checkpoint') from None


def _shapes(named_shapes):
    _require(type(named_shapes) is dict and 0 < len(named_shapes) <= 112)
    for name, shape in named_shapes.items():
        _require(type(name) is str and 0 < len(name) <= 256 and name.isascii()
                 and all(c.isalnum() or c in '._' for c in name))
        _require(type(shape) is list and 1 <= len(shape) <= 2
                 and all(type(v) is int and 0 < v <= 151936 for v in shape)
                 and math.prod(shape) <= 1146880)
    _require(sum(math.prod(s) for s in named_shapes.values()) <= 1146880)
    return named_shapes


def validate_bytes(raw, step, named_shapes, identity, expected_digest, *, rng_bytes):
    """Check the complete original safetensors envelope before tensor allocation.

    The runtime supplies the actual RNG state length and named parameter shapes.
    This checks byte integrity/structure, not tensor finiteness or RNG validity.
    """
    validate_cursor(step, step); identity = validate_identity(identity)
    named_shapes = _shapes(named_shapes)
    _require(type(raw) is bytes and 8 < len(raw) <= MAX_STATE_BYTES)
    _require(sha(expected_digest) and hashlib.sha256(raw).hexdigest() == expected_digest)
    _require(type(rng_bytes) is int and 0 < rng_bytes <= 65536)
    size = int.from_bytes(raw[:8], 'little')
    _require(0 < size <= MAX_HEADER_BYTES and size + 8 < len(raw))
    header = _json(raw[8:8+size])
    _require(type(header) is dict)
    metadata = header.pop('__metadata__', None)
    _require(type(metadata) is dict and set(metadata) == {'manifest'} and type(metadata['manifest']) is str)
    manifest = _json(metadata['manifest'])
    _require(type(manifest) is dict and set(manifest) == {
        'version', 'kind', 'step', 'next_cursor', 'identity', 'named_shapes', 'evidence'})
    _require(type(manifest['version']) is int and manifest['version'] == 1
             and manifest['kind'] == 'qwen_examples' and type(manifest['step']) is int
             and manifest['step'] == step)
    validate_cursor(manifest['step'], manifest['next_cursor'])
    require_identity(manifest['identity'], identity)
    _require(canonical(manifest['named_shapes']) == canonical(named_shapes))
    _require(manifest['evidence'] is None or type(manifest['evidence']) is dict)
    specs = {'rng.cpu': ('U8', [rng_bytes])}
    for name, shape in named_shapes.items():
        specs['adapter.'+name] = ('F32', shape)
        if step:
            for field in FIELDS:
                specs[f'adam.{field}.{name}'] = ('F32', [] if field == 'step' else shape)
    _require(set(header) == set(specs))
    ranges = []
    for name, (dtype, shape) in specs.items():
        entry = header[name]
        _require(type(entry) is dict and set(entry) == {'dtype', 'shape', 'data_offsets'})
        _require(entry['dtype'] == dtype and canonical(entry['shape']) == canonical(shape))
        offsets = entry['data_offsets']
        _require(type(offsets) is list and len(offsets) == 2
                 and all(type(v) is int and v >= 0 for v in offsets))
        start, end = offsets
        _require(end - start == math.prod(shape) * (1 if dtype == 'U8' else 4))
        ranges.append((start, end))
    cursor = 0
    for start, end in sorted(ranges):
        _require(start == cursor and end > start)
        cursor = end
    _require(cursor == len(raw) - 8 - size)
    return manifest


def _native_inventory(named, optimizer):
    import torch
    _require(type(named) is dict)
    shapes = _shapes({name: list(p.shape) for name, p in named.items()})
    _require(all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in named.values()))
    parameters = [p for group in optimizer.param_groups for p in group['params']]
    _require(len(parameters) == len(named) and {id(p) for p in parameters} == {id(p) for p in named.values()})
    _require(all(any(p is value for value in named.values()) for p in optimizer.state))
    return shapes


def save_bytes(step, named, optimizer, identity, evidence=None):
    """Serialise actual adapter, named AdamW moments/counters and CPU RNG.

    The caller publishes these bytes atomically through checked owned handles.
    Numerical path awaits the separate native acceptance run.
    """
    import torch
    from safetensors.torch import save
    validate_cursor(step, step); identity = validate_identity(identity)
    shapes = _native_inventory(named, optimizer)
    tensors = {'rng.cpu': torch.get_rng_state().clone()}
    for name, p in named.items():
        tensors['adapter.'+name] = p.detach().cpu().contiguous().clone()
        state = optimizer.state.get(p, {})
        if step:
            _require(set(state) == set(FIELDS))
            for field in FIELDS:
                tensor = state[field]
                _require(tensor.device.type == 'cpu' and tensor.dtype == torch.float32
                         and list(tensor.shape) == ([] if field == 'step' else shapes[name]))
                tensors[f'adam.{field}.{name}'] = tensor.detach().cpu().contiguous().clone()
            _require(state['step'].item() == step and (state['exp_avg_sq'] >= 0).all().item())
        else:
            _require(not state)
    _require(all(value.isfinite().all().item() for value in tensors.values()))
    manifest = dict(version=1, kind='qwen_examples', step=step, next_cursor=step,
                    identity=identity, named_shapes=shapes, evidence=evidence)
    _require(len(canonical(manifest)) <= MAX_HEADER_BYTES)
    raw = save(tensors, metadata={'manifest': canonical(manifest).decode('utf-8')})
    digest = hashlib.sha256(raw).hexdigest()
    validate_bytes(raw, step, shapes, identity, digest, rng_bytes=tensors['rng.cpu'].numel())
    return raw, dict(sha256=digest, bytes=len(raw), step=step)


def restore_bytes(raw, step, named, optimizer, identity, expected_digest):
    """Restore actual optimiser/RNG/weights only after full bounded validation.

    The dispatch layer additionally enforces the parent's latest committed save.
    No random restart or missing-state fallback is provided.
    """
    import torch
    from safetensors.torch import load
    shapes = _native_inventory(named, optimizer)
    old_rng = torch.get_rng_state().clone()
    manifest = validate_bytes(raw, step, shapes, identity, expected_digest, rng_bytes=old_rng.numel())
    tensors = load(raw)
    generator = torch.Generator(device='cpu')
    try:
        generator.set_state(tensors['rng.cpu'])
        _require(torch.equal(generator.get_state(), tensors['rng.cpu']))
    except RuntimeError:
        raise ValueError('invalid_custom_checkpoint_rng') from None
    _require(all(value.isfinite().all().item() for value in tensors.values()))
    for name in named:
        if step:
            _require(tensors[f'adam.step.{name}'].item() == step
                     and (tensors[f'adam.exp_avg_sq.{name}'] >= 0).all().item())
    # Stage every value before changing live state. CPU-only matching shapes and
    # dtypes avoid device transfer during the commit below.
    prepared = {p: (tensors['adapter.'+name].clone(),
                     {field: tensors[f'adam.{field}.{name}'].clone() for field in FIELDS} if step else {})
                for name, p in named.items()}
    previous = {p: (p.detach().clone(), optimizer.state.get(p)) for p in named.values()}
    try:
        torch.set_rng_state(tensors['rng.cpu'])
        with torch.no_grad():
            for p, (weight, moments) in prepared.items():
                p.copy_(weight); optimizer.state[p] = moments
    except BaseException:
        torch.set_rng_state(old_rng)
        with torch.no_grad():
            for p, (weight, moments) in previous.items():
                p.copy_(weight)
                if moments is None: optimizer.state.pop(p, None)
                else: optimizer.state[p] = moments
        raise
    return manifest
