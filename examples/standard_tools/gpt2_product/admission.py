"""Bounded structural admission for compatible local GPT-2 content.

Runs only inside the guarded optional interpreter. Structural success is not
preflight, permission, resource eligibility or public activation. Default proof
limits and original source bytes are never changed.
"""
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import stat
import struct
import sys

import numpy as np
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from gpt2_tuning import inputs
from gpt2_tuning.probe import fullsize_inventory

_read_regular = inputs._read_regular
POLICY_VERSION = 'gpt2-local-product-v1'
ROOT = Path(__file__).resolve().parents[3]
POLICY_FILE = ROOT / 'runtime/gpt2_product/policy.json'
FILE_LIMITS = {**inputs.LIMITS, 'model.safetensors': 497824776}
MAX_BUNDLE_BYTES = 512 * 1024 * 1024


def product_policy() -> dict:
    with POLICY_FILE.open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('Product policy exceeds metadata bound')
    policy = inputs._decode(raw)
    if not isinstance(policy, dict) or policy.get('version') != POLICY_VERSION:
        raise ValueError('Unsupported product policy')
    return policy


def shape_class(config) -> str:
    """Two bounded classes; a large nearly-standard variant cannot fall back."""
    # Bound the effective config even when this helper is called independently.
    dimensions = {key:getattr(config,key) for key, _, _ in inputs.DIMENSION_LIMITS}
    dimensions['n_inner'] = config.n_inner
    inputs._dimensions(dimensions)
    if config.model_type != 'gpt2' or not config.tie_word_embeddings or config.add_cross_attention:
        raise ValueError('Only ordinary tied GPT-2 supported')
    shapes = _development_inventory(config)
    count = sum(math.prod(shape) for shape in shapes.values())
    if count <= inputs.MAX_PARAMETERS:
        return 'development'
    expected = {'n_layer':12, 'n_head':12, 'n_embd':768, 'n_positions':1024, 'vocab_size':50257,
                'activation_function':'gelu_new', 'bos_token_id':50256, 'eos_token_id':50256,
                'attn_pdrop':.1, 'embd_pdrop':.1, 'resid_pdrop':.1}
    if (any(getattr(config, key) != value for key, value in expected.items())
        or config.n_inner not in (None, 3072) or count != 124439808
        or shapes != fullsize_inventory()):
        raise ValueError('Outside development bounds and exact standard GPT-2 architecture')
    return 'standard124m'


def _development_inventory(config):
    width = config.n_embd
    inner = config.n_inner if config.n_inner is not None else 4 * width
    shapes = {'transformer.wte.weight':(config.vocab_size,width),
              'transformer.wpe.weight':(config.n_positions,width),
              'transformer.ln_f.weight':(width,), 'transformer.ln_f.bias':(width,)}
    for layer in range(config.n_layer):
        prefix = f'transformer.h.{layer}.'
        for norm in ('ln_1', 'ln_2'):
            for suffix in ('weight', 'bias'):
                shapes[prefix + norm + '.' + suffix] = (width,)
        for module, shape in (('attn.c_attn',(width,3*width)), ('attn.c_proj',(width,width)),
                              ('mlp.c_fc',(width,inner)), ('mlp.c_proj',(inner,width))):
            shapes[prefix + module + '.weight'] = shape
            shapes[prefix + module + '.bias'] = (shape[1],)
    return dict(sorted(shapes.items()))


def _decode_header(raw: bytes):
    """Match safetensors' UTF-8/scalar-string requirements without loading tensors."""
    try:
        text = raw.decode('utf-8', errors='strict')
        if text.startswith('\ufeff'):
            raise ValueError('Tensor header must be UTF-8 without BOM')
        # Passing text prevents json.loads from auto-detecting UTF-16/UTF-32.
        header = inputs._decode(text)
        pending = [header]
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                value.encode('utf-8', errors='strict')
            elif isinstance(value, dict):
                pending.extend(value.keys())
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
        return header
    except UnicodeError as error:
        raise ValueError('Tensor header requires valid Unicode scalar strings') from error


def validate_header(raw: bytes, payload_bytes: int, config):
    """Validate all names/shapes/contiguous payload intervals without a model.

    Ordering and content hashes are arbitrary; intervals must cover the payload
    exactly once. This rejects trailing data, gaps, aliases and overlapping views.
    """
    kind = shape_class(config)
    limit = 65536 if kind == 'standard124m' else inputs.MAX_HEADER
    if not isinstance(raw, bytes) or not 0 < len(raw) <= limit or type(payload_bytes) is not int or payload_bytes < 0:
        raise ValueError('Header or payload size bound')
    header = _decode_header(raw)
    if not isinstance(header, dict):
        raise ValueError('Tensor header must be an object')
    metadata = header.get('__metadata__')
    if '__metadata__' in header and (not isinstance(metadata, dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in metadata.items())):
        raise ValueError('Only inert string safetensors metadata supported')
    expected = _development_inventory(config)
    if set(header) - {'__metadata__'} != set(expected):
        raise ValueError('Missing or extra tensors')
    inventory = []
    intervals = []
    for name, shape in expected.items():
        record = header[name]
        if (not isinstance(record, dict) or set(record) != {'dtype','shape','data_offsets'}
            or record['dtype'] != 'F32' or not isinstance(record['shape'], list)
            or any(type(dim) is not int for dim in record['shape']) or tuple(record['shape']) != shape):
            raise ValueError('Wrong dtype or architecture shape')
        offsets = record['data_offsets']
        elements = math.prod(shape)
        if (not isinstance(offsets, list) or len(offsets) != 2 or any(type(value) is not int for value in offsets)
            or offsets[0] < 0 or offsets[1] - offsets[0] != elements * 4 or offsets[1] > payload_bytes):
            raise ValueError('Malformed tensor byte offsets')
        intervals.append(tuple(offsets))
        inventory.append(inputs.TensorRecord(name, shape, 'F32', elements))
    cursor = 0
    for start, stop in sorted(intervals):
        if start != cursor:
            raise ValueError('Overlapping or gapped tensor payload')
        cursor = stop
    if cursor != payload_bytes:
        raise ValueError('Trailing payload bytes')
    count = sum(record.elements for record in inventory)
    if kind == 'standard124m' and (count != 124439808 or payload_bytes != 497759232 or len(inventory) != 148):
        raise ValueError('Standard GPT-2 payload differs')
    if kind == 'development' and count > inputs.MAX_PARAMETERS:
        raise ValueError('Development parameter bound')
    return tuple(inventory), count


def _checked_graph(data: bytes):
    graph = inputs._decode(data)
    if not isinstance(graph, dict) or 'post_processor' not in graph:
        raise ValueError('Invalid or incomplete tokeniser graph')
    processor = graph.get('post_processor')
    if processor is not None:
        if (not isinstance(processor, dict) or set(processor) != {'type','add_prefix_space','trim_offsets','use_regex'}
            or processor['type'] != 'ByteLevel'
            or any(type(processor[key]) is not bool for key in ('add_prefix_space','trim_offsets','use_regex'))):
            raise ValueError('Only the exact offset-only ByteLevel postprocessor is supported')
    # Remove only the offset processor in a temporary validation representation.
    # The original bytes remain unchanged and are used for the actual encoder.
    validation = {**graph, 'post_processor':None}
    encoded = inputs._json(validation).encode()
    inputs._checked_tokeniser_graph(encoded)
    return encoded


def _tokeniser(files):
    original = next(f for f in files if f.name == 'tokenizer.json')
    validation = _checked_graph(original.data)
    temporary = tuple(replace(f, data=validation, length=len(validation), sha256=inputs._digest(validation))
                      if f.name == 'tokenizer.json' else f for f in files)
    # Reuse the reviewed metadata/special-token/dictionary checks. No source file
    # or retained receipt is rewritten. This encoder is only a checked reference.
    checked = inputs._tokeniser(temporary)
    backend = Tokenizer.from_str(original.data.decode('utf-8'))
    tok = PreTrainedTokenizerFast(tokenizer_object=backend,
        bos_token=checked.bos_token, eos_token=checked.eos_token,
        unk_token=checked.unk_token, pad_token=checked.pad_token)
    if tok.get_vocab() != checked.get_vocab():
        raise ValueError('Original tokeniser dictionary changed')
    return tok


def open_product_tokeniser(base):
    """Product preparation uses this for the reviewed offset-only extension."""
    tok = _tokeniser(base.files)
    if inputs.tokeniser_identity(tok) != base.tokeniser_sha256:
        raise ValueError('Original tokeniser identity differs')
    return tok


def inspect_product_base(directory: Path, *, policy: dict) -> inputs.BaseReceipt:
    if inputs._json(policy) != inputs._json(product_policy()):
        raise ValueError('Product policy differs from frozen policy')
    directory = Path(directory)
    ancestors = inputs._plain_ancestors(directory)
    before = inputs._stamp(directory.lstat())
    names = sorted(p.name for p in directory.iterdir())
    if not inputs.REQUIRED.issubset(names) or set(names) - FILE_LIMITS.keys():
        raise ValueError('Unsupported or incomplete local bundle inventory')
    total = 0
    for name in names:
        info = (directory / name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > FILE_LIMITS[name]:
            raise ValueError('Expected bounded plain single-link file')
        total += info.st_size
    if total > MAX_BUNDLE_BYTES:
        raise ValueError('Bundle exceeds 512 MiB')
    config_data, config_stamp = _read_regular(directory, 'config.json', FILE_LIMITS['config.json'])
    raw = inputs._decode(config_data)
    config = inputs._checked_config(raw)
    for key in ('dtype', 'torch_dtype'):
        if raw.get(key) not in (None, 'float32', 'torch.float32'):
            raise ValueError('Only declared float32 source weights supported')
    kind = shape_class(config)
    weights_limit = 497824776 if kind == 'standard124m' else inputs.MAX_WEIGHTS
    if (directory / 'model.safetensors').lstat().st_size > weights_limit:
        raise ValueError('Weights exceed architecture policy')
    files = []
    stamps = {'config.json':config_stamp}
    for name in names:
        if name == 'config.json':
            data = config_data
        else:
            data, stamps[name] = _read_regular(directory, name, weights_limit if name == 'model.safetensors' else FILE_LIMITS[name])
        files.append(inputs.CheckedFile(name, len(data), inputs._digest(data), data))
    content = {f.name:f.data for f in files}
    weights = content['model.safetensors']
    if len(weights) < 8:
        raise ValueError('Truncated weights container')
    size = struct.unpack('<Q', weights[:8])[0]
    header_limit = 65536 if kind == 'standard124m' else inputs.MAX_HEADER
    if not 0 < size <= header_limit or size > len(weights) - 8:
        raise ValueError('Excessive weights header')
    inventory, count = validate_header(weights[8:8+size], len(weights)-8-size, config)
    payload = memoryview(weights)[8+size:]
    for start in range(0, len(payload), 1024*1024):
        if not np.isfinite(np.frombuffer(payload[start:start+1024*1024], dtype='<f4')).all():
            raise ValueError('Non-finite weight values')
    tok = _tokeniser(files)
    if len(tok) != config.vocab_size or set(tok.get_vocab().values()) != set(range(config.vocab_size)) or tok.eos_token_id is None:
        raise ValueError('Inconsistent original dictionary')
    for key in ('bos_token_id', 'eos_token_id', 'pad_token_id'):
        value = raw.get(key)
        if value is not None and (type(value) is not int or value != getattr(tok, key)):
            raise ValueError('Inconsistent original special IDs')
    if kind == 'standard124m' and (tok.eos_token_id != 50256 or tok.bos_token_id != 50256):
        raise ValueError('Standard GPT-2 special IDs differ')
    identity = inputs.tokeniser_identity(tok)
    recorded = raw.get('standard_tools_tokeniser_sha256')
    if recorded is not None and recorded != identity:
        raise ValueError('Recorded original dictionary identity mismatch')
    versions = (('python',sys.version.split()[0]),) + tuple((name,importlib.metadata.version(name)) for name in ('torch','transformers','tokenizers','peft','safetensors'))
    # Keep the numerical BaseReceipt contract exactly compatible. Task 2's owned
    # AssetInfo/receipt separately binds product policy/source/runtime/guard IDs.
    manifest = {'files':[(f.name,f.length,f.sha256) for f in files], 'runtime':versions, 'recipe':inputs.RECIPE_JSON}
    result = inputs.BaseReceipt(inputs._digest(inputs._json(manifest).encode()),tuple(files),inputs._json(raw),identity,
        'matches_recorded_identity' if recorded else 'original_pairing_unknown', 'GPT2LMHeadModel',inventory,count,versions,
        tok.eos_token_id,tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,min(64,config.n_positions),
        compatibility='checked_product_'+kind+'_structure',hardware_readiness='unavailable_requires_preflight_and_approval')
    if (inputs._stamp(directory.lstat()) != before or names != sorted(p.name for p in directory.iterdir())
        or inputs._plain_ancestors(directory) != ancestors):
        raise ValueError('Source directory changed during admission')
    for name, stamp in stamps.items():
        if inputs._stamp((directory/name).lstat()) != stamp:
            raise ValueError('Source file changed during admission')
    return result
