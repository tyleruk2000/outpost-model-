"""Read a GGUF file's header by hand and check it against the float model it came from.

Step two's first check (plan Task 7). It uses only the standard library, so it does
not share code with the converter that wrote the file (llama.cpp's gguf-py): a
mistake in one is not repeated by the other.

A GGUF file is: the letters GGUF, a version, the number of tensors and of settings,
the settings (name, type, value), one record per tensor (name, shape, number type,
offset), padding, then the tensor data. Shapes are written smallest dimension first,
so a PyTorch weight of shape (out, in) appears as [in, out]. The bytes are in the
same order in both files.

``check`` compares, against the merged FP32 folder:

- the tensor list: every name (after llama.cpp's renaming), shape and number type,
  and that each tensor's bytes fit inside the file;
- sampled values: the first 256 numbers of every tensor, and one named coordinate,
  must equal the FP32 value rounded to F16 (or be identical for F32 tensors);
- the model settings that decide the arithmetic (layers, widths, heads, rope base,
  norm epsilon, context length);
- the tokeniser: every token's text and type (by the converter's own rule, which
  also makes added tokens written like <|...|> control tokens), the merge list, the end-of-turn and
  padding IDs, no beginning-of-text token added, and the chat template, byte for byte.
"""
import json
import struct
from pathlib import Path

MAGIC = b'GGUF'
SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
MAX_STRING_BYTES = 1024 * 1024
MAX_ITEMS = 1_000_000
MAX_SETTINGS = 10_000
MAX_TENSORS = 100_000
# GGML number types this reader accepts, with bytes per number. Anything else (a
# quantised block type) is refused: this step only writes float files.
FLOAT_TYPES = {0: ('F32', 4), 1: ('F16', 2), 30: ('BF16', 2)}
OUTTYPES = {'f16': (1, 'F16'), 'f32': (0, 'F32')}  # general.file_type and the 2-D tensor type
SAMPLE = 256
# GGUF token types (gguf-py's TokenType): 1 normal, 3 control, 4 user-defined, 5 unused.
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5
LAYER_PARTS = {
    'input_layernorm': 'attn_norm', 'post_attention_layernorm': 'ffn_norm',
    'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v',
    'self_attn.o_proj': 'attn_output', 'self_attn.q_norm': 'attn_q_norm', 'self_attn.k_norm': 'attn_k_norm',
    'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down',
}


class Header:
    """The settings and tensor records of one GGUF file."""

    def __init__(self, version, settings, tensors, data_start, file_bytes):
        self.version, self.settings, self.tensors = version, settings, tensors
        self.data_start, self.file_bytes = data_start, file_bytes


def read_header(path):
    """Read every setting and tensor record. Refuses malformed or oversized headers."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, 'rb') as stream:
        def number(code):
            width = struct.calcsize('<' + code)
            raw = stream.read(width)
            if len(raw) != width:
                raise ValueError('the GGUF file ended inside its header')
            return struct.unpack('<' + code, raw)[0]

        def text():
            length = number('Q')
            if length > MAX_STRING_BYTES:
                raise ValueError('a GGUF string is longer than this reader accepts')
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError('the GGUF file ended inside a string')
            return raw.decode('utf-8', errors='surrogateescape')

        def value(kind, nested=False):
            if kind == 8:
                return text()
            if kind == 9:
                if nested:
                    raise ValueError('a GGUF list inside a list is not read here')
                item, count = number('I'), number('Q')
                if count > MAX_ITEMS:
                    raise ValueError('a GGUF list is longer than this reader accepts')
                if item in SCALARS:
                    code = SCALARS[item]
                    width = struct.calcsize('<' + code)
                    raw = stream.read(width * count)
                    if len(raw) != width * count:
                        raise ValueError('the GGUF file ended inside a list')
                    return list(struct.unpack(f'<{count}{code}', raw))
                return [value(item, nested=True) for _ in range(count)]
            if kind not in SCALARS:
                raise ValueError('unknown GGUF value type')
            return number(SCALARS[kind])

        if stream.read(4) != MAGIC:
            raise ValueError('not a GGUF file')
        version = number('I')
        if version != 3:
            raise ValueError('only GGUF version 3 is read here')
        n_tensors, n_settings = number('Q'), number('Q')
        if n_tensors > MAX_TENSORS or n_settings > MAX_SETTINGS:
            raise ValueError('the GGUF file declares more entries than this reader accepts')
        settings = {}
        for _ in range(n_settings):
            key = text()
            if key in settings:
                raise ValueError('a GGUF setting appears twice: ' + key)
            settings[key] = value(number('I'))
        tensors = {}
        for _ in range(n_tensors):
            name = text()
            dims = [number('Q') for _ in range(number('I'))]
            kind, offset = number('I'), number('Q')
            if name in tensors:
                raise ValueError('a GGUF tensor appears twice: ' + name)
            if kind not in FLOAT_TYPES:
                raise ValueError(f'tensor {name} has a number type this reader does not accept ({kind})')
            count = 1
            for d in dims:
                count *= d
            tensors[name] = {'shape': dims, 'type': FLOAT_TYPES[kind][0], 'offset': offset,
                             'bytes': count * FLOAT_TYPES[kind][1], 'count': count}
        alignment = settings.get('general.alignment', 32)
        here = stream.tell()
    data_start = here + (-here % alignment)
    for name, t in tensors.items():
        if t['offset'] % alignment or data_start + t['offset'] + t['bytes'] > size:
            raise ValueError(f'tensor {name} does not fit inside the file')
    return Header(version, settings, tensors, data_start, size)


def safetensors_header(path):
    """Return ({name: {dtype, shape, data_offsets}}, data_start) from a .safetensors file."""
    with open(path, 'rb') as stream:
        length = struct.unpack('<Q', stream.read(8))[0]
        if length > 64 * 2**20:
            raise ValueError('safetensors header too large')
        header = json.loads(stream.read(length))
    header.pop('__metadata__', None)
    return header, 8 + length


def gguf_name(name):
    """llama.cpp's name for one Hugging Face Qwen3 tensor, or None if it has no counterpart."""
    fixed = {'model.embed_tokens.weight': 'token_embd.weight', 'model.norm.weight': 'output_norm.weight',
             'lm_head.weight': 'output.weight'}
    if name in fixed:
        return fixed[name]
    parts = name.split('.')
    if len(parts) >= 5 and parts[:2] == ['model', 'layers'] and parts[-1] == 'weight':
        part = LAYER_PARTS.get('.'.join(parts[3:-1]))
        if part:
            return f'blk.{int(parts[2])}.{part}.weight'
    return None


def _f16(x):
    """Round one float to the nearest F16 value (ties to even), as the converter's numpy does."""
    return struct.unpack('<e', struct.pack('<e', x))[0]


def _read_numbers(path, start, kind, first, count):
    """Read count numbers of one type from a file, beginning at number index first."""
    code, width = {'F32': ('f', 4), 'F16': ('e', 2)}[kind]
    with open(path, 'rb') as stream:
        stream.seek(start + first * width)
        raw = stream.read(count * width)
    if len(raw) != count * width:
        raise ValueError('file ended inside a tensor')
    return list(struct.unpack(f'<{count}{code}', raw))


def _result(name, passed, detail):
    return {'check': name, 'passed': bool(passed), 'detail': detail}


def _tensor_checks(header, gguf_path, model_dir, outtype, coordinate):
    """Compare names, shapes, types and sampled values with model.safetensors."""
    weights = Path(model_dir) / 'model.safetensors'
    source, source_start = safetensors_header(weights)
    expected = {}
    unmapped = []
    for name, info in source.items():
        target = gguf_name(name)
        if target is None:
            unmapped.append(name)
            continue
        two_d = len(info['shape']) >= 2
        expected[target] = (name, list(reversed(info['shape'])), OUTTYPES[outtype][1] if two_d else 'F32')
    out = [_result('every model weight has a GGUF name', not unmapped,
                   {'unmapped': unmapped[:10], 'weights': len(source)})]
    missing = sorted(set(expected) - set(header.tensors))
    extra = sorted(set(header.tensors) - set(expected))
    out.append(_result('same tensor names', not missing and not extra,
                       {'gguf_tensors': len(header.tensors), 'expected': len(expected),
                        'missing': missing[:10], 'unexpected': extra[:10]}))
    wrong_shape, wrong_type = [], []
    for target, (_, shape, kind) in sorted(expected.items()):
        t = header.tensors.get(target)
        if t is None:
            continue
        if t['shape'] != shape:
            wrong_shape.append(target)
        if t['type'] != kind:
            wrong_type.append(target)
    out.append(_result('same shapes (GGUF lists them smallest first)', not wrong_shape,
                       {'differ': wrong_shape[:10]}))
    out.append(_result(f'2-D weights stored as {OUTTYPES[outtype][1]}, 1-D norms as F32', not wrong_type,
                       {'differ': wrong_type[:10]}))
    differ, sampled = [], 0
    if not missing:
        for target, (name, _, kind) in sorted(expected.items()):
            info, t = source[name], header.tensors[target]
            if info['dtype'] != 'F32':
                differ.append(target)
                continue
            n = min(SAMPLE, t['count'])
            want = _read_numbers(weights, source_start + info['data_offsets'][0], 'F32', 0, n)
            got = _read_numbers(gguf_path, header.data_start + t['offset'], t['type'], 0, n)
            if t['type'] == 'F16':
                want = [_f16(x) for x in want]
            if got != want:
                differ.append(target)
            sampled += n
    out.append(_result(f'first {SAMPLE} values of every tensor equal the FP32 value '
                       f'{"rounded to F16" if outtype == "f16" else "exactly"}',
                       not missing and not differ, {'values_compared': sampled, 'differ': differ[:10]}))
    if coordinate and not missing:
        target = gguf_name(coordinate['parameter'])
        t = header.tensors[target]
        index = coordinate['row'] * t['shape'][0] + coordinate['column']
        got = _read_numbers(gguf_path, header.data_start + t['offset'], t['type'], index, 1)[0]
        fp32 = coordinate['merged_fp32']
        want = _f16(fp32) if t['type'] == 'F16' else fp32
        out.append(_result('the recorded coordinate', got == want,
                           {'tensor': target, 'row': coordinate['row'], 'column': coordinate['column'],
                            'fp32': fp32, 'gguf': got}))
    return out


def _settings_checks(settings, config, outtype):
    """Compare the GGUF model settings with config.json."""
    arch = settings.get('general.architecture')
    pairs = {
        'block_count': config['num_hidden_layers'], 'context_length': config['max_position_embeddings'],
        'embedding_length': config['hidden_size'], 'feed_forward_length': config['intermediate_size'],
        'attention.head_count': config['num_attention_heads'],
        'attention.head_count_kv': config['num_key_value_heads'],
        'attention.key_length': config['head_dim'], 'attention.value_length': config['head_dim'],
    }
    wrong = {k: [settings.get(f'{arch}.{k}'), v] for k, v in pairs.items() if settings.get(f'{arch}.{k}') != v}
    # Stored as float32 in the GGUF file, so compare after the same rounding.
    for key, value in (('rope.freq_base', config['rope_theta']),
                       ('attention.layer_norm_rms_epsilon', config['rms_norm_eps'])):
        got = settings.get(f'{arch}.{key}')
        if got is None or struct.unpack('<f', struct.pack('<f', value))[0] != got:
            wrong[key] = [got, value]
    return [
        _result('architecture is qwen3', arch == 'qwen3' == config['model_type'], {'gguf': arch}),
        _result('file type', settings.get('general.file_type') == OUTTYPES[outtype][0],
                {'gguf': settings.get('general.file_type'), 'expected': OUTTYPES[outtype][0]}),
        _result('model settings match config.json', not wrong, {'differ': wrong, 'compared': len(pairs) + 2}),
    ]


def _tokeniser_checks(settings, model_dir, vocab_size):
    """Compare the token list, types, merges, special IDs and chat template."""
    folder = Path(model_dir)
    tok = json.loads((folder / 'tokenizer.json').read_text(encoding='utf-8'))
    tok_config = json.loads((folder / 'tokenizer_config.json').read_text(encoding='utf-8'))
    by_id = {i: (text, NORMAL) for text, i in tok['model']['vocab'].items()}
    # llama.cpp's converter (conversion/base.py, does_token_look_special) also makes an
    # added token a control token when its text looks like <|...|>, even if
    # tokenizer.json does not mark it special. Count those so the reader can see them.
    promoted = []
    for added in tok['added_tokens']:
        text = added['content']
        looks = text.startswith('<|') and text.endswith('|>')
        if looks and not added['special']:
            promoted.append(text)
        by_id[added['id']] = (text, CONTROL if added['special'] or looks else USER_DEFINED)
    tokens = settings.get('tokenizer.ggml.tokens') or []
    types = settings.get('tokenizer.ggml.token_type') or []
    text_differ, type_differ = [], []
    for i in range(max(len(tokens), vocab_size)):
        want_text, want_type = by_id.get(i, (f'[PAD{i}]', UNUSED))
        if i >= len(tokens) or tokens[i] != want_text:
            text_differ.append(i)
        if i >= len(types) or types[i] != want_type:
            type_differ.append(i)
    merges = [' '.join(m) if isinstance(m, list) else m for m in tok['model']['merges']]
    ids = {text: i for i, (text, _) in by_id.items()}
    special = {
        'eos_token_id': ids.get(tok_config.get('eos_token')),
        'padding_token_id': ids.get(tok_config.get('pad_token')),
    }
    special_wrong = {k: [settings.get('tokenizer.ggml.' + k), v] for k, v in special.items()
                     if settings.get('tokenizer.ggml.' + k) != v}
    template = settings.get('tokenizer.chat_template')
    return [
        _result('tokeniser model is byte-pair (gpt2) with the qwen2 pre-tokeniser',
                settings.get('tokenizer.ggml.model') == 'gpt2' and settings.get('tokenizer.ggml.pre') == 'qwen2',
                {'model': settings.get('tokenizer.ggml.model'), 'pre': settings.get('tokenizer.ggml.pre')}),
        _result('every token text matches tokenizer.json (padding entries named [PADn])', not text_differ,
                {'tokens': len(tokens), 'vocab_size': vocab_size, 'from_tokenizer': len(by_id),
                 'differ': text_differ[:10]}),
        _result('every token type matches (normal, control, user-defined, unused)', not type_differ,
                {'differ': type_differ[:10], 'control_by_look': promoted}),
        _result('merge list identical', settings.get('tokenizer.ggml.merges') == merges,
                {'merges': len(merges)}),
        _result('end-of-turn and padding IDs', not special_wrong, {'expected': special, 'differ': special_wrong}),
        _result('no beginning-of-text token is added', settings.get('tokenizer.ggml.add_bos_token') in (None, False),
                {'add_bos_token': settings.get('tokenizer.ggml.add_bos_token')}),
        _result('chat template identical, byte for byte', template is not None and
                template == tok_config.get('chat_template'),
                {'characters': len(template or '')}),
    ]


def check(gguf_path, model_dir, *, outtype='f16', coordinate=None):
    """Check one GGUF file against the FP32 folder it was converted from.

    coordinate, if given, is {'parameter', 'row', 'column', 'merged_fp32'} for one
    weight to read back. Returns {'passed', 'checks', 'tensors', 'settings', 'bytes'}.
    """
    if outtype not in OUTTYPES:
        raise ValueError('outtype must be f16 or f32')
    config = json.loads((Path(model_dir) / 'config.json').read_text())
    header = read_header(gguf_path)
    checks = (_tensor_checks(header, gguf_path, model_dir, outtype, coordinate)
              + _settings_checks(header.settings, config, outtype)
              + _tokeniser_checks(header.settings, model_dir, config['vocab_size']))
    return {'passed': all(c['passed'] for c in checks), 'checks': checks,
            'tensors': len(header.tensors), 'settings': len(header.settings), 'bytes': header.file_bytes,
            'data_start': header.data_start}
