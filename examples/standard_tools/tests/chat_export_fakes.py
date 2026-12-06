"""Stand-ins for the export tests: a tiny FP32 model folder, a GGUF writer and a fake llama.cpp checkout.

Nothing here needs the real llama.cpp, a model download or the network. The fake
converter writes a GGUF file the way the real one does for Qwen3 (names, reversed
shapes, F16 2-D weights, F32 norms, the tokeniser and its template), and can be told
to misbehave through ``mode.txt`` in the fake checkout.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

# Shared with the fake converter, which runs as a separate process: kept as source.
WRITER = r'''
import struct

def _text(value):
    raw = value.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw

def _value(kind, value):
    if kind == 8:
        return _text(value)
    if kind == 9:
        item, items = value
        return struct.pack('<IQ', item, len(items)) + b''.join(_value(item, v) for v in items)
    code = {0: 'B', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q'}[kind]
    return struct.pack('<' + code, value)

def write_gguf(path, settings, tensors, *, magic=b'GGUF', version=3, alignment=32, truncate=0):
    """settings: [(key, kind, value)]; tensors: [(name, dims, ggml_type, raw bytes)]."""
    head = magic + struct.pack('<IQQ', version, len(tensors), len(settings))
    for key, kind, value in settings:
        head += _text(key) + struct.pack('<I', kind) + _value(kind, value)
    offset, infos, blobs = 0, b'', []
    for name, dims, kind, raw in tensors:
        infos += _text(name) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims)
        infos += struct.pack('<IQ', kind, offset)
        pad = -len(raw) % alignment
        blobs.append(raw + b'\0' * pad)
        offset += len(raw) + pad
    head += infos
    head += b'\0' * (-len(head) % alignment)
    data = head + b''.join(blobs)
    with open(path, 'wb') as stream:
        stream.write(data[:len(data) - truncate] if truncate else data)
'''

CONVERTER = WRITER + r'''
import json, sys, time
from pathlib import Path

PARTS = {'input_layernorm': 'attn_norm', 'post_attention_layernorm': 'ffn_norm', 'self_attn.q_proj': 'attn_q',
         'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
         'self_attn.q_norm': 'attn_q_norm', 'self_attn.k_norm': 'attn_k_norm', 'mlp.gate_proj': 'ffn_gate',
         'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down'}

def rename(name):
    if name == 'model.embed_tokens.weight':
        return 'token_embd.weight'
    if name == 'model.norm.weight':
        return 'output_norm.weight'
    p = name.split('.')
    return f'blk.{p[2]}.{PARTS[".".join(p[3:-1])]}.weight'

def main():
    args = sys.argv[1:]
    model, out = Path(args[0]), Path(args[args.index('--outfile') + 1])
    here = Path(__file__).resolve().parent
    mode = (here / 'mode.txt').read_text().strip() if (here / 'mode.txt').exists() else 'ok'
    if mode == 'fail':
        raise SystemExit(4)
    if mode == 'sleep':
        time.sleep(30)
    if mode == 'escape':
        import socket
        try:
            (out.parent.parent.parent / 'escaped.txt').write_text('outside')
            raise SystemExit(5)
        except PermissionError:
            pass
        try:
            socket.create_connection(('127.0.0.1', 9), timeout=1)
            raise SystemExit(6)
        except PermissionError:
            pass
        except OSError as error:
            if error.errno not in (1, 13):
                raise SystemExit(7)
    config = json.loads((model / 'config.json').read_text())
    raw = (model / 'model.safetensors').read_bytes()
    n = struct.unpack('<Q', raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    header.pop('__metadata__', None)
    tensors = []
    for name, info in sorted(header.items()):
        start, end = info['data_offsets']
        values = struct.unpack(f'<{(end - start) // 4}f', raw[8 + n + start:8 + n + end])
        dims = list(reversed(info['shape']))
        if mode == 'wrong-shape' and name.endswith('k_proj.weight'):
            dims = dims[::-1]
        if len(info['shape']) >= 2:
            if mode == 'wrong-value' and name.endswith('q_proj.weight'):
                values = (values[0] + 0.5,) + values[1:]
            tensors.append((rename(name), dims, 1, struct.pack(f'<{len(values)}e', *values)))
        else:
            tensors.append((rename(name), dims, 0, struct.pack(f'<{len(values)}f', *values)))
    tok = json.loads((model / 'tokenizer.json').read_text())
    tok_config = json.loads((model / 'tokenizer_config.json').read_text())
    by_id = {i: (t, 1) for t, i in tok['model']['vocab'].items()}
    for added in tok['added_tokens']:
        looks = added['content'].startswith('<|') and added['content'].endswith('|>')
        by_id[added['id']] = (added['content'], 3 if added['special'] or looks else 4)
    tokens = [by_id.get(i, (f'[PAD{i}]', 5)) for i in range(config['vocab_size'])]
    ids = {t: i for i, (t, _) in by_id.items()}
    arch = 'qwen3'
    template = tok_config['chat_template'] + (' changed' if mode == 'template' else '')
    settings = [
        ('general.architecture', 8, arch), ('general.file_type', 4, 1),
        (f'{arch}.block_count', 4, config['num_hidden_layers']),
        (f'{arch}.context_length', 4, config['max_position_embeddings']),
        (f'{arch}.embedding_length', 4, config['hidden_size']),
        (f'{arch}.feed_forward_length', 4, config['intermediate_size']),
        (f'{arch}.attention.head_count', 4, config['num_attention_heads']),
        (f'{arch}.attention.head_count_kv', 4, config['num_key_value_heads']),
        (f'{arch}.attention.key_length', 4, config['head_dim']),
        (f'{arch}.attention.value_length', 4, config['head_dim']),
        (f'{arch}.rope.freq_base', 6, config['rope_theta']),
        (f'{arch}.attention.layer_norm_rms_epsilon', 6, config['rms_norm_eps']),
        ('tokenizer.ggml.model', 8, 'gpt2'), ('tokenizer.ggml.pre', 8, 'qwen2'),
        ('tokenizer.ggml.tokens', 9, (8, [t for t, _ in tokens])),
        ('tokenizer.ggml.token_type', 9, (5, [k for _, k in tokens])),
        ('tokenizer.ggml.merges', 9, (8, [' '.join(m) for m in tok['model']['merges']])),
        ('tokenizer.ggml.eos_token_id', 4, ids[tok_config['eos_token']]),
        ('tokenizer.ggml.padding_token_id', 4, ids[tok_config['pad_token']]),
        ('tokenizer.ggml.add_bos_token', 7, mode == 'bos'),
        ('tokenizer.chat_template', 8, template),
    ]
    write_gguf(out, settings, tensors)
    if mode == 'huge':
        with open(out, 'ab') as stream:
            stream.write(b'\0' * (64 * 2**20 + 2**20))

main()
'''


def _safetensors(path, tensors):
    """Write {name: (shape, [floats])} as an FP32 safetensors file, with the standard library."""
    header, blobs, offset = {}, [], 0
    for name, (shape, values) in sorted(tensors.items()):
        raw = struct.pack(f'<{len(values)}f', *values)
        header[name] = {'dtype': 'F32', 'shape': list(shape), 'data_offsets': [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    text += b' ' * (-len(text) % 8)
    Path(path).write_bytes(struct.pack('<Q', len(text)) + text + b''.join(blobs))


CONFIG = {'model_type': 'qwen3', 'architectures': ['Qwen3ForCausalLM'], 'vocab_size': 10, 'hidden_size': 4,
          'intermediate_size': 6, 'num_hidden_layers': 1, 'num_attention_heads': 2, 'num_key_value_heads': 1,
          'head_dim': 2, 'max_position_embeddings': 64, 'rope_theta': 1000000, 'rms_norm_eps': 1e-6,
          'tie_word_embeddings': True}
SHAPES = {'model.embed_tokens.weight': (10, 4), 'model.norm.weight': (4,),
          'model.layers.0.input_layernorm.weight': (4,), 'model.layers.0.post_attention_layernorm.weight': (4,),
          'model.layers.0.self_attn.q_proj.weight': (4, 4), 'model.layers.0.self_attn.k_proj.weight': (2, 4),
          'model.layers.0.self_attn.v_proj.weight': (2, 4), 'model.layers.0.self_attn.o_proj.weight': (4, 4),
          'model.layers.0.self_attn.q_norm.weight': (2,), 'model.layers.0.self_attn.k_norm.weight': (2,),
          'model.layers.0.mlp.gate_proj.weight': (6, 4), 'model.layers.0.mlp.up_proj.weight': (6, 4),
          'model.layers.0.mlp.down_proj.weight': (4, 6)}
TOKENISER = {'model': {'type': 'BPE', 'vocab': {'a': 0, 'b': 1, 'ab': 2, 'Ġ': 3, 'c': 4},
                       'merges': [['a', 'b']]},
             'added_tokens': [{'id': 5, 'content': '<|im_end|>', 'special': True},
                              {'id': 6, 'content': '<|endoftext|>', 'special': True},
                              {'id': 7, 'content': '<|fim_pad|>', 'special': False},
                              {'id': 8, 'content': '<think>', 'special': False}]}
TOKENISER_CONFIG = {'eos_token': '<|im_end|>', 'pad_token': '<|endoftext|>',
                    'chat_template': '{% for m in messages %}{{ m.content }}{% endfor %}'}


def model_folder(folder, shift=0.0):
    """A tiny FP32 Qwen3-shaped folder with tokeniser files. shift changes q_proj's values."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    tensors = {}
    for i, (name, shape) in enumerate(sorted(SHAPES.items())):
        count = 1
        for d in shape:
            count *= d
        values = [((i * 31 + j * 7) % 19 - 9) / 37.0 for j in range(count)]
        if name.endswith('q_proj.weight'):
            values = [v + shift for v in values]
        tensors[name] = (shape, values)
    _safetensors(folder / 'model.safetensors', tensors)
    (folder / 'config.json').write_text(json.dumps(CONFIG))
    (folder / 'tokenizer.json').write_text(json.dumps(TOKENISER))
    (folder / 'tokenizer_config.json').write_text(json.dumps(TOKENISER_CONFIG))
    (folder / 'LICENSE').write_text('stand-in licence')
    return folder


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def variants_folder(root, *, passed=True):
    """What merge.py writes: base-fp32, merged-fp32 and a receipt naming one coordinate."""
    root = Path(root)
    model_folder(root / 'base-fp32')
    model_folder(root / 'merged-fp32', shift=0.001)
    name = 'model.layers.0.self_attn.q_proj.weight'
    header = json.loads((root / 'base-fp32' / 'model.safetensors').read_bytes()[8:][
        :struct.unpack('<Q', (root / 'base-fp32' / 'model.safetensors').read_bytes()[:8])[0]])

    def value(variant, index):
        raw = (root / variant / 'model.safetensors').read_bytes()
        n = struct.unpack('<Q', raw[:8])[0]
        start = header[name]['data_offsets'][0] + 4 * index
        return struct.unpack('<f', raw[8 + n + start:8 + n + start + 4])[0]

    receipt = {'version': 1, 'step': 12, 'adapter_sha256': 'a' * 64, 'base_unchanged': True,
               'merge_parity': {'passed': passed, 'max_abs': 1e-5, 'mean_abs': 1e-6, 'positions': 3,
                                'top_id_differences': 0, 'tolerances': {}},
               'tuned_versus_base': {'max_abs': 1.0, 'mean_abs': 0.1, 'positions': 3, 'top_id_differences': 1},
               'coordinate': {'parameter': name, 'row': 1, 'column': 2, 'scale': 2.0, 'b_times_a': 0.0005,
                              'base': value('base-fp32', 6), 'merged': value('merged-fp32', 6)},
               'variants': {v: {'sha256': _sha(root / v / 'model.safetensors'),
                                'bytes': (root / v / 'model.safetensors').stat().st_size, 'tensors': len(SHAPES)}
                            for v in ('base-fp32', 'merged-fp32')}}
    (root / 'receipt.json').write_text(json.dumps(receipt))
    return root


def checkout(folder, mode='ok'):
    """A fake llama.cpp checkout: the converter, its packages, LICENSE and a detached .git/HEAD."""
    folder = Path(folder)
    (folder / 'conversion').mkdir(parents=True)
    (folder / 'gguf-py' / 'gguf').mkdir(parents=True)
    (folder / '.git').mkdir()
    (folder / '.git' / 'HEAD').write_text('1' * 40 + '\n')
    (folder / 'LICENSE').write_text('MIT License (stand-in)\n')
    (folder / 'conversion' / '__init__.py').write_text('')
    (folder / 'conversion' / 'base.py').write_text('class TextModel:\n    pass\n')
    (folder / 'gguf-py' / 'gguf' / '__init__.py').write_text('')
    (folder / 'convert_hf_to_gguf.py').write_text(CONVERTER)
    (folder / 'mode.txt').write_text(mode)
    return folder


def receipt_for(folder):
    """A toolchain receipt matching a fake checkout."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from chat_export import toolchain
    return {'llama_cpp': {'url': 'https://example.invalid/llama.cpp', 'tag': 'v0.0.0-test', 'commit': '1' * 40,
                          'licence': 'MIT', 'licence_sha256': _sha(Path(folder) / 'LICENSE'),
                          'converter_digest': toolchain.converter_digest(folder),
                          'importable': toolchain.importable(folder)},
            'reference_build': {}}
