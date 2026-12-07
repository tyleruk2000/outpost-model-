"""Export step two: the pinned toolchain, guarded conversion, the GGUF reader and the reference comparison.

Every test uses stand-ins (chat_export_fakes.py): a tiny model folder, a fake llama.cpp
checkout whose converter writes a small GGUF file, and a fake reference reader. None
needs the real llama.cpp, a model, Ollama or the network. The real run is described
in docs/export-for-ollama.md; set MODELLAB_REAL_EXPORT=<folder convert.py wrote> to
re-read real GGUF files with gguf_check.
"""
import json
import os
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chat_export_fakes as fakes  # noqa: E402
from chat_export import convert, gguf_check, guard, reference, toolchain  # noqa: E402

SANDBOX = guard.SANDBOX.is_file()
namespace = {}
exec(fakes.WRITER, namespace)
write_gguf = namespace['write_gguf']


@pytest.fixture
def variants(tmp_path):
    return fakes.variants_folder(tmp_path / 'variants')


def _tools(tmp_path, mode='ok'):
    folder = fakes.checkout(tmp_path / 'llama.cpp', mode)
    return folder, fakes.receipt_for(folder)


def _convert(tmp_path, variants, mode='ok', **kwargs):
    tools, pinned = _tools(tmp_path, mode)
    return convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX, **kwargs)


# --- the pinned checkout -------------------------------------------------------------

def test_toolchain_ready_only_for_the_recorded_checkout(tmp_path):
    tools, pinned = _tools(tmp_path)
    assert toolchain.check(tools, pinned)['state'] == 'ready'
    (tools / 'conversion' / 'base.py').write_text('class TextModel:\n    changed = True\n')
    state = toolchain.check(tools, pinned)
    assert state['state'] == 'different' and 'converter' in state['reason']


def test_toolchain_names_a_missing_checkout_and_a_wrong_commit(tmp_path):
    assert toolchain.check(tmp_path / 'absent', fakes.receipt_for(fakes.checkout(tmp_path / 'x')))['state'] == 'missing'
    tools, pinned = _tools(tmp_path)
    (tools / '.git' / 'HEAD').write_text('2' * 40)
    assert 'commit' in toolchain.check(tools, pinned)['reason']
    (tools / '.git' / 'HEAD').write_text('1' * 40)
    (tools / 'LICENSE').write_text('other')
    assert 'LICENSE' in toolchain.check(tools, pinned)['reason']


@pytest.mark.parametrize('added', ['torch.py', 'numpy/__init__.py', 'gguf-py/safetensors.py',
                                   'gguf-py/gguf/constants.abi3.so', 'conversion/qwen.pyc'])
def test_a_module_added_where_the_converter_imports_from_is_refused(tmp_path, added):
    # The converter imports torch, numpy and safetensors; the checkout and gguf-py come
    # first on its path, so a file like these would run instead and is not in the digest.
    tools, pinned = _tools(tmp_path)
    (tools / added).parent.mkdir(parents=True, exist_ok=True)
    (tools / added).write_text('raise SystemExit(9)\n')
    state = toolchain.check(tools, pinned)
    assert state['state'] == 'different' and 'import' in state['reason']


def test_a_planted_bytecode_cache_is_not_run(tmp_path, variants):
    # A __pycache__ file whose recorded size and time match the source would be run in
    # place of the digested source; the converter is started with its own cache folder.
    import py_compile
    tools, pinned = _tools(tmp_path)
    source = tools / 'conversion' / 'base.py'
    original, stat = source.read_bytes(), source.stat()
    evil = b'raise SystemExit(8)\n'
    source.write_bytes(evil.ljust(len(original), b'#'))
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    import importlib.util
    py_compile.compile(str(source), cfile=importlib.util.cache_from_source(str(source)), doraise=True)
    source.write_bytes(original)
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert toolchain.check(tools, pinned)['state'] == 'ready'
    result = convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)
    assert result['files']['merged-f16.gguf']['check']['passed']


def test_the_committed_receipt_names_one_mit_release():
    pinned = toolchain.read_receipt()['llama_cpp']
    assert pinned['licence'] == 'MIT'
    assert len(pinned['commit']) == 40 and pinned['tag'].startswith('v')
    assert pinned['url'] == 'https://github.com/ggml-org/llama.cpp'
    assert '-DLLAMA_USE_PREBUILT_UI=OFF' in toolchain.read_receipt()['reference_build']['configure']


# --- the GGUF reader and checks ------------------------------------------------------

def test_converted_files_pass_every_check(tmp_path, variants):
    result = _convert(tmp_path, variants)
    for name, variant in (('base-f16.gguf', 'base-fp32'), ('merged-f16.gguf', 'merged-fp32')):
        info = result['files'][name]
        assert info['check']['passed'], [c for c in info['check']['checks'] if not c['passed']]
        assert info['bytes'] == (tmp_path / 'gguf' / name).stat().st_size
        assert info['from'] == variant
    checks = {c['check']: c for c in result['files']['merged-f16.gguf']['check']['checks']}
    point = checks['the recorded coordinate']['detail']
    assert point['gguf'] == struct.unpack('<e', struct.pack('<e', point['fp32']))[0]
    assert checks['every token type matches (normal, control, user-defined, unused)']['detail'][
        'control_by_look'] == ['<|fim_pad|>']
    assert json.loads((tmp_path / 'gguf' / 'receipt.json').read_text()) == result
    assert result['toolchain']['tag'] == 'v0.0.0-test'
    assert not (tmp_path / 'gguf' / 'jobs').exists()


@pytest.mark.parametrize('mode, failed', [
    ('wrong-shape', 'same shapes'),
    ('wrong-value', 'first 256 values'),
    ('template', 'chat template identical'),
    ('bos', 'no beginning-of-text token'),
])
def test_unexpected_gguf_output_is_refused_and_nothing_is_kept(tmp_path, variants, mode, failed):
    with pytest.raises(ValueError, match=failed):
        _convert(tmp_path, variants, mode)
    assert not (tmp_path / 'gguf').exists()
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith('.gguf')] == []


def _settings_and_tensors(model):
    """Write a correct GGUF for one model folder through the fake converter's own logic."""
    out = model.parent / 'direct.gguf'
    ns = {'__file__': str(model.parent / 'none.py')}
    argv = sys.argv
    sys.argv = ['x', str(model), '--outtype', 'f16', '--outfile', str(out)]
    try:
        exec(fakes.CONVERTER, ns)
    finally:
        sys.argv = argv
    return out


def test_reader_refuses_malformed_files(tmp_path, variants):
    good = _settings_and_tensors(variants / 'merged-fp32')
    assert gguf_check.check(good, variants / 'merged-fp32')['passed']
    raw = good.read_bytes()
    (tmp_path / 'magic.gguf').write_bytes(b'GGUX' + raw[4:])
    with pytest.raises(ValueError, match='not a GGUF'):
        gguf_check.read_header(tmp_path / 'magic.gguf')
    (tmp_path / 'short.gguf').write_bytes(raw[:200])
    with pytest.raises(ValueError, match='ended'):
        gguf_check.read_header(tmp_path / 'short.gguf')
    (tmp_path / 'cut.gguf').write_bytes(raw[:-64])
    with pytest.raises(ValueError, match='does not fit'):
        gguf_check.read_header(tmp_path / 'cut.gguf')
    write_gguf(tmp_path / 'quant.gguf', [], [('token_embd.weight', [32], 2, b'\0' * 18)])
    with pytest.raises(ValueError, match='number type'):
        gguf_check.read_header(tmp_path / 'quant.gguf')


def test_a_missing_tensor_and_an_extra_tensor_are_named(tmp_path, variants):
    model = variants / 'merged-fp32'
    good = gguf_check.read_header(_settings_and_tensors(model))
    tensors = []
    for name, t in good.tensors.items():
        if name == 'blk.0.ffn_up.weight':
            continue
        tensors.append((name, t['shape'], 1 if t['type'] == 'F16' else 0, b'\0' * t['bytes']))
    tensors.append(('output.weight', [4, 10], 1, b'\0' * 80))
    kinds = {str: 8, bool: 7, int: 4, float: 6}
    settings = []
    for k, v in good.settings.items():
        if isinstance(v, list):
            settings.append((k, 9, (8 if isinstance(v[0], str) else 5, v)))
        else:
            settings.append((k, kinds[type(v)], v))
    write_gguf(tmp_path / 'odd.gguf', settings, tensors)
    result = gguf_check.check(tmp_path / 'odd.gguf', model)
    names = next(c for c in result['checks'] if c['check'] == 'same tensor names')
    assert not names['passed']
    assert names['detail']['missing'] == ['blk.0.ffn_up.weight']
    assert names['detail']['unexpected'] == ['output.weight']


# --- guarded conversion --------------------------------------------------------------

def test_existing_output_and_unpassed_merge_are_refused_before_any_child(tmp_path):
    variants = fakes.variants_folder(tmp_path / 'variants', passed=False)
    tools, pinned = _tools(tmp_path, 'fail')
    with pytest.raises(ValueError, match='merge step did not pass'):
        convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)
    (tmp_path / 'gguf').mkdir()
    with pytest.raises(ValueError, match='already exists'):
        convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)
    with pytest.raises(ValueError, match='outside the merged copies'):
        convert.convert(variants, variants / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)


def test_changed_merged_copy_and_changed_converter_are_refused(tmp_path, variants):
    tools, pinned = _tools(tmp_path)
    (tools / 'convert_hf_to_gguf.py').write_text('print(1)\n')
    with pytest.raises(ValueError, match='converter'):
        convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)
    tools, pinned = _tools(tmp_path / 'again')
    path = variants / 'merged-fp32' / 'model.safetensors'
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match='changed since'):
        convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)


def test_a_tokenizer_model_file_is_refused_because_sentencepiece_is_not_installed(tmp_path, variants):
    (variants / 'base-fp32' / 'tokenizer.model').write_bytes(b'x')
    tools, pinned = _tools(tmp_path)
    with pytest.raises(ValueError, match='sentencepiece'):
        convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=SANDBOX)


def test_too_large_output_stops_the_child_and_keeps_nothing(tmp_path, variants):
    with pytest.raises(guard.Refused, match='byte limit'):
        _convert(tmp_path, variants, 'huge')
    assert not (tmp_path / 'gguf').exists()


def test_time_limit_stops_the_child(tmp_path, variants):
    with pytest.raises(guard.Refused, match='s limit'):
        _convert(tmp_path, variants, 'sleep', seconds=1)
    assert not (tmp_path / 'gguf').exists()


def test_a_failing_converter_is_reported_with_its_status(tmp_path, variants):
    with pytest.raises(guard.Refused, match='exit status 4'):
        _convert(tmp_path, variants, 'fail')


def test_not_enough_disk_is_refused_before_converting(tmp_path, variants, monkeypatch):
    monkeypatch.setattr(convert.shutil, 'disk_usage', lambda _p: type('U', (), {'free': 10})())
    with pytest.raises(ValueError, match='not enough free disk'):
        _convert(tmp_path, variants)


@pytest.mark.skipif(not SANDBOX, reason='sandbox-exec exists only on macOS')
def test_the_sandbox_refuses_writes_outside_the_job_and_network(tmp_path, variants):
    # The fake converter tries both and exits non-zero if either succeeds.
    result = _convert(tmp_path, variants, 'escape')
    assert result['sandboxed'] is True
    assert not (tmp_path / 'gguf' / 'escaped.txt').exists()


def test_without_sandbox_exec_the_child_is_refused_unless_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, 'SANDBOX', tmp_path / 'no-sandbox-exec')
    with pytest.raises(guard.Refused, match='sandbox-exec is not on this computer'):
        guard.run(tmp_path / 'job', [sys.executable, '-c', 'pass'], reads=[], programs=[], seconds=5,
                  max_output_bytes=10)


def test_profile_quotes_paths_and_refuses_control_characters(tmp_path):
    text = guard.profile(tmp_path / 'a "b"', [tmp_path / 'café'], [Path('/bin/x')])
    assert '(deny network*)' in text and 'café' in text and r'a \"b\"' in text
    with pytest.raises(ValueError):
        guard.profile(tmp_path / 'bad\nname', [], [])


# --- the reference comparison --------------------------------------------------------

FAKE_READER = r'''#!{python}
import struct, sys
ids = {ids}
print('M 3 ' + '{template}'.encode().hex(), flush=True)
for line in sys.stdin:
    if line.startswith('T '):
        print('T ' + ' '.join(map(str, ids)), flush=True)
    elif line.startswith('P '):
        print('P ' + {pieces}[int(line[2:])].hex(), flush=True)
    elif line.startswith('L '):
        parts = line.split()
        n = len(parts) - 2
        with open(parts[1], 'wb') as out:
            out.write(struct.pack('<' + str(3 * n) + 'f', *([1.0, 2.0, 0.5] * n)))
        print(f'L {{n}} 3', flush=True)
'''


def _reader(tmp_path, ids, pieces):
    path = tmp_path / 'reader'
    path.write_text(FAKE_READER.format(python=sys.executable, ids=ids, template='tpl', pieces=pieces))
    path.chmod(0o755)
    return path


def test_reference_reader_replies_are_parsed(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    tools = tmp_path / 'tools'
    (tools / 'build-cpu' / 'bin').mkdir(parents=True)
    reader = _reader(tmp_path, [0, 1], {0: b'a', 1: b'b'})
    monkeypatch.setattr(toolchain, 'REFERENCE_BINARY', '../reader')  # tools/../reader is the fake
    (tmp_path / 'm.gguf').write_bytes(b'')
    template, ids, pieces, logits, _ = reference.read_gguf(tmp_path / 'm.gguf', {'c': [0, 1]}, {'c': 'ab'},
                                                           tools=tools, sandbox=False, work=tmp_path / 'work')
    assert template == 'tpl' and ids == {'c': [0, 1]} and pieces == {'c': [b'a', b'b']}
    assert torch.equal(logits['c'], torch.tensor([[1.0, 2.0, 0.5], [1.0, 2.0, 0.5]]))


def test_same_count_but_different_prompt_ids_fail():
    result = reference.prompt_checks({'c': [1, 2, 3]}, {'c': [1, 2, 4]}, {'c': [b'a', b'b', b'c']}, {'c': 'abc'})
    assert result['prompt_ids_identical'] is False and result['prompt_ids_differ'] == ['c']
    assert result['pieces_rebuild_prompt'] is True
    result = reference.prompt_checks({'c': [1, 2]}, {'c': [1, 2]}, {'c': [b'a', b'x']}, {'c': 'ab'})
    assert result['prompt_ids_identical'] is True and result['pieces_rebuild_prompt'] is False


def test_noisy_near_tie_passes_but_a_clear_swap_fails():
    torch = pytest.importorskip('torch')
    from chat_export import merge
    zeros = [0.0] * 30  # the rest of a small vocabulary, unchanged, so the mean stays small
    reference_logits = {'c': torch.tensor([[5.0, 4.6, *zeros]])}
    near = {'c': torch.tensor([[4.8, 4.85, *zeros]])}   # top two were 0.4 apart: within the 1.0 margin
    assert merge.compare_logits(reference_logits, near, reference.F16_TOLERANCES)['passed']
    near_result = merge.compare_logits(reference_logits, near, reference.F16_TOLERANCES)
    assert near_result['top_id_differences'] == 1 and near_result['top_id_differences_outside_tie_margin'] == 0
    far = {'c': torch.tensor([[5.0, 3.5, *zeros]])}       # a clear leader, 1.5 ahead
    swapped = {'c': torch.tensor([[4.4, 4.6, *zeros]])}
    result = merge.compare_logits(far, swapped, reference.F16_TOLERANCES)
    assert not result['passed'] and result['top_id_differences_outside_tie_margin'] == 1


def test_measure_refuses_without_a_built_reader(tmp_path, variants):
    tools, pinned = _tools(tmp_path)
    with pytest.raises(ValueError):
        reference.measure(variants, tmp_path, 'inputs.json', ['c'], tools=tools, receipt=pinned)


@pytest.mark.skipif(not os.environ.get('MODELLAB_REAL_EXPORT'),
                    reason='set MODELLAB_REAL_EXPORT to a real export step folder (with variants/ and gguf/)')
def test_real_gguf_files_pass_the_reader():
    folder = Path(os.environ['MODELLAB_REAL_EXPORT'])
    for variant in ('base', 'merged'):
        assert gguf_check.check(folder / 'gguf' / f'{variant}-f16.gguf', folder / 'variants' / f'{variant}-fp32')['passed']


def test_a_nested_conversion_or_check_outside_an_app_sandbox_is_refused(tmp_path, variants):
    # --nested trusts the app job's fence; this test process has none.
    tools, pinned = _tools(tmp_path)
    with pytest.raises(ValueError, match='only inside the app job'):
        convert.convert(variants, tmp_path / 'gguf', tools=tools, receipt=pinned, sandbox=False, nested=True)
    with pytest.raises(ValueError, match='nested check'):
        reference.measure(variants, tmp_path, tmp_path / 'inputs.json', ['a'], tools=tools, sandbox=False,
                          nested=True, out=tmp_path)
    assert not (tmp_path / 'gguf').exists()


NESTED = '''
import json, sys
sys.path.insert(0, sys.argv[1])
from chat_export import convert
receipt = json.loads(open(sys.argv[4]).read())
result = convert.convert(sys.argv[2], sys.argv[3], tools=sys.argv[5], receipt=receipt, sandbox=False, nested=True)
print(json.dumps(result['sandboxed']))
'''


@pytest.mark.skipif(not SANDBOX, reason='sandbox-exec exists only on macOS')
def test_a_nested_conversion_runs_inside_one_guarded_app_child(tmp_path, variants, monkeypatch):
    # The app's shape: one guarded child with a receipt runs the whole step; the
    # converter children run inside its fence and group.
    monkeypatch.setattr(guard, 'lock_path', lambda: tmp_path / 'native.lock')
    tools, pinned = _tools(tmp_path)
    (tmp_path / 'pinned.json').write_text(json.dumps(pinned))
    (tmp_path / 'nested.py').write_text(NESTED)
    job = tmp_path / 'jobs' / ('export-' + 'a' * 32)
    ran = guard.run(job, [sys.executable, '-I', '-B', tmp_path / 'nested.py', ROOT, variants,
                          job / 'output' / 'gguf', tmp_path / 'pinned.json', tools],
                    reads=[ROOT, variants, tools, tmp_path, Path(sys.prefix), Path(sys.base_prefix)],
                    programs=guard.executables(sys.executable), seconds=120, max_output_bytes=2**26,
                    receipt=True)
    assert ran['output_bytes'] > 0
    assert (job / 'output' / 'gguf' / 'receipt.json').is_file()
    assert json.loads((job / 'supervisor.json').read_text())['child_exit_confirmed'] is True
