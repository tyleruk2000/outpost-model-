"""Compare the GGUF files with the FP32 copies through a second program: llama.cpp itself.

Step two's second check (plan Task 7). For each held-back prompt it asks llama.cpp,
reading the GGUF file, for three things and compares them with the FP32 model:

1. the token IDs of the rendered prompt text: they must equal the lesson's IDs exactly
   (not just in number);
2. the text of every one of those tokens: joined, they must give back the prompt's bytes;
3. the logits at every position, compared with PyTorch's on the FP32 copy, within the
   F16 limits below, which were written down before the first measurement.

The reference reader (reference_logits.c) is built against libllama from the pinned
checkout with this computer's own compiler (``--build``); configure and build run
with all network access denied, so nothing is fetched. It runs as a guarded child
(guard.py) on the CPU with float32 K and V caches.

When the app runs this check it starts this whole file as one guarded child of its
own (``--nested --out``): the reader then runs inside that child's fence and process
group, and the receipt is written to ``--out`` (inside the app job's folder) for the
app to move beside the GGUF files.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_export import guard, toolchain  # noqa: E402

HERE = Path(__file__).resolve().parent
# Declared before the first F16 measurement. F16 keeps 11 significant bits, so each
# weight moves by up to about 1 part in 2,000; llama.cpp's CPU code also rounds the
# activations to F16 before each F16 matrix product. Over 28 layers and logits of
# size 10 to 30 that gives differences of a few hundredths, with rarer larger ones.
# The tie margin is twice max_abs, for the same reason as in merge.py.
F16_TOLERANCES = {'max_abs': 0.5, 'mean_abs': 0.02, 'tie_margin': 1.0}
SECONDS = 600
THREADS = 4


def build(tools=None, receipt=None):
    """Build libllama (CPU only) and the reference reader, with the network denied."""
    tools = Path(tools) if tools is not None else toolchain.tools_folder()
    receipt = receipt if receipt is not None else toolchain.read_receipt()
    state = toolchain.check(tools, receipt)
    if state['state'] != 'ready':
        raise ValueError(state['reason'])
    build_cfg = receipt['reference_build']
    folder = tools / build_cfg['build_folder']
    fence = ['/usr/bin/sandbox-exec', '-p', '(version 1)(allow default)(deny network*)']
    env = {'PATH': '/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin', 'HOME': str(folder)}
    subprocess.run([*fence, 'cmake', '-S', str(tools), '-B', str(folder), *build_cfg['configure']],
                   check=True, env=env)
    subprocess.run([*fence, 'cmake', '--build', str(folder), '-j', '8', '--target', build_cfg['target']],
                   check=True, env=env)
    subprocess.run([*fence, 'cc', '-O2', '-Wall', '-Wno-deprecated-declarations', '-I', str(tools / 'include'),
                    '-I', str(tools / 'ggml' / 'include'), str(HERE / 'reference_logits.c'),
                    '-L', str(folder / 'bin'), '-lllama', '-Wl,-rpath,' + str(folder / 'bin'),
                    '-o', str(tools / toolchain.REFERENCE_BINARY)], check=True, env=env)


def read_gguf(gguf, prompts, texts, *, tools, sandbox=True, work, nested=False):
    """Ask the reference reader for token IDs, each token's text and logits. Returns (template, ids, pieces, logits)."""
    import torch
    binary = tools / toolchain.REFERENCE_BINARY
    job = guard.fresh_job(work, Path(gguf).stem)
    requests = []
    for case in sorted(prompts):
        requests.append(b'T ' + texts[case].encode('utf-8').hex().encode())
        requests += [f'P {i}'.encode() for i in prompts[case]]
        out = job / 'output' / f'{case}.f32'
        requests.append(f'L {out} '.encode() + ' '.join(map(str, prompts[case])).encode())
    limit = sum(len(ids) for ids in prompts.values()) * 160_000 * 4 + 2**20
    ran = guard.run(job, [binary, gguf, str(THREADS)], reads=[Path(gguf).parent, tools],
                    programs=guard.executables(binary), seconds=SECONDS, max_output_bytes=limit,
                    stdin=requests, sandbox=sandbox, new_session=not nested)
    lines = iter(ran['lines'])
    start = next(lines).split(' ')
    if start[0] != 'M':
        raise guard.Refused('the reference reader did not start')
    vocab = int(start[1])
    template = bytes.fromhex(start[2]).decode('utf-8') if len(start) > 2 and start[2] else None
    ids, pieces, logits = {}, {}, {}
    for case in sorted(prompts):
        reply = next(lines).split(' ')
        if reply[0] != 'T':
            raise guard.Refused('tokenise failed: ' + ' '.join(reply))
        ids[case] = [int(x) for x in reply[1:]]
        got = []
        for _ in prompts[case]:
            reply = next(lines).split(' ')
            if reply[0] != 'P':
                raise guard.Refused('token text failed')
            got.append(bytes.fromhex(reply[1]) if len(reply) > 1 else b'')
        pieces[case] = got
        reply = next(lines).split(' ')
        if reply[0] != 'L' or int(reply[1]) != len(prompts[case]) or int(reply[2]) != vocab:
            raise guard.Refused('logits failed: ' + ' '.join(reply))
        raw = (job / 'output' / f'{case}.f32').read_bytes()
        logits[case] = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(len(prompts[case]), vocab)
    return template, ids, pieces, logits, ran['seconds']


def prompt_checks(ids, expected, pieces, texts):
    """Exact token IDs (not just their number) and token texts that rebuild each prompt's bytes."""
    id_differ = [c for c in sorted(expected) if ids.get(c) != expected[c]]
    piece_differ = [c for c in sorted(expected) if b''.join(pieces.get(c, [])) != texts[c].encode('utf-8')]
    return {'prompt_ids_identical': not id_differ, 'prompt_ids_differ': id_differ,
            'pieces_rebuild_prompt': not piece_differ, 'pieces_differ': piece_differ}


def _top_changes(base, tuned):
    """{case: positions where the highest-scoring token differs between two models}."""
    return {case: (base[case].argmax(-1) != tuned[case].argmax(-1)).nonzero().reshape(-1).tolist()
            for case in sorted(base)}


def measure(variants, gguf_dir, inputs, cases, *, tools=None, sandbox=True, receipt=None, nested=False, out=None):
    """Run every comparison and return the reference receipt (also written to gguf_dir, or to out)."""
    if nested and (sandbox or out is None or not guard.sandboxed()):
        raise ValueError('a nested check runs inside the app job\'s fence and writes to its own folder')
    import torch
    from chat_export import merge
    variants, gguf_dir = Path(variants).resolve(strict=True), Path(gguf_dir).resolve(strict=True)
    tools = Path(tools) if tools is not None else toolchain.tools_folder()
    state = toolchain.check(tools, receipt)
    if state['state'] != 'ready' or not state['reference']:
        raise ValueError(state['reason'] or 'the reference reader is not built (run with --build)')
    cases_data = json.loads(Path(inputs).read_text())['cases']
    prompts = {c: cases_data[c]['input_ids'] for c in cases}
    texts = {c: cases_data[c]['rendered_prompt'] for c in cases}
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    result = {'version': 1, 'tolerances': F16_TOLERANCES, 'threads': THREADS, 'cases': list(cases),
              'positions': sum(map(len, prompts.values())), 'sandboxed': bool(sandbox) or nested, 'models': {}}
    fp32, native = {}, {}
    target = Path(out).resolve(strict=True) if out is not None else gguf_dir
    work = Path(tempfile.mkdtemp(prefix='.reference-', dir=target if out is not None else gguf_dir.parent))
    try:
        for variant in ('base', 'merged'):
            fp32[variant] = merge._reload_logits(variants / f'{variant}-fp32', prompts)
            template, ids, pieces, native[variant], seconds = read_gguf(
                gguf_dir / f'{variant}-f16.gguf', prompts, texts, tools=tools, sandbox=sandbox, work=work,
                nested=nested)
            prompt = prompt_checks(ids, prompts, pieces, texts)
            tok_config = json.loads((variants / f'{variant}-fp32' / 'tokenizer_config.json').read_text())
            parity = merge.compare_logits(fp32[variant], native[variant], F16_TOLERANCES)
            result['models'][variant] = {
                'gguf_sha256': json.loads((gguf_dir / 'receipt.json').read_text())['files'][f'{variant}-f16.gguf']['sha256'],
                **prompt,
                'template_identical': template == tok_config.get('chat_template'),
                'logits': parity, 'seconds': seconds,
                'passed': prompt['prompt_ids_identical'] and prompt['pieces_rebuild_prompt'] and parity['passed']
                and template == tok_config.get('chat_template'),
            }
        torch_changes, native_changes = _top_changes(fp32['base'], fp32['merged']), _top_changes(native['base'], native['merged'])
        result['update'] = {
            'fp32_top_changes': sum(map(len, torch_changes.values())),
            'gguf_top_changes': sum(map(len, native_changes.values())),
            'same_positions': sum(len(set(torch_changes[c]) & set(native_changes[c])) for c in cases),
        }
        result['passed'] = all(m['passed'] for m in result['models'].values())
        stage = target / '.reference.json'
        stage.write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False))
        os.replace(stage, target / 'reference.json')
        return result
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


def main():
    """Command line: optionally build the reader, then compare and print the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--build', action='store_true', help='build libllama and the reader first')
    parser.add_argument('--variants', help='the folder merge.py wrote')
    parser.add_argument('--gguf', help='the folder convert.py wrote')
    parser.add_argument('--inputs', help='JSON with cases: {name: {input_ids, rendered_prompt}}')
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--tools')
    parser.add_argument('--nested', action='store_true',
                        help='run by the app inside its own guarded child: the reader shares its fence')
    parser.add_argument('--out', help='with --nested: the folder for reference.json')
    args = parser.parse_args()
    tools = Path(args.tools) if args.tools else None
    if args.build:
        build(tools)
    if args.variants:
        result = measure(args.variants, args.gguf, args.inputs, args.cases, tools=tools,
                         sandbox=not args.nested, nested=args.nested, out=args.out)
        summary = {v: {k: m[k] for k in ('prompt_ids_identical', 'pieces_rebuild_prompt', 'template_identical',
                                          'passed')} | {k: m['logits'][k] for k in ('max_abs', 'mean_abs',
                                          'top_id_differences', 'top_id_differences_outside_tie_margin')}
                   for v, m in result['models'].items()}
        print(json.dumps({'models': summary, 'update': result['update'], 'passed': result['passed']}, indent=1))


if __name__ == '__main__':
    main()
