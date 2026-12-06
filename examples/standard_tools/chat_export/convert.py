"""Turn the two FP32 copies into GGUF files with the pinned converter, then check them.

Step two of the export plan (docs/superpowers/plans/2026-12-03-chat-model-fine-tuning.md,
Task 7). It takes the folder merge.py wrote (``base-fp32``, ``merged-fp32`` and
``receipt.json``) and writes one new folder holding ``base-f16.gguf``,
``merged-f16.gguf`` and ``receipt.json``. Both copies go through the same converter
with the same number type (F16, as the plan asks), so any difference between the two
files comes from the adapter and nothing else. The adapter can come from a chat lesson
run or from an own-examples run: merge.py reads both save formats.

Each conversion runs llama.cpp's ``convert_hf_to_gguf.py`` from the checkout that
toolchain.py has checked, as a guarded child (guard.py): no network, writes only into
its own job folder, at most 15 minutes, and at most the expected file size plus
64 MiB. Each file is then read back with gguf_check.py, which does not share code
with the converter. Anything that fails leaves no output folder.

When the app runs this step it starts this whole file as one guarded child of its
own (``--nested``): the converter children then run inside that child's fence
(``sandbox=False`` for them, and no new session, so the app's teardown of its
child's group reaches them).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_export import gguf_check, guard, toolchain  # noqa: E402

HERE = Path(__file__).resolve().parent
# The converter runs with the interpreter running this step (the examples environment).
PYTHON = Path(sys.executable)
VARIANTS = ('base-fp32', 'merged-fp32')
OUTTYPE = 'f16'
SECONDS = 900
HEADER_ALLOWANCE = 64 * 2**20
DISK_RESERVE = 2**30


def output_name(variant):
    """base-fp32 -> base-f16.gguf."""
    return variant.replace('-fp32', f'-{OUTTYPE}') + '.gguf'


def expected_bytes(model_dir):
    """Tensor bytes the F16 file will hold: 2-D weights at 2 bytes, 1-D norms at 4."""
    header, _ = gguf_check.safetensors_header(Path(model_dir) / 'model.safetensors')
    total = 0
    for info in header.values():
        count = 1
        for d in info['shape']:
            count *= d
        total += count * (2 if len(info['shape']) >= 2 else 4)
    return total


def _sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _merge_receipt(variants):
    """The merge step's receipt; refuses a folder whose merge did not pass."""
    receipt = json.loads((variants / 'receipt.json').read_text())
    if not receipt.get('merge_parity', {}).get('passed') or not receipt.get('base_unchanged'):
        raise ValueError('the merge step did not pass, so there is nothing checked to convert')
    for variant in VARIANTS:
        recorded = receipt['variants'][variant]['sha256']
        if _sha256(variants / variant / 'model.safetensors') != recorded:
            raise ValueError(f'{variant} changed since the merge step wrote it')
    return receipt


def convert(variants, out, *, tools=None, python=PYTHON, receipt=None, sandbox=True, seconds=SECONDS, nested=False):
    """Convert both copies in variants into a new folder out and return the receipt.

    ``nested``: this process already runs inside an app job's guard, so the
    converter children run in its fence and its process group.
    """
    if nested and (sandbox or not guard.sandboxed()):
        raise ValueError('a nested conversion runs only inside the app job\'s sandbox, not a second one')
    variants, out = Path(variants).resolve(strict=True), Path(out).absolute()
    if out.exists() or out.is_symlink():
        raise ValueError('output folder already exists')
    if variants == out.resolve() or variants in out.resolve().parents:
        raise ValueError('output folder must be outside the merged copies')
    tools = Path(tools) if tools is not None else toolchain.tools_folder()
    pinned = receipt if receipt is not None else toolchain.read_receipt()
    state = toolchain.check(tools, pinned)
    if state['state'] != 'ready':
        raise ValueError(state['reason'])
    merge_receipt = _merge_receipt(variants)
    for variant in VARIANTS:
        if (variants / variant / 'tokenizer.model').exists():
            raise ValueError('a tokenizer.model file would need sentencepiece, which is not installed')
    limits = {v: expected_bytes(variants / v) + HEADER_ALLOWANCE for v in VARIANTS}
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free
    if free < sum(limits.values()) + DISK_RESERVE:
        raise ValueError(f'not enough free disk: {free:,} bytes free, {sum(limits.values()) + DISK_RESERVE:,} needed')
    stage = Path(tempfile.mkdtemp(prefix='.' + out.name + '-', dir=out.parent))
    try:
        files = {}
        coordinate = merge_receipt['coordinate']
        for variant in VARIANTS:
            job = guard.fresh_job(stage / 'jobs', variant)
            target = job / 'output' / output_name(variant)
            venv = Path(sys.prefix) if Path(python) == PYTHON else Path(python).parent.parent
            # Its own empty bytecode folder: __pycache__ files in the checkout are never read.
            ran = guard.run(job, [python, '-I', '-B', '-X', f'pycache_prefix={job / "cache" / "pycache"}',
                                  HERE / 'convert_child.py', tools, variants / variant,
                                  target, OUTTYPE],
                            reads=[variants / variant, tools, HERE, venv],
                            programs=guard.executables(python), seconds=seconds,
                            max_output_bytes=limits[variant], sandbox=sandbox, new_session=not nested)
            if not target.is_file():
                raise guard.Refused('the converter finished without writing its file')
            final = stage / output_name(variant)
            os.rename(target, final)
            point = {'parameter': coordinate['parameter'], 'row': coordinate['row'], 'column': coordinate['column'],
                     'merged_fp32': coordinate['merged' if variant == 'merged-fp32' else 'base']}
            checked = gguf_check.check(final, variants / variant, outtype=OUTTYPE, coordinate=point)
            if not checked['passed']:
                failed = [c['check'] for c in checked['checks'] if not c['passed']]
                raise ValueError(f'{output_name(variant)} failed its checks: ' + '; '.join(failed))
            files[output_name(variant)] = {'from': variant, 'bytes': final.stat().st_size, 'sha256': _sha256(final),
                                           'seconds': ran['seconds'], 'byte_limit': limits[variant],
                                           'check': checked}
        shutil.rmtree(stage / 'jobs')
        result = {
            'version': 1, 'outtype': OUTTYPE, 'sandboxed': bool(sandbox) or nested,
            'toolchain': {k: pinned['llama_cpp'][k] for k in ('url', 'tag', 'commit', 'licence', 'converter_digest')},
            'merge': {'step': merge_receipt['step'], 'adapter_sha256': merge_receipt['adapter_sha256'],
                      'receipt_sha256': _sha256(variants / 'receipt.json'),
                      'merge_parity_passed': merge_receipt['merge_parity']['passed']},
            'files': files,
        }
        (stage / 'receipt.json').write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False))
        os.rename(stage, out)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    """Command line: convert one merge folder and print what was checked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--variants', required=True, help='the folder merge.py wrote')
    parser.add_argument('--out', required=True, help='new folder to create')
    parser.add_argument('--tools', help='llama.cpp checkout (default tools/llama.cpp)')
    parser.add_argument('--no-sandbox', action='store_true',
                        help='run the converter without sandbox-exec (computers that do not have it)')
    parser.add_argument('--nested', action='store_true',
                        help='run by the app inside its own guarded child: the converters share its fence')
    args = parser.parse_args()
    result = convert(args.variants, args.out, tools=args.tools, sandbox=not (args.no_sandbox or args.nested),
                     nested=args.nested)
    for name, info in result['files'].items():
        print(name, f"{info['bytes']:,} bytes", f"{info['seconds']} s",
              'checks passed' if info['check']['passed'] else 'checks FAILED')


if __name__ == '__main__':
    main()
