"""Read a chat lesson step's export folder, and import its checked GGUF into Ollama on request.

The export has three steps (docs/export-for-ollama.md). The first two run from the app
as guarded children (tuning/chat_export_jobs.py) or as commands in Terminal:

1. merge  (examples/standard_tools/chat_export/merge.py)     -> variants/  two FP32 copies
2. convert (chat_export/convert.py, then chat_export/reference.py) -> gguf/  two F16 GGUF files
3. import (this module, only when the person presses Import)   -> one model in their Ollama

Every step writes into ``<data>/chat-export/<run>/step-<n>/`` for a chat lesson run, or
``<data>/qwen-export/<run>/step-<n>/`` for an own-examples run (``root``). Reading the status opens
no model, runs nothing and contacts nothing: it reads the receipts each step wrote and
checks the files' sizes against them.

The import is the only part that changes anything outside the lab's data folder. It
adds one model to the person's Ollama, so it runs only from an explicit request that
repeats the model name and the file's SHA-256 from the preview. It refuses a name that
already exists (it never overwrites), re-hashes the file first, and runs
``ollama create`` with a fixed Modelfile and a time limit.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from modellab.config import REPO_ROOT
from modellab.errors import LabError
from modellab.knowledge.ollama_transport import endpoint

ROOT_NAME = 'chat-export'
OWN_ROOT = 'qwen-export'
# Each export root and the run IDs it holds: chat lesson runs, own-examples runs.
ROOTS = {ROOT_NAME: re.compile(r'[0-9a-f]{6,64}'),
         OWN_ROOT: re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')}
STEPS = (0, 1, 4, 8, 12)
OUTTYPE = 'f16'
CREATE_SECONDS = 600
LIST_SECONDS = 30
MAX_LIST_BYTES = 1024 * 1024
DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434'
# The lesson's held-back replies use greedy decoding, no thinking and at most 64 new
# tokens (runtime/chat_tuning/policy.json, "decoding"). There is no TEMPLATE line: the
# GGUF file carries Qwen3's own chat template, checked byte for byte against
# tokenizer_config.json, and Ollama 0.40.16 used that template for chat in the
# isolated check (its log: selected=gguf_chat_template) even when a Go TEMPLATE was
# given. The lesson's replies need thinking off, which a chat request asks for with
# "think": false (ollama run: --think=false).
PARAMETERS = (('stop', '"<|im_end|>"'), ('stop', '"<|im_start|>"'), ('stop', '"<|endoftext|>"'),
              ('temperature', '0'), ('num_predict', '64'), ('num_ctx', '4096'))
_import_lock = threading.Lock()
# Set only while run_import works, so a deletion holding _import_lock is not mistaken for an import.
_importing = threading.Event()


def _toolchain():
    """The examples' stdlib-only toolchain checker, loaded from its file."""
    path = REPO_ROOT / 'examples' / 'standard_tools' / 'chat_export' / 'toolchain.py'
    spec = importlib.util.spec_from_file_location('modellab_chat_export_toolchain', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def folder(data_dir, run_id, step, root=ROOT_NAME) -> Path:
    """The one export folder for a saved step."""
    if (root not in ROOTS or type(run_id) is not str or not ROOTS[root].fullmatch(run_id)
            or step not in STEPS):
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404)
    return Path(data_dir) / root / run_id / f'step-{step}'


def _json(path):
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 2**20:
            return None
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _merge(base):
    receipt = _json(base / 'variants' / 'receipt.json')
    if receipt is None:
        return {'state': 'absent'}
    try:
        variants = {name: {'bytes': v['bytes'], 'sha256': v['sha256'], 'tensors': v['tensors']}
                    for name, v in receipt['variants'].items()}
        present = all((base / 'variants' / n / 'model.safetensors').is_file()
                      and (base / 'variants' / n / 'model.safetensors').stat().st_size == v['bytes']
                      for n, v in variants.items())
        keep = ('max_abs', 'mean_abs', 'positions', 'top_id_differences')
        return {'state': 'ready' if present and receipt['merge_parity']['passed'] else 'invalid',
                'step': receipt['step'], 'adapter_sha256': receipt['adapter_sha256'], 'variants': variants,
                'merge_parity': {k: receipt['merge_parity'][k] for k in (*keep, 'tolerances', 'passed')},
                'tuned_versus_base': {k: receipt['tuned_versus_base'][k] for k in keep},
                'coordinate': {k: receipt['coordinate'][k] for k in
                               ('parameter', 'row', 'column', 'scale', 'b_times_a', 'base', 'merged')},
                'reason': None if present else 'A merged copy is missing or a different size from its receipt.'}
    except (KeyError, TypeError):
        return {'state': 'invalid', 'reason': 'The merge receipt is not one this lab wrote.'}


def _convert(base, merge):
    receipt = _json(base / 'gguf' / 'receipt.json')
    if receipt is None:
        return {'state': 'absent'}
    try:
        files = {}
        for name, info in receipt['files'].items():
            path = base / 'gguf' / name
            files[name] = {'bytes': info['bytes'], 'sha256': info['sha256'], 'seconds': info['seconds'],
                           'present': path.is_file() and path.stat().st_size == info['bytes'],
                           'checks': [{'check': c['check'], 'passed': c['passed']} for c in info['check']['checks']],
                           'passed': info['check']['passed']}
        matches = (merge.get('state') == 'ready' and receipt['merge']['adapter_sha256'] == merge['adapter_sha256']
                   and _sha256(base / 'variants' / 'receipt.json') == receipt['merge']['receipt_sha256'])
        ok = matches and all(f['present'] and f['passed'] for f in files.values()) and receipt['outtype'] == OUTTYPE
        point = next((c['detail'] for c in receipt['files'].get(f'merged-{OUTTYPE}.gguf', {}).get('check', {}).get('checks', [])
                      if c['check'] == 'the recorded coordinate'), None)
        return {'state': 'ready' if ok else 'invalid', 'outtype': receipt['outtype'], 'files': files,
                'coordinate': point,
                'toolchain': receipt['toolchain'], 'sandboxed': receipt['sandboxed'],
                'reason': None if ok else 'The GGUF files do not match their receipt or the merged copies.'}
    except (KeyError, TypeError, OSError):
        return {'state': 'invalid', 'reason': 'The conversion receipt is not one this lab wrote.'}


def _reference(base, convert):
    receipt = _json(base / 'gguf' / 'reference.json')
    if receipt is None:
        return {'state': 'absent'}
    try:
        models = {}
        for name, m in receipt['models'].items():
            recorded = convert.get('files', {}).get(f'{name}-{OUTTYPE}.gguf', {}).get('sha256')
            models[name] = {'passed': m['passed'] and m['gguf_sha256'] == recorded,
                            'prompt_ids_identical': m['prompt_ids_identical'],
                            'pieces_rebuild_prompt': m['pieces_rebuild_prompt'],
                            'template_identical': m['template_identical'],
                            **{k: m['logits'][k] for k in ('max_abs', 'mean_abs', 'positions', 'top_id_differences')}}
        ok = convert.get('state') == 'ready' and all(m['passed'] for m in models.values()) and set(models) == {'base', 'merged'}
        return {'state': 'ready' if ok else 'invalid', 'tolerances': receipt['tolerances'], 'models': models,
                'update': receipt['update'],
                'reason': None if ok else 'The reference check failed or was made on other files.'}
    except (KeyError, TypeError):
        return {'state': 'invalid', 'reason': 'The reference receipt is not one this lab wrote.'}


def _ollama_check(base, convert):
    record = _json(base / 'ollama' / 'check.json')
    if record is None:
        return {'state': 'absent'}
    try:
        replies = record['tuned'] + record['base']
        files = {name: f['sha256'] for name, f in convert.get('files', {}).items()}
        ok = record['passed'] and record['your_store']['unchanged'] and record['gguf_sha256'] == files
        return {'state': 'ready' if ok else 'invalid', 'ollama_version': record['ollama_version'],
                'date': record['started'][:10], 'replies': len(replies), 'same': sum(r['same'] for r in replies),
                'your_store_unchanged': record['your_store']['unchanged'],
                'template': (record.get('template_selection') or [None])[0],
                'reason': None if ok else 'The separate Ollama check failed or was made on other files.'}
    except (KeyError, TypeError):
        return {'state': 'invalid', 'reason': 'The Ollama check record is not one this lab wrote.'}


def _tools():
    try:
        checker = _toolchain()
        state = checker.check()
    except (OSError, ValueError, KeyError) as error:
        return {'state': 'missing', 'reason': f'The toolchain receipt could not be read ({type(error).__name__}).'}
    return {k: state.get(k) for k in ('state', 'reason', 'folder', 'tag', 'commit', 'licence', 'reference')}


def ollama_binary():
    """The Ollama program the import would run, or None."""
    found = os.environ.get('MODELLAB_OLLAMA_BIN') or shutil.which('ollama')
    return found if found and Path(found).is_file() else None


def import_running() -> bool:
    """Whether an Ollama import is running now (it holds the step's files)."""
    return _importing.is_set()


@contextmanager
def no_import():
    """Held while the shared deletion removes an export, so no import starts reading it
    in between. Refused at once, rather than waited for, while an import runs."""
    if not _import_lock.acquire(blocking=False):
        raise LabError('deletion_busy', 'An Ollama import is running, so this export cannot be deleted now.',
                       'Wait for it to finish, then preview the deletion again.', status=409)
    try:
        yield
    finally:
        _import_lock.release()


def saved_exports(data_dir, root_name=ROOT_NAME):
    """Every export folder on disk, as (run id, step), whatever state its steps are in."""
    root = Path(data_dir) / root_name
    found = []
    if not root.is_dir() or root.is_symlink():
        return found
    for run in sorted(root.iterdir()):
        if not ROOTS[root_name].fullmatch(run.name) or run.is_symlink() or not run.is_dir():
            continue
        for step in STEPS:
            place = run / f'step-{step}'
            if place.is_dir() and not place.is_symlink():
                found.append((run.name, step))
    return found


def model_name(run_id, step, root=ROOT_NAME):
    """The fixed name the import would create."""
    if root == OWN_ROOT:
        return f'modellab-own-{run_id}-step{step}:{OUTTYPE}'
    return f'modellab-chat-{run_id}-step{step}:{OUTTYPE}'


def commands(data_dir, run_id, step, root=ROOT_NAME, adapter=None):
    """The exact commands for each step, with this step's folder filled in."""
    base = folder(data_dir, run_id, step, root)
    python = 'examples/standard_tools/.venv/bin/python -I'
    if adapter is None:
        adapter = Path(data_dir) / 'runs' / run_id / 'checkpoints' / f'step_{step}.pt'
    return {
        'merge': (f'{python} examples/standard_tools/chat_export/merge.py --base "$bundle" '
                  f'--adapter "{adapter}" '
                  f'--out "{base / "variants"}" --inputs server/modellab/tuning/authored_chat_inputs.json '
                  '--policy runtime/chat_tuning/policy.json --cases alder-crates hazel-colour rowan-lamps '
                  'aspen-paraphrase spruce-absent larch-citation'),
        'convert': (f'{python} examples/standard_tools/chat_export/convert.py --variants "{base / "variants"}" '
                    f'--out "{base / "gguf"}"'),
        'reference': (f'{python} examples/standard_tools/chat_export/reference.py --build '
                      f'--variants "{base / "variants"}" --gguf "{base / "gguf"}" '
                      '--inputs server/modellab/tuning/authored_chat_inputs.json --cases alder-crates hazel-colour '
                      'rowan-lamps aspen-paraphrase spruce-absent larch-citation'),
        'check': (f'cd server && uv run python -m modellab.tuning.chat_export_check --data "{data_dir}" '
                  f'--run {run_id} --step {step}'),
        'tools': 'git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp tools/llama.cpp',
    }


def status(data_dir, run_id, step, root=ROOT_NAME, adapter=None):
    """Everything the export screen shows for one saved step. Reads receipts only."""
    base = folder(data_dir, run_id, step, root)
    merge = _merge(base)
    if merge.get('state') == 'ready' and merge['step'] != step:
        merge = {'state': 'invalid', 'reason': 'The merged copies were made from a different saved step.'}
    convert = _convert(base, merge) if merge['state'] != 'absent' else {'state': 'absent'}
    reference = _reference(base, convert) if convert['state'] != 'absent' else {'state': 'absent'}
    imported = _json(base / 'ollama' / 'import.json')
    check = _ollama_check(base, convert) if convert['state'] == 'ready' else {'state': 'absent'}
    return {'run_id': run_id, 'step': step, 'folder': str(base), 'tools': _tools(), 'merge': merge,
            'convert': convert, 'reference': reference, 'ollama_check': check,
            'verified': reference['state'] == 'ready' and check['state'] == 'ready',
            'ollama': {'available': ollama_binary() is not None, 'name': model_name(run_id, step, root),
                       'imported': imported},
            'commands': commands(data_dir, run_id, step, root, adapter)}


def modelfile(licence_text, run_id, step, toolchain, variant='merged', root=ROOT_NAME):
    """The Modelfile text: the GGUF, the template, fixed parameters, the licence and a change notice.

    The Modelfile is written to the step's ``ollama/`` folder and names the GGUF by a
    path relative to itself, which Ollama's Modelfile reference allows, so a data
    folder whose path has spaces needs no quoting."""
    lines = [
        (f'# Qwen3-0.6B (Apache-2.0) changed by Model lab: the LoRA adapter from '
         f'{"own-examples run" if root == OWN_ROOT else "run"} {run_id}, step {step},'
         if variant == 'merged' else '# Qwen3-0.6B (Apache-2.0), saved again by Model lab with no adapter (the base copy),'),
        (f'# merged into the weights, then converted to GGUF {OUTTYPE.upper()} with llama.cpp {toolchain["tag"]}'
         if variant == 'merged' else f'# converted to GGUF {OUTTYPE.upper()} with llama.cpp {toolchain["tag"]}')
        + f' ({toolchain["commit"]}).',
        '# The chat template is the one inside the GGUF file. Ask for replies with thinking off',
        '# ("think": false, or ollama run --think=false), as the lesson does.',
        f'FROM ../gguf/{variant}-{OUTTYPE}.gguf',
        *(f'PARAMETER {k} {v}' for k, v in PARAMETERS),
    ]
    if licence_text:
        lines.append(f'LICENSE """{licence_text.replace(chr(34) * 3, chr(39) * 3)}"""')
    return '\n'.join(lines) + '\n'


def _ollama_env():
    host = endpoint(os.environ.get('MODELLAB_OLLAMA_URL', DEFAULT_OLLAMA_URL)).split('://', 1)[1]
    return {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/'), 'OLLAMA_HOST': host}, host


def _run(args, seconds):
    binary = ollama_binary()
    if binary is None:
        raise LabError('ollama_missing', 'Ollama is not installed on this computer.',
                       'Install Ollama, then open this page again.', status=409)
    env, _ = _ollama_env()
    try:
        done = subprocess.run([binary, *args], env=env, capture_output=True, timeout=seconds,
                              stdin=subprocess.DEVNULL, start_new_session=True)
    except subprocess.TimeoutExpired:
        raise LabError('ollama_timeout', f'Ollama did not finish within {seconds} seconds.',
                       'Check that Ollama is running, then try again.', status=504) from None
    if len(done.stdout) > MAX_LIST_BYTES:
        raise LabError('ollama_reply_large', 'Ollama printed more than the lab reads.', status=502)
    return done


def installed_names():
    """Model names in the person's Ollama, read with ``ollama list``."""
    done = _run(['list'], LIST_SECONDS)
    if done.returncode != 0:
        raise LabError('ollama_unreachable', 'Ollama did not answer.',
                       'Start Ollama (for example, open the Ollama app), then try again.', status=502)
    rows = done.stdout.decode('utf-8', 'replace').splitlines()[1:]
    return {row.split()[0] for row in rows if row.strip()}


def _checked_file(data_dir, run_id, step, root=ROOT_NAME):
    current = status(data_dir, run_id, step, root)
    if current['reference']['state'] != 'ready':
        raise LabError('chat_export_unchecked', 'This step has no checked GGUF file yet.',
                       'Run the merge, convert and reference steps first.', status=409)
    base = folder(data_dir, run_id, step, root)
    name = f'merged-{OUTTYPE}.gguf'
    return current, base / 'gguf' / name, current['convert']['files'][name]


def preview(data_dir, run_id, step, root=ROOT_NAME):
    """What Import would do, without doing it. Reads ``ollama list`` to find a name collision."""
    current, gguf, info = _checked_file(data_dir, run_id, step, root)
    name = model_name(run_id, step, root)
    exists = name in installed_names()
    _, host = _ollama_env()
    licence = Path(folder(data_dir, run_id, step, root)) / 'variants' / 'merged-fp32' / 'LICENSE'
    text = licence.read_text(encoding='utf-8') if licence.is_file() else ''
    return {'name': name, 'exists': exists, 'host': host, 'gguf': str(gguf), 'bytes': info['bytes'],
            'sha256': info['sha256'], 'remove': f'ollama rm {name}',
            'modelfile': modelfile(text, run_id, step, current['convert']['toolchain'], root=root)}


def run_import(data_dir, run_id, step, *, name, sha256, record=True, root=ROOT_NAME):
    """Add the checked GGUF to the person's Ollama under the previewed name. Never overwrites."""
    if not _import_lock.acquire(blocking=False):
        raise LabError('ollama_import_busy', 'Another import is still running.', 'Wait for it to finish.', status=409)
    _importing.set()
    try:
        plan = preview(data_dir, run_id, step, root)
        if name != plan['name'] or sha256 != plan['sha256']:
            raise LabError('ollama_import_changed', 'The export changed since the preview.',
                           'Preview the import again.', status=409)
        if plan['exists']:
            raise LabError('ollama_name_taken', f'Your Ollama already has a model called {name}.',
                           f'The lab never replaces a model. Remove it first with: ollama rm {name}', status=409)
        if _sha256(plan['gguf']) != sha256:
            raise LabError('chat_export_changed', 'The GGUF file no longer matches its receipt.',
                           'Run the convert step again.', status=409)
        target = folder(data_dir, run_id, step, root) / 'ollama'
        target.mkdir(exist_ok=True)
        (target / 'Modelfile').write_text(plan['modelfile'], encoding='utf-8')
        started = time.monotonic()
        done = _run(['create', name, '-f', str(target / 'Modelfile')], CREATE_SECONDS)
        seconds = round(time.monotonic() - started, 1)
        if done.returncode != 0:
            detail = done.stderr.decode('utf-8', 'replace').strip().splitlines()[-1:] or ['']
            raise LabError('ollama_create_failed', 'Ollama refused the import.', detail[0][:300], status=502)
        if name not in installed_names():
            raise LabError('ollama_create_unconfirmed', 'Ollama finished but does not list the new model.',
                           'Run ollama list to check.', status=502)
        result = {'name': name, 'sha256': sha256, 'bytes': plan['bytes'], 'seconds': seconds, 'host': plan['host'],
                  'imported_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'remove': plan['remove']}
        if record:
            stage = target / '.import.json'
            stage.write_text(json.dumps(result, indent=1))
            os.replace(stage, target / 'import.json')
        return result
    finally:
        _importing.clear()
        _import_lock.release()
