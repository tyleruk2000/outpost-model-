"""Check a step's GGUF files in a separate, temporary Ollama, and prove your own store was not touched.

Run from a terminal (never from the app):

    cd server && uv run python -m modellab.tuning.chat_export_check --data <lab data folder> --run <id> --step <n>

What it does, in order:

1. Records your usual Ollama store: every file under ``~/.ollama`` and under
   ``OLLAMA_MODELS`` if set (name, size, modification time), the SHA-256 of every
   manifest, and ``ollama list``.
2. Starts a second ``ollama serve`` on a free loopback port with an empty temporary
   store inside the step's export folder (``OLLAMA_MODELS``, ``OLLAMA_HOST``), with
   cloud features off (``OLLAMA_NO_CLOUD=1``). Ollama's FAQ documents all three
   (https://docs.ollama.com/faq, read 6 December 2026).
3. Imports the merged and the base GGUF there with the same code and Modelfile as the
   app's Import button, then asks each for the lesson's six held-back replies with
   thinking off, greedy decoding and at most 64 new tokens, and compares each reply
   with the one the lab's own evaluator saved for this run.
4. Stops that server, deletes the temporary store, and records your store again.
   The check passes only if every reply matched and the two records are identical.

It writes ``ollama/check.json`` in the step's export folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from . import chat_export

CHAT_SECONDS = 300
START_SECONDS = 60
PROMPT = re.compile(r'<\|im_start\|>system\n(.*?)<\|im_end\|>\n<\|im_start\|>user\n(.*?)<\|im_end\|>\n'
                    r'<\|im_start\|>assistant\n<think>\n\n</think>\n\n', re.S)


def store_record(home=None):
    """Every file under ~/.ollama and OLLAMA_MODELS (size, mtime), manifest hashes and ollama list."""
    home = Path(home or Path.home() / '.ollama')
    roots = [home] + ([Path(os.environ['OLLAMA_MODELS'])] if os.environ.get('OLLAMA_MODELS') else [])
    files = {}
    for root in roots:
        for path in sorted(root.rglob('*')) if root.is_dir() else []:
            if path.is_file() and not path.is_symlink():
                st = path.stat()
                files[str(path)] = [st.st_size, st.st_mtime_ns]
    manifests = {}
    for root in roots:
        folder = root / 'models' / 'manifests' if root == home else root / 'manifests'
        for path in sorted(folder.rglob('*')) if folder.is_dir() else []:
            if path.is_file():
                manifests[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    binary = chat_export.ollama_binary()
    listed = None
    if binary:
        done = subprocess.run([binary, 'list'], capture_output=True, timeout=30, stdin=subprocess.DEVNULL,
                              env={'PATH': '/usr/bin:/bin', 'HOME': str(Path.home())})
        listed = sorted(' '.join(row.split()[:3]) for row in done.stdout.decode().splitlines()[1:] if row.strip())
    return {'files': files, 'manifests': manifests, 'list': listed,
            'bytes': sum(size for size, _ in files.values())}


def _free_port():
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


def _post(port, path, body, seconds):
    request = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(),
                                     {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=seconds) as reply:
        return json.loads(reply.read(2 * 2**20))


def _replies(port, model, cases, arm):
    out = []
    for case in cases:
        rendered = case[f'{arm}_input']['rendered_prompt']
        parts = PROMPT.fullmatch(rendered)
        if parts is None:
            raise ValueError('a saved prompt is not one system and one user message')
        reply = _post(port, '/api/chat', {
            'model': model, 'stream': False, 'think': False,
            'messages': [{'role': 'system', 'content': parts.group(1)}, {'role': 'user', 'content': parts.group(2)}],
            'options': {'temperature': 0, 'num_predict': 64, 'seed': 0}}, CHAT_SECONDS)
        text = reply['message']['content']
        out.append({'case': case['id'], 'ollama': text, 'lab': case[arm]['reply'],
                    'same': text.strip() == (case[arm]['reply'] or '').strip(),
                    'done_reason': reply.get('done_reason'), 'prompt_tokens_counted': reply.get('prompt_eval_count'),
                    'lab_prompt_ids': len(case[f'{arm}_input']['input_ids'])})
    return out


def run(data_dir, run_id, step, comparison):
    """Do the whole check and return (and write) its record."""
    base = chat_export.folder(data_dir, run_id, step)
    current = chat_export.status(data_dir, run_id, step)
    if current['reference']['state'] != 'ready':
        raise SystemExit('Run the merge, convert and reference steps first.')
    binary = chat_export.ollama_binary()
    if binary is None:
        raise SystemExit('Ollama is not installed.')
    cases = json.loads(Path(comparison).read_text())['comparison']['cases']
    before = store_record()
    port = _free_port()
    temp = Path(tempfile.mkdtemp(prefix='.ollama-check-', dir=base))
    log = open(temp / 'serve.log', 'wb')
    server = subprocess.Popen([binary, 'serve'], stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                              start_new_session=True,
                              env={'PATH': '/usr/bin:/bin', 'HOME': str(Path.home()), 'OLLAMA_NO_CLOUD': '1',
                                   'OLLAMA_MODELS': str(temp / 'store'), 'OLLAMA_HOST': f'127.0.0.1:{port}'})
    saved_url = os.environ.get('MODELLAB_OLLAMA_URL')
    record = {'version': 1, 'port': port, 'started': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    try:
        deadline = time.monotonic() + START_SECONDS
        while True:
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{port}/api/version', timeout=2).read()
                break
            except OSError:
                if time.monotonic() > deadline or server.poll() is not None:
                    raise SystemExit('The temporary Ollama did not start.')
                time.sleep(0.5)
        version = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{port}/api/version', timeout=5).read())
        record['ollama_version'] = version.get('version')
        os.environ['MODELLAB_OLLAMA_URL'] = f'http://127.0.0.1:{port}'
        plan = chat_export.preview(data_dir, run_id, step)
        merged = chat_export.run_import(data_dir, run_id, step, name=plan['name'], sha256=plan['sha256'], record=False)
        modelfile = base / 'ollama' / 'Modelfile-base'
        licence = base / 'variants' / 'base-fp32' / 'LICENSE'
        modelfile.write_text(chat_export.modelfile(licence.read_text() if licence.is_file() else '', run_id, step,
                                                   current['convert']['toolchain'], variant='base'))
        base_name = f'modellab-chat-{run_id}-step{step}-base:{chat_export.OUTTYPE}'
        created = chat_export._run(['create', base_name, '-f', str(modelfile)], chat_export.CREATE_SECONDS)
        if created.returncode != 0:
            raise SystemExit('The temporary Ollama refused the base file.')
        record['imports'] = {'merged': merged, 'base': {'name': base_name}}
        record['tuned'] = _replies(port, plan['name'], cases, 'tuned')
        record['base'] = _replies(port, base_name, cases, 'base')
        text = (temp / 'serve.log').read_bytes().decode('utf-8', 'replace')
        record['template_selection'] = re.findall(r'msg="template selection".*?selected=(\S+)', text)[:2]
    finally:
        if saved_url is None:
            os.environ.pop('MODELLAB_OLLAMA_URL', None)
        else:
            os.environ['MODELLAB_OLLAMA_URL'] = saved_url
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()
        log.close()
        record['temporary_store_bytes'] = sum(p.stat().st_size for p in (temp / 'store').rglob('*') if p.is_file()) \
            if (temp / 'store').is_dir() else 0
        shutil.rmtree(temp)
    after = store_record()
    record['your_store'] = {'unchanged': before == after, 'files': len(before['files']), 'bytes': before['bytes'],
                            'list': before['list']}
    record['gguf_sha256'] = {name: f['sha256'] for name, f in current['convert']['files'].items()}
    record['passed'] = (record['your_store']['unchanged'] and all(r['same'] for r in record['tuned'] + record['base']))
    out = base / 'ollama' / 'check.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--data', required=True, help='the lab data folder that holds chat-export/')
    parser.add_argument('--run', required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--comparison', help='the run\'s comparison.json (default: <data>/runs/<run>/comparison.json)')
    args = parser.parse_args()
    comparison = args.comparison or Path(args.data) / 'runs' / args.run / 'comparison.json'
    record = run(args.data, args.run, args.step, comparison)
    same = sum(r['same'] for r in record['tuned'] + record['base'])
    print(f"replies identical: {same} of {len(record['tuned']) + len(record['base'])}; "
          f"your Ollama store unchanged: {record['your_store']['unchanged']}; passed: {record['passed']}")


if __name__ == '__main__':
    main()
