"""Own examples from authoring to checked GGUF files, through the running app (macOS, opt-in).

In a disposable practice lab with the switch on: the authored examples are saved and
prepared with the real tokeniser, trained (12 updates), compared on the held-back rows
(the base alone and the base with the run's last save), and the save is exported:
merged, converted to GGUF and checked against llama.cpp's own reader. Every step runs
as a guarded child from the app. Checked throughout: the lab's copy of the weights has
the manifest's hash, nothing is left running (every export job has its confirmed
receipt), and the export receipts pass.

Needs MODELLAB_TEST_QWEN_TRAIN=1, MODELLAB_TEST_QWEN_BUNDLE (only read) and the llama.cpp
checkout with its reference reader built (MODELLAB_LLAMA_CPP or tools/llama.cpp). It
never runs Import and never contacts Ollama. It prints the measured times and results.
"""
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from modellab.app import create_app
from modellab.fine_tuning import qwen_activation
from modellab.fine_tuning.qwen_contracts import canonical
from modellab.tuning import chat_export
from modellab.tuning.chat_assets import MANIFEST
from modellab.tuning.chat_ownership import assert_jobs_settled
from prerequisites import QWEN_BUNDLE_VARIABLE, needs_macos_sandbox, needs_qwen_tokeniser, needs_qwen_training
from test_qwen_examples_tokeniser import ROWS


def _wait(client, path, deadline, *, key='state', busy=('queued', 'running')):
    while True:
        one = client.get(path).json()
        if one[key] not in busy and one.get('job_state') not in busy:
            return one
        assert time.monotonic() < deadline, one
        time.sleep(1)


def _sha(path):
    import hashlib
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@needs_macos_sandbox
@needs_qwen_tokeniser
@needs_qwen_training
def test_own_examples_from_authoring_to_checked_gguf(tmp_path, monkeypatch):
    if chat_export._tools().get('state') != 'ready' or not chat_export._tools().get('reference'):
        pytest.skip('needs the pinned llama.cpp checkout with its reference reader built')
    measured = {}
    bundle_data = Path(os.environ[QWEN_BUNDLE_VARIABLE]).parents[1]
    weights = Path(os.environ[QWEN_BUNDLE_VARIABLE]) / 'model.safetensors'
    expected = MANIFEST['files']['model.safetensors']['sha256']
    assert _sha(weights) == expected
    data = qwen_activation.create(tmp_path)
    monkeypatch.setenv(qwen_activation.FLAG, '1')
    app = create_app(data, allowed_hosts=('testserver',))
    with TestClient(app) as client:
        app.state.qwen_preparation.close()
        app.state.qwen_preparation = qwen_activation.open_service(
            data, app.state.worker, app.state.qwen_examples, flag='1', asset_data_dir=bundle_data)
        app.state.tasks.qwen_preparation = app.state.qwen_preparation

        raw = b'\n'.join(canonical(r) for r in ROWS)
        meta = dict(display_name='Authored', reviewed=True, private=True, confirm_private=True, operation_id=str(uuid4()))
        info = client.post('/api/fine-tuning/qwen/examples', content=raw, headers={
            'content-type': 'application/x-ndjson', 'x-qwen-import': json.dumps(meta)}).json()
        common = dict(examples_id=info['examples_id'], examples_revision=info['revision'], confirm_private=True)

        preparation_id = str(uuid4())
        started = time.monotonic()
        assert client.post('/api/fine-tuning/qwen/preparation', json=dict(
            **common, operation_id=preparation_id)).status_code == 202
        prepared = _wait(client, f'/api/fine-tuning/qwen/preparation/{preparation_id}', time.monotonic() + 600)
        assert prepared['state'] == 'completed', prepared
        measured['prepare_seconds'] = round(time.monotonic() - started, 1)

        run_id = str(uuid4())
        started = time.monotonic()
        assert client.post('/api/fine-tuning/qwen/training', json=dict(
            **common, preparation_id=preparation_id, operation_id=run_id)).status_code == 202
        run = _wait(client, f'/api/fine-tuning/qwen/training/{run_id}', time.monotonic() + 1800)
        assert run['state'] == 'completed', run
        measured['train_seconds'] = round(time.monotonic() - started, 1)
        measured['losses'] = [round(u['loss'], 4) for u in run['run']['updates']]

        evaluation_id = str(uuid4())
        started = time.monotonic()
        response = client.post('/api/fine-tuning/qwen/evaluations', json=dict(
            **common, training_run_id=run_id, operation_id=evaluation_id))
        assert response.status_code == 202, response.text
        compared = _wait(client, f'/api/fine-tuning/qwen/evaluations/{evaluation_id}', time.monotonic() + 1800)
        assert compared['state'] == 'completed', compared
        measured['compare_seconds'] = round(time.monotonic() - started, 1)
        compared['rows'] = client.post(f'/api/fine-tuning/qwen/evaluations/{evaluation_id}/rows', json=dict(
            examples_id=info['examples_id'], expected_revision=info['revision'], confirm_private=True,
            operation_id=str(uuid4()))).json()['rows']
        summary = compared['summary']
        assert summary['complete'] is True and summary['base']['before_sha256'] == expected == summary['base']['after_sha256']
        for row in compared['rows']:
            for arm in ('base', 'tuned'):
                case = row[arm]
                assert case['prompt_ids'] == row['prompt_ids'] and case['finish'] in ('end_of_turn', 'end_of_text',
                                                                                     'max_new_tokens')
                assert case['reference_positions'] == len(row['reference_ids']) + 1
        measured['compare'] = {k: summary[k] for k in ('rows', 'compared', 'changed', 'literal_matches',
                                                       'lower_reference_nll')}
        measured['rows'] = [dict(id=r['id'], split=r['split'], changed=r['changed'],
                                 finish={a: r[a]['finish'] for a in ('base', 'tuned')},
                                 tokens={a: r[a]['output_tokens'] for a in ('base', 'tuned')},
                                 nll={a: round(r[a]['reference_mean_nll'], 3) for a in ('base', 'tuned')},
                                 seconds={a: r[a]['seconds'] for a in ('base', 'tuned')},
                                 literal={a: r[a]['literal_match'] for a in ('base', 'tuned')})
                            for r in compared['rows']]

        step = 12
        base = f'/api/fine-tuning/qwen/training/{run_id}/steps/{step}/export'
        status = client.get(base).json()
        assert status['actions']['merge'] == {'available': True, 'reason': None}, status['actions']
        for action, limit in (('merge', 1800), ('convert', 2400), ('reference', 1800)):
            started = time.monotonic()
            job = client.post(f'{base}/steps/{action}').json()
            assert job['state'] == 'running', job
            while True:
                current = client.get(base).json()['job']
                if current['id'] == job['id'] and current['state'] not in ('running', 'stopping'):
                    break
                assert time.monotonic() - started < limit, current
                time.sleep(2)
            assert current['state'] == 'completed', current
            measured[f'{action}_seconds'] = round(time.monotonic() - started, 1)
        status = client.get(base).json()
        assert status['merge']['state'] == 'ready' and status['merge']['merge_parity']['passed'] is True
        assert status['convert']['state'] == 'ready' and status['convert']['sandboxed'] is True
        assert status['reference']['state'] == 'ready', status['reference']
        measured['merge'] = {k: status['merge']['merge_parity'][k] for k in ('max_abs', 'mean_abs', 'positions',
                                                                            'top_id_differences')}
        measured['tuned_versus_base'] = status['merge']['tuned_versus_base']
        measured['gguf'] = {n: dict(bytes=f['bytes'], seconds=f['seconds'], checks=sum(c['passed'] for c in f['checks']),
                                    of=len(f['checks'])) for n, f in status['convert']['files'].items()}
        measured['reference'] = {n: {k: m[k] for k in ('max_abs', 'mean_abs', 'top_id_differences', 'positions',
                                                       'prompt_ids_identical', 'template_identical', 'passed')}
                                 for n, m in status['reference']['models'].items()}
        measured['update'] = status['reference']['update']
        jobs = sorted((data / 'chat-export-jobs').iterdir())
        assert len(jobs) == 3
        for job in jobs:
            receipt = json.loads((job / 'supervisor.json').read_text())
            assert receipt['child_exit_confirmed'] is True and receipt['return_code'] == 0
        measured['export_job_seconds'] = [json.loads((j / 'supervisor.json').read_text())['seconds'] for j in jobs]
        assert_jobs_settled(data)
        assert status['ollama']['imported'] is None
    assert _sha(weights) == expected
    print(json.dumps(measured))
