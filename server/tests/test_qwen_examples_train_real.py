"""Own-example training through the running app, with the real model (macOS, opt-in).

A disposable practice lab is made with the owner's command, the app starts in
it with the switch on, the authored examples are saved and prepared, and then
trained: one sandboxed child runs the chat lesson's recipe on the two train
rows (12 updates, saves at 0, 1, 4, 8 and 12). Checked: every update's loss is
reported, the saved record joins its completed ledger, the lab's copy of the
weights has the manifest's hash before and after, each save is read again on
its own, and the archived operation keeps the saves but not the staged copy of
the weights. The bundle named by MODELLAB_TEST_QWEN_BUNDLE is only read.
"""
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from fastapi.testclient import TestClient

from modellab.app import create_app
from modellab.fine_tuning import qwen_activation
from modellab.fine_tuning.qwen_contracts import canonical
from modellab.tuning.chat_assets import MANIFEST
from prerequisites import QWEN_BUNDLE_VARIABLE, needs_macos_sandbox, needs_qwen_tokeniser, needs_qwen_training
from test_qwen_examples_tokeniser import ROWS


def _wait(client, path, deadline):
    while True:
        one = client.get(path).json()
        if one['state'] not in ('queued', 'running') and one['job_state'] not in ('queued', 'running'):
            return one
        assert time.monotonic() < deadline, one
        time.sleep(1)


@needs_macos_sandbox
@needs_qwen_tokeniser
@needs_qwen_training
def test_own_examples_train_through_the_app(tmp_path, monkeypatch):
    data = qwen_activation.create(tmp_path)
    monkeypatch.setenv(qwen_activation.FLAG, '1')
    app = create_app(data, allowed_hosts=('testserver',))
    with TestClient(app) as client:
        assert client.get('/api/fine-tuning/qwen/training').json()['available'] is False
        app.state.qwen_preparation.close()
        app.state.qwen_preparation = qwen_activation.open_service(
            data, app.state.worker, app.state.qwen_examples, flag='1',
            asset_data_dir=Path(os.environ[QWEN_BUNDLE_VARIABLE]).parents[1])
        app.state.tasks.qwen_preparation = app.state.qwen_preparation
        assert client.get('/api/fine-tuning/qwen/training').json()['available'] is True

        raw = b'\n'.join(canonical(r) for r in ROWS)
        headers = {'content-type': 'application/x-ndjson'}
        meta = dict(display_name='Authored', reviewed=True, private=True, confirm_private=True, operation_id=str(uuid4()))
        info = client.post('/api/fine-tuning/qwen/examples', content=raw,
                           headers={**headers, 'x-qwen-import': json.dumps(meta)}).json()
        preparation_id = str(uuid4())
        assert client.post('/api/fine-tuning/qwen/preparation', json=dict(
            examples_id=info['examples_id'], examples_revision=info['revision'], confirm_private=True,
            operation_id=preparation_id)).status_code == 202
        prepared = _wait(client, f'/api/fine-tuning/qwen/preparation/{preparation_id}', time.monotonic() + 600)
        assert prepared['state'] == 'completed', prepared

        # Start needs current consent.
        refused = client.post('/api/fine-tuning/qwen/training', json=dict(
            preparation_id=preparation_id, examples_id=info['examples_id'], examples_revision=info['revision'],
            operation_id=str(uuid4())))
        assert refused.status_code == 403
        operation_id = str(uuid4())
        started = time.monotonic()
        response = client.post('/api/fine-tuning/qwen/training', json=dict(
            preparation_id=preparation_id, examples_id=info['examples_id'], examples_revision=info['revision'],
            confirm_private=True, operation_id=operation_id))
        assert response.status_code == 202, response.text
        run = _wait(client, f'/api/fine-tuning/qwen/training/{operation_id}', time.monotonic() + 1800)
        seconds = time.monotonic() - started
        assert run['state'] == 'completed', run
        summary = run['run']
        assert [u['step'] for u in summary['updates']] == list(range(1, 13)) and summary['stopped'] is False
        assert [p['step'] for p in run['progress']] == list(range(1, 13))
        assert all(u['loss'] > 0 for u in summary['updates'])
        assert sorted(summary['saves'], key=int) == ['0', '1', '4', '8', '12']
        expected = MANIFEST['files']['model.safetensors']['sha256']
        assert summary['base'] == dict(file='model.safetensors', expected_sha256=expected,
                                       before_sha256=expected, after_sha256=expected)
        assert all(item['ok'] and item['adapter_tensors'] == 112 for item in run['reopened'].values())
        archived = data / 'qwen-train-archive' / operation_id
        assert archived.is_dir() and not (data / 'qwen-train-work' / operation_id).exists()
        child = next(p for p in archived.iterdir() if p.name.startswith('qwen-worker-'))
        assert sorted(p.name for p in (child / 'output').iterdir() if p.suffix == '.safetensors') == [
            f'step-{s}.safetensors' for s in (0, 1, 12, 4, 8)]
        assert not any((child / 'model').iterdir())
        print(json.dumps(dict(seconds=round(seconds, 1), losses=[round(u['loss'], 4) for u in summary['updates']],
                              update_seconds=[round(u['seconds'], 2) for u in summary['updates']],
                              norms=[round(u['gradient_norm_before_clip'], 3) for u in summary['updates']],
                              saves={k: v['bytes'] for k, v in summary['saves'].items()},
                              adapter_digest=summary['adapter_digest'],
                              frozen=summary['frozen_parameters_digest'])))
