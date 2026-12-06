"""Own-example preparation through the running app, with the real tokeniser (macOS only).

A disposable practice lab is made with the same command the owner uses
(``qwen_activation.create``), the app starts in it with the switch on, and
the examples are checked, saved and prepared over HTTP: both sandboxed
tokeniser children, the staged store and the completed-terminal join. The
rows page is then read back with current access and checked: exact template
bytes, answer-only labels, the one causal shift, and the over-long row left
out with its reason. The bundle named by MODELLAB_TEST_QWEN_BUNDLE is only
read (its data folder is the asset source; nothing is copied or downloaded).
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
from prerequisites import QWEN_BUNDLE_VARIABLE, needs_macos_sandbox, needs_qwen_tokeniser
from test_qwen_examples_tokeniser import ROWS

EOS = 151645
IGNORED = -100
LONG = dict(id='long-notes', family='long', split='train', system='Answer from the passage only.',
            passages=[dict(marker='1', text=' '.join(['The meeting notes ran on and on.'] * 40))],
            question='What did the notes do?', reference='They ran on.')


@needs_macos_sandbox
@needs_qwen_tokeniser
def test_own_examples_prepare_through_the_app_and_join_before_completed(tmp_path, monkeypatch):
    data = qwen_activation.create(tmp_path)
    monkeypatch.setenv(qwen_activation.FLAG, '1')
    app = create_app(data, allowed_hosts=('testserver',))
    with TestClient(app) as client:
        # The app's own service found no verified model copy in this lab: it says so.
        status = client.get('/api/fine-tuning/qwen/preparation').json()
        assert status['switch'] is True and [r['code'] for r in status['reasons']] == ['model_missing']
        # Read the already verified bundle where it is, read only.
        app.state.qwen_preparation.close()
        app.state.qwen_preparation = qwen_activation.open_service(
            data, app.state.worker, app.state.qwen_examples, flag='1',
            asset_data_dir=Path(os.environ[QWEN_BUNDLE_VARIABLE]).parents[1])
        app.state.tasks.qwen_preparation = app.state.qwen_preparation
        assert client.get('/api/fine-tuning/qwen/preparation').json()['available'] is True

        raw = b'\n'.join(canonical(r) for r in [*ROWS, LONG])
        headers = {'content-type': 'application/x-ndjson'}
        assert client.post('/api/fine-tuning/qwen/examples/check', content=raw, headers=headers).json()['ok'] is True
        meta = dict(display_name='Authored', reviewed=True, private=True, confirm_private=True, operation_id=str(uuid4()))
        info = client.post('/api/fine-tuning/qwen/examples', content=raw,
                           headers={**headers, 'x-qwen-import': json.dumps(meta)}).json()
        operation_id = str(uuid4())
        started = client.post('/api/fine-tuning/qwen/preparation', json=dict(
            examples_id=info['examples_id'], examples_revision=info['revision'], confirm_private=True,
            operation_id=operation_id))
        assert started.status_code == 202, started.text
        deadline = time.monotonic() + 600
        while True:
            one = client.get(f'/api/fine-tuning/qwen/preparation/{operation_id}').json()
            # The join can hold as soon as the terminal is durable, before the job
            # has archived its folder; wait for the job itself to finish too.
            if one['state'] not in ('queued', 'running') and one['job_state'] not in ('queued', 'running'):
                break
            assert time.monotonic() < deadline
            time.sleep(0.5)
        assert one['state'] == 'completed', one
        assert (data / 'qwen-prepare-archive' / operation_id).is_dir()
        assert not (data / 'qwen-prepare-work' / operation_id).exists()

        rows, offset = [], 0
        while offset is not None:
            page = client.post(f'/api/fine-tuning/qwen/preparation/{operation_id}/rows', json=dict(
                examples_id=info['examples_id'], expected_revision=info['revision'], confirm_private=True,
                operation_id=str(uuid4()), offset=offset)).json()
            rows += page['rows']
            offset = page['next_offset']
        assert page['preparation_revision'] == one['preparation_revision']
        assert page['omitted'] == {'positions_exceed_128': 1} and page['data_eligible'] is False
        assert [r['id'] for r in rows] == [r['id'] for r in [*ROWS, LONG]]
        long_row = rows[-1]
        assert long_row['reason'] == 'positions_exceed_128' and 'tokens' not in long_row
        for row in rows[:-1]:
            tokens, start, end = row['tokens'], row['assistant_start'], row['assistant_end']
            text = ''.join(p['text'] for p in row['pieces'])
            assert b''.join(bytes.fromhex(t['bytes']) for t in tokens) == text.encode('utf-8')
            ids = [t['id'] for t in tokens]
            labels = [t['label'] for t in tokens]
            assert labels[start:end] == ids[start:end] and ids[end - 1] == EOS
            assert all(label == IGNORED for label in labels[:start] + labels[end:])
            # Position t predicts labels[t + 1]: from the last prompt token to the end marker.
            targets = [t for t in range(len(ids) - 1) if labels[t + 1] != IGNORED]
            assert targets == list(range(start - 1, end - 1))
            prompt = ''.join(p['text'] for p in row['pieces'][:row['prompt_end']])
            assert b''.join(bytes.fromhex(t['bytes']) for t in tokens[:start]) == prompt.encode('utf-8')
        # Permission is taken again for every read: without confirmation, refused.
        refused = client.post(f'/api/fine-tuning/qwen/preparation/{operation_id}/rows', json=dict(
            examples_id=info['examples_id'], expected_revision=info['revision'], operation_id=str(uuid4())))
        assert refused.status_code == 403
