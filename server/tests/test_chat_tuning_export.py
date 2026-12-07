"""Chat export status, the Import preview and the explicit Ollama import, with a fake Ollama.

No test runs the real Ollama, reads the person's Ollama store or needs the llama.cpp
checkout: the export folder is built from small stand-in files with receipts, and a
fake ``ollama`` program keeps its models in a JSON file in the test folder.
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modellab.errors import LabError, _render_lab_error
from modellab.reset_data import COLLECTIONS
from modellab.tuning import chat_export, chat_export_check, chat_export_routes

RUN = '477ead963295'
FAKE_OLLAMA = r'''#!{python}
import json, sys
from pathlib import Path
state = Path({state!r})
models = json.loads(state.read_text()) if state.exists() else []
calls = Path({calls!r})
calls.write_text(calls.read_text() + json.dumps(sys.argv[1:]) + '\n' if calls.exists() else json.dumps(sys.argv[1:]) + '\n')
if sys.argv[1] == 'list':
    print('NAME    ID    SIZE    MODIFIED')
    for name in models:
        print(name + '    abc    1.2 GB    now')
elif sys.argv[1] == 'create':
    name, modelfile = sys.argv[2], Path(sys.argv[4])
    source = next(l for l in modelfile.read_text().splitlines() if l.startswith('FROM '))[5:]
    if not (modelfile.parent / source).is_file():
        sys.exit('no such file')
    if {fail}:
        sys.exit('error: refused')
    models.append(name)
    state.write_text(json.dumps(models))
'''


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def make_export(data, *, step=12, reference=True, check=True):
    """A step folder with merge, convert and reference receipts and small stand-in files."""
    base = Path(data) / 'chat-export' / RUN / f'step-{step}'
    files = {}
    for variant in ('base', 'merged'):
        folder = base / 'variants' / f'{variant}-fp32'
        folder.mkdir(parents=True)
        (folder / 'model.safetensors').write_bytes(variant.encode() * 10)
        (folder / 'LICENSE').write_text('Apache License 2.0 (stand-in)')
        files[variant] = (folder / 'model.safetensors').read_bytes()
    merge = {'step': step, 'adapter_sha256': 'a' * 64,
             'variants': {f'{v}-fp32': {'bytes': len(raw), 'sha256': _sha(raw), 'tensors': 310} for v, raw in files.items()},
             'merge_parity': {'max_abs': 1e-4, 'mean_abs': 1e-5, 'positions': 338, 'top_id_differences': 0,
                              'tolerances': {'max_abs': 1e-3}, 'passed': True},
             'tuned_versus_base': {'max_abs': 7.5, 'mean_abs': 0.37, 'positions': 338, 'top_id_differences': 45},
             'coordinate': {'parameter': 'model.layers.0.self_attn.q_proj.weight', 'row': 1351, 'column': 9,
                            'scale': 2.0, 'b_times_a': -0.000255, 'base': 0.0215, 'merged': 0.02097}}
    (base / 'variants' / 'receipt.json').write_text(json.dumps(merge))
    (base / 'gguf').mkdir()
    gguf = {}
    for variant in ('base', 'merged'):
        raw = b'GGUF' + variant.encode() * 50
        (base / 'gguf' / f'{variant}-f16.gguf').write_bytes(raw)
        gguf[f'{variant}-f16.gguf'] = {'from': f'{variant}-fp32', 'bytes': len(raw), 'sha256': _sha(raw), 'seconds': 13.0,
                                       'check': {'passed': True, 'checks': [
                                           {'check': 'same tensor names', 'passed': True, 'detail': {}},
                                           {'check': 'the recorded coordinate', 'passed': True,
                                            'detail': {'fp32': 0.02097, 'gguf': 0.02098}}]}}
    convert = {'outtype': 'f16', 'sandboxed': True, 'files': gguf,
               'toolchain': {'url': 'https://github.com/ggml-org/llama.cpp', 'tag': 'v1.1.1', 'commit': '1' * 40,
                             'licence': 'MIT', 'converter_digest': 'd' * 64},
               'merge': {'adapter_sha256': 'a' * 64,
                         'receipt_sha256': _sha((base / 'variants' / 'receipt.json').read_bytes())}}
    (base / 'gguf' / 'receipt.json').write_text(json.dumps(convert))
    if reference:
        model = {'prompt_ids_identical': True, 'pieces_rebuild_prompt': True, 'template_identical': True,
                 'passed': True, 'logits': {'max_abs': 0.04, 'mean_abs': 0.002, 'positions': 338, 'top_id_differences': 0}}
        (base / 'gguf' / 'reference.json').write_text(json.dumps({
            'tolerances': {'max_abs': 0.5, 'mean_abs': 0.02, 'tie_margin': 1.0},
            'update': {'fp32_top_changes': 45, 'gguf_top_changes': 45, 'same_positions': 45},
            'models': {v: {**model, 'gguf_sha256': gguf[f'{v}-f16.gguf']['sha256']} for v in ('base', 'merged')}}))
    if check:
        (base / 'ollama').mkdir()
        reply = {'case': 'alder-crates', 'ollama': 'x', 'lab': 'x', 'same': True}
        (base / 'ollama' / 'check.json').write_text(json.dumps({
            'started': '2026-12-06T19:15:20Z', 'ollama_version': '0.40.16', 'tuned': [reply] * 6, 'base': [reply] * 6,
            'template_selection': ['gguf_chat_template'], 'passed': True,
            'your_store': {'unchanged': True}, 'gguf_sha256': {k: v['sha256'] for k, v in gguf.items()}}))
    return base


@pytest.fixture
def ollama(tmp_path, monkeypatch):
    """A fake ollama program; returns a helper to read its models and the calls it received."""
    def make(fail=False, models=()):
        state, calls = tmp_path / 'ollama-state.json', tmp_path / 'ollama-calls.txt'
        state.write_text(json.dumps(list(models)))
        path = tmp_path / 'ollama'
        path.write_text(FAKE_OLLAMA.format(python=sys.executable, state=str(state), calls=str(calls), fail=fail))
        path.chmod(0o755)
        monkeypatch.setenv('MODELLAB_OLLAMA_BIN', str(path))
        monkeypatch.setenv('MODELLAB_OLLAMA_URL', 'http://127.0.0.1:11999')
        return SimpleNamespace(models=lambda: json.loads(state.read_text()),
                               calls=lambda: [json.loads(l) for l in calls.read_text().splitlines()] if calls.exists() else [])
    return make


@pytest.fixture(autouse=True)
def no_tools(tmp_path, monkeypatch):
    monkeypatch.setenv('MODELLAB_LLAMA_CPP', str(tmp_path / 'no-llama-cpp'))


def test_empty_step_reads_as_absent_and_names_the_missing_tools(tmp_path):
    status = chat_export.status(tmp_path, RUN, 12)
    assert status['merge'] == {'state': 'absent'} and status['convert'] == {'state': 'absent'}
    assert status['reference'] == {'state': 'absent'} and status['verified'] is False
    assert status['tools']['state'] == 'missing'
    assert status['tools']['tag'] == 'v1.1.1'
    assert 'git clone --depth 1 --branch v1.1.1' in status['commands']['tools']
    assert f'--out "{tmp_path / "chat-export" / RUN / "step-12" / "variants"}"' in status['commands']['merge']


def test_full_receipts_read_as_ready_and_verified(tmp_path):
    make_export(tmp_path)
    status = chat_export.status(tmp_path, RUN, 12)
    assert [status[k]['state'] for k in ('merge', 'convert', 'reference', 'ollama_check')] == ['ready'] * 4
    assert status['verified'] is True
    assert status['convert']['files']['merged-f16.gguf']['bytes'] == 304
    assert status['convert']['coordinate'] == {'fp32': 0.02097, 'gguf': 0.02098}
    assert status['ollama_check']['same'] == 12


def test_verified_needs_the_separate_ollama_check(tmp_path):
    make_export(tmp_path, check=False)
    status = chat_export.status(tmp_path, RUN, 12)
    assert status['reference']['state'] == 'ready' and status['verified'] is False


def test_a_changed_or_missing_file_is_invalid_not_ready(tmp_path):
    base = make_export(tmp_path)
    (base / 'gguf' / 'merged-f16.gguf').write_bytes(b'short')
    status = chat_export.status(tmp_path, RUN, 12)
    assert status['convert']['state'] == 'invalid' and status['reference']['state'] == 'invalid'
    assert status['verified'] is False
    (base / 'variants' / 'merged-fp32' / 'model.safetensors').unlink()
    assert chat_export.status(tmp_path, RUN, 12)['merge']['state'] == 'invalid'


def test_merge_from_another_step_is_refused(tmp_path):
    make_export(tmp_path, step=8)
    base = tmp_path / 'chat-export' / RUN
    (base / 'step-8').rename(base / 'step-12')
    assert chat_export.status(tmp_path, RUN, 12)['merge']['state'] == 'invalid'


def test_reference_made_on_other_files_is_invalid(tmp_path):
    base = make_export(tmp_path)
    ref = json.loads((base / 'gguf' / 'reference.json').read_text())
    ref['models']['merged']['gguf_sha256'] = '0' * 64
    (base / 'gguf' / 'reference.json').write_text(json.dumps(ref))
    assert chat_export.status(tmp_path, RUN, 12)['reference']['state'] == 'invalid'


@pytest.mark.parametrize('run_id, step', [('../x', 12), (RUN, 3), ('ABC', 12)])
def test_unknown_run_or_step_is_refused(tmp_path, run_id, step):
    with pytest.raises(LabError):
        chat_export.status(tmp_path, run_id, step)


def test_preview_needs_a_checked_file(tmp_path, ollama):
    fake = ollama()
    make_export(tmp_path, reference=False)
    with pytest.raises(LabError) as error:
        chat_export.preview(tmp_path, RUN, 12)
    assert error.value.code == 'chat_export_unchecked'
    assert fake.calls() == []


def test_preview_changes_nothing_and_describes_the_import(tmp_path, ollama):
    fake = ollama()
    make_export(tmp_path)
    plan = chat_export.preview(tmp_path, RUN, 12)
    assert plan['name'] == f'modellab-chat-{RUN}-step12:f16'
    assert plan['exists'] is False and plan['host'] == '127.0.0.1:11999'
    assert plan['remove'] == f'ollama rm {plan["name"]}'
    assert plan['bytes'] == 304
    text = plan['modelfile']
    assert 'FROM ../gguf/merged-f16.gguf' in text and 'TEMPLATE' not in text
    assert 'PARAMETER temperature 0' in text and 'PARAMETER num_predict 64' in text
    assert 'PARAMETER stop "<|im_end|>"' in text
    assert 'LICENSE """Apache License 2.0 (stand-in)"""' in text
    assert f'run {RUN}, step 12' in text and 'v1.1.1' in text
    assert fake.calls() == [['list']] and fake.models() == []
    assert not (tmp_path / 'chat-export' / RUN / 'step-12' / 'ollama' / 'Modelfile').exists()


def test_import_adds_one_model_and_records_it(tmp_path, ollama):
    fake = ollama(models=['qwen3:0.6b'])
    make_export(tmp_path)
    plan = chat_export.preview(tmp_path, RUN, 12)
    result = chat_export.run_import(tmp_path, RUN, 12, name=plan['name'], sha256=plan['sha256'])
    assert fake.models() == ['qwen3:0.6b', plan['name']]
    assert result['remove'] == f'ollama rm {plan["name"]}'
    assert chat_export.status(tmp_path, RUN, 12)['ollama']['imported']['name'] == plan['name']
    creates = [c for c in fake.calls() if c[0] == 'create']
    assert creates == [['create', plan['name'], '-f', str(tmp_path / 'chat-export' / RUN / 'step-12' / 'ollama' / 'Modelfile')]]


def test_an_existing_name_is_never_overwritten(tmp_path, ollama):
    fake = ollama(models=[f'modellab-chat-{RUN}-step12:f16'])
    make_export(tmp_path)
    plan = chat_export.preview(tmp_path, RUN, 12)
    assert plan['exists'] is True
    with pytest.raises(LabError) as error:
        chat_export.run_import(tmp_path, RUN, 12, name=plan['name'], sha256=plan['sha256'])
    assert error.value.code == 'ollama_name_taken' and 'ollama rm' in error.value.hint
    assert not any(c[0] == 'create' for c in fake.calls())


def test_a_stale_preview_or_changed_file_is_refused(tmp_path, ollama):
    fake = ollama()
    base = make_export(tmp_path)
    plan = chat_export.preview(tmp_path, RUN, 12)
    with pytest.raises(LabError) as error:
        chat_export.run_import(tmp_path, RUN, 12, name='other:f16', sha256=plan['sha256'])
    assert error.value.code == 'ollama_import_changed'
    path = base / 'gguf' / 'merged-f16.gguf'
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))  # same size, different bytes: only the hash shows it
    with pytest.raises(LabError) as error:
        chat_export.run_import(tmp_path, RUN, 12, name=plan['name'], sha256=plan['sha256'])
    assert error.value.code == 'chat_export_changed'
    assert not any(c[0] == 'create' for c in fake.calls())


def test_a_refused_create_is_reported_and_not_recorded(tmp_path, ollama):
    ollama(fail=True)
    make_export(tmp_path)
    plan = chat_export.preview(tmp_path, RUN, 12)
    with pytest.raises(LabError) as error:
        chat_export.run_import(tmp_path, RUN, 12, name=plan['name'], sha256=plan['sha256'])
    assert error.value.code == 'ollama_create_failed'
    assert chat_export.status(tmp_path, RUN, 12)['ollama']['imported'] is None


def test_missing_ollama_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv('MODELLAB_OLLAMA_BIN', str(tmp_path / 'absent'))
    monkeypatch.setattr(chat_export.shutil, 'which', lambda _n: None)
    make_export(tmp_path)
    assert chat_export.status(tmp_path, RUN, 12)['ollama']['available'] is False
    with pytest.raises(LabError) as error:
        chat_export.preview(tmp_path, RUN, 12)
    assert error.value.code == 'ollama_missing'


def test_non_loopback_ollama_address_is_refused(tmp_path, ollama, monkeypatch):
    ollama()
    monkeypatch.setenv('MODELLAB_OLLAMA_URL', 'http://192.168.1.5:11434')
    make_export(tmp_path)
    with pytest.raises(LabError) as error:
        chat_export.preview(tmp_path, RUN, 12)
    assert error.value.code == 'ollama_address'


def test_store_record_sees_any_change(tmp_path):
    home = tmp_path / '.ollama'
    (home / 'models' / 'manifests' / 'r').mkdir(parents=True)
    (home / 'models' / 'manifests' / 'r' / 'm').write_text('one')
    before = chat_export_check.store_record(home)
    assert chat_export_check.store_record(home) == before
    (home / 'models' / 'blobs').mkdir()
    (home / 'models' / 'blobs' / 'sha256-x').write_text('new')
    assert chat_export_check.store_record(home) != before


def test_reset_lists_the_export_folder_and_says_an_imported_model_stays_in_ollama():
    assert 'chat-export' in COLLECTIONS
    assert 'stays in Ollama' in COLLECTIONS['chat-export'] and 'ollama rm' in COLLECTIONS['chat-export']


# --- routes --------------------------------------------------------------------------

class Store:
    def __init__(self, runs):
        self.runs = runs

    def get(self, run_id, **_kwargs):
        if run_id not in self.runs:
            raise LabError('run_missing', 'No such run.', status=404)
        return self.runs[run_id]


def _client(tmp_path, runs):
    app = FastAPI()
    app.add_exception_handler(LabError, _render_lab_error)
    app.include_router(chat_export_routes.router)
    app.state.data_dir = tmp_path
    app.state.worker = SimpleNamespace(store=Store(runs))
    return TestClient(app)


def _run(kind='chat_tuning', archived=False, steps=(0, 1, 4, 8, 12)):
    return SimpleNamespace(kind=kind, archived=archived, steps_available=list(steps))


def test_routes_read_status_only_for_a_saved_chat_lesson_step(tmp_path):
    make_export(tmp_path)
    client = _client(tmp_path, {RUN: _run(), 'aaaaaaaaaaaa': _run(kind='gpt'), 'bbbbbbbbbbbb': _run(steps=(0, 1))})
    reply = client.get(f'/api/chat-tuning/runs/{RUN}/steps/12/export')
    assert reply.status_code == 200 and reply.json()['verified'] is True
    for path in ('/api/chat-tuning/runs/aaaaaaaaaaaa/steps/12/export', '/api/chat-tuning/runs/bbbbbbbbbbbb/steps/12/export',
                 '/api/chat-tuning/runs/cccccccccccc/steps/12/export'):
        assert client.get(path).json()['error']['code'] == 'chat_export_step'


def test_import_route_needs_the_previewed_name_and_hash(tmp_path, ollama):
    fake = ollama()
    make_export(tmp_path)
    client = _client(tmp_path, {RUN: _run()})
    plan = client.post(f'/api/chat-tuning/runs/{RUN}/steps/12/export/ollama-preview').json()
    assert client.post(f'/api/chat-tuning/runs/{RUN}/steps/12/export/ollama-import', json={}).status_code == 422
    reply = client.post(f'/api/chat-tuning/runs/{RUN}/steps/12/export/ollama-import',
                        json={'name': plan['name'], 'sha256': plan['sha256']})
    assert reply.status_code == 200 and fake.models() == [plan['name']]


# --- the whole lab: cross-site rules, Storage and the shared deletion ----------------

def test_another_site_cannot_make_the_lab_run_ollama(lab, ollama):
    """Preview runs `ollama list` and Import runs `ollama create`, so both are POSTs:
    another site's request is refused before any route runs (hosts.py). Reading the
    export status runs nothing and contacts nothing, so it needs no page header."""
    fake = ollama()
    base = f'/api/chat-tuning/runs/{RUN}/steps/12/export'
    for headers in ({'Sec-Fetch-Site': 'cross-site'}, {'Origin': 'http://evil.example'}):
        for path, body in ((base + '/ollama-preview', None), (base + '/ollama-import', {'name': 'x', 'sha256': '0' * 64})):
            assert lab.client.post(path, json=body, headers=headers).status_code == 403
        assert lab.client.get(base, headers=headers).status_code == 403
    assert lab.client.get(base).json()['error']['code'] == 'chat_export_step'
    assert fake.calls() == []


def test_an_export_is_counted_once_and_deleted_only_through_the_shared_preview(lab, ollama):
    fake = ollama(models=['qwen3:0.6b'])
    base = make_export(lab.data_dir)
    size = sum(path.stat().st_size for path in base.rglob('*') if path.is_file())
    storage = lab.client.get('/api/storage').json()
    rest = [row for row in storage['rest'] if row['id'] == 'chat-export']
    assert rest == [{'type': 'other', 'id': 'chat-export', 'name': COLLECTIONS['chat-export'], 'bytes': size, 'archived': False}]
    item_id = f'{RUN}-step-12'
    assert lab.client.get('/api/deletions/chat-export').json() == [
        {'id': item_id, 'name': f'Export of chat lesson run {RUN}, saved step 12', 'bytes': size, 'used_by': []}]
    for unknown in (f'{RUN}-step-3', f'{RUN}-step-8', 'ZZZ-step-12', f'{RUN}-step-012'):
        assert lab.client.get(f'/api/deletions/chat-export/{unknown}').status_code == 404
    preview = lab.client.get(f'/api/deletions/chat-export/{item_id}').json()
    assert [item['path'] for item in preview['items']] == [f'chat-export/{RUN}/step-12']
    # While an import runs (it holds the lock and marks itself), the preview says so and Confirm is refused.
    assert chat_export._import_lock.acquire(blocking=False)
    chat_export._importing.set()
    try:
        assert lab.client.get(f'/api/deletions/chat-export/{item_id}').json()['working'] == 'An Ollama import is running'
        refused = lab.client.post(f'/api/deletions/chat-export/{item_id}', json={'token': preview['token']})
        assert (refused.status_code, refused.json()['error']['code']) == (409, 'deletion_busy')
    finally:
        chat_export._importing.clear()
        chat_export._import_lock.release()
    assert base.is_dir()
    done = lab.client.post(f'/api/deletions/chat-export/{item_id}', json={'token': preview['token']})
    assert done.status_code == 200 and done.json()['bytes'] == size, done.json()
    assert not base.exists() and lab.client.get('/api/deletions/chat-export').json() == []
    # The lab never touches the person's Ollama when it deletes an export.
    assert fake.calls() == [] and fake.models() == ['qwen3:0.6b']


def test_an_own_examples_export_is_deleted_only_through_the_shared_preview_and_not_while_a_step_writes(lab, ollama):
    from modellab.tuning import chat_export_jobs
    fake = ollama(models=['qwen3:0.6b'])
    run = '22222222-2222-4222-8222-222222222222'
    base = lab.data_dir / 'qwen-export' / run / 'step-12'
    (base / 'gguf').mkdir(parents=True)
    (base / 'gguf' / 'merged-f16.gguf').write_bytes(b'g' * 64)
    item_id = f'{run}-step-12'
    assert lab.client.get('/api/deletions/qwen-export').json() == [
        {'id': item_id, 'name': f'Export of own-examples run {run}, saved step 12', 'bytes': 64, 'used_by': []}]
    assert lab.client.get(f'/api/deletions/chat-export/{item_id}').status_code == 404
    preview = lab.client.get(f'/api/deletions/qwen-export/{item_id}').json()
    assert [item['path'] for item in preview['items']] == [f'qwen-export/{run}/step-12']
    key = ('qwen-export', run, 12)
    chat_export_jobs._writing.add(key)
    try:
        assert lab.client.get(f'/api/deletions/qwen-export/{item_id}').json()['working'] == \
            'An export step is writing into this export'
        refused = lab.client.post(f'/api/deletions/qwen-export/{item_id}', json={'token': preview['token']})
        assert (refused.status_code, refused.json()['error']['code']) == (409, 'deletion_busy')
    finally:
        chat_export_jobs._writing.discard(key)
    preview = lab.client.get(f'/api/deletions/qwen-export/{item_id}').json()
    done = lab.client.post(f'/api/deletions/qwen-export/{item_id}', json={'token': preview['token']})
    assert done.status_code == 200 and done.json()['bytes'] == 64, done.json()
    assert not base.exists() and fake.calls() == []
