"""Reset tests use only each test's disposable data directory."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PHRASE = "DELETE MODEL LAB DATA"


def preview(lab):
    response = lab.client.get('/api/settings/reset-preview')
    assert response.status_code == 200, response.text
    return response.json()


def reset(lab, plan=None, **body):
    plan = plan or preview(lab)
    return lab.client.post('/api/settings/reset', json={'confirmation': PHRASE, 'token': plan['token'], **body})


def test_reset_deletes_only_named_local_state_and_can_create_again(lab, tmp_path):
    outside = tmp_path / 'original.txt'
    outside.write_text('keep original')
    lab.client.post('/api/datasets', json={'name': 'Sample'})
    lab.client.put('/api/settings', json={'openai_api': True})
    (lab.data_dir / 'notes.txt').write_text('keep unknown')
    (lab.data_dir / 'datasets' / 'external').symlink_to(outside)
    result = reset(lab)
    assert result.status_code == 200, result.text
    assert lab.client.get('/api/datasets').json() == []
    assert lab.client.get('/api/settings').json() == {'openai_api': False, 'mcp_server': False}
    assert outside.read_text() == 'keep original'
    assert (lab.data_dir / 'notes.txt').read_text() == 'keep unknown'
    assert lab.client.post('/api/datasets', json={'name': 'Fresh'}).status_code == 200
    assert lab.client.get('/api/downloads').status_code == 200


def test_reset_requires_current_preview_and_exact_confirmation(lab):
    plan = preview(lab)
    assert reset(lab, plan, confirmation='delete').status_code == 422
    assert reset(lab, plan, token='invented').status_code == 409
    plan = preview(lab)
    (lab.data_dir / 'settings.json').write_text('{}')
    assert reset(lab, plan).status_code == 409
    assert (lab.data_dir / 'settings.json').exists()


def test_reset_preserves_external_archive(lab, tmp_path):
    archive = tmp_path / 'archive'
    archive.mkdir()
    sentinel = archive / 'saved.pt'
    sentinel.write_text('saved')
    (lab.data_dir / 'settings.json').write_text(json.dumps({'archive_dir': str(archive)}))
    assert reset(lab).status_code == 200
    assert sentinel.read_text() == 'saved'


def test_reset_refuses_archive_inside_local_data(lab):
    archive = lab.data_dir / 'runs' / 'archive'
    archive.mkdir(parents=True)
    (archive / 'keep').write_text('saved')
    (lab.data_dir / 'settings.json').write_text(json.dumps({'archive_dir': str(archive)}))
    assert lab.client.get('/api/settings/reset-preview').status_code == 409
    assert (archive / 'keep').exists()


def test_reset_refuses_linked_collection(lab, tmp_path):
    original = tmp_path / 'original'
    original.mkdir()
    (original / 'keep').write_text('keep')
    (lab.data_dir / 'datasets').symlink_to(original)
    assert lab.client.get('/api/settings/reset-preview').status_code == 409
    assert (original / 'keep').exists()


@pytest.mark.parametrize('kind', ['training', 'dataset_build', 'dataset_conversion', 'tokeniser_training', 'encoding', 'neuron_index'])
def test_reset_refuses_background_tasks(lab, monkeypatch, kind):
    plan = preview(lab)
    monkeypatch.setattr(lab.app.state.tasks, 'tasks', lambda: [{'kind': kind}])
    result = reset(lab, plan)
    assert result.status_code == 409
    assert result.json()['error']['code'] == 'reset_busy'


def test_reset_refuses_download_worker_even_after_cancel(lab):
    plan = preview(lab)
    service = lab.app.state.downloads
    with service._lock:
        service._workers['still-exiting'] = SimpleNamespace()
    try:
        assert reset(lab, plan).status_code == 409
    finally:
        with service._lock:
            service._workers.clear()


def test_reset_refuses_storage_transfer(lab):
    plan = preview(lab)
    lab.app.state.storage._threads.add(object())
    try:
        assert reset(lab, plan).status_code == 409
    finally:
        lab.app.state.storage._threads.clear()


def test_reset_retains_host_and_origin_protection(lab):
    assert lab.client.post('/api/settings/reset', headers={'Origin': 'https://example.com'}, json={}).status_code == 403


def test_reset_refuses_special_settings_before_reading(lab, monkeypatch):
    import os
    from modellab import reset_data
    def refuse_read(*args):
        pytest.fail("Read attempted on a FIFO")
    monkeypatch.setattr(reset_data, "read_settings", refuse_read)
    os.mkfifo(lab.data_dir / 'settings.json')
    # A special settings file must be rejected before read_settings could block.
    response = lab.client.get('/api/settings/reset-preview')
    assert response.status_code == 409


@pytest.mark.parametrize('name', ['dataset-cancelled', 'tokeniser-failed', 'neurons-finalising', 'run-finishing', 'convert-finishing', 'encode', 'queue-hand-over'])
def test_reset_waits_for_writer_after_it_leaves_task_register(lab, name):
    import threading
    plan = preview(lab)
    done = threading.Event()
    thread = threading.Thread(target=done.wait, name=name)
    thread.start()
    try:
        assert reset(lab, plan).status_code == 409
    finally:
        done.set()
        thread.join()
    assert reset(lab).status_code == 200


def test_reset_refuses_request_in_flight(lab):
    import threading
    entered, finish = threading.Event(), threading.Event()

    @lab.app.get('/api/test-held-request')
    def held():
        entered.set()
        assert finish.wait(5)
        return {}

    lab.app.router.routes.insert(0, lab.app.router.routes.pop())
    plan = preview(lab)
    thread = threading.Thread(target=lambda: lab.client.get('/api/test-held-request'))
    thread.start()
    try:
        assert entered.wait(5)
        assert reset(lab, plan).status_code == 409
    finally:
        finish.set()
        thread.join()
    assert reset(lab).status_code == 200


def test_reset_blocks_new_requests_until_complete(lab, monkeypatch):
    import shutil
    import threading
    lab.client.post('/api/datasets', json={'name': 'Sample'})
    plan = preview(lab)
    entered, finish = threading.Event(), threading.Event()
    original = shutil.rmtree

    def held(path, *args, **kwargs):
        entered.set()
        assert finish.wait(5)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(shutil, 'rmtree', held)
    answers = []
    thread = threading.Thread(target=lambda: answers.append(reset(lab, plan)))
    thread.start()
    try:
        assert entered.wait(5)
        assert lab.client.post('/api/datasets', json={'name': 'Too soon'}).status_code == 409
    finally:
        finish.set()
        thread.join()
    assert answers[0].status_code == 200


def test_partial_reset_failure_blocks_stale_services_until_restart(lab, monkeypatch):
    lab.client.post('/api/datasets', json={'name': 'Sample'})
    plan = preview(lab)
    def fail(*args, **kwargs):
        raise OSError('disk failure')
    import shutil
    # The removal goes through safefs, which removes a folder with shutil.rmtree by descriptor.
    monkeypatch.setattr(shutil, 'rmtree', fail)
    result = reset(lab, plan)
    assert result.status_code == 503
    assert result.json()['error']['code'] == 'reset_failed'
    assert lab.client.post('/api/datasets', json={'name': 'Too soon'}).status_code == 503


def test_reset_removes_every_owned_collection_but_no_unknown_entry(lab, tmp_path):
    for name in ('datasets', 'tokenisers', 'runs', 'experiments', 'uploads'):
        directory = lab.data_dir / name
        directory.mkdir(exist_ok=True)
        (directory / 'local-copy').write_text('owned')
    outside = tmp_path / 'Outpost'
    outside.mkdir()
    (outside / 'original').write_text('untouched')
    (lab.data_dir / 'datasets' / 'linked-source').symlink_to(outside, target_is_directory=True)
    (lab.data_dir / 'source').mkdir()
    (lab.data_dir / 'source' / 'code.py').write_text('keep code')
    result = reset(lab)
    assert result.status_code == 200
    for name in ('datasets', 'tokenisers', 'runs', 'experiments', 'uploads'):
        assert not (lab.data_dir / name).exists()
    assert (outside / 'original').read_text() == 'untouched'
    assert (lab.data_dir / 'source' / 'code.py').read_text() == 'keep code'


def test_reset_preview_expires(lab, monkeypatch):
    from modellab import reset_data
    plan = preview(lab)
    expiry = lab.app.state.reset_gate.preview[2]
    monkeypatch.setattr(reset_data.time, 'monotonic', lambda: expiry + 1)
    assert reset(lab, plan).status_code == 409


def test_reset_refuses_queued_download_even_before_worker_starts(lab):
    plan = preview(lab)
    service = lab.app.state.downloads
    # Hold scheduler admission while testing the queued state.
    service.close()
    service._records['queued'] = {'id': 'queued', 'state': 'queued'}
    try:
        assert reset(lab, plan).status_code == 409
    finally:
        service._records.clear()


def test_reset_refuses_nested_mount(lab, monkeypatch):
    from modellab import reset_data
    nested = lab.data_dir / 'datasets' / 'another-disk'
    nested.mkdir(parents=True)
    (nested / 'keep').write_text('keep')
    original = reset_data.os.path.ismount
    monkeypatch.setattr(reset_data.os.path, 'ismount', lambda path: Path(path) == nested or original(path))
    assert lab.client.get('/api/settings/reset-preview').status_code == 409
    assert (nested / 'keep').exists()


def test_reset_removes_archived_qwen_preparations(lab):
    """Finished own-example Qwen preparations are moved to an archive the
    prior-job guard does not walk; Delete lab data must still remove them."""
    from modellab.reset_data import COLLECTIONS
    assert "qwen-prepare-archive" in COLLECTIONS
    kept = lab.data_dir / "qwen-prepare-archive" / "12345678-1234-4234-8234-123456789abc"
    (kept / ("qwen-worker-" + "a" * 32) / "output").mkdir(parents=True)
    record = kept / "composite-terminal.json"
    record.write_text("{}")
    record.chmod(0o400)
    result = reset(lab)
    assert result.status_code == 200, result.text
    assert not (lab.data_dir / "qwen-prepare-archive").exists()


def test_reset_preview_names_what_the_qwen_archive_holds_and_counts_it(lab):
    """The archive keeps each preparation's output, which holds token IDs made
    from private rows, so the preview must say so and count them."""
    from modellab.reset_data import COLLECTIONS
    assert "token IDs made from your private examples" in COLLECTIONS["qwen-prepare-archive"]
    root = lab.data_dir / "qwen-prepare-archive"
    for name in ("12345678-1234-4234-8234-123456789abc", "22345678-1234-4234-8234-123456789abc"):
        (root / name / ("qwen-worker-" + "a" * 32) / "output").mkdir(parents=True)
    (root / "not-an-operation").mkdir()
    (root / "32345678-1234-4234-8234-123456789abc").write_text("not a folder")
    entries = {entry["path"]: entry for entry in lab.client.get("/api/settings/reset-preview").json()["entries"]}
    assert entries["qwen-prepare-archive"]["count"] == 2


def test_reset_removes_downloads_through_safefs_following_no_link(lab, monkeypatch, tmp_path):
    """Every file operation under <data>/downloads goes through downloads/safefs.py, the
    reset's removal of it included (security review 5, P2-4)."""
    from modellab.downloads.safefs import Folder

    outside = tmp_path / 'elsewhere'
    outside.mkdir()
    (outside / 'model.bin').write_text('not the lab\'s')
    downloads = lab.data_dir / 'downloads'
    downloads.mkdir(exist_ok=True)
    (downloads / 'files').mkdir(exist_ok=True)
    (downloads / 'files' / 'partial.part').write_text('partial')
    (downloads / 'files' / 'linked').symlink_to(outside, target_is_directory=True)
    removed = []
    original = Folder.remove_folder

    def recording(folder, name):
        removed.append(name)
        return original(folder, name)

    monkeypatch.setattr(Folder, 'remove_folder', recording)
    result = reset(lab)
    assert result.status_code == 200, result.text
    assert 'downloads' in removed
    assert not downloads.exists() or not (downloads / 'files' / 'partial.part').exists()
    assert (outside / 'model.bin').read_text() == "not the lab's"
