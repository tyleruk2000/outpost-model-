"""Exercise the fixed lesson through the real app, using disposable data only."""

import subprocess
import threading

import pytest

from modellab.tuning.chat_lesson_contract import Setup


def test_passive_chat_setup_is_registered_without_starting_a_process(lab, monkeypatch):
    monkeypatch.delenv('MODELLAB_QWEN3_SOURCE', raising=False)

    def unexpected_process(*args, **kwargs):
        raise AssertionError('Passive setup must not start a process')

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, 'Popen', unexpected_process)
        response = lab.client.get('/api/chat-tuning/setup')
    assert response.status_code == 200, response.text
    setup = Setup.model_validate(response.json())
    assert setup.assets.status == 'missing'
    assert all(device.status == 'unavailable' for device in setup.devices)
    assert lab.client.get('/api/runs').json() == []


def test_asset_shutdown_waits_for_a_synchronous_writer_to_unwind():
    from modellab.app import _close_chat_assets

    stopped, released, done = threading.Event(), threading.Event(), threading.Event()
    errors = []

    class Assets:
        def close(self, timeout):
            stopped.set()

        def busy(self):
            return not released.is_set()

    def close():
        try:
            _close_chat_assets(Assets(), timeout=1)
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert stopped.wait(1)
        assert not done.wait(0.05), 'A writer still owns the asset operation'
    finally:
        released.set()
        thread.join(2)
    assert not thread.is_alive()
    assert errors == []


def test_asset_shutdown_refuses_to_report_completion_while_still_busy():
    from modellab.app import _close_chat_assets

    class Assets:
        def close(self, timeout):
            pass

        def busy(self):
            return True

    with pytest.raises(RuntimeError, match='still stopping'):
        _close_chat_assets(Assets(), timeout=0.01)


def test_missing_chat_assets_refuse_explicit_device_check_without_a_process(lab, monkeypatch):
    from modellab.tuning.chat_lesson_contract import ASSET_REVISION

    def unexpected_process(*args, **kwargs):
        raise AssertionError('Missing assets must refuse before a device process')

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, 'Popen', unexpected_process)
        response = lab.client.post('/api/chat-tuning/devices/check', json={
            'asset_revision': ASSET_REVISION, 'device': 'cpu',
        })
    assert response.status_code == 409, response.text
    assert response.json()['error']['code']
    assert lab.client.get('/api/runs').json() == []


def _reset(lab):
    plan = lab.client.get('/api/settings/reset-preview')
    assert plan.status_code == 200, plan.text
    return lab.client.post('/api/settings/reset', json={
        'token': plan.json()['token'], 'confirmation': 'DELETE MODEL LAB DATA'})


def test_reset_replaces_chat_registry_and_rebinds_downloads(lab):
    old = lab.app.state.chat_runs
    result = _reset(lab)
    assert result.status_code == 200, result.text
    state = lab.app.state
    assert state.chat_runs is not old
    assert old._closed.is_set()
    assert state.worker.chat_runs is state.chat_runs
    assert state.chat_runs.assets is state.chat_assets
    assert state.chat_assets.downloads is state.downloads
    assert lab.client.get('/api/chat-tuning/setup').status_code == 200


@pytest.mark.parametrize('owner', ['assets', 'native'])
def test_reset_refuses_active_chat_owner(lab, monkeypatch, owner):
    state = lab.app.state
    if owner == 'assets':
        monkeypatch.setattr(state.chat_assets, 'busy', lambda: True)
    else:
        state.chat_runs._active.add('owned-child')
    try:
        response = _reset(lab)
        assert response.status_code == 409, response.text
        assert not state.chat_runs._closed.is_set()
    finally:
        if owner == 'assets':
            monkeypatch.undo()
        else:
            state.chat_runs._active.clear()


def test_aborted_reset_rebinds_chat_assets_to_reopened_downloads(lab, monkeypatch):
    from modellab import reset_data
    from modellab.errors import LabError

    state = lab.app.state
    old_downloads, old_runs = state.downloads, state.chat_runs
    original = reset_data._inventory
    calls = 0

    def changed_at_final_barrier(data_dir):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise LabError('reset_preview_changed', 'Changed at final barrier.', status=409)
        return original(data_dir)

    monkeypatch.setattr(reset_data, '_inventory', changed_at_final_barrier)
    result = _reset(lab)
    assert result.status_code == 409, result.text
    assert state.downloads is not old_downloads
    assert state.chat_runs is old_runs
    assert not old_runs._closed.is_set()
    assert state.chat_assets.downloads is state.downloads
    assert lab.client.get('/api/chat-tuning/setup').status_code == 200


@pytest.mark.parametrize('prefix', ['worker', 'probe', 'base', 'tuned'])
def test_reset_refuses_prior_app_child_without_terminal_receipt(lab, prefix):
    job = lab.data_dir / 'chat-tuning-jobs' / (prefix + '-previous')
    job.mkdir(parents=True)
    (job / 'profile.sb').write_text('disposable prior worker')
    saved = lab.data_dir / 'runs' / 'keep.txt'
    saved.parent.mkdir(exist_ok=True)
    saved.write_text('saved evidence')
    result = _reset(lab)
    assert result.status_code == 409, result.text
    assert result.json()['error']['code'] == 'chat_ownership_unresolved'
    assert saved.read_text() == 'saved evidence'
    assert (job / 'profile.sb').read_text() == 'disposable prior worker'


@pytest.mark.parametrize('return_code', [0, 7])
def test_reset_accepts_verified_terminal_child_even_after_failure(lab, return_code):
    import json
    job = lab.data_dir / 'chat-tuning-jobs' / 'worker-previous'
    job.mkdir(parents=True)
    (job / 'supervisor.json').write_text(json.dumps({
        'child_exit_confirmed': True, 'return_code': return_code}))
    result = _reset(lab)
    assert result.status_code == 200, result.text
    assert not job.exists()


@pytest.mark.parametrize('kind', ['gpt', 'embedding', 'minilm', 'chat_tuning'])
def test_unresolved_previous_child_blocks_restore_before_loading_any_model(lab, kind, monkeypatch):
    from types import SimpleNamespace
    from modellab.errors import LabError
    from modellab.training import worker as training

    job = lab.data_dir / 'chat-tuning-jobs' / 'worker-previous'
    job.mkdir(parents=True)
    (job / 'supervisor.json').write_text('{"child_exit_confirmed":false,"return_code":null}')

    def forbidden(*args, **kwargs):
        raise AssertionError('No model may load while prior child ownership is unresolved')

    monkeypatch.setattr(training, 'open_minilm_training', forbidden)
    monkeypatch.setattr(training, 'prepare_gpt_state', forbidden)
    with pytest.raises(LabError) as caught:
        lab.app.state.worker._prepare_continuation(
            SimpleNamespace(kind=kind), 1, None, 'cpu')
    assert caught.value.code == 'chat_ownership_unresolved'


def test_unresolved_previous_child_blocks_new_training_launch(lab):
    from types import SimpleNamespace
    from modellab.errors import LabError

    job = lab.data_dir / 'chat-tuning-jobs' / 'probe-previous'
    job.mkdir(parents=True)
    with pytest.raises(LabError) as caught:
        lab.app.state.worker._launch(SimpleNamespace(id='gpt'),
            SimpleNamespace(id='uncreated'), 'cpu', None, None)
    assert caught.value.code == 'chat_ownership_unresolved'


def test_fresh_app_preserves_job_root_while_unregistered_child_can_still_write(tmp_path):
    """Use a real disposable child outside the new app's in-memory owner list."""
    import json
    import sys
    from conftest import running_lab

    data_dir = tmp_path / 'data'
    job = data_dir / 'chat-tuning-jobs' / 'worker-prior-app'
    job.mkdir(parents=True)
    child = subprocess.Popen([
        sys.executable, '-c',
        'import pathlib,sys; sys.stdin.read(1); pathlib.Path(sys.argv[1]).write_text("child finished")',
        str(job / 'finished.txt'),
    ], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with running_lab(data_dir) as fresh:
            assert not fresh.app.state.chat_runs.busy
            assert child.poll() is None
            response = _reset(fresh)
            assert response.status_code == 409, response.text
            assert response.json()['error']['code'] == 'chat_ownership_unresolved'
            _, errors = child.communicate(b'1', timeout=5)
            assert child.returncode == 0, errors.decode()
            assert (job / 'finished.txt').read_text() == 'child finished'
            # A confirmed receipt is fixture input, only after our owned child exits.
            (job / 'supervisor.json').write_text(json.dumps({
                'child_exit_confirmed': True, 'return_code': child.returncode}))
            assert _reset(fresh).status_code == 200
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)


def test_system_reports_unresolved_prior_child_as_busy(lab):
    job = lab.data_dir / 'chat-tuning-jobs' / 'base-previous'
    job.mkdir(parents=True)
    response = lab.client.get('/api/system')
    assert response.status_code == 200
    assert response.json()['activity']['busy'] is True
    assert response.json()['activity']['unsettled_chat_jobs'] is True


def test_app_shutdown_orders_chat_assets_downloads_worker_then_final_custody(tmp_path, monkeypatch):
    from conftest import running_lab
    from modellab.downloads import service as downloads

    order = []
    with monkeypatch.context() as patch:
        with running_lab(tmp_path / 'data') as running:
            state = running.app.state

            def record(label, action):
                def wrapped(*args, **kwargs):
                    order.append(label)
                    return action(*args, **kwargs)
                return wrapped

            patch.setattr(state.chat_assets, 'close', record('assets', state.chat_assets.close))
            patch.setattr(downloads, 'close_service', record('downloads', downloads.close_service))
            patch.setattr(state.worker, 'shutdown', record('worker', state.worker.shutdown))
            patch.setattr(state.chat_runs, 'close', record('chat', state.chat_runs.close))
        assert order == ['assets', 'downloads', 'worker', 'chat']


@pytest.mark.parametrize('failed_owner', ['assets', 'worker'])
def test_app_shutdown_attempts_remaining_owners_after_failure(tmp_path, monkeypatch, failed_owner):
    from conftest import running_lab
    from modellab.downloads import service as downloads

    order = []
    refusal = RuntimeError(f'{failed_owner} still owns work')
    with monkeypatch.context() as patch:
        with pytest.raises(ExceptionGroup) as caught:
            with running_lab(tmp_path / 'data') as running:
                state = running.app.state

                def record(label, action):
                    def wrapped(*args, **kwargs):
                        order.append(label)
                        if label == failed_owner:
                            raise refusal
                        return action(*args, **kwargs)
                    return wrapped

                patch.setattr(state.chat_assets, 'close', record('assets', state.chat_assets.close))
                patch.setattr(downloads, 'close_service', record('downloads', downloads.close_service))
                patch.setattr(state.worker, 'shutdown', record('worker', state.worker.shutdown))
                patch.setattr(state.chat_runs, 'close', record('chat', state.chat_runs.close))
        assert order == ['assets', 'downloads', 'worker', 'chat']
        assert refusal in caught.value.exceptions
