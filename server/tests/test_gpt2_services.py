"""Production composition uses disposable metadata and the real shared scheduler."""
import json
import threading
from uuid import uuid4

import pytest

from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.fine_tuning import gpt2_contracts as c


def configured(tmp_path, monkeypatch, private=False):
    source = tmp_path / 'source'
    source.mkdir()
    for name in c.ALLOWLIST:
        (source / name).write_bytes(b'inert authored bytes')
    config = tmp_path / 'sources.json'
    record = dict(id='local', label='Local', path=str(source), private=private, licence='', provenance='')
    config.write_text(json.dumps([record])); config.chmod(0o600)
    monkeypatch.setenv('MODELLAB_GPT2_SOURCES_FILE', str(config))
    return source, config, record


def opened(tmp_path):
    from modellab.fine_tuning.gpt2_services import open_services
    data = tmp_path / 'data'; data.mkdir(exist_ok=True)
    worker = TrainingWorker(data, EventBus(), RunStore(data))
    assets, jobs = open_services(data, worker, worker.bus)
    return assets, jobs, worker


def test_default_factory_is_passive_and_denies_activation(tmp_path, monkeypatch):
    monkeypatch.delenv('MODELLAB_GPT2_SOURCES_FILE', raising=False)
    monkeypatch.delenv('MODELLAB_GPT2_APPROVAL_FILE', raising=False)
    assets, jobs, worker = opened(tmp_path)
    assert assets.sources() == []
    assert jobs.active() == []
    assert not assets.executor.production_lease(None)
    assert not assets.executor.catalogue_ready({})
    assert not (assets.data_dir / 'gpt2-work').exists()
    jobs.close(); assets.close(); worker.shutdown(1)


def test_permission_tracks_config_without_opening_source(tmp_path, monkeypatch):
    source, config, record = configured(tmp_path, monkeypatch, True)
    assets, jobs, worker = opened(tmp_path)
    first = assets.permission('local')
    assert first.authorised and first.effective_private
    assert not assets.permission('unconfigured').authorised
    source.rename(tmp_path / 'moved-source')
    assert assets.permission('local') == first
    record['private'] = False
    config.write_text(json.dumps([record]))
    assert assets.permission('local').revision != first.revision
    config.write_text('[]')
    assert not assets.permission('local').authorised
    jobs.close(); assets.close(); worker.shutdown(1)


def test_private_submission_refused_before_source_bytes(tmp_path, monkeypatch):
    source, _, _ = configured(tmp_path, monkeypatch, True)
    assets, jobs, worker = opened(tmp_path)
    info = assets.sources()[0]
    import os
    original = os.open
    def guarded(path, *args, **kwargs):
        if str(path) == str(source) or path in c.ALLOWLIST:
            pytest.fail('Private source opened without consent')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(os, 'open', guarded)
    with pytest.raises(PermissionError):
        jobs.submit('scan', c.ScanRequest(source_id='local', expected_config_revision=info.config_revision, operation_id=str(uuid4())))
    assert not jobs.active()
    jobs.close(); assets.close(); worker.shutdown(1)


def test_real_scan_lease_retains_reset_ownership_and_task_metadata(tmp_path, monkeypatch):
    configured(tmp_path, monkeypatch)
    assets, jobs, worker = opened(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = assets.scan_source
    def held(*args):
        entered.set(); assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(assets, 'scan_source', held)
    req = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    info = jobs.submit('scan', req)
    try:
        assert entered.wait(5)
        assert worker.work_status()[2]
        from modellab.tasks import TaskBoard
        board = TaskBoard(assets.data_dir, worker, gpt2_jobs=jobs)
        rows = board.tasks()
        assert len(rows) == 1 and rows[0]['kind'] == 'gpt2'
        assert rows[0]['subject'] == {'job_id': info.job_id}
        assert 'source' not in json.dumps(rows)
    finally:
        release.set(); jobs.close(); assets.close(); worker.shutdown(1)


def test_app_registers_read_only_empty_catalogue(lab, monkeypatch):
    response = lab.client.get('/api/fine-tuning/gpt2/sources')
    assert response.status_code == 200
    assert response.json() == []
    assert response.headers['cache-control'] == 'no-store'
    assert lab.app.state.gpt2_jobs.active() == []
    assert lab.app.state.gpt2_jobs.comparisons.runs is lab.app.state.gpt2_runs


def test_successful_reset_rebinds_product_services(lab):
    from test_reset_data import reset
    before = lab.app.state.gpt2_jobs
    old_runs = lab.app.state.gpt2_runs
    (lab.data_dir / 'gpt2-assets').mkdir()
    (lab.data_dir / 'gpt2-preparations').mkdir()
    response = reset(lab)
    assert response.status_code == 200, response.text
    assert before._closed
    assert lab.app.state.gpt2_jobs is not before
    assert lab.app.state.tasks.gpt2_jobs is lab.app.state.gpt2_jobs
    assert lab.app.state.gpt2_runs is not old_runs
    assert lab.app.state.gpt2_runs is lab.app.state.worker.gpt2_runs
    assert lab.app.state.gpt2_runs.assets is lab.app.state.gpt2_assets
    assert lab.app.state.gpt2_jobs.comparisons.runs is lab.app.state.gpt2_runs
    assert not (lab.data_dir / 'gpt2-assets').exists()
    assert not (lab.data_dir / 'gpt2-preparations').exists()


def test_unconfirmed_prior_job_keeps_app_readable_and_refuses_all_new_work(tmp_path, monkeypatch):
    from modellab.fine_tuning.gpt2_services import open_services
    configured(tmp_path, monkeypatch)
    assets, jobs, worker = opened(tmp_path)
    req = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    from modellab.fine_tuning.gpt2_jobs import Job
    # Genuine strict native request, with no affirmative child teardown receipt.
    admission = c.AdmissionRequest(source_id='local', scan_id='scan_prior', expected_source_revision='a'*64,
                                   operation_id=req.operation_id)
    info = c.JobInfo(job_id='job_prior', operation_id=req.operation_id, kind='admit', status='running', result=None, error=None)
    jobs._save(Job(info, admission, 'local', False, threading.Event()))
    jobs.close(); assets.close()
    assets, jobs = open_services(assets.data_dir, worker, worker.bus)
    assert assets.sources()
    with pytest.raises(ValueError, match='ownership'):
        jobs.submit('scan', req.model_copy(update={'operation_id':str(uuid4())}))
    assert not worker.work_status()[2]
    jobs.close(); assets.close(); worker.shutdown(1)


def test_close_keeps_asset_handles_when_job_custody_is_unsettled(tmp_path, monkeypatch):
    from modellab.fine_tuning.gpt2_services import close_services
    configured(tmp_path, monkeypatch)
    assets, jobs, worker = opened(tmp_path)
    req = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    assets.scan_source(req, assets.access('local', 'scan'), lambda: None)
    def refuse():
        raise RuntimeError('Unconfirmed test custody')
    original = jobs.close
    monkeypatch.setattr(jobs, 'close', refuse)
    with pytest.raises(RuntimeError):
        close_services(assets, jobs)
    assert assets._scans
    monkeypatch.setattr(jobs, 'close', original)
    close_services(assets, jobs)
    assert not assets._scans
    worker.shutdown(1)


def test_malformed_config_is_bounded_no_store_error(lab, tmp_path, monkeypatch):
    path = tmp_path / 'secret-path.json'; path.write_text('{broken')
    lab.app.state.gpt2_assets.config_file = path
    response = lab.client.get('/api/fine-tuning/gpt2/sources')
    assert response.status_code == 409
    assert response.headers['cache-control'] == 'no-store'
    assert str(path) not in response.text


@pytest.mark.parametrize('headers,status', [({'host':'evil.example'},400), ({'origin':'https://evil.example'},403)])
def test_app_host_origin_fences_product_routes(lab, headers, status):
    response = lab.client.post('/api/fine-tuning/gpt2/scan', json={}, headers=headers)
    assert response.status_code == status
    assert not lab.app.state.gpt2_jobs.active()


def test_get_catalogue_never_dispatches_or_imports_optional_worker(lab, monkeypatch):
    import builtins
    import subprocess
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.startswith(('gpt2_product', 'transformers')):
            pytest.fail('GET imported native optional work')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('GET spawned a process'))
    assert lab.client.get('/api/fine-tuning/gpt2/sources').json() == []


def test_scan_blocks_reset_at_actual_app_barrier(lab, tmp_path, monkeypatch):
    from test_reset_data import reset
    _, config, _ = configured(tmp_path, monkeypatch)
    assets, jobs = lab.app.state.gpt2_assets, lab.app.state.gpt2_jobs
    assets.config_file = config
    entered, release = threading.Event(), threading.Event()
    original = assets.scan_source
    def held(*args):
        entered.set(); assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(assets, 'scan_source', held)
    req = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    response = lab.client.post('/api/fine-tuning/gpt2/scan', json=req.model_dump())
    assert response.status_code == 200
    try:
        assert entered.wait(5)
        result = reset(lab)
        assert result.status_code == 409, result.text
        assert lab.app.state.gpt2_jobs is jobs and not jobs._closed
    finally:
        release.set()
        for job in jobs._jobs.values():
            job.thread.join(5)
    assert not jobs.active()


def test_thread_registration_refusal_leaves_no_unjoinable_owner(tmp_path, monkeypatch):
    configured(tmp_path, monkeypatch)
    assets, jobs, worker = opened(tmp_path)
    from modellab.catalogue import owner as catalogue_owner
    def refuse(thread, **kwargs):
        raise RuntimeError('Host is quiescing')
    monkeypatch.setattr(catalogue_owner, 'start_thread', refuse)
    req = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    with pytest.raises(RuntimeError, match='quiescing'):
        jobs.submit('scan', req)
    assert not jobs.active()
    jobs.close()  # Must not join a thread which was never started.
    assets.close(); worker.shutdown(1)


@pytest.mark.parametrize('kind', ['scan', 'admit', 'prepare', 'compare'])
def test_every_product_lease_checks_prior_native_custody(tmp_path, monkeypatch, kind):
    from test_gpt2_ownership import operation, native
    from modellab.errors import LabError
    assets, jobs, worker = opened(tmp_path)
    native(operation(assets.data_dir))
    with pytest.raises(LabError) as caught:
        with jobs.lease_factory(operation_id=str(uuid4()), kind=kind, check_stop=lambda: None):
            pytest.fail('Unconfirmed previous native owner was bypassed')
    assert caught.value.code == 'chat_ownership_unresolved'
    assert not worker.work_status()[2]
    jobs.close(); assets.close(); worker.shutdown(1)


def test_current_factory_verifier_accepts_only_held_heavy_lease(tmp_path):
    assets, jobs, worker = opened(tmp_path)
    other = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    with jobs.lease_factory(operation_id=str(uuid4()), kind='admit', check_stop=lambda: None) as lease:
        assert assets.executor.production_lease(lease)
        assert not other.verifies_auxiliary_lease(lease)
        # Held scheduler authority cannot fabricate a missing approval.
        assert not assets.executor.catalogue_ready({})
        lease.confirm_teardown()
    assert not worker.verifies_auxiliary_lease(lease)
    jobs.close(); assets.close(); worker.shutdown(1); other.shutdown(1)


def test_production_job_thread_holds_existing_host_until_return(tmp_path, monkeypatch):
    from modellab.catalogue import owner as catalogue_owner, admission as catalogue_admission
    from modellab.fine_tuning.gpt2_services import open_services
    from modellab.downloads.safefs import Folder
    configured(tmp_path, monkeypatch)
    data = (tmp_path / 'managed').resolve(); data.mkdir()
    with Folder.anchored(data) as folder:
        try:
            catalogue_admission.require_local(folder)
        except catalogue_admission.AdmissionUnavailable:
            pytest.skip('A known local filesystem is required')
    catalogue_admission.enrol(data)
    host = catalogue_owner.elect(data)
    worker = TrainingWorker(data, EventBus(), RunStore(data))
    assets, jobs = open_services(data, worker, worker.bus, host=host)
    entered, release = threading.Event(), threading.Event()
    original = assets.scan_source
    observed = []
    def held(*args):
        observed.append(catalogue_owner.current(data))
        entered.set(); assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(assets, 'scan_source', held)
    req = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    jobs.submit('scan', req)
    try:
        assert entered.wait(5)
        assert observed == [host]
        with pytest.raises(Exception):
            with host.quiesce():
                pytest.fail('Host quiesced while product writer retained ownership')
    finally:
        release.set()
        jobs.close(); assets.close(); worker.shutdown(1); host.close()


def test_missing_approval_admission_never_launches_native(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.delenv('MODELLAB_GPT2_APPROVAL_FILE', raising=False)
    configured(tmp_path, monkeypatch)
    assets, jobs, worker = opened(tmp_path)
    request = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    scan = jobs.submit('scan', request)
    jobs._jobs[scan.job_id].thread.join(5)
    receipt = jobs.get(scan.job_id).result
    assert isinstance(receipt, c.ScanReceipt)
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: pytest.fail('Missing approval launched native work'))
    request = c.AdmissionRequest(source_id='local', scan_id=receipt.scan_id,
                                expected_source_revision=receipt.source_revision, operation_id=str(uuid4()))
    info = jobs.submit('admit', request)
    jobs._jobs[info.job_id].thread.join(5)
    result = jobs.get(info.job_id)
    assert result.status == 'failed' and result.result is None
    assert result.error.code == 'activation_unavailable'
    assert not jobs.active() and not worker.work_status()[2]
    assert not assets._assets
    # Actual scheduler ledger certifies that no constructor was registered.
    from modellab.tuning.chat_ownership import assert_jobs_settled
    proof=json.loads((assets.data_dir/'gpt2-work'/request.operation_id/'no-native-owner.json').read_bytes())
    assert proof['ever_registered']==0 and proof['registration_closed'] is True
    assert_jobs_settled(assets.data_dir)
    jobs.close(); assets.close(); worker.shutdown(1)


def test_shutdown_attempts_worker_but_retains_assets_after_unconfirmed_jobs(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from modellab.app import create_app
    from conftest import TEST_HOSTS
    configured(tmp_path, monkeypatch)
    app = create_app(tmp_path / 'app', allowed_hosts=TEST_HOSTS)
    assets, jobs, worker = app.state.gpt2_assets, app.state.gpt2_jobs, app.state.worker
    request = c.ScanRequest(source_id='local', expected_config_revision=assets.sources()[0].config_revision, operation_id=str(uuid4()))
    assets.scan_source(request, assets.access('local', 'scan'), lambda: None)
    calls = []
    original_jobs, original_assets, original_worker = jobs.close, assets.close, worker.shutdown
    def refuse():
        calls.append('jobs'); raise RuntimeError('Custody is unresolved')
    def close_assets():
        calls.append('assets'); original_assets()
    def close_worker(*args):
        calls.append('worker'); original_worker(*args)
    monkeypatch.setattr(jobs, 'close', refuse)
    monkeypatch.setattr(assets, 'close', close_assets)
    monkeypatch.setattr(worker, 'shutdown', close_worker)
    with pytest.raises(ExceptionGroup):
        with TestClient(app):
            pass
    assert calls == ['jobs', 'worker']
    assert assets._scans  # Strongly owned despite unsuccessful app shutdown.
    original_jobs(); original_assets()


def test_last_reset_barrier_sees_new_scan_reservation(lab, monkeypatch):
    from modellab import reset_data
    from test_reset_data import preview, reset
    plan = preview(lab)
    old = lab.app.state.gpt2_jobs
    inventory = reset_data._inventory
    calls, held = [], []
    def raced(data):
        result = inventory(data)
        calls.append(True)
        if len(calls) == 2:
            context = lab.app.state.worker.auxiliary_job(operation_id=str(uuid4()), kind='scan', check_stop=lambda: None)
            lease = context.__enter__(); held.append((context, lease))
        return result
    monkeypatch.setattr(reset_data, '_inventory', raced)
    try:
        response = reset(lab, plan)
        assert response.status_code == 409, response.text
        assert lab.app.state.gpt2_jobs is old and not old._closed
        assert not lab.app.state.reset_gate.failed
    finally:
        for context, lease in held:
            lease.confirm_teardown(); context.__exit__(None, None, None)


def test_close_waits_for_a_job_thread_in_the_product_exit_wait(tmp_path, monkeypatch):
    """The GPT-2 product supervisor waits up to 5 s, three times over, for its child's
    exit after a clean close (REAP_SECONDS, since 26 December 2026), and the slowest
    exit measured took 3.5 s. Until the owner approved a longer join the same day,
    JobService.close gave up on a job thread after 3 s and reported a clean exit as
    unconfirmed. A thread that ends 4 s after close starts is now waited for."""
    import time
    from types import SimpleNamespace
    monkeypatch.delenv('MODELLAB_GPT2_SOURCES_FILE', raising=False)
    assets, jobs, worker = opened(tmp_path)
    release = threading.Event()
    thread = threading.Thread(target=release.wait, args=(30,), daemon=True)
    thread.start()
    job = SimpleNamespace(stop=threading.Event(), thread=thread, custody=None, lease_context=None, pending_custody=None)
    jobs._jobs['in-the-exit-wait'] = job
    timer = threading.Timer(4, release.set)
    try:
        started = time.monotonic()
        timer.start()
        jobs.close()
        elapsed = time.monotonic() - started
        assert job.stop.is_set() and not thread.is_alive()
        assert 3.5 < elapsed < 15
    finally:
        timer.cancel(); release.set(); thread.join(5)
        jobs._jobs.pop('in-the-exit-wait')
        assets.close(); worker.shutdown(1)


def test_close_joins_a_job_thread_for_fifteen_seconds_then_reports_it_unconfirmed(tmp_path, monkeypatch):
    """Fifteen seconds is the supervisor's three 5 s waits. A thread still alive after
    that is reported unconfirmed, so shutdown never claims a clean exit it did not see.
    A stand-in thread records the join's limit, so the test does not wait 15 s."""
    from types import SimpleNamespace
    monkeypatch.delenv('MODELLAB_GPT2_SOURCES_FILE', raising=False)
    assets, jobs, worker = opened(tmp_path)

    class StillRunning:
        timeouts = []
        def join(self, timeout=None): self.timeouts.append(timeout)
        def is_alive(self): return True

    thread = StillRunning()
    job = SimpleNamespace(stop=threading.Event(), thread=thread, custody=None, lease_context=None, pending_custody=None)
    jobs._jobs['never-ends'] = job
    try:
        with pytest.raises(RuntimeError, match='GPT-2 job exit is unconfirmed'):
            jobs.close()
        assert job.stop.is_set() and thread.timeouts == [15]
    finally:
        jobs._jobs.pop('never-ends')
        assets.close(); worker.shutdown(1)
