"""Passive app restart distinguishes native run attempts from background jobs."""
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest

from modellab.fine_tuning.gpt2_assets import HeldDirectory, write_metadata
from modellab.fine_tuning.gpt2_jobs import JobService
from modellab.fine_tuning.gpt2_training import Gpt2Training
from test_gpt2_assets import service, request
from test_gpt2_jobs import lease_factory, wait


def attempt(data, phase='queued'):
    execution = object.__new__(Gpt2Training)
    execution.run = SimpleNamespace(id='a'*12)
    execution.identity = {'lineage_revision':'b'*64}
    execution.operation_id = str(uuid4())
    folder = data/'gpt2-work'/execution.operation_id
    folder.mkdir(parents=True)
    record = execution._record(phase)
    with HeldDirectory(folder) as held:
        write_metadata(held, 'run.json', record)
    return folder, record


@pytest.mark.parametrize('phase', ['queued','running','settled','interrupted'])
def test_reopens_mixed_background_jobs_and_real_training_record_builder(tmp_path, phase):
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    job = wait(jobs, jobs.submit('scan', request(assets)).job_id)
    jobs.close()
    folder, record = attempt(assets.data_dir, phase)
    before = (folder/'run.json').read_bytes()
    reopened = JobService(assets, lease_factory=lease_factory)
    try:
        assert reopened.get(job.job_id, False).status == 'interrupted'
        assert len(reopened._jobs) == 1
        assert not reopened.active()
        assert (folder/'run.json').read_bytes() == before
        with pytest.raises(ValueError, match='operation'):
            reopened.submit('scan', request(assets).model_copy(update={'operation_id':record['operation_id']}))
        assert not (folder/'job.json').exists()
    finally:
        reopened.close(); assets.close()


def test_real_app_restarts_with_training_attempt_and_remains_passive(tmp_path):
    from conftest import running_lab
    data = tmp_path/'data'
    with running_lab(data) as lab:
        assert lab.client.get('/api/fine-tuning/gpt2/sources').status_code == 200
    folder, _ = attempt(data, 'settled')
    child = folder/('gpt2-worker-'+'c'*32); child.mkdir()
    (child/'supervisor.json').write_text(json.dumps({'child_exit_confirmed':True,'return_code':0}))
    before = (folder/'run.json').read_bytes()
    with running_lab(data) as reopened:
        assert reopened.client.get('/api/fine-tuning/gpt2/sources').json() == []
        assert not reopened.app.state.gpt2_jobs.active()
        assert not reopened.app.state.worker.work_status()[2]
    assert (folder/'run.json').read_bytes() == before


@pytest.mark.parametrize('mutation', [
    lambda r: None,
    lambda r: {**r,'version':True},
    lambda r: {**r,'kind':'scan'},
    lambda r: {**r,'run_id':'bad'},
    lambda r: {**r,'lineage_revision':'bad'},
    lambda r: {**r,'operation_id':str(uuid4())},
    lambda r: {**r,'phase':'complete'},
    lambda r: {**r,'extra':True},
])
def test_malformed_training_record_refuses_recovery(tmp_path, mutation):
    assets, _, _, _ = service(tmp_path)
    folder, record = attempt(assets.data_dir)
    (folder/'run.json').chmod(0o600)
    (folder/'run.json').write_text(json.dumps(mutation(record)))
    with pytest.raises(ValueError):
        JobService(assets, lease_factory=lease_factory)
    assets.close()


def test_ambiguous_training_and_job_record_refuses(tmp_path):
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    job = wait(jobs, jobs.submit('scan', request(assets)).job_id); jobs.close()
    folder, _ = attempt(assets.data_dir)
    (folder/'job.json').write_bytes((assets.data_dir/'gpt2-work'/job.operation_id/'job.json').read_bytes())
    with pytest.raises(ValueError, match='Ambiguous'):
        JobService(assets, lease_factory=lease_factory)
    assets.close()


def test_unconfirmed_training_child_keeps_app_readable_but_blocks_launch_and_reset(tmp_path, monkeypatch):
    from conftest import running_lab
    from test_gpt2_services import configured
    from modellab.errors import LabError
    from modellab.tuning.chat_ownership import assert_jobs_settled
    configured(tmp_path, monkeypatch)
    data = tmp_path/'data'; folder, _ = attempt(data, 'running')
    (folder/('gpt2-worker-'+'c'*32)).mkdir()
    with running_lab(data) as lab:
        assert lab.client.get('/api/fine-tuning/gpt2/sources').status_code == 200
        jobs = lab.app.state.gpt2_jobs
        result = wait(jobs, jobs.submit('scan', request(lab.app.state.gpt2_assets)).job_id)
        assert result.status == 'failed'
        assert not lab.app.state.gpt2_assets._scans
        from test_reset_data import reset
        refused = reset(lab)
        assert refused.status_code == 409
        assert refused.json()['error']['code'] == 'chat_ownership_unresolved'
        with pytest.raises(LabError) as error:
            assert_jobs_settled(data)
        assert error.value.code == 'chat_ownership_unresolved'
        for kind in ('gpt','embedding','minilm','chat_tuning','gpt2_lora'):
            with pytest.raises(LabError) as error:
                lab.app.state.worker._launch(SimpleNamespace(id=kind),SimpleNamespace(id='uncreated'),'cpu',None,None)
            assert error.value.code == 'chat_ownership_unresolved'
    assert folder.exists()


@pytest.mark.parametrize('damage', ['symlink','oversized','duplicate','missing'])
def test_untrusted_run_record_is_not_silently_classified(tmp_path, damage):
    assets, _, _, _ = service(tmp_path)
    folder, record = attempt(assets.data_dir)
    path = folder/'run.json'; path.unlink()
    if damage == 'symlink':
        target = tmp_path/'foreign.json'; target.write_text(json.dumps(record)); path.symlink_to(target)
    elif damage == 'oversized':
        path.write_bytes(b' ' * 65537)
    elif damage == 'duplicate':
        path.write_text(json.dumps(record)[:-1]+',"kind":"train"}')
    with pytest.raises((OSError, ValueError)):
        JobService(assets, lease_factory=lease_factory)
    assets.close()


def test_job_record_appearing_during_run_classification_refuses(tmp_path, monkeypatch):
    from modellab.fine_tuning import gpt2_jobs
    assets, _, _, _ = service(tmp_path)
    folder, _ = attempt(assets.data_dir)
    original = gpt2_jobs.read_metadata
    def changed(owned, name, limit):
        raw = original(owned, name, limit)
        if name == 'run.json':
            (folder/'job.json').write_text('{}')
        return raw
    monkeypatch.setattr(gpt2_jobs, 'read_metadata', changed)
    with pytest.raises(ValueError, match='changed|Ambiguous'):
        JobService(assets, lease_factory=lease_factory)
    assets.close()


def test_same_session_training_attempt_uuid_refuses_before_job_registration(tmp_path):
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory,
                      start_thread=lambda thread: pytest.fail('Conflicting job started'),
                      custody_factory=lambda **kwargs: pytest.fail('Conflicting custody registered'))
    folder, record = attempt(assets.data_dir)
    before = (folder/'run.json').read_bytes()
    try:
        with pytest.raises(ValueError, match='operation'):
            jobs.submit('scan', request(assets).model_copy(update={'operation_id':record['operation_id']}))
        assert not jobs._jobs and not jobs._operations
        assert list(folder.iterdir()) == [folder/'run.json']
        assert (folder/'run.json').read_bytes() == before
    finally:
        jobs.close(); assets.close()


def test_run_record_appearing_before_job_rename_preserves_previous_job(tmp_path, monkeypatch):
    from modellab.fine_tuning import gpt2_jobs
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    info = wait(jobs, jobs.submit('scan', request(assets)).job_id)
    folder = assets.data_dir/'gpt2-work'/info.operation_id
    previous = (folder/'job.json').read_bytes()
    original = gpt2_jobs.write_metadata
    def changed(held, name, value):
        original(held, name, value)
        (folder/'run.json').write_text('{}')
    monkeypatch.setattr(gpt2_jobs, 'write_metadata', changed)
    try:
        with pytest.raises(ValueError, match='operation'):
            jobs._save(jobs._jobs[info.job_id])
        assert (folder/'job.json').read_bytes() == previous
    finally:
        jobs.close(); assets.close()


def test_late_run_collision_failure_save_cannot_publish_job_record(tmp_path, monkeypatch):
    from modellab.fine_tuning import gpt2_jobs
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory,
                      start_thread=lambda thread: pytest.fail('Conflicting job started'))
    req = request(assets)
    folder = assets.data_dir/'gpt2-work'/req.operation_id
    original = gpt2_jobs.write_metadata
    writes = []
    def changed(held, name, value):
        writes.append(name)
        original(held, name, value)
        (folder/'run.json').write_text('{}')
    monkeypatch.setattr(gpt2_jobs, 'write_metadata', changed)
    try:
        with pytest.raises(ValueError, match='operation'):
            jobs.submit('scan', req)
        assert len(writes) == 1  # The failure _save refuses before another write.
        assert not (folder/'job.json').exists()
        assert jobs._unreconciled
        assert next(iter(jobs._jobs.values())).cleanup_error is not None
    finally:
        jobs.close(); assets.close()
