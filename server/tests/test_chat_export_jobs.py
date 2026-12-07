"""The export steps run from the app (tuning/chat_export_jobs.py), with stand-in children.

The real guard runs each stand-in child (unfenced here, so the test also runs on Linux)
with its receipt, lock and teardown; the child's command is replaced by a small Python
script that writes what the real step would. No model, llama.cpp, Ollama or network.
"""
import json
import sys
import time
from pathlib import Path

import pytest

from modellab.errors import LabError
from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning import chat_export, chat_export_jobs as jobs
from modellab.tuning.chat_ownership import assert_jobs_settled

from test_chat_tuning_export import RUN, make_export

SOURCE = jobs.Source(chat_export.ROOT_NAME, RUN, 12)
WRITE_GGUF = '''
import json, os, sys
out = sys.argv[1]
os.makedirs(out)
open(os.path.join(out, 'receipt.json'), 'w').write('{}')
'''


@pytest.fixture
def setting(tmp_path, monkeypatch):
    guard = jobs._load('guard')
    monkeypatch.setattr(guard, 'lock_path', lambda: tmp_path / 'native.lock')
    monkeypatch.setattr(jobs, 'python', lambda: Path(sys.executable))
    monkeypatch.setattr(chat_export, '_tools', lambda: {'state': 'ready', 'reason': None, 'folder': str(tmp_path),
                                                        'tag': 'v1.1.1', 'commit': '1' * 40, 'licence': 'MIT',
                                                        'reference': True})
    data = tmp_path / 'data'
    data.mkdir()
    worker = TrainingWorker(data, EventBus(), RunStore(data))
    return data, worker, guard


def _service(data, worker, guard, script, args=()):
    def launch(folder, command, **kwargs):
        # The real guard, receipt and teardown; only the child's program is a stand-in.
        assert kwargs['receipt'] is True
        return guard.run(folder, [sys.executable, '-c', script, *[str(a(folder)) for a in args]],
                         **{**kwargs, 'sandbox': False})
    return jobs.ExportJobs(data, worker, launch=launch, sandbox=False)


def _wait(service, job_id, states=('completed', 'failed', 'stopped')):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        job = service.get(job_id)
        if job.state in states:
            return job
        time.sleep(0.05)
    raise AssertionError('the export job did not finish')


def _merged_only(data):
    make_export(data, reference=False, check=False)
    base = chat_export.folder(data, RUN, 12)
    import shutil
    shutil.rmtree(base / 'gguf')
    return base


def test_convert_runs_one_guarded_child_with_a_receipt_and_keeps_its_output(setting):
    data, worker, guard = setting
    base = _merged_only(data)
    service = _service(data, worker, guard, WRITE_GGUF, (lambda f: f / 'output' / 'gguf',))
    assert jobs.readiness(data, SOURCE, True, sandbox=False)['convert'] == {'available': True, 'reason': None}
    started = service.start(SOURCE, 'convert', lambda: None)
    job = _wait(service, started['id'])
    assert job.state == 'completed', job.error
    assert (base / 'gguf' / 'receipt.json').is_file()
    folder = data / 'chat-export-jobs' / f'export-{job.id}'
    receipt = json.loads((folder / 'supervisor.json').read_text())
    assert receipt['child_exit_confirmed'] is True and receipt['return_code'] == 0
    assert (folder / 'launch.json').is_file() and not (folder / 'output').exists() and not (folder / 'input').exists()
    assert_jobs_settled(data)
    assert worker._auxiliary is None


def test_stop_ends_the_child_and_its_receipt_lets_later_jobs_start(setting):
    data, worker, guard = setting
    _merged_only(data)
    service = _service(data, worker, guard, 'import time; time.sleep(60)')
    started = service.start(SOURCE, 'convert', lambda: None)
    time.sleep(0.5)
    service.request_stop(started['id'])
    job = _wait(service, started['id'])
    assert job.state == 'stopped' and job.error is None
    folder = data / 'chat-export-jobs' / f'export-{job.id}'
    assert json.loads((folder / 'supervisor.json').read_text())['stopped'] is True
    assert not (chat_export.folder(data, RUN, 12) / 'gguf').exists()
    assert_jobs_settled(data)


def test_a_failing_child_keeps_nothing_and_says_why(setting):
    data, worker, guard = setting
    _merged_only(data)
    service = _service(data, worker, guard, 'raise SystemExit(4)')
    job = _wait(service, service.start(SOURCE, 'convert', lambda: None)['id'])
    assert job.state == 'failed' and 'exit status 4' in job.error['message']
    assert not (chat_export.folder(data, RUN, 12) / 'gguf').exists()
    assert_jobs_settled(data)


def test_an_unconfirmed_teardown_keeps_the_model_slot_and_blocks_later_native_work(setting):
    data, worker, guard = setting
    _merged_only(data)

    def unsettled(folder, command, **kwargs):
        (folder / 'launch.json').write_text('{}')
        raise guard.Unsettled('a process the child started is still alive')

    service = jobs.ExportJobs(data, worker, launch=unsettled, sandbox=False)
    job = _wait(service, service.start(SOURCE, 'convert', lambda: None)['id'])
    assert job.state == 'failed'
    assert worker._auxiliary is not None  # the slot stays held: nothing else may start
    with pytest.raises(LabError) as refused:
        assert_jobs_settled(data)
    assert refused.value.code == 'chat_ownership_unresolved'


def test_an_earlier_export_job_without_a_receipt_refuses_the_next_step(setting):
    data, worker, guard = setting
    _merged_only(data)
    (data / 'chat-export-jobs' / ('export-' + 'b' * 32)).mkdir(parents=True)
    service = _service(data, worker, guard, WRITE_GGUF, (lambda f: f / 'output' / 'gguf',))
    job = _wait(service, service.start(SOURCE, 'convert', lambda: None)['id'])
    assert job.state == 'failed' and job.error['code'] == 'chat_ownership_unresolved'
    assert not (data / 'chat-export-jobs' / f'export-{job.id}').exists()


def test_one_step_at_a_time(setting):
    data, worker, guard = setting
    _merged_only(data)
    service = _service(data, worker, guard, 'import time; time.sleep(60)')
    first = service.start(SOURCE, 'convert', lambda: None)
    try:
        with pytest.raises(LabError) as busy:
            service.start(SOURCE, 'convert', lambda: None)
        assert busy.value.code == 'chat_export_busy'
    finally:
        service.request_stop(first['id'])
        _wait(service, first['id'])


def test_each_step_says_why_it_cannot_run_yet(setting, monkeypatch):
    data, worker, guard = setting
    ready = jobs.readiness(data, SOURCE, True, sandbox=False)
    assert ready['convert']['reason'] == 'Merge first.'
    assert ready['reference']['reason'] == 'Convert first.'
    assert 'not verified' in ready['merge']['reason']
    make_export(data, reference=False, check=False)
    monkeypatch.setattr(chat_export, '_tools', lambda: {'state': 'ready', 'reason': None, 'folder': '/x',
                                                        'reference': False})
    ready = jobs.readiness(data, SOURCE, True, sandbox=False)
    assert ready['convert']['reason'].startswith('Done.')
    assert 'reference reader is not built' in ready['reference']['reason']
    monkeypatch.setattr(chat_export, '_tools', lambda: {'state': 'missing', 'reason': 'No checkout.', 'folder': '/x'})
    assert jobs.readiness(data, SOURCE, True, sandbox=False)['reference']['reason'] == 'No checkout.'
    monkeypatch.setattr(jobs, 'python', lambda: None)
    assert 'Python environment' in jobs.readiness(data, SOURCE, True, sandbox=False)['merge']['reason']
    with pytest.raises(LabError) as refused:
        jobs.ExportJobs(data, worker, sandbox=False).start(SOURCE, 'convert', lambda: None)
    assert refused.value.code == 'chat_export_unavailable'


def test_an_own_examples_run_exports_into_its_own_folder_and_name():
    source = jobs.Source(chat_export.OWN_ROOT, '6c1a3c7e-1f7e-4f43-8d0a-2d6f5a1b9c00', 12)
    assert source.folder('/d') == Path('/d/qwen-export/6c1a3c7e-1f7e-4f43-8d0a-2d6f5a1b9c00/step-12')
    assert chat_export.model_name(source.run_id, 12, source.root).startswith('modellab-own-6c1a3c7e')
    with pytest.raises(LabError):
        chat_export.folder('/d', RUN, 12, chat_export.OWN_ROOT)


def test_a_step_refused_before_its_child_starts_leaves_no_unresolved_job(setting, tmp_path):
    # The guard refuses before launch.json and Popen (here: another native child holds the
    # shared lock). No child ever ran, so the slot is free again and later native work,
    # in any feature, is not refused by an export job folder without a receipt.
    import fcntl
    data, worker, guard = setting
    _merged_only(data)
    service = _service(data, worker, guard, WRITE_GGUF, (lambda f: f / 'output' / 'gguf',))
    with open(tmp_path / 'native.lock', 'w') as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = _wait(service, service.start(SOURCE, 'convert', lambda: None)['id'])
    assert job.state == 'failed' and 'another native model job' in job.error['message']
    assert worker._auxiliary is None
    assert not (data / 'chat-export-jobs' / f'export-{job.id}').exists()
    assert_jobs_settled(data)
    job = _wait(service, service.start(SOURCE, 'convert', lambda: None)['id'])
    assert job.state == 'completed', job.error


def test_a_step_that_fails_a_check_before_the_guard_leaves_no_unresolved_job(setting, monkeypatch):
    # A check in the app between making the job folder and the guard (here the disk
    # check's sibling, the merge order check) fails: no child, no receipt needed.
    data, worker, guard = setting
    _merged_only(data)
    service = _service(data, worker, guard, WRITE_GGUF, (lambda f: f / 'output' / 'gguf',))
    real = chat_export.status

    def merged_then_gone(*args, **kwargs):
        found = real(*args, **kwargs)
        return {**found, 'merge': {**found['merge'], 'state': 'absent'}}

    monkeypatch.setattr(chat_export, 'status', merged_then_gone)
    monkeypatch.setattr(jobs, 'readiness', lambda *a, **k: {'convert': {'available': True, 'reason': None}})
    job = _wait(service, service.start(SOURCE, 'convert', lambda: None)['id'])
    assert job.state == 'failed' and job.error['code'] == 'chat_export_order'
    assert worker._auxiliary is None
    assert not (data / 'chat-export-jobs' / f'export-{job.id}').exists()
    assert_jobs_settled(data)
