"""The export guard's teardown and receipt (chat_export/guard.py), with stand-in children.

No model, llama.cpp, Ollama or network. The sandbox is used where sandbox-exec exists;
elsewhere the children run unfenced, which these tests about process custody allow.
"""
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import psutil
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chat_export import guard  # noqa: E402

SANDBOX = guard.SANDBOX.is_file()


@pytest.fixture(autouse=True)
def private_lock(tmp_path, monkeypatch):
    path = tmp_path / 'native.lock'
    monkeypatch.setattr(guard, 'lock_path', lambda: path)
    return path


def _run(job, code, **kwargs):
    kwargs.setdefault('seconds', 20)
    kwargs.setdefault('max_output_bytes', 2**20)
    return guard.run(job, [sys.executable, '-I', '-c', code], reads=[Path(sys.prefix), Path(sys.base_prefix)],
                     programs=guard.executables(sys.executable), sandbox=SANDBOX, **kwargs)


def _receipt(job):
    return json.loads((job / 'supervisor.json').read_text())


def test_a_finished_child_gets_a_marker_before_launch_and_a_confirmed_receipt_after(tmp_path):
    job = tmp_path / ('export-' + '0' * 32)
    result = _run(job, 'open("output/x","w").write("hi")', receipt=True)
    assert result['output_bytes'] == 2
    launch = json.loads((job / 'launch.json').read_text())
    assert launch['sandboxed'] is SANDBOX
    receipt = _receipt(job)
    assert receipt['child_exit_confirmed'] is True and receipt['return_code'] == 0
    assert receipt['stopped'] is False and receipt['failure'] is None


def test_a_failing_child_still_gets_its_receipt_and_is_reported(tmp_path):
    job = tmp_path / 'job'
    with pytest.raises(guard.Refused, match='exit status 3'):
        _run(job, 'raise SystemExit(3)', receipt=True)
    assert _receipt(job)['return_code'] == 3


def test_stop_kills_the_child_and_a_descendant_that_left_its_group(tmp_path):
    job = tmp_path / 'job'
    # The child starts a grandchild in a new session (outside the child's group),
    # writes its number, and then both wait.
    code = ('import os,subprocess,sys,time\n'
            'p=subprocess.Popen([sys.executable,"-I","-c","import time;time.sleep(60)"],start_new_session=True)\n'
            'open("output/pid","w").write(str(p.pid))\n'
            'time.sleep(60)\n')
    started = time.monotonic()
    asked = []

    def stop():
        asked.append(1)
        return (job / 'output' / 'pid').exists() and time.monotonic() - started > 0.5

    with pytest.raises(guard.Refused, match='stopped'):
        _run(job, code, receipt=True, stop=stop)
    grandchild = int((job / 'output' / 'pid').read_text())
    assert not psutil.pid_exists(grandchild) or psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE
    receipt = _receipt(job)
    assert receipt['stopped'] is True and receipt['descendants_seen'] >= 1
    assert receipt['child_exit_confirmed'] is True


def test_the_time_limit_kills_and_still_writes_the_receipt(tmp_path):
    job = tmp_path / 'job'
    with pytest.raises(guard.Refused, match='s limit'):
        _run(job, 'import time;time.sleep(60)', receipt=True, seconds=1)
    assert _receipt(job)['child_exit_confirmed'] is True


def test_progress_reports_seconds_and_output_bytes(tmp_path):
    seen = []
    _run(tmp_path / 'job', 'import time;open("output/x","w").write("abc");time.sleep(0.4)',
         progress=lambda s, b: seen.append((s, b)))
    assert seen and seen[-1][1] == 3


def test_another_native_child_holding_the_lock_refuses_before_any_marker(tmp_path, private_lock):
    fd = os.open(private_lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = tmp_path / 'job'
        with pytest.raises(guard.Refused, match='another native model job'):
            _run(job, 'pass', receipt=True)
        assert not (job / 'launch.json').exists() and not (job / 'supervisor.json').exists()
    finally:
        os.close(fd)


def test_the_child_inherits_the_lock_so_a_survivor_would_hold_it(tmp_path, private_lock):
    # While the child runs, the lock cannot be taken by anyone else.
    code = 'import time;time.sleep(1)'
    held = []

    def progress(_s, _b):
        fd = os.open(private_lock, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held.append(False)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            held.append(True)
        finally:
            os.close(fd)

    _run(tmp_path / 'job', code, receipt=True, progress=progress)
    assert held and all(held)
    fd = os.open(private_lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(fd)


def test_a_job_folder_that_already_launched_is_refused(tmp_path):
    job = tmp_path / 'job'
    _run(job, 'pass', receipt=True)
    with pytest.raises(guard.Refused, match='already launched'):
        _run(job, 'pass', receipt=True)


def test_a_child_collected_elsewhere_is_never_settled(tmp_path, monkeypatch):
    job = tmp_path / 'job'
    real = guard._Child.exited

    def collected(self):
        raise guard.Unsettled('the child was collected elsewhere')

    monkeypatch.setattr(guard._Child, 'exited', collected)
    with pytest.raises(guard.Unsettled):
        _run(job, 'pass', receipt=True)
    monkeypatch.setattr(guard._Child, 'exited', real)
    assert not (job / 'supervisor.json').exists()


def test_without_a_receipt_nothing_is_written_beside_the_child(tmp_path):
    job = tmp_path / 'job'
    _run(job, 'pass')
    assert not (job / 'launch.json').exists() and not (job / 'supervisor.json').exists()
