"""Profile strength for the older pilots (as review S4 did for own-Qwen).

Every launched child (the GPT-2 product, GPT-2 tuning, the chat tuning worker,
the chat evaluator and the chat device probe) allows exec only of the pinned
interpreter's files (the device probe also /usr/sbin/sysctl, which it runs to
read the CPU name) and signals only to the child itself; writes were already
limited to job/output, job/cache and /dev/null. Here a harmless child under
each real profile shows the forbidden actions are refused and the allowed ones
work, and the real device probe child runs under its profile. The real GPT-2
product child runs every command under its profile in the optional examples
suite (tests/test_gpt2_product_real_child.py); the real GPT-2 tuning child runs
there with MODELLAB_AUTHORED_GPT2. The real chat worker and evaluator children
need the Qwen bundle and were run by hand on 6 December 2026 (docs/architecture.md).
The profile without executables is kept only for the test below, which records
what the rules refuse.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from prerequisites import OPTIONAL_RUNTIME, SANDBOX_EXEC, needs_macos_sandbox, needs_measured_mac

ROOT = Path(__file__).resolve().parents[2]

BOUNDARY = textwrap.dedent('''
    import errno, json, os, signal, subprocess, sys
    job, other = sys.argv[1], int(sys.argv[2])
    def attempt(call):
        try:
            call()
        except OSError as error:
            return error.errno
        return 0
    def run(path):
        return lambda: subprocess.run([path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    def write(path):
        return lambda: open(path, 'xb').close()
    found = dict(exec_echo=attempt(run('/bin/echo')), exec_sysctl=attempt(lambda: subprocess.run(
                     ['/usr/sbin/sysctl', '-n', 'hw.ncpu'], stdout=subprocess.DEVNULL, check=True)),
                 signal_parent=attempt(lambda: os.kill(os.getppid(), 0)),
                 signal_other=attempt(lambda: os.kill(other, signal.SIGTERM)),
                 signal_self=attempt(lambda: os.kill(os.getpid(), 0)),
                 write_job=attempt(write(os.path.join(job, 'denied'))),
                 write_cache=attempt(write(os.path.join(job, 'cache', 'allowed'))),
                 write_output=attempt(write(os.path.join(job, 'output', 'allowed'))))
    print(json.dumps(found))
''')


def boundary(profile, job):
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        child = subprocess.run([str(SANDBOX_EXEC), '-p', profile, str(OPTIONAL_RUNTIME), '-I', '-c', BOUNDARY,
                                str(job), str(other.pid)], capture_output=True, timeout=60, env={'PATH': '/usr/bin:/bin'})
        assert child.returncode == 0, child.stderr
        found = json.loads(child.stdout)
        found['other_alive'] = other.poll() is None
        return found
    finally:
        other.kill()
        other.wait(5)


def job_folder(tmp_path):
    job = Path(os.path.realpath(tmp_path)) / 'job'
    for name in ('output', 'cache'):
        (job / name).mkdir(parents=True)
    return job


def runtime_roots():
    return [OPTIONAL_RUNTIME.parent.parent.resolve(), OPTIONAL_RUNTIME.resolve().parent.parent]


@needs_macos_sandbox
def test_gpt2_product_profile_refuses_exec_signals_and_writes_outside_its_folders(tmp_path):
    sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
    try:
        from gpt2_product import supervision
    finally:
        sys.path.pop(0)
    job = job_folder(tmp_path)
    profile = supervision.seatbelt_profile([job, *runtime_roots()], job,
                                           executables=supervision.interpreter_executables(OPTIONAL_RUNTIME))
    found = boundary(profile, job)
    assert found['exec_echo'] in (1, 13) and found['exec_sysctl'] in (1, 13)
    assert found['signal_parent'] == 1 and found['signal_other'] == 1 and found['signal_self'] == 0
    assert found['other_alive']
    assert found['write_job'] in (1, 13) and not (job / 'denied').exists()
    assert found['write_cache'] == 0 and found['write_output'] == 0


@needs_macos_sandbox
def test_gpt2_tuning_profile_refuses_exec_signals_and_writes_outside_its_folders(tmp_path):
    sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
    try:
        from gpt2_tuning import supervision
    finally:
        sys.path.pop(0)
    job = job_folder(tmp_path)
    profile = supervision.seatbelt_profile([job, *runtime_roots()], job,
                                           executables=supervision.interpreter_executables(OPTIONAL_RUNTIME))
    found = boundary(profile, job)
    assert found['exec_echo'] in (1, 13) and found['exec_sysctl'] in (1, 13)
    assert found['signal_parent'] == 1 and found['signal_other'] == 1 and found['signal_self'] == 0
    assert found['other_alive']
    assert found['write_job'] in (1, 13) and not (job / 'denied').exists()
    assert found['write_cache'] == 0 and found['write_output'] == 0


@needs_macos_sandbox
def test_chat_worker_and_evaluator_profile_refuses_exec_and_signals(tmp_path):
    """The profile the chat tuning worker and the chat evaluator now launch under."""
    from modellab.tuning import chat_process
    job = job_folder(tmp_path)
    profile = chat_process.seatbelt_profile([job, *runtime_roots()], job,
                                            executables=chat_process.interpreter_executables(OPTIONAL_RUNTIME))
    found = boundary(profile, job)
    assert found['exec_echo'] in (1, 13) and found['exec_sysctl'] in (1, 13)
    assert found['signal_parent'] == 1 and found['signal_other'] == 1 and found['signal_self'] == 0
    assert found['other_alive']
    assert found['write_job'] in (1, 13) and found['write_cache'] == 0 and found['write_output'] == 0


def test_gpt2_tuning_empty_exec_list_is_refused():
    sys.path.insert(0, str(ROOT / 'examples/standard_tools'))
    try:
        from gpt2_tuning import supervision
    finally:
        sys.path.pop(0)
    with pytest.raises(ValueError, match='interpreter'):
        supervision.seatbelt_profile([], Path('/private/tmp/job'), executables=[])


@needs_macos_sandbox
def test_device_probe_profile_allows_sysctl_but_no_other_exec_or_signal(tmp_path):
    from modellab.tuning import chat_process
    job = job_folder(tmp_path)
    profile = chat_process.seatbelt_profile([job, *runtime_roots()], job, executables=[
        *chat_process.interpreter_executables(OPTIONAL_RUNTIME), Path('/usr/sbin/sysctl')])
    found = boundary(profile, job)
    assert found['exec_sysctl'] == 0 and found['exec_echo'] in (1, 13)
    assert found['signal_parent'] == 1 and found['signal_other'] == 1 and found['signal_self'] == 0
    assert found['other_alive']
    assert found['write_job'] in (1, 13) and found['write_cache'] == 0


@needs_macos_sandbox
def test_the_older_profile_still_allows_what_the_new_rules_refuse(tmp_path):
    """No launch uses this profile any more; it records what the rules refuse."""
    from modellab.tuning import chat_process
    job = job_folder(tmp_path)
    found = boundary(chat_process.seatbelt_profile([job, *runtime_roots()], job), job)
    # Without the rules the child can run any binary and kill another process
    # of the same user.
    assert found['exec_echo'] == 0 and found['signal_parent'] == 0
    assert found['signal_other'] == 0 and not found['other_alive']
    assert found['write_job'] in (1, 13)


def test_an_empty_exec_list_is_refused():
    from modellab.tuning import chat_process
    with pytest.raises(ValueError, match='interpreter'):
        chat_process.seatbelt_profile([], Path('/private/tmp/job'), executables=[])


@pytest.mark.serial
@needs_measured_mac
@needs_macos_sandbox
@pytest.mark.parametrize('device', ['cpu', 'mps'])
def test_real_device_probe_child_runs_under_its_profile(tmp_path, monkeypatch, device):
    from modellab.tuning import chat_device_probe as d, chat_lesson_contract as c
    # The parent's 8 GiB memory floor is about the machine, not the child.
    monkeypatch.setattr(d.psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 1024**3))
    receipt = SimpleNamespace(asset_revision=c.ASSET_REVISION, recheck=lambda *a: None)
    worker = d.DeviceProbe(receipt, device, job_parent=Path(os.path.realpath(tmp_path)))
    try:
        assert '(deny process-exec)' in worker.profile and '(literal "/usr/sbin/sysctl")' in worker.profile
        assert '(deny signal)' in worker.profile
        assert (worker.job / 'profile.sb').read_text() == worker.profile
        assert worker.observation['result'] == 4.0 and worker.observation['device'] == device
        worker.close()
        saved = json.loads((worker.job / 'supervisor.json').read_text())
        assert saved['return_code'] == 0 and saved['child_exit_confirmed'] and saved['stop_reason'] is None
    finally:
        worker.abort()
