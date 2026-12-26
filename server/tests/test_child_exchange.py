"""The shared bounded child exchange, exercised with real harmless children."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from modellab import child_exchange
from modellab.child_exchange import BUDGET, EXIT, IO, START, THREAD_LIMITS, TIMEOUT, exchange, reap


class Refused(Exception):
    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


class Stopped(Exception):
    pass


def run(script, parts=(b"request",), *, timeout=5.0, max_input=1024**2, max_output=1024**2,
        check_stop=lambda: None, env=None, **startup):
    return exchange([sys.executable, "-I", "-c", script], parts, check_stop=check_stop, timeout=timeout,
                    max_input=max_input, max_output=max_output, errors=Refused,
                    env=dict(THREAD_LIMITS) if env is None else env, **startup)


def refused(kind, script, **options):
    with pytest.raises(Refused) as caught:
        run(script, **options)
    assert caught.value.kind == kind


def gone(pid, wait=3.0):
    """True once no process has this pid. A killed orphan may stay briefly until the system reaps it."""
    deadline = time.monotonic() + wait
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


def open_descriptors():
    return sorted(os.listdir("/dev/fd"))


ECHO = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"


def hang(marker, *, descendant=False, ignore_term=True):
    """A child that records its pid (and its descendant's), then never replies."""
    return (
        "import os, signal, subprocess, sys, time\n"
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_term else "")
        + ("grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
           f"open({str(marker)!r} + '.grand', 'w').write(str(grand.pid))\n" if descendant else "")
        + f"open({str(marker)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )


def test_several_parts_larger_than_a_pipe_buffer_arrive_in_order():
    parts = (b"head", b"", os.urandom(3 * 1024**2 + 17), bytearray(b"tail"))
    assert run(ECHO, parts, max_input=4 * 1024**2, max_output=4 * 1024**2) == b"".join(parts)


def test_empty_request_closes_input_at_once():
    assert run(ECHO, ()) == b""


def test_child_sees_only_the_given_environment():
    script = "import json, os, sys; sys.stdin.buffer.read(); print(json.dumps(dict(os.environ)))"
    seen = json.loads(run(script, env={**THREAD_LIMITS, "ONLY": "this"}))
    seen.pop("__CF_USER_TEXT_ENCODING", None)  # added by macOS to every process
    seen.pop("LC_CTYPE", None)  # set by Python's own start-up on some systems
    assert seen == {**THREAD_LIMITS, "ONLY": "this"}


def test_lab_environment_and_program_are_minimal():
    env = child_exchange.lab_environment()
    assert env == {"PYTHONPATH": str(child_exchange.SERVER_ROOT), **THREAD_LIMITS}
    assert (child_exchange.SERVER_ROOT / "modellab" / "child_exchange.py").is_file()
    assert set(THREAD_LIMITS) == {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                  "VECLIB_MAXIMUM_THREADS"}
    assert child_exchange.module_program("a.b") == [sys.executable, "-B", "-P", "-m", "a.b"]


def test_request_over_its_limit_is_refused_before_any_child_starts(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))
    refused(BUDGET, ECHO, parts=(b"x" * 10, b"y"), max_input=10)


def test_a_spent_deadline_is_refused_before_any_child_starts(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))
    refused(TIMEOUT, ECHO, timeout=0)


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), -float("inf")])
def test_a_deadline_that_is_not_finite_is_refused_before_any_child_starts(monkeypatch, timeout):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))
    refused(TIMEOUT, ECHO, timeout=timeout)


def test_stop_before_start_starts_nothing(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a child"))

    def stop():
        raise Stopped()

    with pytest.raises(Stopped):
        run(ECHO, check_stop=stop)


# ---------------------------------------------------------------- start-up kept out of the deadline (lab-l23)

READY_THEN_ECHO = ("import sys, time; time.sleep({wait}); sys.stdout.buffer.write(b'R'); sys.stdout.buffer.flush(); "
                   "time.sleep({work}); sys.stdout.buffer.write(sys.stdin.buffer.read())")


def test_a_child_slow_to_start_is_not_held_to_the_work_deadline():
    """Its start-up has a limit of its own; the deadline counts from when it says it is ready."""
    started = []
    reply = run(READY_THEN_ECHO.format(wait=1.0, work=0), timeout=0.5, ready=b"R", startup=10.0,
                on_ready=lambda: started.append(time.monotonic()))
    assert reply == b"request" and len(started) == 1


def test_a_child_that_never_says_it_is_ready_meets_the_start_up_limit(tmp_path):
    marker = tmp_path / "pid"
    start = time.monotonic()
    refused(TIMEOUT, hang(marker, descendant=True), timeout=30.0, ready=b"R", startup=1.0)
    assert time.monotonic() - start < 3
    assert gone(int(marker.read_text())) and gone(int((tmp_path / "pid.grand").read_text()))


def test_a_ready_child_still_meets_the_work_deadline():
    start = time.monotonic()
    refused(TIMEOUT, READY_THEN_ECHO.format(wait=0, work=30), timeout=0.5, ready=b"R", startup=10.0)
    assert time.monotonic() - start < 3


@pytest.mark.parametrize("script", [
    "import sys; sys.stdout.buffer.write(b'X'); sys.stdout.buffer.flush(); sys.stdout.buffer.write(sys.stdin.buffer.read())",
    "import sys; sys.exit(0)",
], ids=["another-byte", "exits-first"])
def test_a_child_that_does_not_say_ready_is_refused(script):
    refused(EXIT, script, ready=b"R", startup=5.0)


def test_the_stop_check_runs_while_a_child_starts():
    calls = []

    def stop():
        calls.append(1)
        if len(calls) > 3:
            raise Stopped()

    with pytest.raises(Stopped):
        run(READY_THEN_ECHO.format(wait=30, work=0), ready=b"R", startup=60.0, check_stop=stop)


def test_a_child_that_hangs_meets_the_deadline_and_its_group_is_killed(tmp_path):
    marker = tmp_path / "pid"
    start = time.monotonic()
    refused(TIMEOUT, hang(marker, descendant=True), timeout=1.0)
    assert time.monotonic() - start < 3
    assert gone(int(marker.read_text())) and gone(int((tmp_path / "pid.grand").read_text()))


def test_a_descendant_holding_the_reply_pipe_is_killed_after_its_parent_exits(tmp_path):
    marker = tmp_path / "pid"
    script = (
        "import subprocess, sys\n"
        "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(marker)!r}, 'w').write(str(grand.pid))\n"
    )
    refused(TIMEOUT, script, timeout=1.0)
    assert gone(int(marker.read_text()))


def test_a_child_that_writes_too_much_is_refused_and_reaped():
    refused(BUDGET, "import sys; sys.stdout.buffer.write(b'x' * 1001); sys.stdout.flush()", max_output=1000)
    assert run("import sys; sys.stdout.buffer.write(b'x' * 1000)", max_output=1000) == b"x" * 1000


def test_a_child_that_never_stops_writing_is_refused_quickly():
    start = time.monotonic()
    refused(BUDGET, "import sys\nwhile True: sys.stdout.buffer.write(b'x' * 65536)", max_output=1024**2)
    assert time.monotonic() - start < 3


def test_a_child_that_exits_non_zero_is_refused_even_with_a_reply():
    refused(EXIT, "import sys; sys.stdout.write('{}'); sys.exit(3)")


def test_a_child_that_is_killed_is_refused():
    refused(EXIT, "import os, signal; os.kill(os.getpid(), signal.SIGKILL)")


def test_a_child_that_stops_reading_early_still_replies():
    script = "import os, sys; os.close(0); sys.stdout.write('early')"
    assert run(script, (os.urandom(2 * 1024**2),), max_input=4 * 1024**2) == b"early"


def test_a_large_stderr_is_discarded_without_blocking_the_child():
    script = "import sys; sys.stderr.buffer.write(b'e' * (8 * 1024**2)); sys.stdout.write('done')"
    assert run(script) == b"done"


def test_a_program_that_cannot_start_is_reported_as_start(tmp_path):
    with pytest.raises(Refused) as caught:
        exchange([str(tmp_path / "missing")], (b"x",), check_stop=lambda: None, timeout=5, max_input=10,
                 max_output=10, errors=Refused, env={})
    assert caught.value.kind == START


def test_a_pipe_failure_while_running_is_reported_as_io(monkeypatch):
    spawn = subprocess.Popen

    def broken(*_args):
        raise OSError("read failed")

    def spawn_then_break_reads(program, **options):
        child = spawn(program, **options)
        monkeypatch.setattr(child_exchange.os, "read", broken)  # only once the child has started
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn_then_break_reads)
    refused(IO, ECHO)


@pytest.mark.parametrize("ignore_term", [True, False])
def test_the_caller_stopping_reaps_the_child_and_its_descendants(tmp_path, ignore_term):
    marker = tmp_path / "pid"

    def stop():
        if marker.exists():
            raise Stopped()

    start = time.monotonic()
    with pytest.raises(Stopped):
        run(hang(marker, descendant=True, ignore_term=ignore_term), check_stop=stop, timeout=30)
    assert time.monotonic() - start < 5
    assert gone(int(marker.read_text())) and gone(int((tmp_path / "pid.grand").read_text()))


def watched_children(patch):
    spawn, children = subprocess.Popen, []

    def watched(program, **options):
        children.append(spawn(program, **options))
        return children[-1]

    patch.setattr(subprocess, "Popen", watched)
    return children


def test_a_stop_after_the_child_finished_discards_the_reply(monkeypatch):
    children = watched_children(monkeypatch)

    def stop_after_exit():
        if children and children[0].poll() is not None:
            raise Stopped()

    with pytest.raises(Stopped):
        run("import sys; sys.stdin.buffer.read(); sys.stdout.write('reply')", check_stop=stop_after_exit)
    assert children[0].returncode == 0 and children[0].stdout.closed and children[0].stdin.closed


def test_a_stop_wins_over_a_failed_exit_status(monkeypatch):
    children = watched_children(monkeypatch)

    def stop_after_exit():
        if children and children[0].poll() is not None:
            raise Stopped()

    with pytest.raises(Stopped):
        run("import sys; sys.stdin.buffer.read(); sys.exit(4)", check_stop=stop_after_exit)


def test_a_base_exception_from_the_caller_still_reaps(tmp_path):
    marker = tmp_path / "pid"

    def interrupt():
        if marker.exists():
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(hang(marker), check_stop=interrupt, timeout=30)
    assert gone(int(marker.read_text()))


def test_no_descriptor_is_left_open_on_any_path(tmp_path):
    before = open_descriptors()
    for _ in range(3):
        assert run(ECHO) == b"request"
        with pytest.raises(Refused):
            run("import sys; sys.exit(2)")
        with pytest.raises(Refused):
            run("import sys; sys.stdout.buffer.write(b'x' * 100)", max_output=10)
        with pytest.raises(Refused):
            run(hang(tmp_path / "pid"), timeout=0.3)
        # The start-up paths (lab-l23): ready then a reply, never ready, the wrong byte,
        # ready then a hang, and a stop while the child starts.
        assert run(READY_THEN_ECHO.format(wait=0, work=0), ready=b"R", startup=5.0) == b"request"
        with pytest.raises(Refused):
            run(hang(tmp_path / "pid"), ready=b"R", startup=0.3)
        with pytest.raises(Refused):
            run("import sys; sys.stdout.buffer.write(b'X'); sys.stdout.buffer.flush()", ready=b"R", startup=5.0)
        with pytest.raises(Refused):
            run(READY_THEN_ECHO.format(wait=0, work=30), timeout=0.3, ready=b"R", startup=5.0)
        calls = []

        def stop_once_started():
            calls.append(1)
            if len(calls) > 3:
                raise Stopped()

        with pytest.raises(Stopped):
            run(READY_THEN_ECHO.format(wait=30, work=0), ready=b"R", startup=60.0, check_stop=stop_once_started)
    assert open_descriptors() == before


def test_reap_kills_a_group_that_ignores_terminate_and_closes_pipes():
    child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, "
                              "signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
    assert child.stdout.readline() == b"ready\n"
    reap(child)
    assert child.returncode == -signal.SIGKILL and child.stdin.closed and child.stdout.closed
    reap(child)  # a second reap of a finished child is harmless


def test_reap_signals_the_child_alone_where_group_signals_are_refused(monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)

    def refuse(_pid, _number):
        raise PermissionError

    monkeypatch.setattr(child_exchange.os, "killpg", refuse)
    reap(child)
    assert child.returncode == -signal.SIGTERM


def test_a_descendant_left_behind_by_a_successful_child_is_stopped(tmp_path):
    marker = tmp_path / "pid"
    script = (
        "import subprocess, sys\n"
        "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)\n"
        f"open({str(marker)!r}, 'w').write(str(grand.pid))\n"
        "sys.stdout.write('done')\n"
    )
    assert run(script) == b"done"
    assert gone(int(marker.read_text()))


def test_the_exit_is_observed_without_collecting_the_child(monkeypatch):
    signalled = []
    killpg = os.killpg

    def recording(pid, number):
        # The leader must still be uncollected (a zombie at most) when its group is signalled.
        assert os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
        signalled.append(number)
        killpg(pid, number)

    monkeypatch.setattr(child_exchange.os, "killpg", recording)
    assert run(ECHO) == b"request"
    assert signalled == [signal.SIGTERM, signal.SIGKILL]


def test_reap_never_signals_a_child_that_was_already_collected(monkeypatch):
    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    child.wait()
    monkeypatch.setattr(child_exchange.os, "killpg", lambda *_: pytest.fail("signalled a collected child"))
    monkeypatch.setattr(child_exchange.os, "kill", lambda *_: pytest.fail("signalled a collected child"))
    reap(child)
    assert child.returncode == 0


def test_on_exit_reports_a_clean_exit_a_failure_and_a_signal(tmp_path):
    """`on_exit` is told the child's exit status once it is collected, on every path where it
    started, before any error is raised; `on_start` is told its process id (its group's id too)."""
    seen, started = [], []
    run("import sys; sys.stdin.buffer.read(); sys.exit(0)", on_exit=seen.append, on_start=started.append)
    assert seen == [0] and len(started) == 1 and started[0] > 0
    for script, status in (("import sys; sys.stdin.buffer.read(); sys.exit(3)", 3),
                           ("import os, signal, sys; sys.stdin.buffer.read(); os.kill(os.getpid(), signal.SIGKILL)",
                            -signal.SIGKILL)):
        seen.clear()
        with pytest.raises(Refused) as caught:
            run(script, on_exit=seen.append)
        assert caught.value.kind == EXIT and seen == [status]
    marker = tmp_path / "pid"

    def stop():
        if marker.exists():
            raise Stopped()

    for ignore_term, status in ((False, -signal.SIGTERM), (True, -signal.SIGKILL)):
        seen.clear()
        marker.unlink(missing_ok=True)
        with pytest.raises(Stopped):
            run(hang(marker, ignore_term=ignore_term), check_stop=stop, timeout=30, on_exit=seen.append)
        assert seen == [status]


def test_on_exit_is_not_called_when_nothing_started(tmp_path):
    seen = []
    with pytest.raises(Refused):
        exchange([str(tmp_path / "missing")], (b"x",), check_stop=lambda: None, timeout=5, max_input=10,
                 max_output=10, errors=Refused, env={}, on_exit=seen.append, on_start=seen.append)
    assert seen == []
