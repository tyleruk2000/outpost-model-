"""The parent's side of code mode: the interpreter runs in a child process that asks the parent for each tool call.

The child is started with `python -I -S -B` and the lab's minimal environment, in its own
process group, and that group is killed at every ending. These tests run the real child,
and stand-in children (`fake`) that hang, exit early, flood their output or send
malformed frames, to check the parent trusts nothing the child says.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

from modellab import child_exchange
from modellab.agents.code_mode import host
from modellab.agents.code_mode.interpreter import Limits

TOOLS = {"list_runs": [], "get_run": ["run_id"]}


def answers(log=None, delay=0.0):
    def call(name, arguments):
        if log is not None:
            log.append((name, arguments))
        if delay:
            time.sleep(delay)
        if name == "get_run" and arguments.get("run_id") == "run-z":
            return {"error": "No run has that id."}
        return {"result": [{"id": "run-a"}, {"id": "run-b"}] if name == "list_runs" else {"id": arguments["run_id"]}}
    return call


def run(source, *, call=None, stop=None, limits=None, **options):
    return host.run_program(source, TOOLS, call or answers(), stop or threading.Event(), limits or Limits(), **options)


@pytest.fixture
def launched(monkeypatch):
    """Every child process the host starts, with the arguments it was started with."""
    children = []
    real = subprocess.Popen

    def watched(program, **options):
        child = real(program, **options)
        children.append((program, options, child))
        return child

    monkeypatch.setattr(host.subprocess, "Popen", watched)
    return children


def gone(pid, wait=3.0):
    end = time.monotonic() + wait
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def fake(monkeypatch, script):
    """Run `script` (Python text written by this test) as the child instead of the real one."""
    monkeypatch.setattr(host, "child_program", lambda: [sys.executable, "-I", "-c", script])


STARTED = "import sys, json\nsys.stdin.buffer.readline()\nsys.stdout.write(json.dumps({'started': {'cpu': True, 'memory': False}}) + '\\n')\nsys.stdout.flush()\n"


# --- the real child ------------------------------------------------------------------

def test_a_program_calling_two_tools_is_done_with_both_calls_in_order(launched):
    log = []
    result = run('runs = list_runs()\nr = get_run(runs[1]["id"])\nprint(r["id"])', call=answers(log))
    assert result["state"] == "done" and result["printed"] == "run-b\n"
    assert [c["name"] for c in result["calls"]] == ["list_runs", "get_run"]
    assert result["calls"][1]["arguments"] == {"run_id": "run-b"} and result["calls"][1]["result_bytes"] > 0
    assert result["calls"][0]["at_ms"] <= result["calls"][1]["at_ms"]
    assert log == [("list_runs", {}), ("get_run", {"run_id": "run-b"})]
    assert result["steps"] > 0 and result["wall_ms"] > 0 and result["refusal"] is None
    [(_, _, child)] = launched
    assert child.returncode is not None and gone(child.pid)


def test_the_child_starts_isolated_with_the_labs_minimal_environment_in_its_own_group(launched):
    run("x = 1")
    [(program, options, _)] = launched
    assert program[0] == sys.executable and program[1:4] == ["-I", "-S", "-B"]
    assert program[4].endswith(os.path.join("code_mode", "child.py"))
    assert options["env"] == child_exchange.lab_environment()
    assert options["start_new_session"] is True and options["close_fds"] is True
    assert options["stderr"] == subprocess.DEVNULL


def test_a_refused_program_makes_no_call():
    log = []
    result = run("import os\nlist_runs()", call=answers(log))
    assert result["state"] == "refused" and log == [] and result["calls"] == []
    assert result["refusal"]["construct"] == "import" and result["refusal"]["line"] == 1
    assert result["message"].startswith("line 1: `import` is outside the lab's interpreter")


def test_a_program_that_only_defines_functions_ends_not_called_with_no_call_and_no_refusal():
    log = []
    result = run('def main():\n    print(get_run("run-b"))', call=answers(log))
    assert result["state"] == "not_called" and log == [] and result["calls"] == []
    assert result["refusal"] is None and result["limit"] is None and result["line"] is None
    assert (result["printed"], result["steps"]) == ("", 0)
    assert result["message"].startswith("the program defines `main()` but never calls it, so nothing ran")


def test_a_program_error_and_a_tool_error_end_as_error_with_what_was_printed():
    result = run('print("before")\nget_run("run-z")')
    assert result["state"] == "error" and result["printed"] == "before\n"
    assert "No run has that id." in result["message"] and result["line"] == 2


def test_text_from_the_program_is_always_valid_utf_8():
    # A lone surrogate in a string literal would break saving the record as UTF-8 later.
    result = run('print("a\\ud800b")\nget_run("\\udfff")')
    assert result["printed"] == "a?b\n"
    result["printed"].encode("utf-8")
    assert result["calls"][0]["arguments"] == {"run_id": "?"}
    refused = run('x = y\ud800')
    refused["message"].encode("utf-8")


def test_a_limit_ends_as_limit_naming_it():
    result = run("for i in range(10 ** 6):\n    pass")
    assert result["state"] == "limit" and result["limit"] == "steps"


def test_stop_while_the_child_waits_on_a_tool_ends_stopped_within_a_second(launched):
    stop = threading.Event()
    entered = threading.Event()

    def slow(name, arguments):
        entered.set()
        time.sleep(5)
        return {"result": []}

    threading.Thread(target=lambda: (entered.wait(10), stop.set()), daemon=True).start()
    result = run("list_runs()\nlist_runs()", call=slow, stop=stop)
    assert result["state"] == "stopped"
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)
    assert len(result["calls"]) == 0


def test_stop_reaches_the_host_quickly():
    stop = threading.Event()
    entered = threading.Event()
    stopped_at = []

    def slow(name, arguments):
        entered.set()
        time.sleep(5)
        return {"result": []}

    def press():
        entered.wait(10)
        stopped_at.append(time.monotonic())
        stop.set()

    threading.Thread(target=press, daemon=True).start()
    result = run("list_runs()", call=slow, stop=stop)
    assert result["state"] == "stopped" and time.monotonic() - stopped_at[0] < 1


def test_stop_before_the_start_starts_nothing(launched):
    stop = threading.Event()
    stop.set()
    assert run("x = 1", stop=stop)["state"] == "stopped" and launched == []


def test_a_slow_tool_past_the_wall_time_ends_as_the_wall_limit(launched):
    started = time.monotonic()
    result = run("list_runs()", call=answers(delay=5), limits=Limits(wall_seconds=1.0))
    assert result["state"] == "limit" and result["limit"] == "wall"
    assert time.monotonic() - started < 4
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)


def test_no_further_call_is_made_after_the_wall_limit():
    log = []
    result = run("for i in range(5):\n    list_runs()", call=answers(log, delay=0.6), limits=Limits(wall_seconds=1.0))
    assert result["state"] == "limit" and len(log) <= 2


def test_a_program_spinning_inside_one_python_operation_is_killed_at_the_wall(launched):
    # Comparing two lists that share their insides takes 10**12 element comparisons in one step.
    # The interpreter refuses that itself (`value_size`); its limit is raised here to stand for
    # any long operation inside Python that no check foresaw, which only the parent can end.
    source = ("x = [1] * 1000\na = [list(x)] * 1000\nb = [list(x)] * 1000\n"
              "c = [a] * 1000\nd = [list(b)] * 1000\ne = [c] * 1000\nf = [list(d)] * 1000\nprint(e == f)")
    started = time.monotonic()
    result = run(source, limits=Limits(wall_seconds=1.0, value_items=10 ** 15))
    assert result["state"] == "limit" and result["limit"] in ("wall", "cpu")
    assert time.monotonic() - started < 8
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="RLIMIT_AS is enforced only on Linux; macOS does not enforce it, as the page says")
def test_on_linux_the_childs_memory_is_limited():
    result = run("x = 1")
    assert result["enforced"]["memory"] is True


def test_the_cpu_limit_is_set_and_what_is_enforced_is_reported():
    result = run("x = 1")
    assert result["enforced"]["cpu"] is True
    assert result["enforced"]["memory"] is sys.platform.startswith("linux")


def test_source_that_is_not_text_is_refused_before_any_child_starts(launched):
    with pytest.raises(TypeError):
        run(b"x = 1")
    assert launched == []


# --- stand-in children: the parent trusts nothing the child says ---------------------------

def test_a_child_that_hangs_before_starting_meets_the_startup_limit(monkeypatch, launched):
    fake(monkeypatch, "import time\ntime.sleep(60)")
    started = time.monotonic()
    result = run("x = 1", startup=0.5)
    assert result["state"] == "crashed" and "did not start" in result["message"]
    assert time.monotonic() - started < 3
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)


def test_a_child_that_hangs_after_starting_meets_the_wall_deadline(monkeypatch, launched):
    fake(monkeypatch, STARTED + "import time\ntime.sleep(60)")
    started = time.monotonic()
    result = run("x = 1", limits=Limits(wall_seconds=0.5))
    assert result["state"] == "limit" and result["limit"] == "wall"
    assert time.monotonic() - started < 4
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)


def test_a_descendant_of_the_child_is_killed_with_its_group(monkeypatch, tmp_path):
    marker = tmp_path / "pid"
    fake(monkeypatch, STARTED + f"import subprocess, sys, time\n"
         f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
         f"open({str(marker)!r}, 'w').write(str(p.pid))\ntime.sleep(60)")
    run("x = 1", limits=Limits(wall_seconds=1.0))
    assert gone(int(marker.read_text()))


def test_a_child_that_exits_early_has_crashed(monkeypatch):
    fake(monkeypatch, STARTED + "raise SystemExit(0)")
    result = run("x = 1")
    assert result["state"] == "crashed" and "ended without" in result["message"]


def test_a_child_that_exits_before_starting_has_crashed(monkeypatch):
    fake(monkeypatch, "raise SystemExit(3)")
    assert run("x = 1")["state"] == "crashed"


def test_a_child_killed_by_the_cpu_limit_ends_as_the_cpu_limit(monkeypatch):
    fake(monkeypatch, STARTED + "import os, signal\nos.kill(os.getpid(), signal.SIGXCPU)\nimport time\ntime.sleep(5)")
    result = run("x = 1")
    assert result["state"] == "limit" and result["limit"] == "cpu"


def test_a_child_that_floods_one_line_has_crashed_quickly(monkeypatch, launched):
    fake(monkeypatch, STARTED + "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)")
    started = time.monotonic()
    result = run("x = 1")
    assert result["state"] == "crashed" and "65,536" in result["message"]
    assert time.monotonic() - started < 3
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)


def test_a_line_just_over_the_limit_has_crashed(monkeypatch):
    fake(monkeypatch, STARTED + "import sys\nsys.stdout.write('{\"end\": \"' + 'x' * 65536 + '\"}\\n')\n"
         "sys.stdout.flush()\nimport time\ntime.sleep(5)")
    assert run("x = 1")["state"] == "crashed"


@pytest.mark.parametrize("frame", [
    "not json",
    "[1, 2]",
    '{"unknown": 1}',
    '{"call": {"name": "drop_tables", "arguments": {}}}',
    '{"call": {"name": "list_runs", "arguments": []}}',
    '{"call": {"name": "list_runs"}}',
    '{"call": {"name": "list_runs", "arguments": {}}, "extra": 1}',
    '{"end": "done"}',
    '{"end": "done", "printed": 5, "steps": 1, "calls": 0}',
    '{"end": "done", "printed": "", "steps": 1, "calls": 3}',
    '{"end": "limit", "printed": "", "steps": 1, "calls": 0, "limit": "everything", "message": "m", "line": 0}',
    '{"end": "exploded", "printed": "", "steps": 1, "calls": 0}',
    '{"end": "not_called", "printed": "x", "steps": 0, "calls": 0, "message": "m"}',
    '{"end": "not_called", "printed": "", "steps": 3, "calls": 0, "message": "m"}',
    '{"end": "not_called", "printed": "", "steps": 0, "calls": 0, "message": 1}',
    '{"end": "not_called", "printed": "", "steps": 0, "calls": 0, "message": "m", "line": 1}',
    '{"end": "done", "printed": "", "steps": NaN, "calls": 0}',
    '{"started": {"cpu": true, "memory": false}}',
    "[" * 50000 + "]" * 5000,
])
def test_a_malformed_frame_means_the_child_has_crashed(monkeypatch, frame):
    log = []
    fake(monkeypatch, STARTED + f"import sys\nsys.stdout.write({frame!r} + '\\n')\nsys.stdout.flush()\n"
         "import time\ntime.sleep(5)")
    result = run("x = 1", call=answers(log))
    assert result["state"] == "crashed" and log == []


def test_more_calls_than_the_limit_means_the_child_has_crashed(monkeypatch):
    log = []
    fake(monkeypatch, STARTED + "import sys, json\nfor i in range(30):\n"
         "    sys.stdout.write(json.dumps({'call': {'name': 'list_runs', 'arguments': {}}}) + '\\n')\n"
         "    sys.stdout.flush()\n    sys.stdin.buffer.readline()\n")
    result = run("x = 1", call=answers(log), limits=Limits(tool_calls=3))
    assert result["state"] == "crashed" and len(log) == 3


def test_a_child_that_never_reads_its_answer_cannot_block_the_parent(monkeypatch):
    fake(monkeypatch, STARTED + "import sys, json, time\n"
         "sys.stdout.write(json.dumps({'call': {'name': 'list_runs', 'arguments': {}}}) + '\\n')\n"
         "sys.stdout.flush()\ntime.sleep(60)")
    big = {"result": ["x" * 1000] * 60}
    started = time.monotonic()
    result = run("x = 1", call=lambda name, arguments: big, limits=Limits(wall_seconds=1.0))
    assert result["state"] == "limit" and result["limit"] == "wall" and time.monotonic() - started < 4


def test_a_tool_answer_too_large_to_send_becomes_an_error_for_the_program():
    result = run("x = list_runs()", call=lambda name, arguments: {"result": ["x" * 9000] * 8})
    assert result["state"] == "error" and "65,536 bytes" in result["message"]


def test_a_tool_answer_that_is_not_json_becomes_an_error_for_the_program():
    result = run("x = list_runs()", call=lambda name, arguments: {"result": float("nan")})
    assert result["state"] == "error"


@pytest.mark.parametrize("answer", [None, {"result": 1, "error": "x"}, {"other": 1}, {"error": 5}])
def test_a_malformed_answer_from_the_callback_is_the_hosts_fault(answer):
    with pytest.raises(ValueError):
        run("x = list_runs()", call=lambda name, arguments: answer)


def test_the_callbacks_own_exception_reaches_the_caller_and_the_child_is_reaped(launched):
    class HostBroke(Exception):
        pass

    def broken(name, arguments):
        raise HostBroke

    with pytest.raises(HostBroke):
        run("list_runs()", call=broken)
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)


def test_the_child_module_is_not_importable_as_a_lab_module_by_accident():
    # The child is run as a script with -I, so no PYTHONPATH and no working directory select its code.
    assert host.child_program()[1:4] == ["-I", "-S", "-B"]
    assert os.path.isabs(host.child_program()[4])


def test_signals_used_exist_on_this_platform():
    assert signal.SIGXCPU and signal.SIGKILL
    assert json.dumps(Limits().to_dict())


# --- review (lab-lsz.7 phase 3) ---------------------------------------------------------

@pytest.mark.parametrize("size", [4001, 200_000])
def test_a_program_over_its_size_limit_ends_as_that_limit_without_a_child(launched, size):
    # Past 65,536 bytes the request could not even be sent as one line.
    result = run("#" * size)
    assert result["state"] == "limit" and result["limit"] == "program_size" and launched == []
    assert "4,000 characters" in result["message"]


@pytest.mark.parametrize("call", [
    {"name": "get_run", "arguments": {"run_id": "run-a", "drop": True}},
    {"name": "list_runs", "arguments": {"run_id": "run-a"}},
    {"name": "get_run", "arguments": {"run_id": [[[[[[[[[[[[[[[[[[[[[[[[[["run-a"]]]]]]]]]]]]]]]]]]]]]]]]]]}},
])
def test_a_tool_call_the_program_could_not_have_made_means_the_child_has_crashed(monkeypatch, call):
    log = []
    fake(monkeypatch, STARTED + f"import sys, json\nsys.stdout.write(json.dumps({{'call': {call!r}}}) + '\\n')\n"
         "sys.stdout.flush()\nimport time\ntime.sleep(5)")
    result = run("x = 1", call=answers(log))
    assert result["state"] == "crashed" and log == []


def test_a_planted_module_in_the_server_folder_cannot_replace_the_standard_library(tmp_path):
    # The server folder goes on the path after Python's own library, so `import ast` is Python's.
    marker = tmp_path / "ran"
    (tmp_path / "ast.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    (tmp_path / "modellab").symlink_to(child_exchange.SERVER_ROOT / "modellab")
    program = host.child_program()
    subprocess.run([*program[:-1], str(tmp_path)], input=b"", capture_output=True, timeout=30,
                   env=child_exchange.lab_environment())
    assert not marker.exists()


def test_a_child_that_closes_its_output_and_ignores_sigterm_is_still_killed(monkeypatch, launched):
    fake(monkeypatch, STARTED + "import os, signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
         "os.close(1)\nos.write(2, b'x' * 100000)\ntime.sleep(60)")
    started = time.monotonic()
    result = run("x = 1")
    assert result["state"] == "crashed" and "ended without" in result["message"]
    assert time.monotonic() - started < 5
    [(_, _, child)] = launched
    assert gone(child.pid, wait=0.1)
