"""Pin what each caller of the bounded child exchange shows: its error codes, framing and environment.

Each test swaps the real worker for a small harmless Python child, so only the exchange is exercised.
"""

import os
import subprocess
import sys
import time

import pytest

from modellab.errors import LabError

ECHO = "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read())"
FAIL = "import sys; sys.stdin.buffer.read(); sys.exit(3)"
HANG = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"


def flood(size):
    return f"import sys; sys.stdin.buffer.read(); sys.stdout.buffer.write(b'x' * {size})"


@pytest.fixture
def substitute(monkeypatch):
    """Replace the worker command with a chosen script while keeping every other launch option."""
    spawn = subprocess.Popen
    launched = []

    def install(script):
        def fake(program, **options):
            child = spawn([sys.executable, "-I", "-c", script], **options)
            launched.append((program, options, child))
            return child
        monkeypatch.setattr(subprocess, "Popen", fake)
        return launched

    return install


def refuse(monkeypatch):
    def broken(*_args, **_options):
        raise OSError("no such program")
    monkeypatch.setattr(subprocess, "Popen", broken)


def assert_reaped(launched):
    for _program, _options, child in launched:
        assert child.returncode is not None
        assert child.stdout.closed and (child.stdin is None or child.stdin.closed)


THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


# Workers that say they have started (`READY`) before they read: the debugger and the continuation proof

STARTED = "import sys; sys.stdout.buffer.write(b'R'); sys.stdout.buffer.flush(); "


# The model debugger

def debugger(check_stop=lambda: None, timeout=5.0, startup=10.0):
    from modellab.inspect.model_debugger_process import _exchange
    return _exchange(b'{"packet":1}', b"archive", check_stop, timeout, startup=startup)


def test_debugger_sends_framed_packet_and_archive(substitute):
    from modellab.inspect.model_debugger_protocol import LENGTHS, READY
    assert READY == b"R"
    launched = substitute(STARTED + ECHO)
    assert debugger() == LENGTHS.pack(12, 7) + b'{"packet":1}' + b"archive"
    program, options, _child = launched[0]
    assert program == [sys.executable, "-B", "-P", "-m", "modellab.inspect.model_debugger_worker"]
    assert options["start_new_session"] and options["close_fds"] and options["stderr"] == subprocess.DEVNULL
    assert options["env"]["PYTHONPATH"] == os.path.dirname(os.path.dirname(__import__("modellab").__file__))
    # Changed on purpose when the copies were shared: the debugger now also limits Accelerate's threads.
    assert options["env"] == {"PYTHONPATH": options["env"]["PYTHONPATH"], **THREADS, "VECLIB_MAXIMUM_THREADS": "1"}
    assert_reaped(launched)


@pytest.mark.parametrize("script,code", [
    (STARTED + FAIL, "debugger_failed"), (STARTED + flood(1024 * 1024 + 1), "debugger_budget"),
    # A child that never said it had started has its own code, whatever ended it.
    ("import sys; sys.exit(3)", "debugger_not_started"), (ECHO, "debugger_not_started"),
    ("import sys; sys.stdout.buffer.write(b'X'); sys.stdout.buffer.flush(); import time; time.sleep(5)",
     "debugger_not_started"),
], ids=["exit", "budget", "exits-before-ready", "never-ready", "writes-something-else-first"])
def test_debugger_failures(substitute, script, code):
    launched = substitute(script)
    with pytest.raises(LabError) as caught:
        debugger(startup=1.0)
    assert caught.value.code == code
    assert_reaped(launched)


@pytest.mark.parametrize("script,options,code", [(HANG, {"startup": 0.5}, "debugger_not_started"),
                                                (STARTED + HANG, {"timeout": 0.5}, "debugger_timeout")],
                         ids=["never-starts", "starts-then-hangs"])
def test_debugger_deadline(substitute, script, options, code):
    launched = substitute(script)
    start = time.monotonic()
    with pytest.raises(LabError) as caught:
        debugger(**options)
    assert caught.value.code == code and time.monotonic() - start < 3
    assert_reaped(launched)


def test_debugger_start_up_is_not_taken_from_the_update_time(substitute):
    """A worker that takes longer to start than the update's whole time still replies (lab-016)."""
    from modellab.inspect.model_debugger_protocol import LENGTHS
    launched = substitute("import time; time.sleep(1.0); " + STARTED + ECHO)
    assert debugger(timeout=0.5) == LENGTHS.pack(12, 7) + b'{"packet":1}' + b"archive"
    assert_reaped(launched)


def test_debugger_start_up_has_its_own_stated_limit():
    from modellab.inspect import model_debugger_process
    assert model_debugger_process.TIMEOUT_SECONDS == 20
    assert model_debugger_process.STARTUP_SECONDS == 120


def test_debugger_start_failure(monkeypatch):
    refuse(monkeypatch)
    with pytest.raises(LabError) as caught:
        debugger()
    assert caught.value.code == "debugger_not_started"


def test_a_debugger_child_that_never_starts_says_so_in_its_own_words():
    from modellab.inspect.model_debugger_process import STARTUP_SECONDS
    from modellab.inspect.model_debugger_protocol import failure
    general, not_started = failure("debugger_failed"), failure("debugger_not_started")
    assert not_started.message != general.message and not_started.hint != general.hint
    assert "did not start" in not_started.message and f"{STARTUP_SECONDS} seconds" in not_started.message
    assert not_started.status == 503


def test_a_stop_while_the_debugger_child_starts_is_still_a_stop(substitute):
    class Stopped(Exception):
        pass

    checks = []

    def check_stop():
        checks.append(1)
        if len(checks) > 1:  # the first check, before the child is started, passes
            raise Stopped

    launched = substitute(HANG)
    with pytest.raises(Stopped):
        debugger(check_stop=check_stop, startup=5.0)
    assert len(launched) == 1 and len(checks) == 2  # stopped while the started child was not yet ready
    assert_reaped(launched)


# The continuation proof in retention


def retention(**options):
    from modellab.training.retention import continuation as retention_continuation
    return retention_continuation._exchange(b"{}", b"zip", lambda: None, options.pop("timeout", 5.0),
                                        worker=retention_continuation._WORKER,
                                        max_output=retention_continuation.MAX_RESPONSE_BYTES,
                                        startup=options.pop("startup", 10.0), **options)


def test_retention_uses_the_same_framing_and_its_own_worker(substitute):
    from modellab.inspect.model_debugger_protocol import LENGTHS
    from modellab.training.retention import continuation as retention_continuation
    assert retention_continuation.READY == b"R"
    launched = substitute(STARTED + ECHO)
    assert retention() == LENGTHS.pack(2, 3) + b"{}zip"
    assert launched[0][0][-1] == "modellab.training.retention.continuation_worker"
    assert THREADS.items() <= launched[0][1]["env"].items()
    assert_reaped(launched)


@pytest.mark.parametrize("script,code", [(STARTED + FAIL, "debugger_failed"), (STARTED + flood(4097), "debugger_budget")],
                         ids=["exit", "budget"])
def test_retention_failures_after_ready_keep_the_debugger_codes(substitute, script, code):
    launched = substitute(script)
    with pytest.raises(LabError) as caught:
        retention(startup=1.0)
    assert caught.value.code == code
    assert_reaped(launched)


# A proof child that never said it had started has its own code, whatever ended it (lab-6id).
@pytest.mark.parametrize("script,options", [
    ("import sys; sys.exit(3)", {}), (ECHO, {"startup": 1.0}), (HANG, {"startup": 0.5}),
    ("import sys; sys.stdout.buffer.write(b'X'); sys.stdout.buffer.flush(); import time; time.sleep(5)", {}),
], ids=["exits-before-ready", "never-ready", "never-starts", "writes-something-else-first"])
def test_a_retention_child_that_never_starts_says_so(substitute, script, options):
    launched = substitute(script)
    start = time.monotonic()
    with pytest.raises(LabError) as caught:
        retention(**options)
    assert caught.value.code == "retention_continuation_not_started" and time.monotonic() - start < 3
    assert_reaped(launched)


def test_retention_start_failure_says_the_child_never_started(monkeypatch):
    refuse(monkeypatch)
    with pytest.raises(LabError) as caught:
        retention()
    assert caught.value.code == "retention_continuation_not_started"


def test_retention_unreadable_before_ready_says_the_child_never_started(monkeypatch):
    from modellab import child_exchange
    spawn = subprocess.Popen

    def broken(*_args):
        raise OSError("read failed")

    def spawn_then_break_reads(program, **options):
        # It writes `READY`, but reading it fails, so it is never known to have started.
        child = spawn([sys.executable, "-I", "-c", STARTED + HANG], **options)
        monkeypatch.setattr(child_exchange.os, "read", broken)
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn_then_break_reads)
    with pytest.raises(LabError) as caught:
        retention()
    assert caught.value.code == "retention_continuation_not_started"


def test_retention_deadline_after_ready_is_still_a_timeout(substitute):
    launched = substitute(STARTED + HANG)
    with pytest.raises(LabError) as caught:
        retention(timeout=0.5)
    assert caught.value.code == "debugger_timeout"
    assert_reaped(launched)


def test_a_stop_while_the_retention_child_starts_is_still_a_stop(substitute):
    class Stopped(Exception):
        pass

    checks = []

    def check_stop():
        checks.append(1)
        if len(checks) > 1:  # the first check, before the child is started, passes
            raise Stopped

    from modellab.training.retention import continuation as retention_continuation
    launched = substitute(HANG)
    with pytest.raises(Stopped):
        retention_continuation._exchange(b"{}", b"zip", check_stop, 5.0, startup=5.0)
    assert len(launched) == 1 and len(checks) == 2  # stopped while the started child was not yet ready
    assert_reaped(launched)


def test_a_retention_child_that_never_starts_says_so_in_the_proofs_own_words():
    from modellab.training.retention import continuation as retention_continuation
    refused = retention_continuation.not_started()
    assert refused.code == "retention_continuation_not_started" and refused.status == 503
    assert refused.message == (
        "The process that checks continued training did not start: it could not be launched, ended before it "
        f"was ready, or was not ready within {retention_continuation.STARTUP_SECONDS} seconds. Nothing was checked, "
        "so every full checkpoint is kept.")
    assert refused.hint == ("Close other programs, then check continued training again. If it still does not "
                            "start, restart the lab.")
    assert "capture" not in refused.message + refused.hint


def test_retention_start_up_is_not_taken_from_the_proof_time(substitute):
    """A worker that takes longer to start than the proof's whole time still replies (lab-l23)."""
    from modellab.inspect.model_debugger_protocol import LENGTHS
    launched = substitute("import time; time.sleep(1.0); " + STARTED + ECHO)
    assert retention(timeout=0.5) == LENGTHS.pack(2, 3) + b"{}zip"
    assert_reaped(launched)


# The projections worker

def projections(timeout=5.0, check_stop=lambda: None):
    from modellab.inspect.model_projections_math import EmbeddingTable
    from modellab.inspect.model_projections_process import project_in_child
    import numpy as np
    data = np.asarray([[3, 4], [-3, -4], [0, 0]], dtype="<f4")
    return project_in_child((EmbeddingTable(3, 2, data.tobytes()),), reference_index=0,
                            timeout=timeout, check_stop=check_stop)


@pytest.mark.parametrize("script,code", [
    (FAIL, "projection_worker_failed"), (flood(2 * 1024**2 + 1), "projection_budget"),
    (ECHO, "projection_worker_failed"),
    ('import sys; sys.stdin.buffer.read(); print(\'{"error": "projection_calculation"}\')', "projection_calculation"),
])
def test_projection_failures(substitute, script, code):
    launched = substitute(script)
    with pytest.raises(LabError) as caught:
        projections()
    assert caught.value.code == code
    program, options, _child = launched[0]
    assert program == [sys.executable, "-B", "-P", "-m", "modellab.inspect.model_projections_worker"]
    assert {**THREADS, "VECLIB_MAXIMUM_THREADS": "1"}.items() <= options["env"].items()
    assert "PYTHONPATH" in options["env"]
    assert_reaped(launched)


def test_projection_deadline(substitute):
    launched = substitute(HANG)
    start = time.monotonic()
    with pytest.raises(LabError) as caught:
        projections(timeout=0.5)
    assert caught.value.code == "projection_timeout" and time.monotonic() - start < 3
    assert_reaped(launched)


def test_projection_start_failure(monkeypatch):
    refuse(monkeypatch)
    with pytest.raises(LabError) as caught:
        projections()
    assert caught.value.code == "projection_worker_failed"


# The MiniLM search worker

def minilm(script, request=b'{"question":"q"}', timeout=5.0):
    from modellab.knowledge.minilm_process import _exchange
    return _exchange([sys.executable, "-I", "-c", script], request, lambda: None, timeout=timeout)


def test_minilm_round_trip_and_environment(monkeypatch):
    spawn, seen = subprocess.Popen, []

    def watched(program, **options):
        seen.append(options)
        return spawn(program, **options)

    monkeypatch.setattr(subprocess, "Popen", watched)
    assert minilm(ECHO) == b'{"question":"q"}'
    env = seen[0]["env"]
    assert {**THREADS, "VECLIB_MAXIMUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false"}.items() <= env.items()
    assert "PYTHONPATH" not in env
    assert seen[0]["start_new_session"] and seen[0]["stderr"] == subprocess.DEVNULL


@pytest.mark.parametrize("script,code", [
    (FAIL, "knowledge_minilm_worker"), (flood(32 * 1024**2 + 1), "knowledge_minilm_budget"),
])
def test_minilm_failures(script, code):
    with pytest.raises(LabError) as caught:
        minilm(script)
    assert caught.value.code == code


def test_minilm_deadline():
    with pytest.raises(LabError) as caught:
        minilm(HANG, timeout=0.5)
    assert caught.value.code == "knowledge_minilm_timeout"


def test_minilm_missing_runtime(tmp_path):
    from modellab.knowledge.minilm_process import _exchange
    with pytest.raises(LabError) as caught:
        _exchange([str(tmp_path / "missing-python")], b"{}", lambda: None, timeout=5)
    assert caught.value.code == "knowledge_minilm_runtime"


def test_minilm_pipe_failure_is_a_worker_error(monkeypatch):
    # Changed on purpose when the copies were shared: before, a raw OSError escaped the search.
    from modellab import child_exchange
    spawn = subprocess.Popen

    def broken(*_args):
        raise OSError("read failed")

    def spawn_then_break_reads(program, **options):
        child = spawn(program, **options)
        monkeypatch.setattr(child_exchange.os, "read", broken)
        return child

    monkeypatch.setattr(subprocess, "Popen", spawn_then_break_reads)
    with pytest.raises(LabError) as caught:
        minilm(ECHO)
    assert caught.value.code == "knowledge_minilm_worker"
