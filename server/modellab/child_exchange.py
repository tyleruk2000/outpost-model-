"""Run one helper child: send it one bounded request, read one bounded reply, then reap it.

This serves the small unpinned helper workers: the model debugger's capture, the
continuation proof, the embedding projections, the MiniLM search and each wake of an
agent that sleeps (``agents/actor_host.py``). The sandboxed,
source-locked supervisors (GPT-2, chat tuning, Qwen) keep their own code.

Every path, including a failure, a deadline and the caller's own stop check raising,
signals the child's whole process group, collects the child and closes both pipes. The
child's exit is observed without collecting it, so its process and group IDs stay
reserved until that group signal has been sent.
"""

import os
import selectors
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from math import isfinite
from time import monotonic, sleep

from modellab.paths import SERVER

# One thread for every numerical library a helper may load, so a helper never
# competes with training for cores. VECLIB covers Apple's Accelerate on a Mac.
THREAD_LIMITS: Mapping[str, str] = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
}
POLL_SECONDS = 0.05
CHUNK_BYTES = 64 * 1024
GRACE_SECONDS = 0.25
SERVER_ROOT = SERVER

# The kinds of failure passed to a caller's `errors` mapping.
START, IO, TIMEOUT, BUDGET, EXIT = "start", "io", "timeout", "budget", "exit"

Errors = Callable[[str], BaseException]


def lab_environment() -> dict[str, str]:
    """A minimal environment for a lab module: the installed lab source and the thread limits only."""
    return {"PYTHONPATH": str(SERVER_ROOT), **THREAD_LIMITS}


def module_program(module: str) -> list[str]:
    """Start a lab module without letting the working directory select which code runs."""
    return [sys.executable, "-B", "-P", "-m", module]


def exited(process: subprocess.Popen) -> bool:
    """Whether the child has exited, observed without collecting it so its process and group IDs stay reserved."""
    if process.returncode is not None:
        return True
    try:
        return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except ChildProcessError:
        return process.poll() is not None


def signal_group(process: subprocess.Popen, number: int) -> None:
    """Signal the child's process group, or the child alone where group signals are refused.

    Only a child that has not been collected is signalled: once collected, its process ID
    may belong to another process.
    """
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Managed hosts may allow signalling the owned child but deny group signals.
        with suppress(ProcessLookupError):
            os.kill(process.pid, number)


def reap(process: subprocess.Popen) -> None:
    """Stop the child and anything it started, collect it, and close this process's pipe ends."""
    # A failed child can leave a descendant holding an inherited pipe, so the group is
    # signalled even when its leader has already exited but is not yet collected.
    signal_group(process, signal.SIGTERM)
    grace = monotonic() + GRACE_SECONDS
    while process.returncode is None and not exited(process) and monotonic() < grace:
        sleep(0.01)
    signal_group(process, signal.SIGKILL)
    process.wait()
    for pipe in (process.stdin, process.stdout, process.stderr):
        if pipe is not None:
            pipe.close()


def exchange(program: Sequence[str], parts: Sequence[bytes], *, check_stop: Callable[[], None], timeout: float,
             max_input: int, max_output: int, errors: Errors, env: Mapping[str, str],
             ready: bytes = b"", startup: float = 0.0, on_ready: Callable[[], None] | None = None,
             on_start: Callable[[int], None] | None = None, on_exit: Callable[[int], None] | None = None) -> bytes:
    """Write `parts` to a new child's input, read its whole output and require a zero exit status.

    `errors` turns a failure kind (START, IO, TIMEOUT, BUDGET or EXIT) into the caller's own error.
    Any other exception, such as one raised by `check_stop`, reaches the caller unchanged once the
    child is reaped; an OSError while the child runs counts as IO.

    With `ready`, the child first writes exactly those bytes once it has started (imported
    what it needs), within `startup` seconds; nothing is sent to it before. `timeout` then
    counts from that moment, so a slow start on a busy machine is not taken from the time
    for the work (lab-l23). `on_ready` is called once when they arrive. The reply returned
    is what follows them.

    `on_start` is called with the child's process id (also its group's id) once it has
    started. `on_exit` is called once with its exit status after it is collected, on
    every path where it started, before any error is raised: negative for the signal
    that ended it, so a caller can say "ended by signal 9" (the agent that sleeps).
    """
    check_stop()
    # A spent, infinite or NaN deadline is refused: without a finite deadline a hung child would never be stopped.
    if not (isfinite(timeout) and timeout > 0) or (ready and not (isfinite(startup) and startup > 0)):
        raise errors(TIMEOUT)
    views = [memoryview(part).cast("B") for part in parts]
    if sum(len(view) for view in views) > max_input:
        raise errors(BUDGET)
    deadline = monotonic() + timeout
    started = False
    try:
        with subprocess.Popen(list(program), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env=dict(env), close_fds=True,
                              start_new_session=True) as child:
            started = True
            try:
                if on_start is not None:
                    on_start(child.pid)
                if ready:
                    _await_ready(child, ready, check_stop, monotonic() + startup, errors)
                    deadline = monotonic() + timeout
                    if on_ready is not None:
                        on_ready()
                received = _pump(child, views, check_stop, deadline, max_output, errors)
                while not exited(child):
                    check_stop()
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise errors(TIMEOUT)
                    sleep(min(POLL_SECONDS, remaining))
            finally:
                reap(child)
                if on_exit is not None:
                    on_exit(child.returncode)
            # A stop requested while the child finished wins over its exit status.
            check_stop()
            if child.returncode:
                raise errors(EXIT)
    except OSError as error:
        raise errors(IO if started else START) from error
    return bytes(received)


def _await_ready(child: subprocess.Popen, ready: bytes, check_stop: Callable[[], None], deadline: float,
                 errors: Errors) -> None:
    """Read exactly `ready` from the child before `deadline`; anything else, or its end, is refused."""
    assert child.stdout is not None
    read_fd = child.stdout.fileno()
    os.set_blocking(read_fd, False)
    received = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(read_fd, selectors.EVENT_READ)
        while len(received) < len(ready):
            check_stop()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise errors(TIMEOUT)
            if not selector.select(min(POLL_SECONDS, remaining)):
                continue
            try:
                chunk = os.read(read_fd, len(ready) - len(received))
            except BlockingIOError:
                continue
            if not chunk or not ready.startswith(bytes(received) + chunk):
                raise errors(EXIT)
            received.extend(chunk)


def _pump(child: subprocess.Popen, views: list[memoryview], check_stop: Callable[[], None], deadline: float,
          max_output: int, errors: Errors) -> bytearray:
    assert child.stdin is not None and child.stdout is not None
    write_fd, read_fd = child.stdin.fileno(), child.stdout.fileno()
    pending = iter(views)
    outgoing = next(pending, None)
    while outgoing is not None and not outgoing:
        outgoing = next(pending, None)
    received = bytearray()
    os.set_blocking(write_fd, False)
    os.set_blocking(read_fd, False)
    with selectors.DefaultSelector() as selector:
        if outgoing is None:
            child.stdin.close()
        else:
            selector.register(write_fd, selectors.EVENT_WRITE)
        selector.register(read_fd, selectors.EVENT_READ)
        while selector.get_map():
            check_stop()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise errors(TIMEOUT)
            for key, _event in selector.select(min(POLL_SECONDS, remaining)):
                if key.fd == write_fd:
                    try:
                        sent = os.write(write_fd, outgoing[:CHUNK_BYTES])
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        # The child stopped reading. Its exit status and reply decide the outcome.
                        outgoing = None
                    else:
                        outgoing = outgoing[sent:]
                        while outgoing is not None and not outgoing:
                            outgoing = next(pending, None)
                    if outgoing is None:
                        selector.unregister(write_fd)
                        child.stdin.close()
                else:
                    try:
                        chunk = os.read(read_fd, min(CHUNK_BYTES, max_output + 1 - len(received)))
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(read_fd)
                    elif len(received) + len(chunk) > max_output:
                        raise errors(BUDGET)
                    else:
                        received.extend(chunk)
    return received
