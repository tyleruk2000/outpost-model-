"""Own one optional worker process group and make teardown independent of the server.

Executed directly with the isolated core interpreter. Only the standard library
is available here. The server owns the pipe write end. An inherited copy of
the advisory lease keeps the same data root fenced even if the server dies.
"""

import ctypes
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

SUCCESS, FAILED, TIMEOUT, CANCELLED = 20, 21, 22, 23
SETTLED = frozenset((SUCCESS, FAILED, TIMEOUT, CANCELLED))
ACTIVE_MARKER = ".spark-active"
POLL_SECONDS = 0.1
GRACE_SECONDS = 5.5  # the optional CLI owns its direct-JVM reaper


def _subreaper() -> None:
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "Could not enable child reaping")


def _child_status(pid: int):
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)


def _watch(control, pid: int, deadline: float) -> int:
    while True:
        if control.poll(0):
            return CANCELLED
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return TIMEOUT
        if status := _child_status(pid):
            return SUCCESS if status.si_code == os.CLD_EXITED and status.si_status == 0 else FAILED
        if control.poll(max(1, round(1000 * min(POLL_SECONDS, remaining)))):
            return CANCELLED


def _terminate(pid: int, *, gentle: bool) -> None:
    # Do not reap the leader until the last signal. Even a dead leader still owns
    # its PID here; without that anchor a process-group ID could refer elsewhere.
    if gentle and not _child_status(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + GRACE_SECONDS
        while not _child_status(pid) and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Darwin gives EPERM when a group contains only unreaped zombies.
        # An owned leader that is still running must remain fenced.
        if sys.platform != "darwin" or not _child_status(pid):
            raise


def _reap_adopted() -> None:
    # This isolated guardian has no other children. On Linux the subreaper can
    # reap an orphaned JVM, including when PID 1 in a container would not do so.
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass


def _wait_group(pid: int) -> None:
    """Wait until the OS can no longer find the group, without signalling it again."""
    while True:
        _reap_adopted()
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass  # EPERM is not proof that the group has disappeared
        time.sleep(POLL_SECONDS)


def _retire_marker(root: int, owned: int) -> bool:
    """Retire only the original marker in the pinned datasets directory."""
    identity = os.fstat(owned)
    try:
        if not os.path.samestat(identity, os.stat(ACTIVE_MARKER, dir_fd=root, follow_symlinks=False)):
            return False
        retired = f".spark-retired-marker-{os.urandom(16).hex()}"
        os.rename(ACTIVE_MARKER, retired, src_dir_fd=root, dst_dir_fd=root)
        if not os.path.samestat(identity, os.stat(retired, dir_fd=root, follow_symlinks=False)):
            return False  # the entry that raced retirement is preserved
        os.unlink(retired, dir_fd=root)
    except FileNotFoundError:
        return False
    return True


def main(control: int, lease: int, root: int, attempt: int, seconds: float, job: Path, command: list[str]) -> int:
    # These remain open in this process, but cannot reach the optional worker.
    for descriptor in (control, lease, root, attempt):
        os.set_inheritable(descriptor, False)
    reader = select.poll()
    reader.register(control, select.POLLIN | select.POLLHUP)
    try:
        _subreaper()
        visible_root = job.parent.parent.lstat()
        visible = os.stat(job.parent.name, dir_fd=root, follow_symlinks=False)
        visible_job = os.stat(job.name, dir_fd=attempt, follow_symlinks=False)
        if (not os.path.samestat(os.fstat(root), visible_root) or not os.path.samestat(os.fstat(attempt), visible)
                or not os.path.samestat(os.stat("."), visible_job)):
            return FAILED
    except OSError:
        return FAILED  # no worker was launched
    if reader.poll(0):
        return CANCELLED
    marker = os.open(ACTIVE_MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=root)
    try:
        deadline = time.monotonic() + seconds
        try:
            worker = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, start_new_session=True,
                                      env={key: os.environ[key] for key in ("MODELLAB_SPARK_JAVA_HOME", "PATH", "HOME", "TMPDIR")})
        except OSError:
            _retire_marker(root, marker)
            return FAILED
        outcome = FAILED
        try:
            outcome = _watch(reader, worker.pid, deadline)
        finally:
            _terminate(worker.pid, gentle=outcome != SUCCESS)
            worker.wait()
            _wait_group(worker.pid)
        # Unexpected loss of group ownership leaves the persistent marker behind.
        return outcome if _retire_marker(root, marker) else FAILED
    finally:
        os.close(marker)


if __name__ == "__main__":
    sys.exit(main(*(int(arg) for arg in sys.argv[1:5]), float(sys.argv[5]), Path(sys.argv[6]), sys.argv[7:]))
