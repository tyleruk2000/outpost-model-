"""Drive one trusted optional MiniLM process without inheriting the lab's credentials."""

from collections.abc import Callable
from contextlib import suppress
import os
from pathlib import Path
import re
import secrets
import selectors
import signal
import subprocess
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore, Condition, Event, Lock
from time import monotonic, sleep

from modellab import paths
from modellab.catalogue import owner as catalogue_owner
from modellab.child_exchange import THREAD_LIMITS
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.knowledge.minilm_protocol import LICENCE, PACKAGE_VERSIONS, REPOSITORY, REVISION, TOTAL_ASSET_BYTES
from modellab.minilm_session_protocol import MAX_FRAME, FrameError, check_reply, decode_frame, encode_frame, make_request

_EXAMPLE = paths.REPOSITORY / "examples" / "embeddings" / "minilm"
_WORKER = _EXAMPLE / "session.py"
_BASE = f"all-minilm-l6-v2-{REVISION}"
_WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ASSET_NAMES = frozenset({
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
    "sentence_bert_config.json", "config_sentence_transformers.json", "modules.json", "1_Pooling/config.json",
    "README.md", "model.safetensors",
})
_PROBE_SLOTS = BoundedSemaphore(2)
_ENCODER_SLOT = BoundedSemaphore(1)
_ACTIVITY = Condition()
_SESSIONS = {}
_STOPPING = set()
_SETUP = "Open MiniLM setup for the required local files and separate Python environment."
_ERRORS = {
    "stopping": ("MiniLM has stopped accepting local work.", "Open the lab again before starting another operation.", 503),
    "runtime": ("The separate MiniLM environment is unavailable or does not match the pinned versions.", _SETUP, 503),
    "busy": ("The local MiniLM process is using the encoder.", "Wait for that operation to finish and try again.", 503),
    "assets": ("The pinned local MiniLM files are missing or failed verification.", _SETUP, 409),
    "inputs": ("The selected MiniLM fitting inputs could not be verified.", "Choose a ready pair bundle.", 409),
    "empty": ("This pair bundle has no eligible MiniLM training queries.", "Choose a bundle with a short positive and an explicit usable negative.", 422),
    "checkpoint": ("The exact saved MiniLM checkpoint could not be opened.", "Restore the complete recorded checkpoint.", 409),
    "protocol": ("The local MiniLM process returned invalid evidence.", "Reopen the last completed checkpoint.", 503),
    "worker": ("The local MiniLM process did not finish the operation.", "Reopen the last completed checkpoint.", 503),
    "private": ("Please confirm the local use of this private MiniLM artefact.", "Review the selected inputs and confirm.", 403),
    "selection": ("The selected MiniLM observation is outside the current input or encoder.",
                  "Choose a stretch, layer, head, token and coordinate shown in Inspect.", 422),
    "timeout": ("The local MiniLM operation reached its time limit.", "Try again or restart from the last completed checkpoint.", 503),
}
_DEADLINES = {"ready": 30, "prepare": 60, "start": 90, "restore": 120, "update": 180, "save": 240,
              "close": 5, "inspect_base": 90, "inspect_checkpoint": 120, "evaluate_checkpoint": 240, "export": 240}


def _error(code: str) -> LabError:
    message, hint, status = _ERRORS[code]
    return LabError(f"minilm_{code}", message, hint, status)


def _paths(data_dir: Path) -> tuple[Path, Path]:
    python = Path(os.environ.get("MODELLAB_MINILM_PYTHON", str(_EXAMPLE / ".venv" / "bin" / "python"))).expanduser()
    base = Path(os.environ.get("MODELLAB_MINILM_ASSETS", str(data_dir / "minilm-assets" / _BASE))).expanduser()
    return python, base


def _has_runtime(python: Path) -> bool:
    return python.is_absolute() and python.is_file() and os.access(python, os.X_OK)


def setup_status(data_dir: Path) -> dict:
    """Describe local prerequisite presence without launching a process or reading weights."""
    python, base = _paths(data_dir)
    return {"runtime_present": _has_runtime(python), "asset_directory_present": base.is_absolute() and base.is_dir(),
            "repository": REPOSITORY, "revision": REVISION, "licence": LICENCE, "total_bytes": TOTAL_ASSET_BYTES}


def _environment(root: Path) -> dict[str, str]:
    # Every cache and temporary file stays in this job; no ambient paths, keys or network configuration.
    return {
        "HF_HOME": str(root / "cache"), "XDG_CACHE_HOME": str(root / "cache"), "TMPDIR": str(root),
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false",
        **THREAD_LIMITS,
    }


def _signal_group(process, number):
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Managed hosts may allow signalling the owned child but deny group
        # signals. Never replace the original operation error on an exited child.
        if process.poll() is None:
            process.send_signal(number)


def _reap(process: subprocess.Popen) -> None:
    # Unlike modellab.child_exchange.reap, this also signals the group of a leader that
    # poll() has already collected, so a descendant of an exited worker is still stopped.
    # A failed child can leave a descendant with an inherited pipe. Signal the group even
    # when its leader has just exited, then close this process's ends of the pipes.
    _signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process, signal.SIGKILL)
    process.wait()
    if process.stdin is not None:
        process.stdin.close()
    if process.stdout is not None:
        process.stdout.close()


def start_local_sessions(data_dir: Path) -> None:
    """Open the local MiniLM operation gate when this data folder's app starts."""
    with _ACTIVITY:
        _STOPPING.discard(Path(data_dir).resolve())


def active_session_count(data_dir: Path) -> int:
    """Count this data folder's workers through their final staging cleanup."""
    with _ACTIVITY:
        return len(_SESSIONS.get(Path(data_dir).resolve(), ()))


def stop_local_sessions(data_dir: Path, *, include_training: bool = True, timeout: float = 2.0) -> None:
    """Close admission and cancel the chosen children before closing their host."""
    root = Path(data_dir).resolve()
    with _ACTIVITY:
        _STOPPING.add(root)

        def selected():
            return [session for session in _SESSIONS.get(root, ()) if include_training or not session.training]

        for session in selected():
            session._cancel.set()
        _ACTIVITY.wait_for(lambda: not selected(), timeout=timeout)
        late = selected()
    for session in late:
        process = session._process
        if process is not None and process.poll() is None:
            _signal_group(process, signal.SIGKILL)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=0.25)


def _forget_session(session) -> None:
    with _ACTIVITY:
        remaining = _SESSIONS.get(session.data_dir)
        if remaining is not None:
            remaining.discard(session)
            if not remaining:
                del _SESSIONS[session.data_dir]
        _ACTIVITY.notify_all()


class MiniLMSession:
    """Own one child, one private working folder, and one command at a time."""

    def __init__(self, data_dir: Path, run_id: str, *, training: bool = False, _transport: bool = True):
        if _transport:
            python, base = _paths(data_dir)
            if not _has_runtime(python) or not _WORKER.is_file():
                raise _error("runtime")
            if not base.is_absolute():
                raise _error("assets")
        self.run_id = run_id
        self.data_dir = Path(data_dir).resolve()
        self.training = training
        self._lock = Lock()
        self._closed = False
        self._done = False
        self._cancel = Event()
        self._job = self._process = None
        self._host_work = None
        try:
            if host := catalogue_owner.current(self.data_dir):
                self._host_work = host.reserve()
            with _ACTIVITY:
                if self.data_dir in _STOPPING:
                    raise _error("stopping")
                _SESSIONS.setdefault(self.data_dir, set()).add(self)
            with Folder.at(self.data_dir) as directory:
                with suppress(FileExistsError):
                    directory.mkdir("minilm-work")
                with directory.folder("minilm-work") as working:
                    node = working.stat()
                    if node.st_uid != os.geteuid() or node.st_mode & 0o077:
                        raise _error("runtime")
                    self._job = TemporaryDirectory(prefix=".job-", dir=working.path)
            self.root = Path(self._job.name)
            self.check_live()
            if _transport:
                self._process = subprocess.Popen(
                    [str(python), "-I", "-B", str(_WORKER), str(base)],
                    cwd=self.root, env=_environment(self.root), close_fds=True, start_new_session=True,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                )
            self.check_live()
        except OSError:
            self._close_workspace()
            raise _error("runtime") from None
        except BaseException:
            self._close_workspace()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def check_live(self) -> None:
        """Refuse an operation canceled by the application's shutdown."""
        if self._cancel.is_set():
            raise _error("stopping")

    def close(self) -> None:
        """Reap the child and remove the private workspace, including after failure."""
        self._close_workspace()

    def _close_workspace(self):
        try:
            self._stop()
        finally:
            # Even if signalling or pipe cleanup failed, keep the reservation
            # until the actual child is done with its private workspace.
            if self._process is not None:
                self._process.wait()
            try:
                if self._job is not None:
                    self._job.cleanup()
            finally:
                _forget_session(self)
                if self._host_work is not None:
                    self._host_work.close()
                    self._host_work = None

    def _stop(self):
        if not self._closed:
            self._closed = True
            if self._process is not None:
                _reap(self._process)

    def exchange(self, op: str, step: int, arguments: dict | None = None, *,
                 check_stop: Callable[[], None] = lambda: None, timeout: float | None = None) -> dict:
        """Send a single bounded command and require the exact matching step reply."""
        if not self._lock.acquire(blocking=False):
            raise _error("protocol")
        try:
            if self._closed or self._done:
                raise _error("protocol")
            deadline = monotonic() + (_DEADLINES[op] if timeout is None else timeout)
            command = make_request(self.run_id, secrets.token_hex(16), op, step, arguments if arguments is not None else {})
            def live():
                self.check_live()
                check_stop()

            reply = self._round_trip(encode_frame(command), deadline, live)
            check_reply(command, reply)
            self._wait(deadline, live)
            if reply["status"] == "error":
                raise _error(reply["result"]["code"])
            if op == "close":
                self._finish(deadline, live)
                self._wait(deadline, live)
                self._done = True
            return reply["result"]
        except InterruptedError:
            self._stop()
            raise
        except (FrameError, OSError, KeyError):
            self._stop()
            raise _error("protocol") from None
        except BaseException:
            self._stop()
            raise
        finally:
            self._lock.release()

    @staticmethod
    def _wait(deadline, check_stop):
        check_stop()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise _error("timeout")
        return min(remaining, 0.05)

    def _round_trip(self, frame, deadline, check_stop):
        stdin, stdout = self._process.stdin, self._process.stdout
        os.set_blocking(stdin.fileno(), False)
        os.set_blocking(stdout.fileno(), False)
        sent = 0
        received = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(stdin, selectors.EVENT_WRITE)
            selector.register(stdout, selectors.EVENT_READ)
            while True:
                for key, _ in selector.select(self._wait(deadline, check_stop)):
                    if key.fileobj is stdin:
                        with suppress(BlockingIOError):
                            sent += os.write(stdin.fileno(), frame[sent:])
                        if sent == len(frame):
                            selector.unregister(stdin)
                        continue
                    with suppress(BlockingIOError):
                        part = os.read(stdout.fileno(), MAX_FRAME + 2 - len(received))
                        if not part or sent != len(frame):
                            raise FrameError("Missing command reply.")
                        received += part
                        if b"\n" in received:
                            check_stop()
                            return decode_frame(received)
                        if len(received) > MAX_FRAME:
                            raise FrameError("Oversized reply.")

    def _finish(self, deadline, check_stop):
        stdout = self._process.stdout
        self._process.stdin.close()
        with selectors.DefaultSelector() as selector:
            selector.register(stdout, selectors.EVENT_READ)
            while True:
                if not selector.select(self._wait(deadline, check_stop)):
                    continue
                with suppress(BlockingIOError):
                    if os.read(stdout.fileno(), 1):
                        raise FrameError("Unexpected data after close.")
                    break
        while self._process.poll() is None:
            with suppress(subprocess.TimeoutExpired):
                self._process.wait(timeout=self._wait(deadline, check_stop))
        if self._process.returncode != 0:
            raise FrameError("The worker did not close cleanly.")



class MiniLMEncoderSession(MiniLMSession):
    """Share one full pretrained encoder slot across training and read-only commands."""

    def __init__(self, data_dir: Path, run_id: str, *, training: bool = False, _transport: bool = True):
        if not _ENCODER_SLOT.acquire(blocking=False):
            raise _error("busy")
        self._slot_owned = True
        try:
            super().__init__(data_dir, run_id, training=training, _transport=_transport)
        except BaseException:
            self._slot_owned = False
            _ENCODER_SLOT.release()
            raise

    def close(self) -> None:
        """Reap the full model and allow the next explicit MiniLM operation."""
        if self._slot_owned:
            self._slot_owned = False
            try:
                super().close()
            finally:
                _ENCODER_SLOT.release()


class MiniLMExportSession(MiniLMEncoderSession):
    """Reuse the same private workspace, lifecycle and slot across export executables."""

    def __init__(self, data_dir: Path, run_id: str):
        super().__init__(data_dir, run_id, _transport=False)

    def run_command(self, arguments: list[str], *, timeout: float, allowed=(0,)) -> bytes:
        """Run one trusted offline command with a bounded reply, deadline and cleanup."""
        if not self._lock.acquire(blocking=False):
            raise _error("busy")
        try:
            self.check_live()
            if self._closed:
                raise _error("stopping")
            with Folder.anchored(self.root) as directory, directory.open("command.stdout", "xb", permissions=0o600) as output:
                self._process = subprocess.Popen(arguments, cwd=self.root, env=_environment(self.root),
                                                 close_fds=True, start_new_session=True, stdin=subprocess.DEVNULL,
                                                 stdout=output, stderr=subprocess.DEVNULL)
                deadline = monotonic() + timeout
                try:
                    while self._process.poll() is None:
                        if os.fstat(output.fileno()).st_size > MAX_FRAME:
                            raise _error("protocol")
                        sleep(self._wait(deadline, self.check_live))
                    self._wait(deadline, self.check_live)
                    with directory.open("command.stdout", "rb") as reader:
                        if not os.path.samestat(os.fstat(output.fileno()), os.fstat(reader.fileno())):
                            raise _error("protocol")
                        raw = reader.read(MAX_FRAME + 1)
                    if len(raw) > MAX_FRAME:
                        raise _error("protocol")
                    if self._process.returncode not in allowed:
                        raise _error("worker")
                    return raw
                finally:
                    _reap(self._process)
                    self._process = None
                    directory.unlink("command.stdout")
        except OSError:
            raise _error("runtime") from None
        finally:
            self._lock.release()


def verify_local_setup(data_dir: Path, *, require_assets: bool = True) -> dict:
    """Verify the configured offline interpreter and, on request, every pinned asset."""
    if not _PROBE_SLOTS.acquire(blocking=False):
        raise _error("busy")
    try:
        with MiniLMSession(data_dir, "000000000000") as session:
            ready = session.exchange("ready", 0, {"require_assets": require_assets})
            session.exchange("close", 0)
    finally:
        _PROBE_SLOTS.release()
    if ready.keys() != {"runtime", "base"} or type(runtime := ready["runtime"]) is not dict:
        raise _error("protocol")
    if (runtime.keys() != {*PACKAGE_VERSIONS, "python"} or type(runtime["python"]) is not str
            or not re.fullmatch(r"3\.13\.[0-9]+", runtime["python"])
            or any(type(runtime[name]) is not str or runtime[name].split("+", 1)[0] != expected
                   for name, expected in PACKAGE_VERSIONS.items())):
        raise _error("runtime")
    base = ready["base"]
    if require_assets:
        if (type(base) is not dict or base.keys() != {"repository", "revision", "licence", "total_bytes", "sha256"}
                or (base["repository"], base["revision"], base["licence"], base["total_bytes"])
                != (REPOSITORY, REVISION, LICENCE, TOTAL_ASSET_BYTES)
                or type(base["total_bytes"]) is not int
                or type(hashes := base["sha256"]) is not dict or hashes.keys() != _ASSET_NAMES
                or any(type(digest) is not str or not _SHA256.fullmatch(digest) for digest in hashes.values())
                or hashes["model.safetensors"] != _WEIGHTS_SHA256):
            raise _error("assets")
    elif base is not None:
        raise _error("protocol")
    return {**ready, "base_id": _BASE if require_assets else None}
