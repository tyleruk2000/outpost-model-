"""Optional local Spark runtime and the checked v1 dataset file exchange."""

import hashlib
import json
import math
import os
import re
import select
import stat
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from modellab.config import REPO_ROOT
from modellab.datasets import spark_guardian
from modellab.downloads.safefs import BY_DESCRIPTOR, Folder
from modellab.errors import LabError

MIB = 1024**2
MAX_DOCUMENTS = 1000
MAX_DOCUMENT_BYTES = 4 * MIB
MAX_TEXT_BYTES = 16 * MIB
MAX_LINE_BYTES = 25 * MIB  # LF included
MAX_FILE_BYTES = 100 * MIB
MAX_RECEIPT_BYTES = 4096
SECONDS = 120.0
# The total apparent size of Spark staging, including both sides of the
# exchange. A local maximum input with heavy JSON escaping used about 192 MiB.
# This is a monitored ceiling, not a filesystem quota.
MAX_SPARK_BYTES = 384 * MIB
POLL_SECONDS = 0.1
ENGINE_VERSION = "4.1.4"
SOURCE_TYPES = ("sample", "text", "upload")
JAVA_HOME_VARIABLE = "MODELLAB_SPARK_JAVA_HOME"
_PROJECT = REPO_ROOT / "examples" / "data_tools" / "spark"
_LEASE = ".spark.lock"
_OWNERSHIP = ".spark-owner"
_SPARK_STAGING = re.compile(r"\.staging-[0-9a-f]{12}-spark-[0-9a-f]{8}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_RECEIPT_FIELDS = {
    "schema_version", "engine", "engine_version", "documents", "train_chars",
    "validation_chars", "source_sha256", "output_sha256", "elapsed_seconds",
}
_SETUP_HINT = "Ask the lab host to set up the optional Spark project and set MODELLAB_SPARK_JAVA_HOME to Java 21."
_SMALLER_HINT = "Use fewer or smaller documents, or choose Python to make the dataset."


@dataclass(frozen=True)
class Runtime:
    python: Path
    launcher: Path
    java_home: Path
    version: str = ENGINE_VERSION

    def args(self, job: Path) -> list[str]:
        return [str(self.python), "-I", str(self.launcher), "--input", str(job / "documents.jsonl"),
                "--output", str(job / "result")]


def _local_prefix(path: Path, limit: int) -> bytes:
    """Read bounded installation metadata and refuse special files without waiting."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError
        return stream.read(limit)


def configured_runtime() -> tuple[Runtime | None, str | None]:
    """Check the host's installation files, without executing or importing Spark."""
    if not (sys.platform in {"darwin", "linux"} and BY_DESCRIPTOR and hasattr(os, "waitid")
            and hasattr(os, "WNOWAIT") and hasattr(os, "killpg") and hasattr(select, "poll")):
        return None, "platform_unsupported"
    configured = os.environ.get(JAVA_HOME_VARIABLE)
    if not configured:
        return None, "not_configured"
    try:
        java_home = Path(configured)
        if not java_home.is_absolute():
            return None, "runtime_incomplete"
        java_home = java_home.resolve(strict=True)
        launcher = _PROJECT / "process.py"
        venv = _PROJECT / ".venv"
        python = venv / "bin" / "python"  # retain the venv entry path through exec
        java = java_home / "bin" / "java"
        packages = venv / "lib/python3.13/site-packages"
        jars = packages / "pyspark/jars"
        prerequisites = [launcher, packages / "pyspark/__init__.py", packages / "py4j/__init__.py",
                         *(jars / f"spark-{name}_2.13-{ENGINE_VERSION}.jar" for name in ("core", "sql", "launcher"))]
        if (not all(exe.is_file() and os.access(exe, os.X_OK) for exe in (python, java))
                or not all(path.is_file() and path.stat().st_size > 0 for path in prerequisites)):
            return None, "runtime_incomplete"
        metadata = _local_prefix(packages / f"pyspark-{ENGINE_VERSION}.dist-info/METADATA", 8192)
        release = _local_prefix(java_home / "release", 8192)
        if (re.search(rb"(?m)^Name: pyspark\r?$", metadata)
                and re.search(rb"(?m)^Version: " + re.escape(ENGINE_VERSION.encode()) + rb"\r?$", metadata)
                and re.search(rb'(?m)^JAVA_VERSION="21(?:[.+-][^"]*)?"\r?$', release)
                and _local_prefix(venv / "pyvenv.cfg", 8192)):
            return Runtime(python, launcher, java_home), None
    except (OSError, ValueError, RuntimeError):
        pass
    return None, "runtime_incomplete"


def processors() -> dict:
    runtime, reason = configured_runtime()
    return {
        "default": "python", "python": {"available": True},
        "spark": {
            "available": runtime is not None, "reason": reason, "source_types": list(SOURCE_TYPES),
            "limits": {
                "documents": MAX_DOCUMENTS, "document_utf8_bytes": MAX_DOCUMENT_BYTES,
                "total_utf8_bytes": MAX_TEXT_BYTES,
            },
        },
    }


def require_runtime() -> Runtime:
    runtime, _ = configured_runtime()
    if runtime is None:
        raise LabError("spark_unavailable", "The optional Spark runtime is unavailable.", _SETUP_HINT, status=503)
    return runtime


def input_limit() -> LabError:
    return LabError("spark_input_limit", "The cleaned dataset exceeds the local Spark input limits.", _SMALLER_HINT)


def invalid_input() -> LabError:
    return LabError("spark_invalid_input", "A cleaned document cannot be represented as Spark input.",
                    "Use text without NUL characters or invalid Unicode, or choose Python.")


def _utf8(text: str) -> bytes:
    if not isinstance(text, str) or "\0" in text:
        raise ValueError
    return text.encode("utf-8", errors="strict")


def _json_line(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


class InputWriter:
    """Write only cleaned text and ordinal. Keep expected hashes out of Spark's input."""

    def __init__(self, path: Path):
        self.path = path
        self.digest = hashlib.sha256()
        self.documents: list[dict] = []
        self.text_bytes = self.serialized_bytes = 0

    def __enter__(self):
        self.stream = self.path.open("xb")
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def add(self, text: str) -> None:
        try:
            encoded = _utf8(text)
        except ValueError:
            raise invalid_input() from None
        if (len(self.documents) >= MAX_DOCUMENTS or len(encoded) > MAX_DOCUMENT_BYTES
                or self.text_bytes + len(encoded) > MAX_TEXT_BYTES):
            raise input_limit()
        line = _json_line({"ordinal": len(self.documents), "text": text})
        if len(line) > MAX_LINE_BYTES or self.serialized_bytes + len(line) > MAX_FILE_BYTES:
            raise input_limit()
        self.stream.write(line)
        self.digest.update(line)
        self.serialized_bytes += len(line)
        self.text_bytes += len(encoded)
        self.documents.append({"utf8_sha256": hashlib.sha256(encoded).hexdigest(), "chars": len(text)})

    def metadata(self) -> dict:
        return {"source_sha256": self.digest.hexdigest(), "serialized_bytes": self.serialized_bytes,
                "documents": self.documents}


def _unique_object(pairs) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _nonstandard_constant(_value):
    raise ValueError


def _json(raw: bytes) -> dict:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_nonstandard_constant)
    if not isinstance(value, dict):
        raise ValueError
    return value


def _identity(node: os.stat_result) -> tuple:
    return node.st_dev, node.st_ino, node.st_mode, node.st_nlink, node.st_size, node.st_mtime_ns, node.st_ctime_ns


@contextmanager
def _checked_file(folder: Folder, name: str, limit: int):
    with folder.open(name, "rb") as stream:
        before = os.fstat(stream.fileno())
        if before.st_size > limit:
            raise ValueError
        yield stream, before.st_size
        named = folder.lstat(name)
        if (named is None or _identity(before) != _identity(named)
                or _identity(before) != _identity(os.fstat(stream.fileno()))):
            raise ValueError


def _receipt(folder: Folder, source: dict, version: str) -> dict:
    with _checked_file(folder, "receipt.json", MAX_RECEIPT_BYTES) as (stream, size):
        raw = stream.read(MAX_RECEIPT_BYTES + 1)
        if len(raw) != size:
            raise ValueError
        receipt = _json(raw)
    if (receipt.keys() != _RECEIPT_FIELDS or type(receipt["schema_version"]) is not int
            or receipt["schema_version"] != 1 or receipt["engine"] != "spark" or receipt["engine_version"] != version):
        raise ValueError
    for name in ("documents", "train_chars", "validation_chars"):
        if type(receipt[name]) is not int or receipt[name] < 0:
            raise ValueError
    for name in ("source_sha256", "output_sha256"):
        if not isinstance(receipt[name], str) or not _DIGEST.fullmatch(receipt[name]):
            raise ValueError
    elapsed = receipt["elapsed_seconds"]
    if (type(elapsed) not in (int, float) or not 0 <= elapsed <= SECONDS or not math.isfinite(elapsed)
            or receipt["source_sha256"] != source["source_sha256"]
            or receipt["documents"] != len(source["documents"])):
        raise ValueError
    return receipt


def _read_splits(folder: Folder, expected: list[dict], receipt: dict) -> list[tuple[str, str]]:
    from modellab.datasets.store import VALIDATION_FRACTION

    verified = []
    digest = hashlib.sha256()
    serialized = text_bytes = train_chars = validation_chars = 0
    with _checked_file(folder, "splits.jsonl", MAX_FILE_BYTES) as (stream, size):
        while raw := stream.readline(min(MAX_LINE_BYTES, MAX_FILE_BYTES - serialized) + 1):
            ordinal = len(verified)
            serialized += len(raw)
            if (ordinal >= len(expected) or len(raw) > MAX_LINE_BYTES or serialized > MAX_FILE_BYTES
                    or not raw.endswith(b"\n")):
                raise ValueError
            row = _json(raw)
            if row.keys() != {"ordinal", "train", "validation"} or type(row["ordinal"]) is not int or row["ordinal"] != ordinal:
                raise ValueError
            train, validation = row["train"], row["validation"]
            train_bytes, validation_bytes = _utf8(train), _utf8(validation)
            document_bytes = len(train_bytes) + len(validation_bytes)
            text_bytes += document_bytes
            document = expected[ordinal]
            chars = document["chars"]
            cut = chars - int(chars * VALIDATION_FRACTION)
            if (document_bytes > MAX_DOCUMENT_BYTES or text_bytes > MAX_TEXT_BYTES or len(train) != cut
                    or len(validation) != chars - cut or _json_line(row) != raw):
                raise ValueError
            document_digest = hashlib.sha256(train_bytes)
            document_digest.update(validation_bytes)
            if document_digest.hexdigest() != document["utf8_sha256"]:
                raise ValueError
            digest.update(raw)
            verified.append((train, validation))
            train_chars += len(train)
            validation_chars += len(validation)
        if serialized != size:
            raise ValueError
    if (len(verified) != len(expected) or digest.hexdigest() != receipt["output_sha256"]
            or train_chars != receipt["train_chars"] or validation_chars != receipt["validation_chars"]):
        raise ValueError
    return verified


def read_result(path: Path, source: dict, *, engine_version: str) -> tuple[list[tuple[str, str]], dict]:
    """Check both files and retain only validated split strings and typed evidence."""
    try:
        if not 0 < len(source["documents"]) <= MAX_DOCUMENTS:
            raise ValueError
        with Folder.registered(path.parent.parent) as attempt, attempt.folder(path.parent.name) as job:
            job_before = _identity(job.stat())
            with job.folder(path.name) as result:
                before = _identity(result.stat())
                with result.scan() as entries:
                    if {entry.name for entry in islice(entries, 3)} != {"splits.jsonl", "receipt.json"}:
                        raise ValueError
                receipt = _receipt(result, source, engine_version)
                verified = _read_splits(result, source["documents"], receipt)
                named, job_named = job.lstat(path.name), attempt.lstat(path.parent.name)
                if (named is None or before != _identity(named) or before != _identity(result.stat())
                        or job_named is None or job_before != _identity(job_named)):
                    raise ValueError
        return verified, receipt
    except (OSError, ValueError, OverflowError, RecursionError):
        raise LabError("spark_invalid_result", "Spark returned an invalid or incomplete dataset result.",
                       "Retry with the configured local Spark runtime, or choose Python.") from None


def is_staging(name: str) -> bool:
    return _SPARK_STAGING.fullmatch(name) is not None


def _mark_unsettled(root: Folder) -> None:
    if root.lstat(spark_guardian.ACTIVE_MARKER) is None:
        with suppress(FileExistsError), root.open(spark_guardian.ACTIVE_MARKER, "xb", permissions=0o600):
            pass


def _fenced() -> LabError:
    return LabError("spark_failed", "The previous Spark worker's shutdown could not be verified.",
                    "Ask the lab host to inspect the previous Spark attempt before making another one.")


def _attempt_changed() -> LabError:
    return LabError("spark_failed", "The private Spark working directory changed.",
                    "Retry the dataset after the lab host checks its data folder.")


def _same_entry(parent: Folder, name: str, expected: os.stat_result) -> bool:
    found = parent.lstat(name)
    return found is not None and os.path.samestat(found, expected)


def _claim(node: os.stat_result) -> bytes:
    return f"{node.st_dev}:{node.st_ino}\n".encode()


def _retire_attempt(parent: Folder, name: str, directory: Folder, *, empty_only: bool = False) -> None:
    """Claim a name before deleting, then use only the already opened directory."""
    identity = directory.stat()
    if not _same_entry(parent, name, identity):
        return
    retired = f".spark-retired-{uuid.uuid4().hex}"
    try:
        parent.rename_exclusive(name, parent, retired)
    except FileNotFoundError:
        return
    if not _same_entry(parent, retired, identity):
        # If the original name has since been taken, preserve both entries.
        with suppress(OSError):
            parent.rename_exclusive(retired, parent, name)
        return
    if not empty_only:
        for child in directory.names():
            directory.remove_folder(child)
    if _same_entry(parent, retired, identity):
        parent.rmdir_opened(retired, directory)


@dataclass(frozen=True)
class Lease:
    root: Folder
    descriptor: int

    def check(self) -> None:
        try:
            visible = self.root.path.lstat()
        except OSError:
            raise _attempt_changed() from None
        if not os.path.samestat(visible, self.root.stat()):
            raise _attempt_changed()


@dataclass(frozen=True)
class Attempt:
    lease: Lease
    name: str
    directory: Folder
    job: Folder

    @property
    def path(self) -> Path:
        return self.lease.root.path / self.name

    @property
    def job_path(self) -> Path:
        return self.path / "spark"

    def check(self) -> None:
        self.lease.check()
        if (not _same_entry(self.lease.root, self.name, self.directory.stat())
                or not _same_entry(self.directory, "spark", self.job.stat())):
            raise _attempt_changed()


@contextmanager
def _private_parent(root: Folder):
    """Prepare the attempt behind a private parent before giving it a public name."""
    name = f".spark-new-{uuid.uuid4().hex}"
    root.mkdir(name)
    seen = root.lstat(name)
    with root.folder(name) as parent:
        identity = parent.stat()
        if (seen is None or not os.path.samestat(seen, identity)
                or stat.S_IMODE(identity.st_mode) != 0o700 or parent.names()):
            raise _attempt_changed()
        try:
            yield parent
        finally:
            # An unclaimed child or any other contents must be left in place.
            with suppress(OSError):
                if not parent.names():
                    _retire_attempt(root, name, parent, empty_only=True)


@contextmanager
def create_attempt(lock: Lease, name: str):
    """Make an owned attempt while the caller holds the exclusive lease."""
    lock.check()
    root = lock.root
    pending = "attempt"
    with _private_parent(root) as parent:
        parent.mkdir(pending)
        with parent.folder(pending) as directory:
            identity = directory.stat()
            if stat.S_IMODE(identity.st_mode) != 0o700 or directory.names():
                raise _attempt_changed()
            with directory.open(_OWNERSHIP, "xb", permissions=0o600) as record:
                record.write(_claim(identity))
                record.flush()
                os.fsync(record.fileno())
            directory.fsync(strict=True)
            owner, entry = parent, pending
            try:
                directory.mkdir("spark")
                with directory.folder("spark") as job:
                    if not _same_entry(parent, pending, identity):
                        raise _attempt_changed()
                    parent.rename_exclusive(pending, root, name)
                    owner, entry = root, name
                    attempt = Attempt(lock, name, directory, job)
                    attempt.check()
                    yield attempt
            finally:
                # Cleanup is authorised only after storing the claim. An unresolved
                # guardian keeps its claimed attempt private.
                with suppress(OSError):
                    if root.lstat(spark_guardian.ACTIVE_MARKER) is None:
                        _retire_attempt(owner, entry, directory)


@contextmanager
def lease(datasets: Path, stopped, *, wait: bool = True):
    """Hold one restart-safe exclusive lease. Only closing all copies releases it."""
    import fcntl

    with Folder.registered(datasets.parent.resolve() / datasets.name) as folder:
        with folder.open(_LEASE, "ab", permissions=0o600) as anchor:
            descriptor = anchor.fileno()
            if stat.S_IMODE(os.fstat(descriptor).st_mode) != 0o600:
                raise _fenced()
            while not stopped():
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if wait:
                        time.sleep(POLL_SECONDS)
                        continue
                else:
                    if not stopped():
                        linked = folder.lstat(_LEASE)
                        if linked is None or _identity(linked) != _identity(os.fstat(descriptor)):
                            raise _fenced()
                        yield Lease(folder, descriptor)
                        return
                break
            yield None


def sweep(lock: Lease) -> bool:
    """Only while leased, remove settled Spark staging and retain unresolved jobs."""
    lock.check()
    root = lock.root
    if root.lstat(spark_guardian.ACTIVE_MARKER) is not None:
        return False
    for name in root.names():
        if not is_staging(name):
            continue
        node = root.lstat(name)
        if node is None or not stat.S_ISDIR(node.st_mode):
            continue
        try:
            with root.folder(name) as directory:
                if not os.path.samestat(node, directory.stat()):
                    continue
                with _checked_file(directory, _OWNERSHIP, 64) as (claim, size):
                    raw = claim.read(65)
                if len(raw) == size and raw == _claim(node):
                    _retire_attempt(root, name, directory)
        except (OSError, ValueError):
            continue  # Missing or ambiguous ownership is preserved.
    return True


def check_previous_attempts(lock: Lease) -> None:
    if not sweep(lock):
        raise _fenced()


def _spark_size(folder: Folder, budget: int) -> int:
    """Account for files by descriptor, stopping before traversing beyond the budget."""
    used = 0
    with folder.scan() as entries:
        for entry in entries:
            node = folder.lstat(entry.name)
            if node is None:
                continue
            if stat.S_ISREG(node.st_mode):
                used += node.st_size
            elif stat.S_ISDIR(node.st_mode):
                try:
                    with folder.folder(entry.name) as child:
                        used += _spark_size(child, budget - used)
                except FileNotFoundError:
                    continue  # Spark is still creating and retiring scratch
            if used > budget:
                break
    return used


def _check_output_sizes(folder: Folder) -> None:
    node = folder.lstat("result")
    if node is None:
        return
    with folder.folder("result") as result:
        for name, limit in (("splits.jsonl", MAX_FILE_BYTES), ("receipt.json", MAX_RECEIPT_BYTES)):
            size = result.size(name)
            if size is not None and size > limit:
                raise LabError("spark_invalid_result", "Spark exceeded the dataset result file limits.",
                               "Retry with the configured local Spark runtime, or choose Python.")


def _monitor_disk(job: Path) -> None:
    try:
        with Folder.registered(job) as folder:
            _check_output_sizes(folder)
            if _spark_size(folder, MAX_SPARK_BYTES) > MAX_SPARK_BYTES:
                raise LabError("spark_failed", "Spark exceeded the local working file budget.", _SMALLER_HINT)
    except (OSError, RecursionError):
        raise LabError("spark_invalid_result", "Spark returned an unsafe dataset result location.",
                       "Retry with the configured local Spark runtime, or choose Python.") from None


def _worker_failed() -> LabError:
    return LabError("spark_failed", "Local Spark processing failed.", _SETUP_HINT)


def run(attempt: Attempt, runtime: Runtime, stopped, check_space, *, report=None) -> None:
    """The owner closes its pipe and waits for a positive guardian settlement status."""
    if stopped():
        return
    attempt.check()
    job = attempt.job_path
    # The guardian cannot reopen a displaced attempt or retire another root's fence.
    root = attempt.lease.root
    descriptor = attempt.lease.descriptor
    root_fd, attempt_fd = root._fd, attempt.directory._fd
    read_end, control = os.pipe()
    try:
        try:
            monitor = subprocess.Popen(
                [os.path.abspath(sys.executable), "-I", str(Path(spark_guardian.__file__).resolve()),
                 str(read_end), str(descriptor), str(root_fd), str(attempt_fd), str(SECONDS), str(job), *runtime.args(job)],
                cwd=job, env={"PATH": "/usr/bin:/bin", JAVA_HOME_VARIABLE: str(runtime.java_home),
                              "HOME": str(job), "TMPDIR": str(job)},
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True, pass_fds=(read_end, descriptor, root_fd, attempt_fd),
            )
        except OSError:
            raise _worker_failed() from None
        finally:
            os.close(read_end)

        child = report.attach(monitor.pid, may_spawn=True) if report is not None else None
        try:
            while not stopped() and monitor.poll() is None:
                if report is not None:
                    report.sample()
                check_space()
                attempt.check()
                _monitor_disk(job)
                time.sleep(POLL_SECONDS)
        finally:
            if child is not None:
                report.sample(force=True)
            os.close(control)
            control = None
            outcome = monitor.wait()
            if child is not None:
                report.detach(child)
            if outcome not in spark_guardian.SETTLED:
                # No trusted proof from the monitor. Retain a durable fence even if
                # the guardian exited before it could write its own marker.
                _mark_unsettled(root)
                raise _fenced()
        if stopped():
            return
        if outcome == spark_guardian.TIMEOUT:
            raise LabError("spark_timeout", "Local Spark processing exceeded its time limit.", _SMALLER_HINT)
        if outcome != spark_guardian.SUCCESS:
            require_runtime()  # detect a locally removed installation after launch
            raise _worker_failed()
        attempt.check()
        _monitor_disk(job)
    finally:
        if control is not None:
            os.close(control)
