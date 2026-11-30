"""Private on-disk evidence and the single worker's turn lifecycle.

The host may read atomic manifests while a worker writes. Recovery and deletion
belong to the controller after it has excluded a running worker.
"""
import copy
import errno
import json
import os
import re
import shutil
import stat
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path

FREE_RESERVE_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 256 * 1024 * 1024
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}\Z")
DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _id(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("Invalid capture identifier.")
    return value


def _now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _directory(name, parent=None):
    fd = os.open(name, DIRECTORY, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _file(directory, name, create=False):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL if create else os.O_RDONLY
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=directory)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise ValueError("Expected a private regular capture file.")
    return os.fdopen(fd, "wb" if create else "rb")


def read_metadata(directory, name, limit):
    """Read one bounded atomic snapshot by basename relative to its open directory."""
    if not name or name in (".", "..") or "/" in name:
        raise ValueError("Expected a recorder metadata basename.")
    for _ in range(4):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            with os.fdopen(fd, "rb", closefd=False) as source:
                info = os.fstat(fd)
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 0:
                    # A writer replaced this inode between open and validation.
                    # Close it without reading, then validate the newly published file.
                    continue
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
                    raise ValueError("Expected a bounded private recorder metadata file.")
                data = source.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("The recorder metadata exceeds its size limit.")
                return data
        finally:
            os.close(fd)
    raise ValueError("The recorder metadata changed repeatedly while opening it.")


class _ManifestLimit(ValueError):
    """The manifest cannot fit while keeping room to settle admitted work."""


class _Published(OSError):
    """The new manifest is visible, but its directory sync did not finish."""


class CaptureLimit(OSError):
    """A recorder resource limit the caller can safely report."""


def _room(directory, amount=0):
    space = os.fstatvfs(directory)
    if space.f_bavail * space.f_frsize < FREE_RESERVE_BYTES + amount:
        raise CaptureLimit("Insufficient free space to record this exchange.")


class CaptureStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _directory(self.root):
            pass

    @contextmanager
    def directory(self, session_id):
        with _directory(self.root) as parent, _directory(_id(session_id), parent) as fd:
            yield fd

    def create(self, session_id, metadata):
        key = _id(session_id)
        if not all(isinstance(metadata.get(k), str) and metadata[k].strip()
                   for k in ("model", "source_revision")):
            raise ValueError("A selected model and Outpost source revision are required.")
        record = {"schema_version": 1, "id": key, "created_at": _now(),
                  "metadata": copy.deepcopy(metadata), "state": "idle",
                  "active_turn_id": None, "turns": [], "exchanges": []}
        with _directory(self.root) as parent:
            _room(parent)
            # Build in a hidden, private directory. Readers only see the final
            # name after its first complete manifest exists.
            stage = ".creating-" + uuid.uuid4().hex
            os.mkdir(stage, 0o700, dir_fd=parent)
            published = False
            try:
                with _directory(stage, parent) as directory:
                    self._save_at(directory, record)
                try:
                    os.stat(key, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    raise FileExistsError(key)
                try:
                    os.rename(stage, key, src_dir_fd=parent, dst_dir_fd=parent)
                except OSError as exc:
                    # A concurrent creator can only have published a non-empty directory.
                    if exc.errno in (errno.ENOTEMPTY, errno.EEXIST):
                        raise FileExistsError(key) from exc
                    raise
                published = True
                os.fsync(parent)
            finally:
                if not published:
                    shutil.rmtree(stage, dir_fd=parent)
        return CaptureSession(self, key)

    def _save(self, record):
        with self.directory(record["id"]) as directory:
            self._save_at(directory, record)

    def _save_at(self, directory, record):
        data = json.dumps(record, ensure_ascii=True, allow_nan=False,
                          separators=(",", ":")).encode("ascii")
        # A turn must always fit a final timestamp and a missing-result reason.
        # Each live exchange can add five counts, four timings, observed times,
        # an error and a 256-character stop reason (up to 3072 JSON bytes).
        pending = sum(e["state"] == "recording" for e in record["exchanges"])
        headroom = 4096 * pending + (256 if record["active_turn_id"] else 0)
        if len(data) + headroom > MAX_MANIFEST_BYTES:
            raise _ManifestLimit("The session manifest has reached its size limit.")
        temp = "." + uuid.uuid4().hex
        with _file(directory, temp, create=True) as f:
            try:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                os.replace(temp, "manifest.json", src_dir_fd=directory, dst_dir_fd=directory)
                try:
                    os.fsync(directory)
                except OSError as exc:
                    raise _Published("The published manifest directory could not be synced.") from exc
            finally:
                try:
                    os.unlink(temp, dir_fd=directory)
                except FileNotFoundError:
                    pass

    def get(self, session_id):
        with self.directory(session_id) as directory:
            data = read_metadata(directory, "manifest.json", MAX_MANIFEST_BYTES)
        record = json.loads(data)
        if record["id"] != session_id or record["schema_version"] != 1:
            raise ValueError("Invalid session manifest identity or format.")
        return record

    def _keys(self):
        with _directory(self.root) as parent, os.scandir(parent) as entries:
            return sorted(e.name for e in entries
                          if ID.fullmatch(e.name) and e.is_dir(follow_symlinks=False))

    def list(self):
        summaries = []
        for key in self._keys():
            r = self.get(key)
            r["turn_count"] = len(r.pop("turns"))
            r["exchange_count"] = len(r.pop("exchanges"))
            summaries.append(r)
        return summaries

    def delete(self, session_id):
        r = self.get(session_id)
        if r["active_turn_id"] or any(e["state"] == "recording" for e in r["exchanges"]):
            raise ValueError("Stop the session and settle its captures before deletion.")
        with _directory(self.root) as parent:
            shutil.rmtree(_id(session_id), dir_fd=parent)
            os.fsync(parent)

    def recover(self, session_id=None):
        """Recover only after the caller excludes every writer in the selected scope."""
        keys = self._keys() if session_id is None else [_id(session_id)]
        for key in keys:
            r = self.get(key)
            changed = r["active_turn_id"] is not None
            for turn in r["turns"]:
                if turn["state"] == "recording":
                    turn.update(state="interrupted", finished_at=_now())
                    changed = True
            for e in r["exchanges"]:
                if e["state"] == "recording":
                    count = 0
                    with self.directory(r["id"]) as directory:
                        name = _id(e["id"]) + ".response"
                        try:
                            with _file(directory, name) as f:
                                count = os.fstat(f.fileno()).st_size
                        except FileNotFoundError:
                            pass
                    e.update(state="interrupted", response_bytes=count,
                             error="The recorder stopped before the exchange finished.")
                    changed = True
            if changed:
                r.update(state="interrupted", active_turn_id=None)
                self._save(r)

    def open_body(self, session_id, exchange_id, kind):
        """Return an open binary reader. The caller owns and closes the file."""
        if kind not in ("request", "response"):
            raise ValueError("Unknown capture body kind.")
        with self.directory(session_id) as directory:
            return _file(directory, _id(exchange_id) + "." + kind)


class CaptureSession:
    """One live controller per worker. Captured request IDs never change owner."""
    def __init__(self, store, session_id):
        self.store = store
        self.id = _id(session_id)
        self._record = store.get(session_id)
        self._lock = threading.RLock()
        self._connections = {}
        self._capture_errors = set()

    @property
    def model(self):
        return self._record["metadata"]["model"]

    def status(self):
        with self._lock:
            return copy.deepcopy(self._record)

    def _commit(self, update):
        # Keep readers and the worker on the same side of the atomic rename.
        with self._lock:
            new = copy.deepcopy(self._record)
            update(new)
            try:
                self.store._save(new)
            except _Published:
                self._record = new
                raise
            self._record = new

    def begin(self, turn_id, question):
        _id(turn_id)
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A question is required.")
        with self._lock, self.store.directory(self.id) as directory:
            if self._record["active_turn_id"] or self._connections:
                raise ValueError("Wait for pending requests and the active turn to finish.")
            if any(t["id"] == turn_id for t in self._record["turns"]):
                raise ValueError("This turn identifier already exists.")
            _room(directory)
            def start(r):
                r.update(active_turn_id=turn_id, state="recording")
                r["turns"].append({"id": turn_id, "question": question, "started_at": _now(),
                                   "finished_at": None, "state": "recording", "outpost_result": None})
            self._commit(start)
            return self.status()

    def _active(self, turn_id):
        if not turn_id or self._record["active_turn_id"] != turn_id:
            raise ValueError("This turn is not active.")

    def finish(self, turn_id, outcome, outpost_result=None):
        if outcome not in ("complete", "failed", "cancelled", "partial", "interrupted"):
            raise ValueError("Unknown turn outcome.")
        with self._lock:
            self._active(turn_id)
            if any(owner == turn_id for owner in self._connections.values()):
                raise ValueError("Wait for the active exchange to finish.")
            if self._record["turns"][-1]["state"] == "cancelled":
                outcome = "cancelled"
            elif outcome == "complete" and (
                turn_id in self._capture_errors or any(
                    e["turn_id"] == turn_id and e["state"] in ("partial", "interrupted")
                    for e in self._record["exchanges"]
                )
            ):
                outcome = "partial"
            def done(r):
                r.update(state="idle", active_turn_id=None)
                r["turns"][-1].update(state=outcome, finished_at=_now(),
                                      outpost_result=copy.deepcopy(outpost_result))
            try:
                self._commit(done)
            except _ManifestLimit:
                # Preserve the capture and release its reservation even when the
                # separately supplied final Outpost message cannot be stored.
                if outpost_result is None:
                    raise
                outpost_result = None
                if outcome == "complete":
                    outcome = "partial"
                def missing_result(r):
                    done(r)
                    r["turns"][-1]["result_error"] = "The final Outpost result exceeded the manifest limit."
                self._commit(missing_result)
            self._capture_errors.discard(turn_id)
            return self.status()

    def cancel(self, turn_id):
        with self._lock:
            self._active(turn_id)
            try:
                self._commit(lambda r: r["turns"][-1].update(state="cancelled"))
            finally:
                for conn, owner in self._connections.items():
                    if owner == turn_id:
                        conn.stop("cancelled")
            return self.status()

    def attach(self, connection):
        with self._lock:
            owner = self._record["active_turn_id"]
            if owner and self._record["turns"][-1]["state"] == "cancelled":
                raise ValueError("The turn has been cancelled.")
            self._connections[connection] = owner

    def classify(self, connection, method):
        with self._lock:
            if method == "GET":
                self._connections[connection] = None
            return self._connections[connection]

    def detach(self, connection):
        with self._lock:
            self._connections.pop(connection, None)

    def capture_error(self, owner):
        with self._lock:
            if owner is not None:
                self._capture_errors.add(owner)

    def start_exchange(self, connection, method, path, body):
        with self._lock, self.store.directory(self.id) as directory:
            owner = self._connections[connection] if method == "POST" else None
            _room(directory, len(body))
            key = uuid.uuid4().hex
            record = {"id": key, "turn_id": owner, "phase": "turn" if owner else "setup",
                      "method": method, "path": path, "created_at": _now(),
                      "protocol": "native" if path.startswith("/api/") else "compatibility",
                      "request_file": key + ".request", "response_file": key + ".response",
                      "request_bytes": len(body), "response_bytes": 0, "state": "recording",
                      "status": None, "first_byte_ms": None, "elapsed_ms": None,
                      "error": None, "usage": {}, "backend_timings_ns": {}, "stop_reason": None}
            with ExitStack() as rollback:
                with _file(directory, record["request_file"], create=True) as request:
                    rollback.callback(os.unlink, record["request_file"], dir_fd=directory)
                    request.write(body)
                    request.flush()
                    os.fsync(request.fileno())
                response = _file(directory, record["response_file"], create=True)
                rollback.callback(os.unlink, record["response_file"], dir_fd=directory)
                rollback.callback(response.close)
                try:
                    self._commit(lambda r: r["exchanges"].append(record))
                except _Published:
                    # The visible manifest already references both files. Stop
                    # before forwarding and keep the files even if sync stays down.
                    rollback.pop_all()
                    response.close()
                    self.update_exchange(key, {"state": "failed",
                                               "error": "Could not confirm durable request capture."})
                    raise
                rollback.pop_all()
            return Exchange(self, record, response)

    def update_exchange(self, key, values):
        def change(r):
            next(e for e in r["exchanges"] if e["id"] == key).update(values)
        self._commit(change)


class Exchange:
    def __init__(self, session, record, response):
        self.session = session
        self.id = record["id"]
        self.response = response
        self.started = time.monotonic()
        self.first_byte_ms = None
        self.response_bytes = 0

    def headers(self, status):
        self.session.update_exchange(self.id, {"status": status})

    def write(self, data):
        if self.first_byte_ms is None:
            self.first_byte_ms = (time.monotonic() - self.started) * 1000
        if self.response_bytes + len(data) > MAX_RESPONSE_BYTES:
            raise CaptureLimit("The recorded response reached its byte limit.")
        _room(self.response.fileno(), len(data))
        self.response.write(data)
        self.response.flush()
        self.response_bytes += len(data)

    def finish(self, state, error, summary):
        try:
            os.fsync(self.response.fileno())
        finally:
            self.response.close()
        self.session.update_exchange(self.id, {
            **summary, "state": state, "error": error, "response_bytes": self.response_bytes,
            "first_byte_ms": self.first_byte_ms, "elapsed_ms": (time.monotonic() - self.started) * 1000,
        })
