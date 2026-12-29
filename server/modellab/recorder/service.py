"""Coordinate real Outpost messages with one isolated recorder and durable local evidence."""
import copy
import fcntl
import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.knowledge.ollama_transport import whole_characters
from .capture import CaptureStore, FREE_RESERVE_BYTES, ID, MAX_MANIFEST_BYTES, read_metadata
from . import model_assets
from .runtime import DockerRuntime, RuntimeFailure, capture_pair_observed
from .worker import LIMIT, encode

POLL_SECONDS = 0.3
TURN_SECONDS = 20 * 60
IMPORT_SECONDS = 120
DRAIN_SECONDS = 10
RECONCILE_SECONDS = 5
# One bounded Outpost response plus the host observation envelope.
RESULT_LIMIT = LIMIT + 4096
SHUTDOWN_SECONDS = 3
TITLES = {"model_assets": "Download Qwen3 and Ollama", "prepare": "Prepare recorder images", "start": "Start isolated Outpost",
          "check": "Check recorder isolation", "turn": "Record an Outpost reply",
          "import": "Import text into isolated Outpost", "stop": "Stop isolated Outpost"}
# ECMAScript String.trim(), applied by the pinned Outpost send route.
JS_WHITESPACE = "\t\n\v\f\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
TERMINAL = {"complete", "cut-short", "nothing-found", "failed", "stopped"}


def _now():
    return datetime.now(UTC).isoformat()


def _problem(message, code="recorder_busy", status=409):
    return LabError(code, message, status=status)


def _identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise _problem("The recorder identifier is invalid.", "recorder_id", 422)
    return value


def _regular_file(info, limit):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("Expected a bounded private recorder file.")


def _detail(value, cid=None, use_library=None):
    actual = _identifier(value["conversation"]["id"])
    if cid is not None and actual != cid:
        raise ValueError("Outpost returned another conversation.")
    if use_library is not None and value["conversation"].get("useLibrary") is not use_library:
        raise ValueError("Outpost did not apply the requested library setting.")
    if not isinstance(value["messages"], list):
        raise ValueError("Outpost did not return its saved messages.")
    return actual, value["messages"]


def _new_reply(rows, previous, text):
    """Accept one appended user/assistant pair, even if the send response was lost."""
    if rows[:len(previous)] != previous:
        raise ValueError("The saved conversation history changed before this reply.")
    added = rows[len(previous):]
    if (len(added) != 2 or added[0].get("role") != "user" or added[0].get("text") != text.strip(JS_WHITESPACE)
            or added[1].get("role") != "assistant"):
        raise ValueError("Outpost did not confirm exactly one new reply to this question.")
    aid = _identifier(added[1]["id"])
    prior_ids = {row["id"] for row in previous}
    if aid in prior_ids or added[0]["id"] in prior_ids or aid == added[0]["id"]:
        raise ValueError("Outpost reused a saved message identifier.")
    return added[1]


class _ExportWriter:
    """Keep ZIP members and ZIP bookkeeping within the same temporary-file budget."""
    def __init__(self, target, root):
        self.target = target
        self.root = root
        self.limit = shutil.disk_usage(root).free - FREE_RESERVE_BYTES
        self.extent = 0

    def check(self, size):
        end = self.target.tell() + size
        growth = max(0, end - self.extent)
        if growth and (end > self.limit or shutil.disk_usage(self.root).free < FREE_RESERVE_BYTES + growth):
            raise OSError("There is insufficient space for this temporary export.")

    def member(self, archive, name, data):
        self.check(len(data))
        archive.writestr(name, data)

    def write(self, data):
        # ZipFile also emits headers and a final directory. Its header rewrites
        # can seek backwards and need no extra free space.
        self.check(len(data))
        count = self.target.write(data)
        if count != len(data):
            raise OSError("The temporary recorder export could not be fully written.")
        self.extent = max(self.extent, self.target.tell())
        return count

    def tell(self):
        return self.target.tell()

    def seek(self, offset, whence=0):
        return self.target.seek(offset, whence)

    def flush(self):
        self.target.flush()


class RecorderService:
    def __init__(self, data_dir, bus):
        self.data_dir, self.bus = Path(data_dir), bus
        self._host = catalogue_owner.current()
        self.runtime = DockerRuntime(self.data_dir / "recorder", capture_root=self.data_dir / "captures")
        self._lock = threading.RLock()
        self._owner = None
        self._thread = None
        self._closing = False
        self._exporting = None
        self._cancel = threading.Event()
        self._accept_cancel = False
        self._clear()

    def _clear(self):
        self.handle = None
        self.operation = None
        self.isolation = None
        self.cleanup_error = None

    @property
    def store(self):
        return CaptureStore(self.runtime.capture_root)

    def _own(self):
        # The runtime lock covers a command. This lock covers the host application's
        # lifetime, so a second app cannot interpret its live peer as a crashed one.
        if self._owner is None:
            fd = os.open(self.data_dir, os.O_DIRECTORY | os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                os.close(fd)
                raise _problem("Another Model lab process owns the recorder data folder.") from None
            self._owner = fd

    def _release(self):
        if self._owner is not None:
            os.close(self._owner)
            self._owner = None

    def startup(self):
        with self._lock:
            try:
                self._own()
                self._separate_paths()
                if self.runtime.state.exists() or self.runtime.capture_root.exists():
                    self.runtime.recover()
            except Exception as error:
                self.cleanup_error = str(error)

    def _separate_paths(self):
        self.protect_paths((self.runtime.state, self.runtime.capture_root))

    def protect_paths(self, targets):
        """Check every actual write/delete target before touching any of them."""
        resolved = [path.resolve() for path in targets]
        for original in (self.runtime.source.resolve(), self.runtime.model_root.resolve()):
            for owned in resolved:
                if owned.is_relative_to(original) or original.is_relative_to(owned):
                    raise _problem("The selected lab data paths overlap the Outpost source or the Ollama model store.")

    def _lease(self):
        return any(os.path.lexists(self.runtime.state / name) for name in ("active.json", "model-preparation.json"))

    @property
    def task_running(self) -> bool:
        """Whether the board has a Recorder task, without reading its private details."""
        with self._lock:
            return self.operation is not None and self.operation["state"] == "running"

    @property
    def activity_busy(self) -> bool:
        """Sample Recorder work without acquiring ownership, recovering or reading captures."""
        with self._lock:
            if (self._owner is None or self.handle or self.cleanup_error or self._lease() or self._exporting
                    or self._thread is not None and self._thread.is_alive()):
                return True
            return not capture_pair_observed(self.runtime.state, self.runtime.capture_root)

    def reset_busy(self):
        with self._lock:
            self._own()
            self._separate_paths()
            if (self.handle or self.cleanup_error or self._lease() or self._exporting or
                    self._thread is not None and self._thread.is_alive()):
                return True
            # A journal-free legacy reservation has no proved writer exclusion.
            if self.runtime.capture_root.exists():
                self._check_pairing()
                try:
                    store = self.store
                    return any(self._unsettled(store.get(row["id"])) for row in store.list())
                except (OSError, ValueError, KeyError) as error:
                    raise _problem("The saved recorder inventory could not be verified before reset.") from error
            return False

    def _check_pairing(self):
        # A separately configured runtime might have claimed this capture root
        # after app startup. Never treat an idle-looking manifest as exclusion.
        if self.handle:
            return
        try:
            root = self.runtime.capture_root
            if (root.is_dir() and not os.path.lexists(root / ".runtime-owner.json")
                    and any(ID.fullmatch(p.name) and p.is_dir() for p in root.iterdir())):
                raise ValueError("This unpaired capture store may still have an unknown writer.")
            if self.runtime.state.exists():
                self.runtime.recover()  # callers have already excluded a local active lease
            elif os.path.lexists(self.runtime.capture_root / ".runtime-owner.json"):
                raise ValueError("The capture store is paired with another runtime state.")
        except (ValueError, OSError, RuntimeFailure) as error:
            self.cleanup_error = str(error)
            raise _problem("Recorder ownership could not be confirmed. The evidence was preserved.") from error

    def reset(self):
        with self._lock:
            self._clear()

    @staticmethod
    def _unsettled(record):
        return (record["active_turn_id"] or any(t["state"] == "recording" for t in record["turns"])
                or any(e["state"] == "recording" for e in record["exchanges"]))

    def _session(self, sid):
        with self.store.directory(sid) as directory:
            try:
                value = json.loads(read_metadata(directory, "session.json", MAX_MANIFEST_BYTES))
            except FileNotFoundError:
                return {"schema_version": 1, "session_id": sid, "documents": [], "turns": {}}
            if value["schema_version"] != 1 or value["session_id"] != sid:
                raise ValueError("The recorder session metadata has a different identity.")
            return value

    def _save_session(self, meta):
        data = json.dumps(meta, ensure_ascii=False, allow_nan=False).encode()
        if len(data) > MAX_MANIFEST_BYTES:
            raise ValueError("The local session metadata reached its size limit.")
        self._save_file(meta["session_id"], "session.json", data)

    def _save_file(self, sid, filename, data):
        with self.store.directory(sid) as directory:
            name = ".session-" + uuid.uuid4().hex
            fd = os.open(name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory)
            try:
                with os.fdopen(fd, "wb") as outfile:
                    outfile.write(data)
                    outfile.flush()
                    os.fsync(outfile.fileno())
                os.replace(name, filename, src_dir_fd=directory, dst_dir_fd=directory)
                os.fsync(directory)
            finally:
                try:
                    os.unlink(name, dir_fd=directory)
                except FileNotFoundError:
                    pass

    def _observe(self, sid, tid, cid, row, source):
        """Publish a terminal Outpost observation independently of capture settlement."""
        if row.get("state") not in TERMINAL:
            return
        result = {"schema_version": 1, "session_id": sid, "turn_id": tid, "conversation_id": cid,
                  "assistant_id": row["id"], "source": source, "observed_at": _now(),
                  "state": row["state"], "message": row, "result_error": None}
        data = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        if len(data) > RESULT_LIMIT:
            # A later oversized observation cannot erase a previously saved full reply.
            with self.store.directory(sid) as directory:
                try:
                    previous = self._read_result(directory, sid, tid, {"conversation_id":cid, "assistant_id":row["id"]})[1]
                except FileNotFoundError:
                    previous = None
            if previous and previous["message"] is not None:
                return
            result.update(message=None, result_error="The confirmed Outpost row exceeded the local result size limit.")
            data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        self._save_file(sid, tid + ".outpost.json", data)

    @staticmethod
    def _read_result(directory, sid, tid, binding):
        data = read_metadata(directory, _identifier(tid) + ".outpost.json", RESULT_LIMIT)
        result = json.loads(data)
        if (not isinstance(result, dict) or result.get("schema_version") != 1
                or result.get("session_id") != sid or result.get("turn_id") != tid
                or not isinstance(result.get("state"), str) or result["state"] not in TERMINAL
                or result.get("source") not in ("send", "read", "stop")
                or not isinstance(result.get("observed_at"), str)
                or not all(isinstance(result.get(key), str) and ID.fullmatch(result[key])
                           for key in ("conversation_id", "assistant_id"))):
            raise ValueError("The confirmed Outpost result does not match this turn.")
        if not isinstance(binding, dict) or any(binding.get(key) is not None and binding[key] != result[key]
                                                for key in ("conversation_id", "assistant_id")):
            raise ValueError("The confirmed Outpost result contradicts the saved turn binding.")
        row = result.get("message")
        if row is None:
            if not isinstance(result.get("result_error"), str) or not result["result_error"]:
                raise ValueError("The omitted Outpost result has no recorded explanation.")
        elif (not isinstance(row, dict) or row.get("id") != result["assistant_id"] or row.get("role") != "assistant"
              or row.get("state") != result["state"] or result.get("result_error") is not None):
            raise ValueError("The confirmed Outpost message does not match this reply.")
        return data, result

    def result(self, sid, tid):
        _identifier(sid)
        _identifier(tid)
        if not self.runtime.capture_root.is_dir() or not any(t["id"] == tid for t in self.store.get(sid)["turns"]):
            raise FileNotFoundError(tid)
        with self.store.directory(sid) as directory:
            binding = self._session(sid)["turns"].get(tid, {})
            return self._read_result(directory, sid, tid, binding)[1]

    def _prepared(self):
        assets = {}
        try:
            directory = os.open(self.runtime.state, os.O_DIRECTORY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return assets
        try:
            try:
                receipt = json.loads(read_metadata(directory, "images.json", LIMIT))
            except FileNotFoundError:
                return assets
            return {k: receipt[k] for k in ("revision", "outpost", "helper", "archive_sha256") if k in receipt}
        finally:
            os.close(directory)

    def status(self):
        with self._lock:
            sid = self.handle.session_id if self.handle else None
            op = copy.deepcopy(self.operation)
            runtime = {"session_id": sid, "isolation": self.isolation, "error": self.cleanup_error,
                       "state": "cleanup_required" if self.cleanup_error else "running" if sid else "stopped"}
        prepared = self._prepared()
        return {"setup": {"source_revision": self.runtime.revision, "capture_root": str(self.runtime.capture_root),
                          "model_selection": "exact_local_tag", "prepared": prepared, "model_assets": model_assets.status(self.runtime),
                          "missing_prepared_assets": [key for key in ("outpost", "helper") if key not in prepared]},
                "runtime": runtime, "operation": op,
                "history": self.store.list() if self.runtime.capture_root.exists() else []}

    def detail(self, sid):
        _identifier(sid)
        if not self.runtime.capture_root.is_dir():
            raise FileNotFoundError(sid)
        capture, session = self.store.get(sid), self._session(sid)
        # The file is committed before the mutable binding, including across a
        # host crash. Index the admitted turns without loading their reply bodies.
        confirmed = []
        with self.store.directory(sid) as directory:
            files = set(os.listdir(directory))
            for turn in capture["turns"]:
                name = _identifier(turn["id"]) + ".outpost.json"
                if name in files:
                    _regular_file(os.stat(name, dir_fd=directory, follow_symlinks=False), RESULT_LIMIT)
                    confirmed.append(turn["id"])
        session["confirmed_turn_ids"] = confirmed
        with self._lock:
            running = self.handle and self.handle.session_id == sid
            if not running and not self.cleanup_error and not self._lease():
                # An import saves its end before the runtime can stop and leave the live set, so
                # a session read while it ran may say "importing" though it has ended by now:
                # read it again, under the lock that keeps a new start out, before calling it
                # interrupted (lab-b0v).
                if any(doc["state"] == "importing" for doc in session["documents"]):
                    session = {**self._session(sid), "confirmed_turn_ids": confirmed}
                for doc in session["documents"]:
                    if doc["state"] == "importing":
                        doc.update(state="interrupted", saved_state="importing",
                                   error="Outpost stopped before extraction readiness was recorded.")
        return {"capture": capture, "session": session}

    def task(self):
        with self._lock:
            op = self.operation
            if not op or op["state"] != "running":
                return None
            progress = op.get("progress") or {}
            label = progress.get("label")
            if progress.get("digest"):
                label = f"{label} {progress['digest'][7:19]}"
            return {"id": "recorder:" + op["id"], "kind": "recorder", "title": TITLES[op["kind"]],
                    "state": "running", "stage": op["kind"],
                    "subject": {k: op[k] for k in ("session_id", "turn_id") if op[k] is not None},
                    "started_at": op["started_at"], "updated_at": op.get("updated_at", op["started_at"]), "label": label,
                    "done": progress.get("completed"), "total": progress.get("total"),
                    "unit": "bytes" if progress.get("completed") is not None else None, "rate_per_second": None, "eta_seconds": None}

    def _publish(self):
        op = self.operation
        self.bus.publish({"type": "recorder.operation", **{k: op[k] for k in
                         ("id", "kind", "state", "session_id", "turn_id", "cancel_requested")}})

    def _admit(self):
        self._own()
        self._separate_paths()
        if self._closing or self._exporting or self._thread is not None and self._thread.is_alive():
            raise _problem("Wait for the current recorder operation to finish.")

    def _live(self, sid):
        if not self.handle or self.handle.session_id != sid:
            raise _problem("This session is no longer the running Outpost instance.")
        return self.handle

    def submit(self, kind, sid=None, **fields):
        with self._lock:
            self._admit()
            if kind != "stop" and (self.cleanup_error or self._lease() and not self.handle):
                raise _problem("Stop the recorder to retry cleanup before continuing.")
            if kind in ("prepare", "model_assets", "start") and self.handle:
                raise _problem("Stop the current recorder session first.")
            if kind in ("turn", "import", "check") or kind == "stop" and (self.handle or sid):
                self._live(sid)
            if kind == "stop" and not (self.handle or self.cleanup_error or self._lease()):
                raise _problem("There is no active recorder to stop.")
            if kind == "turn" and fields.get("conversation_id"):
                if not any(turn.get("conversation_id") == fields["conversation_id"]
                           for turn in self._session(sid)["turns"].values()):
                    raise _problem("This conversation does not belong to this session.")
            if kind == "start":
                sid = uuid.uuid4().hex
            tid = uuid.uuid4().hex if kind == "turn" else None
            op = {"id": uuid.uuid4().hex, "kind": kind, "session_id": sid, "turn_id": tid, "state": "running",
                  "started_at": _now(), "finished_at": None, "error": None, "cancel_requested": False}
            self._cancel.clear()
            self._accept_cancel = kind in ("turn", "model_assets")
            self.operation = op
            self._thread = threading.Thread(target=self._work, args=(op, fields), name="recorder-" + kind, daemon=False)
            result = dict(op)
            self._publish()
            try:
                catalogue_owner.start_thread(self._thread, host=self._host or catalogue_owner.current())
            except (RuntimeError, LabError) as error:
                op.update(state="failed", finished_at=_now(), error=str(error))
                self._publish()
                raise _problem("The recorder worker could not start.", "recorder_worker", 503) from error
            return result

    def cancel(self, sid, tid):
        with self._lock:
            self._live(sid)
            op = self.operation
            if not op or op["turn_id"] != tid or op["state"] != "running" or not self._accept_cancel:
                raise _problem("That turn is no longer running.")
            self._cancel.set()
            op["cancel_requested"] = True
            self._publish()
            return dict(op)

    def cancel_assets(self, operation_id):
        with self._lock:
            op = self.operation
            if (not op or op["kind"] != "model_assets" or op["id"] != operation_id
                    or op["state"] != "running" or not self._accept_cancel):
                raise _problem("That model download is no longer running.")
            self._cancel.set()
            op["cancel_requested"] = True
            self._publish()
            return dict(op)

    def _install_assets(self, op):
        # The status polls see each reading. Coalesce events that wake all task-board subscribers.
        last_event = 0
        def report(reading):
            nonlocal last_event
            with self._lock:
                phase_changed = reading["label"] != (op.get("progress") or {}).get("label")
                op.update(progress=reading, updated_at=_now())
                if phase_changed or time.monotonic() - last_event >= 1:
                    self._publish()
                    last_event = time.monotonic()
        def finalise():
            with self._lock:
                model_assets.check_cancel(self._cancel)
                self._accept_cancel = False
        model_assets.install(self.runtime, self._cancel, report, finalise=finalise)

    def _stop(self):
        try:
            if self.handle:
                self.runtime.stop(self.handle)
            else:
                self.runtime.recover()
        except Exception as error:
            with self._lock:
                self.cleanup_error = str(error)
            raise
        with self._lock:
            self.handle = self.isolation = self.cleanup_error = None

    def _work(self, op, fields):
        error = None
        cancelled = False
        try:
            sid, kind = op["session_id"], op["kind"]
            if kind == "model_assets":
                self._install_assets(op)
            elif kind == "prepare":
                self.runtime.prepare()
            elif kind == "start":
                self.runtime.tools_enabled = fields["tools_enabled"]
                handle = self.runtime.start(sid, fields["model"], self.runtime.capture_root, self.runtime.model_root)
                with self._lock:
                    self.handle = handle
                meta = self._session(sid)
                meta["source_archive_sha256"] = self._prepared().get("archive_sha256")
                self._save_session(meta)
            elif kind == "check":
                self._check()
            elif kind == "turn":
                self._turn(op, **fields)
            elif kind == "import":
                self._import(sid, **fields)
            elif kind == "stop":
                self._stop()
        except model_assets.Cancelled:
            cancelled = True
        except Exception as cause:
            error = str(cause)
            if op["kind"] == "start" and isinstance(cause, FileNotFoundError):
                error = ("A required local file or tool is missing. Check that Docker is installed, "
                         "prepare both recorder images and supply the exact tag of an installed Ollama model. "
                         + str(cause))
            if op["kind"] == "model_assets" and self._lease():
                self.cleanup_error = "Stop setup to retry cleanup of the temporary model download."
            if op["kind"] == "start" and (self.handle or self._lease()):
                self.cleanup_error = "Startup did not finish. Stop the recorder to retry cleanup."
        finally:
            with self._lock:
                op.update(state="cancelled" if cancelled else "failed" if error is not None else "succeeded",
                          error=error, finished_at=_now())
                self._publish()

    def _check(self):
        self.isolation = None
        report = self.runtime.check(self.handle)
        models = self.runtime.outpost(self.handle, "models", {})
        if not models.get("ollama") or not any(m.get("id") == report.model for m in models.get("models", [])):
            raise RuntimeFailure("Outpost could not discover the selected local Ollama tag.")
        isolation = {**asdict(report), "checked_at": _now()}
        meta = self._session(self.handle.session_id)
        meta["last_isolation"] = isolation
        self._save_session(meta)
        self.isolation = isolation

    def _import(self, sid, name, text):
        meta = self._session(sid)
        utf8 = text.encode()
        record = {"id": uuid.uuid4().hex, "name": name, "sha256": hashlib.sha256(utf8).hexdigest(),
                  "bytes": len(utf8), "supplied_at": _now(), "state": "importing", "document_id": None,
                  "upload_status": None, "extraction": None, "text_chars": None, "error": None}
        meta["documents"].append(record)
        self._save_session(meta)
        try:
            results = self.runtime.outpost(self.handle, "import", {"name": name, "text": text})["results"]
            if len(results) != 1:
                raise RuntimeFailure("Outpost did not return one document result.")
            result = results[0]
            record["upload_status"] = result["status"]
            if result["status"] not in ("created", "duplicate"):
                raise RuntimeFailure(result.get("reason") or "Outpost rejected the document.")
            did = _identifier(result["document"]["id"])
            record["document_id"] = did
            self._save_session(meta)
            deadline = time.monotonic() + IMPORT_SECONDS
            while time.monotonic() < deadline and not self._closing:
                doc = self.runtime.outpost(self.handle, "document", {"document_id": did})["document"]
                if doc.get("id") != did:
                    raise RuntimeFailure("Outpost returned a different document.")
                record.update(extraction=doc["extraction"], text_chars=doc.get("textChars"))
                if doc["extraction"] == "done" and (doc.get("textChars") or 0) > 0:
                    record["state"] = "ready"
                    break
                if doc["extraction"] not in ("pending", "running"):
                    raise RuntimeFailure(doc.get("extractionDetail") or "Outpost extracted no usable text.")
                time.sleep(POLL_SECONDS)
            else:
                raise RuntimeFailure("Document extraction did not finish in time.")
        except Exception as error:
            record.update(state="failed", error=str(error))
            raise
        finally:
            self._save_session(meta)

    def _outpost(self, op, cid, **fields):
        value = self._conversation(op, {"conversation_id": cid, **fields})
        return _detail(value, cid, fields.get("use_library"))[1]

    def _conversation(self, op, payload):
        """Outpost's saved conversation, with each lone surrogate escape in it (half of a
        UTF-16 pair, which no UTF-8 text can hold) read as U+FFFD, so the observed reply
        can be saved and shown (lab-bl5). The captured model exchange keeps its bytes."""
        return whole_characters(self.runtime.outpost(self.handle, op, payload))

    def _turn(self, op, text, use_library, conversation_id=None):
        sid, tid = op["session_id"], op["turn_id"]
        self._check()
        meta = self._session(sid)
        binding = {"conversation_id": conversation_id, "assistant_id": None, "use_library": use_library,
                   "error": None}
        meta["turns"][tid] = binding
        self._save_session(meta)
        armed = sent = False
        try:
            # If a control receipt is lost, stopping the owned runtime provides exclusion.
            self.runtime.control(self.handle, "begin", {"turn_id": tid, "question": text})
            armed = True
            if conversation_id:
                self._outpost("read", conversation_id)
                rows = self._outpost("set_library", conversation_id, use_library=use_library)
            else:
                detail = self._conversation("create", {"use_library": use_library})
                conversation_id, rows = _detail(detail, use_library=use_library)
                binding["conversation_id"] = conversation_id
                self._save_session(meta)
            previous = rows
            if self._cancel.is_set():
                self._outpost("stop", conversation_id)
                self.runtime.control(self.handle, "cancel", {"turn_id": tid})
                self._finish(sid, tid, "cancelled", None)
                return
            sent = True
            observation_source = "send"
            try:
                rows = self._outpost("send", conversation_id, text=text)
            except (RuntimeFailure, OSError, ValueError) as error:
                if isinstance(error, RuntimeFailure) and isinstance(error.details, dict) and any(
                        error.details.get(flag) for flag in ("setup", "noModel", "busy")):
                    # The pinned send handler returns these before inserting either message.
                    sent = False
                    raise
                # Wait only while the exact pre-send history remains unchanged.
                # A different prefix, extra row or wrong pair immediately fails closed.
                observation_source = "read"
                deadline = time.monotonic() + RECONCILE_SECONDS
                while True:
                    rows = self._outpost("read", conversation_id)
                    if rows != previous:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise RuntimeFailure("The uncertain send did not appear in the saved conversation in time.")
                    time.sleep(min(POLL_SECONDS, remaining))
            row = _new_reply(rows, previous, text)
            aid = binding["assistant_id"] = row["id"]
            self._observe(sid, tid, conversation_id, row, observation_source)
            self._save_session(meta)
            deadline = time.monotonic() + TURN_SECONDS
            stopped = False
            while True:
                if self._cancel.is_set() and not stopped:
                    observation_source = "stop"
                    rows = self._outpost("stop", conversation_id)
                    stopped = True
                else:
                    observation_source = "read"
                    rows = self._outpost("read", conversation_id)
                matches = [r for r in rows if r.get("id") == aid and r.get("role") == "assistant"]
                if len(matches) != 1:
                    raise RuntimeFailure("The saved Outpost reply could not be identified.")
                row = matches[0]
                if row.get("state") in TERMINAL:
                    self._observe(sid, tid, conversation_id, row, observation_source)
                    with self._lock:
                        if self._cancel.is_set() and not stopped:
                            continue  # honour a cancel accepted during the final read
                        self._accept_cancel = False
                    break
                if row.get("state") != "writing" or time.monotonic() >= deadline or stopped:
                    raise RuntimeFailure("The Outpost reply did not settle in time.")
                self._cancel.wait(POLL_SECONDS)
            outcome = {"stopped": "cancelled", "failed": "failed"}.get(row["state"], "complete")
            if outcome == "cancelled":
                self.runtime.control(self.handle, "cancel", {"turn_id": tid})
            result = {"conversation_id": conversation_id, "assistant_id": aid, "message": row}
            self._finish(sid, tid, outcome, result)
        except Exception as error:
            binding["error"] = str(error)
            try:
                self._save_session(meta)
            finally:
                if armed and not sent:
                    try:
                        self._finish(sid, tid, "failed", None)
                    except Exception:
                        self._stop()
                else:
                    # The send, capture receipt, or final settlement was uncertain.
                    # The runtime stops its writer before marking remaining evidence interrupted.
                    self._stop()
            raise

    def _finish(self, sid, tid, outcome, result):
        deadline = time.monotonic() + DRAIN_SECONDS
        while True:
            state = outcome
            if result and outcome == "complete" and result["message"]["state"] != "nothing-found":
                exchanges = self.store.get(sid)["exchanges"]
                if any(e["turn_id"] == tid and e["state"] == "recording" for e in exchanges):
                    if time.monotonic() >= deadline:
                        raise RuntimeFailure("The active capture exchange did not finish in time.")
                    time.sleep(POLL_SECONDS)
                    continue
                if not any(e["turn_id"] == tid and e["state"] == "complete" and
                           200 <= (e["status"] or 0) < 300 for e in exchanges):
                    state = "partial"
            payload = {"turn_id": tid, "outcome": state, "outpost_result": result}
            try:
                encode({"operation": "finish", "payload": payload})
            except ValueError:
                # The control pipe is smaller than the on-disk manifest. Preserve
                # the identity and explicit loss even if the full row cannot pass.
                payload.update(outcome="partial" if state == "complete" else state, outpost_result={
                    "conversation_id": result["conversation_id"], "assistant_id": result["assistant_id"],
                    "result_error": "The final Outpost result exceeded the control-message size limit."})
            try:
                self.runtime.control(self.handle, "finish", payload)
                return
            except RuntimeFailure as error:
                if "Wait for the active exchange" not in str(error) or time.monotonic() >= deadline:
                    raise
                time.sleep(POLL_SECONDS)

    def _stopped(self, sid):
        _identifier(sid)
        self._admit()
        if (self.cleanup_error or self.handle and self.handle.session_id == sid
                or self._lease() and not self.handle):
            raise _problem("Stop the recorder and complete cleanup before exporting or deleting this session.")
        self._check_pairing()
        detail = self.detail(sid)
        if self._unsettled(detail["capture"]):
            raise _problem("The capture still has unsettled work.")
        return detail

    def delete(self, sid):
        with self._lock:
            self._stopped(sid)
            # The rename is the deletion commit. A failure before it leaves every
            # file available. A cleanup error after it leaves private, resettable
            # trash, never a partly deleted capture displayed as history.
            root = self.runtime.capture_root
            trash = root / (".deleted-" + uuid.uuid4().hex)
            os.rename(root / sid, trash)
            try:
                shutil.rmtree(trash)
            except OSError:
                return {"deleted": True, "cleanup_pending": True}
            return {"deleted": True, "cleanup_pending": False}

    def body(self, sid, eid, kind):
        with self._lock:
            capture = self.detail(sid)["capture"]
            _identifier(eid)
            if not any(e["id"] == eid for e in capture["exchanges"]):
                raise FileNotFoundError(eid)
            return self.store.open_body(sid, eid, kind)

    def export(self, sid):
        with self._lock:
            detail = self._stopped(sid)
            self._exporting = sid
        try:
            target = tempfile.TemporaryFile(dir=self.runtime.capture_root, buffering=0)
            try:
                writer = _ExportWriter(target, self.runtime.capture_root)
                with zipfile.ZipFile(writer, "w", compression=zipfile.ZIP_STORED) as archive:
                    with self.store.directory(sid) as directory:
                        writer.member(archive, "manifest.json", read_metadata(directory, "manifest.json", MAX_MANIFEST_BYTES))
                        try:
                            sidecar = read_metadata(directory, "session.json", MAX_MANIFEST_BYTES)
                        except FileNotFoundError:
                            sidecar = json.dumps(detail["session"]).encode()
                        writer.member(archive, "session.json", sidecar)
                        bindings = json.loads(sidecar)["turns"]
                        for tid in detail["session"]["confirmed_turn_ids"]:
                            data, _ = self._read_result(directory, sid, tid, bindings.get(tid, {}))
                            writer.member(archive, tid + ".outpost.json", data)
                    for exchange in detail["capture"]["exchanges"]:
                        for kind in ("request", "response"):
                            with self.store.open_body(sid, exchange["id"], kind) as source:
                                size = os.fstat(source.fileno()).st_size
                                writer.check(size)
                                with archive.open(exchange["id"] + "." + kind, "w", force_zip64=True) as dest:
                                    shutil.copyfileobj(source, dest, 64 * 1024)
                target.seek(0)
                return target
            except BaseException:
                target.close()
                raise
        finally:
            with self._lock:
                self._exporting = None

    def _shutdown_owned(self, worker):
        try:
            if worker is not None:
                worker.join()
            if self.handle or self._lease():
                self._separate_paths()
                self._stop()
        except Exception as error:
            # A subsequent startup must retry against the original journal.
            self.cleanup_error = str(error)
            logging.getLogger("modellab").exception("Recorder shutdown could not confirm cleanup; recovery is required.")
        finally:
            with self._lock:
                self._release()

    def shutdown(self):
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._cancel.set()
            worker = self._thread
            if self._owner is None or not (self.handle or self._lease() or worker and worker.is_alive()):
                self._release()
                return
            # A slow bounded Docker command can outlast app shutdown. Retain
            # ownership until its worker exits, then stop before releasing it.
            cleanup = threading.Thread(target=self._shutdown_owned, args=(worker,),
                                       name="recorder-shutdown", daemon=False)
            self._thread = cleanup
            catalogue_owner.start_thread(cleanup, host=self._host or catalogue_owner.current())
        cleanup.join(SHUTDOWN_SECONDS)
