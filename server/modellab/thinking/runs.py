"""Run one authored question through a local Ollama model, thinking on or off, and save it.

One run at a time. It holds the knowledge-base lab's work lease, so a data reset or a
knowledge-base job waits for it. The saved record keeps the exact chat request, every
streamed piece of text with the time it reached the lab, Ollama's reported counts and
durations, and the answer check. A stopped or failed run keeps the text that arrived.
"""

from collections import OrderedDict
from datetime import UTC, datetime
import json
import threading
from time import perf_counter
from uuid import uuid4

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.knowledge.ollama import chat_payload
from modellab.knowledge.types import canonical_bytes, content_digest

from .checks import check_answer, describe
from .questions import question as find_question
from .template import render_prompt

VERSION = 1
MAX_RECORD_BYTES = 8 * 1024 * 1024
MAX_LISTED = 200  # The most saved runs one overview request lists.
LISTED = 50  # How many it lists when the request does not say.
MAX_JOBS = 16
# The same settings for every run, so the only change between two runs is the think field.
# 2,048 output tokens is the stop the design recommends; 4,096 is the window the lab asks
# Ollama to use, sent so it is known rather than left to Ollama's default.
SETTINGS = {"max_new_tokens": 2048, "num_ctx": 4096, "seed": 1}


class StopRequested(Exception):
    """The person pressed Stop."""


def _now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _damaged():
    return LabError("thinking_record_damaged", "This saved thinking run could not be verified.",
                    "Run the question again to make a new record.", 409)


def _missing():
    return LabError("thinking_record_missing", "This thinking run is not saved here.", status=404)


def _error(error: Exception) -> dict:
    if isinstance(error, LabError):
        return {"code": error.code, "message": error.message, "hint": error.hint}
    return {"code": "thinking_failed", "message": "The thinking run could not finish.", "hint": "Try again."}


# [excerpt: thinking_run]
class Timer:
    """Times one reply from the moment the chat request is sent, and keeps every piece.

    Ollama streams the reply as JSON lines, each carrying some answer text, some thinking
    text or both. The lab notes when each line arrives. These are the lab's own clock
    readings on this machine, separate from the durations Ollama reports at the end."""

    def __init__(self):
        self.sent = None
        self.pieces = []  # [milliseconds after sending, "thinking" or "answer", text]

    def request_sent(self):
        self.sent = perf_counter()

    def piece(self, piece):
        at = round((perf_counter() - self.sent) * 1000, 1)
        if piece["thinking"]:
            self.pieces.append([at, "thinking", piece["thinking"]])
        if piece["content"]:
            self.pieces.append([at, "answer", piece["content"]])

    def first(self, kind=None):
        return next((at for at, which, _ in self.pieces if kind in (None, which)), None)

    def summary(self, finished_at):
        """Times in milliseconds, and how many pieces of each kind arrived."""
        return {
            "wall_ms": None if self.sent is None else round((finished_at - self.sent) * 1000, 1),
            "first_piece_ms": self.first(),
            "first_thinking_ms": self.first("thinking"),
            "first_answer_ms": self.first("answer"),
            "last_piece_ms": self.pieces[-1][0] if self.pieces else None,
            "thinking_pieces": sum(1 for piece in self.pieces if piece[1] == "thinking"),
            "answer_pieces": sum(1 for piece in self.pieces if piece[1] == "answer"),
        }
# [/excerpt]


def _store(data_dir, *, create=False):
    root = Folder.registered(data_dir)
    try:
        knowledge = root.folder("knowledge_bases", create=create)
    finally:
        root.close()
    try:
        return knowledge.folder("thinking", create=create)
    finally:
        knowledge.close()


def save(data_dir, record: dict) -> dict:
    """Write a record with its content digest, refusing one that is too large."""
    saved = {**record, "digest": content_digest(record)}
    raw = canonical_bytes(saved)
    if len(raw) > MAX_RECORD_BYTES:
        raise LabError("thinking_record_large", "This run's reply is too large to save.", status=413)
    with _store(data_dir, create=True) as folder:
        folder.write(record["id"] + ".json", raw, durable=True, strict=True)
    return saved


def load(data_dir, run_id: str) -> dict:
    """Read one saved record and check its digest."""
    if len(run_id) != 32 or any(char not in "0123456789abcdef" for char in run_id):
        raise _missing()
    try:
        with _store(data_dir) as folder, folder.open(run_id + ".json", "rb") as stream:
            raw = stream.read(MAX_RECORD_BYTES + 1)
    except FileNotFoundError:
        raise _missing() from None
    except OSError:
        raise _damaged() from None
    try:
        record = json.loads(raw)
        digest = record.pop("digest")
        if len(raw) > MAX_RECORD_BYTES or record.get("version") != VERSION or record.get("id") != run_id \
                or content_digest(record) != digest:
            raise _damaged()
    except (ValueError, TypeError, KeyError, AttributeError):
        raise _damaged() from None
    return {**record, "digest": digest}


def verdict(check: dict | None) -> str | None:
    """The check's verdict; a record saved before verdicts existed has only right or wrong."""
    if not check:
        return None
    return check.get("verdict") or ("right" if check["right"] else "wrong")


def summary(record: dict) -> dict:
    """The fields the run list shows."""
    metrics = (record.get("reply") or {}).get("metrics") or {}
    return {
        "id": record["id"], "created_at": record["created_at"], "state": record["state"],
        "question_id": record["question"]["id"], "think": record["think"],
        "model": record["model"]["model"], "digest": record["model"]["digest"],
        "right": record["check"]["right"] if record.get("check") else None, "verdict": verdict(record.get("check")),
        "eval_count": metrics.get("eval_count"), "prompt_eval_count": metrics.get("prompt_eval_count"),
        "load_duration": metrics.get("load_duration"),
        "prompt_eval_cached_count": metrics.get("prompt_eval_cached_count"),
        "done_reason": (record.get("reply") or {}).get("done_reason"),
        **{key: record["timing"][key] for key in ("wall_ms", "first_answer_ms", "thinking_pieces", "answer_pieces")},
    }


# Summaries already read and verified, by data folder and file name, with the file's size
# and modification time. A record is written once, so an unchanged size and time means the
# summary still holds and the file is not read and digested again on the next listing.
_SUMMARIES: dict[tuple[str, str], tuple[tuple[int, int], dict]] = {}
_SUMMARIES_LOCK = threading.Lock()


def saved_runs(data_dir, limit: int = LISTED) -> tuple[list[dict], int]:
    """The newest `limit` saved run summaries, newest first, and how many are saved.

    A damaged record is left out. Listing still looks at every file's size and time; only
    a new or changed record is read and verified."""
    try:
        with _store(data_dir) as folder:
            stamps = {}
            for name in folder.names():
                node = folder.lstat(name) if name.endswith(".json") else None
                if node is not None:
                    stamps[name] = (node.st_size, node.st_mtime_ns)
    except FileNotFoundError:
        return [], 0
    root = str(data_dir)
    found = []
    with _SUMMARIES_LOCK:
        for key in [key for key in _SUMMARIES if key[0] == root and key[1] not in stamps]:
            del _SUMMARIES[key]
        known = {name: _SUMMARIES.get((root, name)) for name in stamps}
    for name, stamp in stamps.items():
        cached = known[name]
        if cached is not None and cached[0] == stamp:
            found.append(cached[1])
            continue
        try:
            item = summary(load(data_dir, name.removesuffix(".json")))
        except LabError:
            continue
        with _SUMMARIES_LOCK:
            _SUMMARIES[(root, name)] = (stamp, item)
        found.append(item)
    found.sort(key=lambda item: item["created_at"], reverse=True)
    return [dict(item) for item in found[:limit]], len(found)


def disk_bytes(data_dir) -> int | None:
    """Bytes of the saved run records, or None when the folder cannot be read."""
    try:
        with _store(data_dir) as folder:
            return sum(folder.size(name) or 0 for name in folder.names() if name.endswith(".json"))
    except FileNotFoundError:
        return 0
    except (LabError, OSError):
        return None


def _identity(identity: dict) -> dict:
    keep = ("model", "digest", "version", "architecture", "capabilities", "context_length", "template_sha256", "details")
    return {key: identity.get(key) for key in keep}


def ask(data_dir, provider, question_id: str, model: str, digest: str, think: bool, *, check_stop, timer: Timer) -> dict:
    """Ask one question once and save what happened. Returns the saved record."""
    item = find_question(question_id)
    messages = [{"role": "user", "content": item["text"]}]
    identity = provider.describe(model, digest, check_stop=check_stop)
    payload = chat_payload(model, messages, SETTINGS, identity, think=think)
    record = {
        "version": VERSION, "id": uuid4().hex, "created_at": _now(), "state": "complete", "error": None,
        "question": item, "think": think, "settings": SETTINGS, "model": _identity(identity),
        "request": payload, "messages": messages,
        "rendered_prompt": render_prompt(identity.get("template_sha256"), messages, think),
        "reply": None, "check": None,
    }
    try:
        # The provider refuses to send if the model or payload changed since `describe`.
        result = provider.generate(model, digest, messages, SETTINGS, think=think, check_stop=check_stop,
                                   on_piece=timer.piece, on_request=timer.request_sent,
                                   expected_payload=payload, expected_identity=identity, report_cached=True)
    except Exception as error:
        finished = perf_counter()
        if not timer.pieces:
            raise
        stopped = isinstance(error, StopRequested)
        text = {"thinking": "".join(p[2] for p in timer.pieces if p[1] == "thinking"),
                "content": "".join(p[2] for p in timer.pieces if p[1] == "answer")}
        record.update(state="stopped" if stopped else "failed", error=None if stopped else _error(error),
                      reply={**text, "done_reason": None, "metrics": None}, pieces=timer.pieces,
                      timing=timer.summary(finished))
        return save(data_dir, record)
    finished = perf_counter()
    record.update(
        reply={"thinking": result["thinking"], "content": result["output"],
               "done_reason": result["done_reason"], "metrics": result["metrics"]},
        pieces=timer.pieces, timing=timer.summary(finished),
        check=_cut_off(item) if result["done_reason"] == "length" else check_answer(item, result["output"]),
    )
    return save(data_dir, record)


def _cut_off(item: dict) -> dict:
    """No verdict for a reply Ollama stopped at the output limit: the answer may be unfinished."""
    return {"verdict": "cut_off", "right": None, "found": None, "how": None,
            "reason": "Ollama stopped the reply at the output limit (done_reason \"length\"), so the answer may be "
                      "unfinished. It was not checked.", "rule": describe(item["check"])}


class ThinkingRuns:
    """One background run at a time, with live text for the screen and a Stop."""

    def __init__(self, data_dir, knowledge):
        self.data_dir = data_dir
        self._knowledge = knowledge
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, dict] = OrderedDict()
        self._timers: dict[str, Timer] = {}
        self._stops: dict[str, threading.Event] = {}

    def active(self) -> dict | None:
        with self._lock:
            ids = [job_id for job_id, job in self._jobs.items() if job["state"] in ("running", "stopping")]
        return self.status(ids[-1]) if ids else None

    def start(self, provider, question_id: str, model: str, digest: str, think: bool) -> dict:
        """Start a run in the background once it holds the work lease, or raise why not."""
        find_question(question_id)
        job_id = uuid4().hex
        stop = threading.Event()
        admitted = threading.Event()
        timer = Timer()
        job = {"id": job_id, "state": "running", "question_id": question_id, "model": model, "digest": digest,
               "think": think, "started_at": _now(), "run_id": None, "error": None}

        def check_stop():
            if stop.is_set():
                raise StopRequested()

        def work(lease_stop):
            admitted.set()

            def check():
                lease_stop()
                check_stop()

            return ask(self.data_dir, provider, question_id, model, digest, think, check_stop=check, timer=timer)

        def thread():
            try:
                saved = self._knowledge.inspect(work)
                self._finish(job_id, state=saved["state"], run_id=saved["id"], error=saved["error"])
            except StopRequested:
                self._finish(job_id, state="stopped", error=None)
            except Exception as error:
                self._finish(job_id, state="failed", error=_error(error))

        with self._lock:
            if any(item["state"] in ("running", "stopping") for item in self._jobs.values()):
                raise LabError("thinking_busy", "A thinking run is already going.",
                               "Wait for it to finish or stop it, then try again.", 409)
            self._jobs[job_id] = job
            self._timers[job_id], self._stops[job_id] = timer, stop
            while len(self._jobs) > MAX_JOBS:
                old, _ = self._jobs.popitem(last=False)
                self._timers.pop(old, None)
                self._stops.pop(old, None)
        worker = threading.Thread(target=thread, name="thinking-run", daemon=True)
        worker.start()
        # Report a refusal before the run held the lease (such as the knowledge-base lab
        # being busy) to the request itself, rather than as a failed run.
        while not admitted.wait(0.02):
            if not worker.is_alive():
                status = self.status(job_id)
                if status["state"] == "failed":
                    with self._lock:
                        self._jobs.pop(job_id, None)
                    error = status["error"]
                    raise LabError(error["code"], error["message"], error["hint"], 409)
                break
        return self.status(job_id)

    def _finish(self, job_id, **fields):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def status(self, job_id: str) -> dict:
        """The job's state, with the text that has arrived so far."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise LabError("thinking_job_missing", "This thinking run is not running here.",
                               "Open its saved record from the list instead.", 404)
            job = dict(job)
            pieces = list(self._timers[job_id].pieces)
            sent = self._timers[job_id].sent
        return {**job,
                "thinking": "".join(p[2] for p in pieces if p[1] == "thinking"),
                "content": "".join(p[2] for p in pieces if p[1] == "answer"),
                "pieces": len(pieces),
                "elapsed_ms": None if sent is None or job["state"] not in ("running", "stopping")
                else round((perf_counter() - sent) * 1000, 1)}

    def stop(self, job_id: str) -> dict:
        """Ask a running job to stop; the text that arrived is saved."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise LabError("thinking_job_missing", "This thinking run is not running here.", status=404)
            if job["state"] == "running":
                job["state"] = "stopping"
                self._stops[job_id].set()
        return self.status(job_id)
