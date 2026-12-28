"""The generation job: a model writes lines from a plan of prompts, then labels the lines that survive cleaning.

One job at a time, in one thread (`distil-set`), one call at a time: the next call is sent
when the last has finished, so each call's time is a measurement of that call.

**Two passes.** The generation pass sends each planned call (a prompt and its sampling
settings; the plan comes from the pipeline, a list of prompts, and nothing here names a
task) and appends one entry per call to the set's `journal.jsonl`. The labelling pass asks
the pipeline which lines need a label (those that survived the cleaning steps before it,
read from the journal), sends one labelling call each and appends one entry per call to
`relabel.jsonl`. Then the pipeline's funnel runs on both journals and its record and kept
lines are written. A pipeline with no labelling (`to_label` gives nothing) is a plain
generation job.

**An entry** holds the request's SHA-256 and settings (not the whole request: it is
rebuilt from the plan and checked against the hash), the reply's bytes as they came (as
text when they are UTF-8, which a JSON reply is, with their SHA-256), Ollama's counts
and durations, the lab's clock from sending to the last byte, and the machine's load. A
call that did not end `ok` is recorded too, with how it ended; Resume sends it again.

**Stop** lets the call in flight finish (up to its limit) and be journalled, then ends the
job `stopped`. **The time limit** (`MAX_JOB_SECONDS` a run) ends it the same way, with the
reason. **Three calls in a row** that do not end `ok` end it `failed`. A journal that
would pass its byte limit ends it `failed` with the reason. **Resume** walks the plan
again and skips every call whose `ok` entry is in the journal, and every line already
labelled, so each call is journalled `ok` at most once. Resume refuses when Ollama's
version or the teacher's digest differs from the set's record ("the teacher has changed;
start a new set"), because a set must have one teacher. A job left `running` or
`stopping` by a lab that stopped reads `left_running` when the lab starts, and can be
resumed. Whether the same seed gives the same text twice is not assumed: the journal, not
regeneration, is the record.

**What it refuses**: a start or resume without the operator's local-only statement,
while other Ollama work named by `others()` is going, while a job is going, with
`MAX_SETS` sets kept or `MAX_SETS_BYTES` used, or a plan the pipeline refuses.

**Re-run cleaning** (`clean`) reads the journals and runs the funnel again with other
switches; it contacts nothing.
"""

import base64
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

from .journal import EntryTooLarge, JournalFull
from .store import SetStore, new_id

THREAD = "distil-set"
VERSION = 1
FAILURES_IN_A_ROW = 3
# Re-set from the default set made on 28 December 2026 (336 generation calls, then 1,923
# labelling calls, 22.7 minutes in all at a load average of 52 to 85 on 12 cores), by the
# design's rules. One run of a job (a start or a resume) is three times the default plan's
# time (68 minutes, rounded up), then it stops as Stop does.
MAX_JOB_SECONDS = 70 * 60
# The generation journal took 491,785 bytes for 336 calls (1.5 KB an entry, the largest
# reply 2,367 bytes), so the most a set may plan (600 calls) needs about 1 MB: 4 MiB.
MAX_JOURNAL_BYTES = 4 * 1024 * 1024
# The labelling journal took 21,930,414 bytes for 1,923 calls (11.4 KB an entry: each reply
# carries 20 alternatives at every position). The largest plan asks for 6,000 lines; if the
# same share survived to be labelled (1,923 of 3,236), that is about 3,600 calls, 41 MB.
MAX_RELABEL_BYTES = 48 * 1024 * 1024
MAX_LINE_BYTES = 160 * 1024  # a 64 KiB reply, escaped as JSON text, and the entry's other fields
MAX_SETS = 20
MAX_SETS_BYTES = 256 * 1024 * 1024
STATES = ("running", "stopping", "complete", "stopped", "failed", "left_running")
RESUMABLE = ("stopped", "failed", "left_running")
METRICS = ("done_reason", "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
           "eval_count", "eval_duration")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def machine_load() -> dict:
    """The one-minute load average and the number of cores now."""
    try:
        one = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        one = None
    return {"load_1m": one, "cores": os.cpu_count()}


def sha256(data: bytes) -> str:
    """The SHA-256 of `data`, in hex."""
    return hashlib.sha256(data).hexdigest()


def encode(body: dict) -> bytes:
    """The exact bytes sent for a request: compact JSON, UTF-8."""
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class PlannedCall:
    """One call of a set's plan: its number, its prompt and the pipeline's own facts about it."""

    number: int  # from 1, in the order the calls are sent
    prompt: str
    meta: dict = field(default_factory=dict)  # the pipeline's own facts about the call (a label, a style)


def chat_body(model: str, prompt: str, *, temperature: float, top_p: float, seed: int, num_predict: int) -> dict:
    """The `/api/chat` body of one generation call: one user message, no thinking, no log-probabilities."""
    return {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "think": False,
            "options": {"temperature": temperature, "top_p": top_p, "seed": seed, "num_predict": num_predict}}


def reply_bytes(entry: dict) -> bytes | None:
    """The reply's bytes as a journal entry keeps them."""
    if isinstance(entry.get("reply"), str):
        return entry["reply"].encode("utf-8")
    if isinstance(entry.get("reply_base64"), str):
        try:
            return base64.b64decode(entry["reply_base64"], validate=True)
        except ValueError:
            return None
    return None


def reply_content(entry: dict) -> str | None:
    """The text the model wrote, from a journal entry that ended `ok`."""
    raw = reply_bytes(entry) if entry.get("ended") == "ok" else None
    if raw is None:
        return None
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError, UnicodeDecodeError):
        return None
    message = data.get("message") if isinstance(data, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else None


def metrics(raw: bytes) -> dict:
    """Ollama's counts and durations from a reply, each None when it did not send it."""
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError, UnicodeDecodeError):
        data = None
    found = {}
    for name in METRICS:
        value = data.get(name) if isinstance(data, dict) else None
        if name == "done_reason":
            found[name] = value if isinstance(value, str) else None
        else:
            found[name] = value if type(value) is int and 0 <= value <= 2**53 - 1 else None
    return found


@dataclass(frozen=True)
class Sent:
    """How one call ended: the HTTP status, the reply's bytes, the lab's milliseconds and any error in words."""

    ended: str  # ok, refused, bad_reply, too_large, timed_out, not_answering
    status: int | None
    reply: bytes
    lab_ms: float
    error: str | None = None


def send(body: bytes, limits: ollama.Limits, transport=None) -> Sent:
    """Send one request byte for byte to the local Ollama's `/api/chat` and keep the reply's bytes."""
    received = bytearray()
    started = time.perf_counter()

    def elapsed():
        return round((time.perf_counter() - started) * 1000, 3)

    try:
        with ollama.client(limits, transport) as session, \
                ollama.stream_chat(session, body, limits, received) as (status, chunks):
            for _ in chunks:
                pass
    except LabError as error:
        if len(received) > limits.max_reply_bytes:
            return Sent("too_large", None, bytes(received), elapsed(), error.message)
        if error.code == "ollama_timeout":  # the call's overall limit
            return Sent("timed_out", None, bytes(received), elapsed(), error.message)
        raise  # the lab's own refusal (the address, the local-only statement): not a call that failed
    except httpx.TimeoutException:
        return Sent("not_answering", None, bytes(received), elapsed(), "Ollama did not answer in time.")
    except httpx.HTTPError:
        return Sent("not_answering", None, bytes(received), elapsed(), "Ollama is not answering.")
    raw = bytes(received)
    if status != 200:
        return Sent("refused", status, raw, elapsed(), None)
    content = reply_content({"ended": "ok", "reply_base64": base64.b64encode(raw).decode("ascii")})
    return Sent("ok" if content is not None else "bad_reply", status, raw, elapsed(), None)


def _refused(code: str, message: str, hint: str | None = None, status: int = 409) -> LabError:
    return LabError(code, message, hint, status)


def _missing() -> LabError:
    return _refused("distil_set_missing", "There is no such set.", "Refresh the page to see the sets kept now.", 404)


def _closed() -> LabError:
    return _refused("distil_closed", "The lab is stopping, so no set can start.", "Start the lab again.", 503)


class SetJobs:
    """Synthetic sets: start, stop, resume, re-run cleaning and read, one job at a time.

    `pipeline` holds the task (`topics.Pipeline` for the distillation lesson): its settings
    and plan, the request bodies, which lines need a label, and the funnel. `describe(model)`
    reads Ollama's version and the model's digest (`teacher.Teacher.describe`); `transport`
    is a test's `httpx.MockTransport`; `others()` names other Ollama work going now; `clock`
    is the monotonic clock the time limit is read on; `admission` is a lock shared with
    other work that refuses a set (held while the check is made again and the job marked
    running)."""

    def __init__(self, data_dir, pipeline, *, describe: Callable[[str], dict], transport=None,
                 others: Callable[[], list[str]] = lambda: [], load: Callable[[], dict] = machine_load,
                 clock: Callable[[], float] = time.monotonic, max_seconds: float = MAX_JOB_SECONDS,
                 store: SetStore | None = None, admission=None):
        self.store = store or SetStore(data_dir)
        # Held while `others()` is asked again and the job is marked running, so work that
        # shares the same lock (the edge bench, the Ollama reference) cannot start between.
        self.admission = admission or threading.Lock()
        self.pipeline = pipeline
        self.describe = describe
        self.transport = transport
        self.others = others
        self.load = load
        self.clock = clock
        self.max_seconds = max_seconds
        self._lock = threading.Lock()
        self._running: dict | None = None
        self._progress: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self.recover()

    # ---- files ----

    def journal(self, set_id: str):
        """The set's generation journal, `journal.jsonl`."""
        return self.store.journal(set_id, "journal.jsonl", max_bytes=MAX_JOURNAL_BYTES, max_line_bytes=MAX_LINE_BYTES)

    def relabels(self, set_id: str):
        """The set's labelling journal, `relabel.jsonl`."""
        return self.store.journal(set_id, "relabel.jsonl", max_bytes=MAX_RELABEL_BYTES, max_line_bytes=MAX_LINE_BYTES)

    def recover(self) -> None:
        """A job left running or stopping by a lab that stopped reads `left_running`."""
        for set_id in self.store.ids():
            record = self.store.read_plan(set_id)
            if record is not None and record.get("state") in ("running", "stopping"):
                record["state"] = "left_running"
                try:
                    self.store.write_plan(record)
                except (OSError, ValueError):
                    pass

    # ---- reading (contacts nothing) ----

    def get(self, set_id: str) -> dict:
        """The set's plan with its progress (live for the set being written, else counted from its journals)."""
        with self._lock:
            if self._running is not None and self._running["id"] == set_id:
                return {**json.loads(json.dumps(self._running)), "progress": dict(self._progress or {})}
        record = self.store.read_plan(set_id) if self.store.valid(set_id) else None
        if record is None:
            raise _missing()
        return {**record, "progress": self._counted(record)}

    def sets(self) -> list[dict]:
        """Every set that can be read, newest first; one that cannot is left out."""
        found = []
        for set_id in reversed(self.store.ids()):
            try:
                found.append(self.get(set_id))
            except LabError:
                continue
        return found

    def running(self) -> dict | None:
        """A copy of the plan of the set being written now, or None."""
        with self._lock:
            return dict(self._running) if self._running is not None else None

    def funnel(self, set_id: str) -> dict | None:
        """The set's `funnel.json`, or None when there is none or it cannot be read."""
        return self.store.read_json(set_id, "funnel.json", limit=8 * 1024 * 1024)

    def rows(self, set_id: str) -> list[dict]:
        """The set's kept lines (`set.jsonl`) with their labels and split."""
        return self.store.read_rows(set_id, "set.jsonl")

    def _counted(self, record: dict) -> dict:
        generated = self.journal(record["id"]).entries()
        labelled = self.relabels(record["id"]).entries()
        ok_calls = {entry.get("call") for entry in generated if entry.get("ended") == "ok"}
        ok_texts = {entry.get("text") for entry in labelled if entry.get("ended") == "ok"}
        return {"phase": record.get("phase"), "planned": record.get("calls"), "generated": len(ok_calls),
                "generation_not_ok": len([e for e in generated if e.get("ended") != "ok"]),
                "labelled": len(ok_texts), "labelling_not_ok": len([e for e in labelled if e.get("ended") != "ok"])}

    # ---- start, stop, resume (only these contact Ollama, each by a press) ----

    def _check_can_start(self) -> None:
        if self._closed:
            raise _closed()
        ollama.local_only_required()
        other = self.others()
        if other:
            raise _refused("distil_shared", f"Other Ollama work is going ({'; '.join(other)}), and its calls would "
                           "share Ollama with this set's.", "Wait for it to finish, then start the set.")
        with self._lock:
            if self._running is not None:
                raise _refused("distil_busy", "A set is already being written.", "Wait for it or stop it.")

    def start(self, spec: dict) -> dict:
        """Check the plan and the teacher, write `plan.json`, and run the job in the background."""
        settings, refusals = self.pipeline.settings(spec if isinstance(spec, dict) else {})
        if refusals:
            raise _refused("distil_plan_refused", f"This plan cannot run: {refusals[0]}", "Change the plan.", 422)
        self._check_can_start()
        if len(self.store.ids()) >= MAX_SETS:
            raise _refused("distil_sets_full", f"The lab keeps at most {MAX_SETS} sets.", "Delete a set first.")
        if self.store.total_bytes() >= MAX_SETS_BYTES:
            raise _refused("distil_sets_full", f"The sets kept use {MAX_SETS_BYTES // (1024 * 1024)} MiB, the most "
                           "the lab keeps.", "Delete a set first.")
        planned = self.pipeline.planned_calls(settings)
        facts = self.describe(settings["model"])  # by the press: the version and digest now
        record = {"v": VERSION, "id": new_id(), "settings": settings, "calls": len(planned),
                  "teacher": facts, "state": "running", "phase": "generating", "created": _now(), "runs": [],
                  "error": None}
        return self._launch(record)

    def resume(self, set_id: str) -> dict:
        """Resume a stopped, failed or left-running set in the background; refused when the teacher has changed."""
        record = self.store.read_plan(set_id) if self.store.valid(set_id) else None
        if record is None:
            raise _missing()
        if record.get("state") not in RESUMABLE:
            raise _refused("distil_resume", "Only a stopped, failed or left-running set can be resumed.",
                           "Start a new set instead.")
        self._check_can_start()
        facts = self.describe(record["settings"]["model"])
        before = record.get("teacher") or {}
        if facts.get("digest") != before.get("digest") or facts.get("version") != before.get("version"):
            raise _refused("distil_teacher_changed", "The teacher has changed since this set was made (Ollama's "
                           "version or the model's digest is not the one recorded), so a resumed set would have two "
                           "teachers.", "Start a new set.")
        record.update(state="running", error=None)
        return self._launch(record)

    def _launch(self, record: dict) -> dict:
        with self.admission:
            other = self.others()
            if other:
                raise _refused("distil_shared", f"Other Ollama work is going ({'; '.join(other)}), and its calls would "
                               "share Ollama with this set's.", "Wait for it to finish, then start the set.")
            return self._mark_running(record)

    def _mark_running(self, record: dict) -> dict:
        with self._lock:
            if self._closed:
                raise _closed()
            if self._running is not None:
                raise _refused("distil_busy", "A set is already being written.", "Wait for it or stop it.")
            record["runs"] = [*record.get("runs", []), {"started": _now(), "ended": None, "state": None,
                                                        "reason": None, "load_start": self.load(), "load_end": None}]
            self.store.write_plan(record)
            self._running = record
            self._progress = self._counted(record)
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(record,), name=THREAD, daemon=True)
            self._thread.start()
            return {**json.loads(json.dumps(record)), "progress": dict(self._progress)}

    def stop(self, set_id: str) -> dict:
        """Stop after the call in flight: it finishes, is journalled, and the job ends `stopped`."""
        with self._lock:
            if self._running is not None and self._running["id"] == set_id and self._running["state"] == "running":
                self._running["state"] = "stopping"
                self._stop.set()
        return self.get(set_id)

    def wait(self, seconds: float | None = None) -> None:
        """Wait for the job's thread to end, for at most `seconds` (None: for as long as it takes)."""
        thread = self._thread
        if thread is not None:
            thread.join(seconds)

    def shutdown(self) -> None:
        """Stop the job going after its call in flight, wait for it, and refuse every start from now on."""
        with self._lock:
            self._closed = True
            if self._running is not None and self._running["state"] == "running":
                self._running["state"] = "stopping"
            self._stop.set()
        self.wait(ollama.DISTIL_GENERATE.overall_seconds + 10)

    # ---- re-run cleaning (contacts nothing) ----

    def clean(self, set_id: str, cleaning: dict | None = None) -> dict:
        """Run the funnel again on the set's journals with other switches and write its record and lines.

        Refused while the set is being written; contacts nothing."""
        record = self.store.read_plan(set_id) if self.store.valid(set_id) else None
        if record is None:
            raise _missing()
        with self._lock:
            if self._running is not None and self._running["id"] == set_id:
                raise _refused("distil_set_busy", "This set is being written now.", "Wait for it or stop it.")
        return self._finish(record, cleaning or {})

    def _finish(self, record: dict, cleaning: dict) -> dict:
        planned = self.pipeline.planned_calls(record["settings"])
        funnel, rows = self.pipeline.clean(record["settings"], planned, self.journal(record["id"]).entries(),
                                           self.relabels(record["id"]).entries(), cleaning)
        funnel = {**funnel, "set_id": record["id"], "made": _now(), "state": record.get("state")}
        self.store.write_json(record["id"], "funnel.json", funnel, limit=8 * 1024 * 1024)
        self.store.write_rows(record["id"], "set.jsonl", rows)
        return funnel

    # ---- the job's thread ----

    def _entry(self, sent: Sent, body: bytes, **fields) -> dict:
        try:
            reply = {"reply": sent.reply.decode("utf-8")}
        except UnicodeDecodeError:
            reply = {"reply_base64": base64.b64encode(sent.reply).decode("ascii")}
        return {"v": VERSION, **fields, "request_sha256": sha256(body), "ended": sent.ended, "status": sent.status,
                **reply, "reply_sha256": sha256(sent.reply), "reply_bytes": len(sent.reply), "lab_ms": sent.lab_ms,
                "metrics": metrics(sent.reply), "error": sent.error, "at": _now(),
                "load_1m": self.load().get("load_1m"), "other_ollama_work": self.others()}

    def _advance(self, entry: dict, key: str) -> None:
        with self._lock:
            progress = dict(self._progress or {})
            if entry["ended"] == "ok":
                progress[key] = progress.get(key, 0) + 1
            else:
                progress[f"{key}_not_ok"] = progress.get(f"{key}_not_ok", 0) + 1
            found = entry["metrics"]
            if found.get("eval_count") and found.get("eval_duration"):
                progress["tokens_per_second"] = round(found["eval_count"] / (found["eval_duration"] / 1e9), 1)
            progress["load_1m"] = entry["load_1m"]
            progress["last_lab_ms"] = entry["lab_ms"]
            self._progress = progress

    def _pass(self, items, journal, key: str, deadline: float) -> tuple[str | None, dict | None]:
        """Send each `(fields, body)` in turn; the state and error that end the pass early, or (None, None)."""
        failing: list[dict] = []
        for fields, body in items:
            if self._stop.is_set():
                return "stopped", None
            if self.clock() >= deadline:
                return "stopped", {"code": "distil_time_limit", "message": f"The job reached its limit of "
                                   f"{round(self.max_seconds / 60)} minutes and stopped after its last call. "
                                   "Resume continues."}
            ollama.local_only_required()
            sent = send(body, self.pipeline.limits(key), self.transport)
            entry = self._entry(sent, body, **fields)
            try:
                journal.append(entry)
            except EntryTooLarge:
                entry = {**entry, "reply": None, "reply_base64": None, "ended": "too_large_to_keep"}
                journal.append(entry)
            except JournalFull:
                return "failed", {"code": "distil_journal_full", "message": "The set's journal reached its limit, so "
                                  "this reply was not kept. The calls so far are kept."}
            self._advance(entry, key)
            failing = failing + [entry] if entry["ended"] != "ok" else []
            if len(failing) >= FAILURES_IN_A_ROW:
                last = failing[-1]
                return "failed", {"code": "distil_calls_failing", "message": f"Ollama refused or failed "
                                  f"{FAILURES_IN_A_ROW} calls in a row; the last ended {last['ended']}. The calls so "
                                  "far are kept; Resume continues."}
        return None, None

    def _generation_items(self, record: dict):
        settings = record["settings"]
        done = {entry.get("call") for entry in self.journal(record["id"]).entries() if entry.get("ended") == "ok"}
        for call in self.pipeline.planned_calls(settings):
            if call.number in done:
                continue
            body = self.pipeline.generation_body(settings, call)
            yield {"kind": "generate", "call": call.number, "meta": call.meta, "options": body.get("options")}, \
                encode(body)

    def _labelling_items(self, record: dict, texts: list[str]):
        model = record["settings"]["model"]
        done = {entry.get("text") for entry in self.relabels(record["id"]).entries() if entry.get("ended") == "ok"}
        for text in texts:
            if text in done:
                continue
            yield {"kind": "label", "text": text}, encode(self.pipeline.labelling_body(model, text))

    def _set_phase(self, record: dict, phase: str) -> None:
        with self._lock:
            self._running["phase"] = phase
            record["phase"] = phase
            self._progress = {**(self._progress or {}), "phase": phase}
        self.store.write_plan({**record, "state": "running"})

    def _run(self, record: dict) -> None:
        state, error = "complete", None
        deadline = self.clock() + self.max_seconds
        try:
            self._set_phase(record, "generating")
            ended, error = self._pass(self._generation_items(record), self.journal(record["id"]), "generated",
                                      deadline)
            if ended is None:
                planned = self.pipeline.planned_calls(record["settings"])
                texts, _ = self.pipeline.to_label(record["settings"], planned, self.journal(record["id"]).entries(),
                                                  {})
                with self._lock:
                    self._progress = {**(self._progress or {}), "to_label": len(texts)}
                self._set_phase(record, "labelling")
                ended, error = self._pass(self._labelling_items(record, texts), self.relabels(record["id"]),
                                          "labelled", deadline)
            if ended is not None:
                state = ended
            else:
                self._set_phase(record, "done")
        except LabError as failure:
            state, error = "failed", {"code": failure.code, "message": failure.message}
        except Exception:  # noqa: BLE001 - a job never leaves its record running
            state, error = "failed", {"code": "distil_failed", "message": "The job stopped on an error."}
        finally:
            with self._lock:
                final = {**self._running, "state": state, "error": error}
                final["runs"] = [*final["runs"][:-1], {**final["runs"][-1], "ended": _now(), "state": state,
                                                       "reason": (error or {}).get("code"),
                                                       "load_end": self.load()}]
            try:
                self._finish(final, {})
            except Exception:  # noqa: BLE001 - the record is still written below
                final["funnel_error"] = "The funnel could not be run on this set's journals."
            try:
                self.store.write_plan(final)
            except (OSError, ValueError):
                pass
            with self._lock:
                self._running = None
                self._progress = None
