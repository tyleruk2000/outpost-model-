"""Freeze recorded turns into a case set, then replay each saved request to several models.

A replay sends the exact saved request body to the local Ollama with one field changed:
``model``. The messages, the passages inside them, the tools and the settings stay as
Outpost sent them, so a difference in the reply comes from the model (and from sampling:
Outpost sets a temperature, so the same model can answer differently on another try).
Tool rounds are not run again: a replay is one request and its reply.
"""

import base64
import json
import logging
import re
import os
import threading
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama
from modellab.knowledge.ollama_transport import REPLAY, WARM_UP, local_tag, not_running, whole_characters

from . import store
from .context import OUTPOST_REVISION, describe, split
from .outpost_eval import Untranslatable, given_passages, judge, read_questions

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 4 * 1024 * 1024
# The reply budgets and the time limits are the transport's (``ollama_transport.REPLAY``
# for each case, ``WARM_UP`` for the warm-up).
UNSAVED = {"code": "outpost_chat_unsaved", "message": "The lab could not save this comparison, so it stopped. Replies saved before that are kept.",
           "hint": "Check the free space and permissions of the lab's data folder, then start the comparison again."}
# A comparison whose first save failed, so it never started (lab-3z9).
UNSTARTED = {**UNSAVED, "message": "The lab could not save this comparison, so it did not start."}
# A comparison saved, whose thread could not be made (lab-3z9).
NOT_STARTED = {"code": "outpost_chat_not_started", "message": "The lab could not start this comparison.",
               "hint": "Try again. If it happens again, restart the lab."}

# A comparison saved as running that no run in this lab is behind: the lab process that ran
# it stopped (closed, killed or crashed) before it finished (lab-xyv).
INTERRUPTED = {"code": "outpost_chat_interrupted",
               "message": "The lab stopped while this comparison was running. Replies saved before that are kept.",
               "hint": "To replay every case, start a new comparison from the case set."}


def too_large() -> dict:
    """Why a comparison stopped when its record outgrew ``store.MAX_RECORD_BYTES``. The
    record keeps each reply's text, thinking and tool calls; the exact bytes are kept
    beside it, so they do not count towards the limit."""
    limit = store.MAX_RECORD_BYTES
    size = f"{limit // 2**20} MiB" if limit % 2**20 == 0 else f"{limit:,} bytes"
    return {"code": "outpost_chat_too_large",
            "message": f"This comparison's record grew larger than the lab keeps ({size}), so it stopped. Replies saved before that are kept.",
            "hint": "The record holds every reply's text and thinking. Start a comparison with fewer cases or fewer models."}


VERDICT_GRADES = {"correct": "right", "correct-uncited": "right", "missed": "wrong", "not-retrieved": "wrong",
                  "wrong": "wrong", "refused": "declined", "made-up": "wrong", "failed": None}


def _error(error: Exception) -> dict:
    if isinstance(error, LabError):
        return {"code": error.code, "message": error.message, "hint": error.hint}
    return {"code": "outpost_chat_failed", "message": "The replay could not finish.", "hint": "Try again."}


def _final_request(capture: dict, turn_id: str) -> dict | None:
    """The last complete native chat exchange of a turn: the request that produced its answer."""
    rows = [e for e in capture["exchanges"] if e.get("turn_id") == turn_id and e["method"] == "POST"
            and e["path"] == "/api/chat" and e["state"] == "complete"]
    return rows[-1] if rows else None


# [excerpt: outpost_replay]
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def replay_body(saved: bytes, model: str) -> bytes:
    """The saved request with only ``model`` changed. Every other field keeps its value."""
    body = json.loads(saved)
    body["model"] = model
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    # A lone surrogate escape such as "\ud800" (half of a UTF-16 pair, lab-5rj.7) is not a
    # character UTF-8 can hold. Write it back as the escape it was read from, in the
    # lower-case form JavaScript's JSON.stringify uses, so the bytes match Outpost's.
    return _LONE_SURROGATE.sub(lambda match: f"\\u{ord(match[0]):04x}", text).encode("utf-8")


def read_stream(lines, clock):
    """Read Ollama's streamed (or single) reply: text, thinking, tool calls, the final counts.

    ``clock()`` gives milliseconds since the request was sent; the first line carrying
    reply or thinking text sets the time to first token, as the lab measured it."""
    reply = {"content": "", "thinking": "", "tool_calls": [], "done": False, "done_reason": None,
             "usage": {}, "timings_ns": {}, "first_token_ms": None, "first_answer_ms": None, "error": None}
    for line in lines:
        if not line.strip():
            continue
        # A lone surrogate escape in the reply reads as U+FFFD, so the record can be saved
        # (lab-bl5); the response bytes keep the escape.
        event = whole_characters(json.loads(line))
        if not isinstance(event, dict) or not isinstance(event.get("message") or {}, dict):
            raise ValueError("a reply line that is not a chat event")
        if event.get("error"):
            reply["error"] = str(event["error"])[:500]
        message = event.get("message") or {}
        if (message.get("content") or message.get("thinking")) and reply["first_token_ms"] is None:
            reply["first_token_ms"] = clock()
        if message.get("content") and reply["first_answer_ms"] is None:
            reply["first_answer_ms"] = clock()
        reply["content"] += message.get("content") or ""
        reply["thinking"] += message.get("thinking") or ""
        reply["tool_calls"].extend(message.get("tool_calls") or [])
        if event.get("done") is True:
            reply["done"] = True
            reply["done_reason"] = event.get("done_reason")
            for key in ("prompt_eval_count", "eval_count", "prompt_eval_cached_count"):
                if type(event.get(key)) is int:
                    reply["usage"][key] = event[key]
            for key in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
                if type(event.get(key)) is int:
                    reply["timings_ns"][key] = event[key]
    return reply
# [/excerpt: outpost_replay]


def lone_surrogates(value) -> int:
    """How many lone surrogates a parsed request holds, in its keys and string values."""
    if isinstance(value, str):
        return len(_LONE_SURROGATE.findall(value))
    if isinstance(value, list):
        return sum(lone_surrogates(item) for item in value)
    if isinstance(value, dict):
        return sum(lone_surrogates(key) + lone_surrogates(item) for key, item in value.items())
    return 0


class OutpostChat:
    """Case sets and one background comparison at a time."""

    def __init__(self, data_dir, recorder, transport=None):
        self.data_dir = Path(data_dir)
        self.recorder = recorder
        self.transport = transport
        self._lock = threading.Lock()
        # Held while a comparison is registered, while a grade is saved and while anything is
        # deleted, so a deletion never removes a case set or comparison that a comparison has
        # just started on, and a grade never writes a deleted comparison back.
        self._custody = threading.Lock()
        self._active = None
        self._stop = threading.Event()
        # How each comparison this lab ran ended ({id: {"state", "error"}}), so a record whose
        # final save failed is never shown as running, even after a later comparison starts.
        self._ended: dict[str, dict] = {}

    # ---- addresses and discovery ----

    @property
    def address(self):
        return ollama.configured_endpoint()

    @property
    def checkout(self) -> Path:
        override = os.environ.get("MODELLAB_OUTPOST_CHECKOUT")
        return Path(override) if override else Path(self.recorder.runtime.source)

    @property
    def model_root(self) -> Path:
        return Path(self.recorder.runtime.model_root)

    def _client(self):
        return ollama.client(REPLAY, self.transport)

    def installed(self) -> dict:
        """Ask the local Ollama which models it has (only when the person asks)."""
        address = self.address
        try:
            with self._client() as client:
                tags = client.get("/api/tags").json()
                version = client.get("/api/version").json().get("version")
        except (httpx.HTTPError, ValueError):
            raise not_running(address) from None
        models = []
        # Cloud aliases look like local tags; leave them out, as the knowledge lab does.
        for item in ollama.installed_models(tags.get("models") or []):
            details = item.get("details") or {}
            models.append({"name": item["name"], "digest": item.get("digest"), "size": item.get("size"),
                           "parameter_size": details.get("parameter_size"), "quantization": details.get("quantization_level"),
                           "family": details.get("family")})
        return {"address": address, "version": version, "models": sorted(models, key=lambda m: m["name"])}

    def outpost_questions(self) -> dict:
        return read_questions(self.checkout)

    # ---- the context view ----

    def context(self, sid: str, eid: str) -> dict:
        capture = self.recorder.detail(sid)["capture"]
        exchange = next((e for e in capture["exchanges"] if e["id"] == eid), None)
        if exchange is None:
            raise FileNotFoundError(eid)
        if exchange["method"] != "POST" or exchange["path"] != "/api/chat":
            raise LabError("outpost_chat_not_native", "The context view reads native Ollama chat requests (POST /api/chat).",
                           "Choose a generation exchange that used the native route.", 422)
        with self.recorder.body(sid, eid, "request") as source:
            raw = source.read(MAX_REQUEST_BYTES + 1)
        if len(raw) > MAX_REQUEST_BYTES:
            raise LabError("outpost_chat_large", "This request is larger than the context view reads (4 MiB).", status=413)
        try:
            body = json.loads(raw)
            if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
                raise ValueError
        except ValueError:
            raise LabError("outpost_chat_unreadable", "This saved request is not a complete chat request.",
                           "A partial capture can stop partway through the body. Read the raw bytes instead.", 422) from None
        # A lone surrogate escape ("\ud800") reads as U+FFFD for display, as a reply does
        # (lab-xyv): no UTF-8 text, so no JSON reply, can hold it. The count tells the page to
        # say so; the size and SHA-256 below are still the saved bytes'.
        replaced = lone_surrogates(body)
        body = whole_characters(body)
        described = describe(body, capture["metadata"].get("source_revision", ""), self.model_root, exchange.get("usage"),
                             capture["metadata"].get("model_digest"))
        described.update(request_bytes=len(raw), request_sha256=store.sha256(raw), replaced_characters=replaced,
                         exchange_state=exchange["state"],
                         stop_reason=exchange.get("stop_reason"), truncate=body.get("truncate"), shift=body.get("shift"),
                         source_revision=capture["metadata"].get("source_revision"),
                         recorded_digest=capture["metadata"].get("model_digest"))
        return described

    # ---- case sets ----

    def make_set(self, name: str, turns: list[dict]) -> dict:
        try:
            questions = self.outpost_questions()
            rules_note = None
        except LabError as error:
            questions, rules_note = None, error.message
        by_text = {q["question"].strip(): q for q in (questions or {}).get("questions", [])}
        cases, skipped = [], []
        for item in turns[:store.MAX_CASES]:
            sid, tid = item["session_id"], item["turn_id"]
            capture = self.recorder.detail(sid)["capture"]
            turn = next((t for t in capture["turns"] if t["id"] == tid), None)
            exchange = _final_request(capture, tid) if turn else None
            if exchange is None:
                skipped.append({"session_id": sid, "turn_id": tid,
                                "reason": "No complete native chat request (POST /api/chat) was recorded for this turn."})
                continue
            with self.recorder.body(sid, exchange["id"], "request") as source:
                raw = source.read(MAX_REQUEST_BYTES + 1)
            try:
                body = json.loads(raw)
                assert len(raw) <= MAX_REQUEST_BYTES and isinstance(body.get("messages"), list)
            except (ValueError, AssertionError, AttributeError):
                skipped.append({"session_id": sid, "turn_id": tid, "reason": "The saved request is not a complete chat request."})
                continue
            # The summary of its settings reads a lone surrogate escape as U+FFFD, so the set
            # can be saved and shown (lab-xyv); request_base64 keeps the exact bytes.
            body = whole_characters(body)
            rule = by_text.get(turn["question"].strip())
            revision = capture["metadata"].get("source_revision", "")
            parts = split(body, revision)["parts"]
            cases.append({
                "id": f"c{len(cases) + 1}", "session_id": sid, "turn_id": tid, "exchange_id": exchange["id"],
                "question": turn["question"], "recorded_model": capture["metadata"]["model"],
                "recorded_digest": capture["metadata"].get("model_digest"), "outpost_revision": revision,
                "request_sha256": store.sha256(raw), "request_bytes": len(raw),
                "request_base64": base64.b64encode(raw).decode("ascii"),
                "settings": {"options": body.get("options"), "think": body.get("think"), "stream": body.get("stream"),
                             "tools": len(body.get("tools") or []), "truncate": body.get("truncate"), "shift": body.get("shift")},
                "recorded_usage": exchange.get("usage") or {},
                "passages": len([p for p in parts if p["kind"] == "passage"]),
                "outpost_rule": None if rule is None else {"id": rule["id"], "question": rule,
                                                            "titles": questions["titles"]},
            })
        if not cases:
            raise LabError("outpost_chat_no_cases", "None of the chosen turns has a complete recorded chat request.",
                           "Choose turns whose model exchange finished, then freeze them again.", 422)
        record = {"version": 1, "id": uuid4().hex, "name": name, "created_at": store.now(), "cases": cases,
                  "skipped": skipped, "outpost_questions": None if questions is None else {
                      "checkout": questions["checkout"], "files": questions["files"], "git": questions["git"]},
                  "outpost_questions_note": rules_note}
        store.save_set(self.data_dir, record)
        return record

    def sets(self):
        found = []
        for name in store.names(self.data_dir, "sets"):
            if name.endswith(".json"):
                try:
                    found.append(store.set_summary(store.load_set(self.data_dir, name[:-5])))
                except LabError:
                    continue
        return sorted(found, key=lambda s: s["created_at"], reverse=True)

    def runs(self):
        found = []
        for name in store.names(self.data_dir, "runs"):
            try:
                shown = self.shown(store.load_run(self.data_dir, name))
            except LabError:  # damaged, or deleted since it was listed
                continue
            found.append({k: shown[k] for k in ("id", "set_id", "set_name", "created_at", "state", "models")})
        return sorted(found, key=lambda s: s["created_at"], reverse=True)

    # ---- comparisons saved as running ----

    def shown(self, record: dict) -> dict:
        """The saved record as it should read now. One saved as "running" is running only while
        this lab runs it: if this lab ran it and it ended without saving that, it reads as it
        ended; if no run in this lab was behind it, it reads as interrupted (not saved here;
        ``settle_left_running`` saves it when the lab starts)."""
        if record.get("state") != "running":
            return record
        with self._lock:
            # ``start`` registers a comparison before its first save and ``_run`` records how
            # it ended before letting go, so a record read as running that is neither active
            # nor ended here was left by another lab process.
            active = self._active
            if active and active["id"] == record.get("id") and active["state"] in ("running", "stopping"):
                return record
            ended = self._ended.get(record.get("id"))
        if ended:
            # It ended here, perhaps after this record was read: the reading can be older than
            # the final save, with fewer results. ``_run`` records the ending only after that
            # save (or its failure), so read the record again: it is what the comparison left.
            # Only if that still says running (the final save failed) does the ending in
            # memory say how it ended.
            record = store.load_run(self.data_dir, record["id"])
            if record.get("state") != "running":
                return record
        return {**record, **(ended or {"state": "interrupted", "error": INTERRUPTED})}

    def settle_left_running(self) -> list[str]:
        """Save as interrupted every comparison saved as running that this lab is not running:
        the lab process that ran it stopped. Called when the lab starts. Only ``state`` and
        ``error`` change; the saved replies are kept. Returns the ids settled."""
        settled = []
        with self._custody:  # no comparison starts, no grade is saved and nothing is deleted meanwhile
            for name in store.names(self.data_dir, "runs"):
                try:
                    record = store.load_run(self.data_dir, name)
                except LabError:
                    continue
                shown = self.shown(record)
                if shown["state"] != "interrupted" or record.get("state") != "running":
                    continue
                record.pop("person_grades", None)
                try:
                    store.save_run(self.data_dir, {**record, "state": "interrupted", "error": INTERRUPTED})
                except Exception:  # noqa: BLE001 - reading it still says interrupted (``shown``)
                    logger.warning("Could not save Outpost chat comparison %s as interrupted", name, exc_info=True)
                    continue
                settled.append(name)
        return settled

    # ---- comparison ----

    def active(self):
        with self._lock:
            return self._active and dict(self._active)

    def start(self, set_id: str, models: list[str], warm_up: bool = False) -> dict:
        # The same operator attestation the knowledge-base lab needs before Ollama generates.
        ollama.local_only_required()
        case_set = store.load_set(self.data_dir, set_id)
        if not 1 <= len(models) <= 4 or len(set(models)) != len(models):
            raise LabError("outpost_chat_models", "Choose between one and four different installed models.", status=422)
        if any(not local_tag(m) for m in models):
            raise LabError("outpost_chat_models", "Choose local Ollama models by their full tag.", status=422)
        found = {m["name"]: m for m in self.installed()["models"]}
        missing = [m for m in models if m not in found]
        if missing:
            raise LabError("ollama_model_missing", f"Ollama does not have {', '.join(missing)} installed.",
                           f"Install it yourself with: ollama pull {missing[0]}. The lab does not download models.", 422)
        record = {"version": 1, "id": uuid4().hex, "set_id": set_id, "set_name": case_set["name"], "created_at": store.now(),
                  "state": "running", "error": None, "address": self.address,
                  "models": [{"name": m, "digest": found[m]["digest"], "size": found[m]["size"],
                              "parameter_size": found[m]["parameter_size"], "quantization": found[m]["quantization"],
                              "memory": None, "warm_up_result": None} for m in models],
                  # Every case goes to the first model, then every case to the next: the order is
                  # saved so the screen can say which requests could reuse what Ollama kept.
                  "order": "model_by_model", "warm_up": warm_up, "results": []}
        with self._custody:
            case_set = store.load_set(self.data_dir, set_id)  # again: it may have been deleted meanwhile
            with self._lock:
                if self._active and self._active["state"] in ("running", "stopping"):
                    raise LabError("outpost_chat_busy", "A comparison is already running.", "Wait for it or stop it.", 409)
                before = self._active
                self._active = {"id": record["id"], "set_id": set_id, "state": "running", "done": 0,
                                "total": len(models) * len(case_set["cases"])}
                self._stop.clear()
            # From here every way out either hands the comparison to its thread (whose
            # ``finally`` says how it ended) or says here how it ended, so it never stays
            # running with nothing behind it (lab-3z9).
            try:
                store.save_run(self.data_dir, record)
            except Exception:  # noqa: BLE001 - any failure to write is stated, not raised as it is
                self._unstarted(record, before)
                raise LabError(status=500, **UNSTARTED) from None
            try:
                threading.Thread(target=self._run, args=(record, case_set), name="outpost-chat-replay", daemon=True).start()
            except Exception:  # noqa: BLE001 - such as "can't start new thread"
                logger.warning("Could not start the Outpost chat comparison %s", record["id"], exc_info=True)
                record.update(state="failed", error=NOT_STARTED)
                self._settle(record)
                with self._lock:
                    self._active.update(state=record["state"], error=record["error"])
                    self._ended[record["id"]] = {"state": record["state"], "error": record["error"]}
                raise LabError(status=503, **NOT_STARTED) from None
        return self.active()

    def _unstarted(self, record, before):
        """The comparison's first save failed: it never started. Remove what that save may
        have left, so nothing half made is listed; if even that fails, try to save it as
        failed. Then the lab is as it was before, and a record left saying running reads as
        failed here (``shown``). Called under ``_custody``, not ``_lock``: it writes."""
        try:
            store.discard_run(self.data_dir, record["id"])
        except Exception:  # noqa: BLE001 - then say on disk, if the disk allows, that it failed
            logger.warning("Could not remove the unstarted Outpost chat comparison %s", record["id"], exc_info=True)
            try:
                store.save_run(self.data_dir, {**record, "state": "failed", "error": UNSTARTED})
            except Exception:  # noqa: BLE001 - the service's own state still says it failed
                pass
        with self._lock:
            self._active = before
            self._ended[record["id"]] = {"state": "failed", "error": UNSTARTED}

    def stop(self):
        with self._lock:
            if self._active and self._active["state"] == "running":
                self._active["state"] = "stopping"
                self._stop.set()
        return self.active()

    def _run(self, record, case_set):
        try:
            for n, model in enumerate(record["models"], 1):
                now = {m["name"]: m["digest"] for m in self.installed()["models"]}
                if now.get(model["name"]) != model["digest"]:
                    raise LabError("ollama_model_changed", f"{model['name']} changed or disappeared in Ollama during the comparison.",
                                   "Start the comparison again.", 409)
                if record.get("warm_up"):
                    model["warm_up_result"] = self._warm_up(record, case_set["cases"][0], n, model["name"])
                    store.save_run(self.data_dir, record)
                for case in case_set["cases"]:
                    if self._stop.is_set():
                        raise InterruptedError
                    record["results"].append(self._one(record, case, model["name"]))
                    store.save_run(self.data_dir, record)
                    with self._lock:
                        self._active["done"] += 1
                    # A stop during the final stream has no next case to catch it.
                    # Keep the partial reply and its bytes, then settle as stopped.
                    if self._stop.is_set():
                        raise InterruptedError
                model["memory"] = self._memory(model["name"])
            record["state"] = "complete"
        except InterruptedError:
            record["state"] = "stopped"
        except Exception as error:  # Saved, with every result that finished before it.
            record.update(state="failed", error=_error(error))
        try:
            self._settle(record)
        finally:
            # Whatever happened above, the comparison is no longer running (lab-bl5).
            with self._lock:
                self._active.update(state=record["state"], error=record["error"])
                self._ended[record["id"]] = {"state": record["state"], "error": record["error"]}

    def _settle(self, record):
        """Save the finished record. If it cannot be written, mark the record as last saved
        failed instead, with a stated error, so the comparison never stays "running"."""
        try:
            store.save_run(self.data_dir, record)
            return
        except LabError as error:
            # Refused for its size is not a write failure: say what was too large (lab-xyv).
            failure = too_large() if error.code == "outpost_chat_large" else UNSAVED
        except Exception:  # noqa: BLE001 - any failure to write is stated, not raised
            failure = UNSAVED
        record.update(state="failed", error=failure)
        try:
            last = store.load_run(self.data_dir, record["id"])
            last.pop("person_grades", None)
            store.save_run(self.data_dir, {**last, "state": "failed", "error": failure})
        except Exception:  # noqa: BLE001 - the service's own state still says it failed
            pass

    def _memory(self, model):
        """What Ollama's /api/ps reported holding for the model just after its cases."""
        try:
            with self._client() as client:
                running = client.get("/api/ps").json().get("models") or []
        except (httpx.HTTPError, ValueError):
            return None
        row = next((r for r in running if r.get("name") == model or r.get("model") == model), None)
        return None if row is None else {"size": row.get("size"), "size_vram": row.get("size_vram"),
                                         "context_length": row.get("context_length")}

    def _warm_up(self, record, case, n, model) -> dict:
        """Ask Ollama to load the model before timing: the first case's request with no
        messages and no tools (Ollama's way to load a model without generating). Every other
        field is kept, because on Ollama 0.40.16 a loading request without the case's
        ``truncate`` and ``shift`` was followed by a second load on the first case (measured
        on the owner's Mac, 6 December 2026). Only when the person chose it; the exact bytes
        both ways are kept as evidence."""
        saved = json.loads(base64.b64decode(case["request_base64"]))
        body = {key: value for key, value in saved.items() if key not in ("messages", "tools", "format")}
        body.update(model=model, messages=[], stream=False)
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        # A lone surrogate escape is written back as recorded, as `replay_body` does (lab-5rj.7).
        raw = _LONE_SURROGATE.sub(lambda match: f"\\u{ord(match[0]):04x}", text).encode("utf-8")
        store.save_evidence(self.data_dir, record["id"], f"warmup-{n}.request", raw)
        result = {"http_status": None, "total_ms": None, "load_duration_ms": None, "error": None}
        sent = perf_counter()
        received = bytearray()
        try:
            # Read as it arrives, within the warm-up's own byte budget and time limit (``WARM_UP``).
            with ollama.client(WARM_UP, self.transport) as client, \
                    ollama.stream_chat(client, raw, WARM_UP, received) as (status, chunks):
                result["http_status"] = status
                for _ in chunks:
                    pass
            answer = json.loads(received or b"{}")
            if not isinstance(answer, dict):
                raise ValueError("a warm-up reply that is not an object")
            load = answer.get("load_duration")
            result["load_duration_ms"] = round(load / 1e6, 1) if type(load) is int else None
        except httpx.HTTPError:
            result["error"] = _error(not_running(self.address))
        except LabError as error:
            result["error"] = _error(error)
        except ValueError:
            result["error"] = {"code": "ollama_reply", "message": "Ollama's reply to the warm-up could not be read.", "hint": None}
        result["total_ms"] = round((perf_counter() - sent) * 1000, 1)
        store.save_evidence(self.data_dir, record["id"], f"warmup-{n}.response", bytes(received))
        return result

    # ---- deleting, always after a preview ----
    #
    # Case sets and comparisons are deleted through the lab's shared preview and confirmation
    # (modellab/deletion.py; the kinds are in modellab/deletion_evidence_kinds.py). The kinds
    # ask `_running` what is working and hold `_custody` while they remove.

    def _running(self, run_ids=(), set_id=None) -> bool:
        with self._lock:
            active = self._active
            return bool(active and active["state"] in ("running", "stopping")
                        and (active["id"] in run_ids or (set_id is not None and active.get("set_id") == set_id)))

    def _one(self, record, case, model) -> dict:
        """Send one saved request to one model; keep the exact bytes both ways."""
        saved = base64.b64decode(case["request_base64"])
        body = replay_body(saved, model)
        index = len(record["results"]) + 1
        store.save_evidence(self.data_dir, record["id"], f"{index}.request", body)
        result = {"index": index, "case_id": case["id"], "model": model, "state": "complete", "error": None,
                  "http_status": None, "request_sha256": store.sha256(body), "request_bytes": len(body),
                  # Computed: written out with the recorded model, would the lab's bytes be the recorded bytes?
                  # Then the bytes sent differ from the recording only in the model field.
                  "request_matches_recorded": replay_body(saved, json.loads(saved).get("model")) == saved,
                  "response_bytes": 0, "first_byte_ms": None, "total_ms": None, "reply": None, "outpost_grade": None}
        raw = bytearray()
        sent = perf_counter()

        def clock():
            return round((perf_counter() - sent) * 1000, 1)

        def lines(chunks):
            # Lines as they arrive, so the first text is timed when it reaches the lab. The
            # transport keeps every byte in ``raw`` and refuses a reply over the budget.
            pending = b""
            for chunk in chunks:
                if result["first_byte_ms"] is None:
                    result["first_byte_ms"] = clock()
                if self._stop.is_set():
                    result["state"] = "stopped"
                    return
                pending += chunk
                *complete, pending = pending.split(b"\n")
                for line in complete:
                    yield line.decode("utf-8")
            if pending.strip():
                yield pending.decode("utf-8")

        try:
            with self._client() as client, ollama.stream_chat(client, body, REPLAY, raw) as (status, chunks):
                result["http_status"] = status
                result["reply"] = read_stream(lines(chunks), clock)
        except httpx.HTTPError:
            result.update(state="failed", error=_error(not_running(self.address)))
        except LabError as error:
            result.update(state="failed", error=_error(error))
        except (ValueError, UnicodeDecodeError):
            result.update(state="failed", error={"code": "ollama_reply", "message": "Ollama's reply could not be read.",
                                                  "hint": "The exact response bytes are saved with this comparison."})
        result["total_ms"] = clock()
        store.save_evidence(self.data_dir, record["id"], f"{index}.response", bytes(raw))
        result["response_bytes"] = len(raw)
        reply = result["reply"]
        if result["state"] == "complete":
            if (result["http_status"] or 0) >= 400:
                message = (reply or {}).get("error") or f"Ollama answered HTTP {result['http_status']}."
                result.update(state="failed", error={"code": "ollama_http", "message": message, "hint": None})
            elif reply and reply["error"]:
                result.update(state="failed", error={"code": "ollama_error", "message": reply["error"], "hint": None})
            elif reply and not reply["done"]:
                result["state"] = "partial"
        result["outpost_grade"] = self._grade(case, result)
        return result

    def _grade(self, case, result):
        rule = case["outpost_rule"]
        if rule is None or result["reply"] is None:
            return None
        body = json.loads(base64.b64decode(case["request_base64"]))
        given = given_passages(split(body, case["outpost_revision"])["parts"], rule["titles"])
        failure = None if result["state"] == "complete" else (result["error"] or {}).get("code", result["state"])
        try:
            judged = judge(rule["question"], {"outcome": "answered", "text": result["reply"]["content"], "given": given,
                                              "cut_short": result["reply"]["done_reason"] == "length", "failure": failure})
        except Untranslatable as error:
            # Refused rather than guessed: the person grades this reply instead.
            return {"verdict": "not-graded", "grade": None, "question_id": rule["id"], "given": len(given),
                    "reason": f"One of the rule's patterns uses {error}, which the lab does not translate from JavaScript.",
                    "retrieved": None, "refused": False, "asked": True,
                    "faults": {"invented": False, "everything": False, "after_refusal": False, "none": False}}
        return {**judged, "question_id": rule["id"], "grade": VERDICT_GRADES[judged["verdict"]], "given": len(given)}

    def grade(self, run_id, case_id, model, grade, note):
        # Under the custody lock, so a grade never writes a comparison's folder back while a
        # deletion removes it: once it is gone, loading it says so.
        with self._custody:
            return self._grade_saved(run_id, case_id, model, grade, note)

    def _grade_saved(self, run_id, case_id, model, grade, note):
        record = store.load_run(self.data_dir, run_id)
        if not any(r["case_id"] == case_id and r["model"] == model for r in record["results"]):
            raise LabError("outpost_chat_missing", "That case and model are not in this comparison.", status=404)
        grades = record["person_grades"]
        key = f"{case_id}|{model}"
        if grade is None:
            grades.pop(key, None)
        else:
            grades[key] = {"grade": grade, "note": note, "at": store.now()}
        store.save_grades(self.data_dir, run_id, grades)
        return grades
