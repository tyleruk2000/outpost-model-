"""Freeze recorded turns into a case set, then replay each saved request to several models.

A replay sends the exact saved request body to the local Ollama with one field changed:
``model``. The messages, the passages inside them, the tools and the settings stay as
Outpost sent them, so a difference in the reply comes from the model (and from sampling:
Outpost sets a temperature, so the same model can answer differently on another try).
Tool rounds are not run again: a replay is one request and its reply.
"""

import base64
import json
import re
import os
import threading
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from modellab import deletion
from modellab.errors import LabError
from modellab.knowledge.ollama import DEFAULT_URL, _local_tag, _remote_fields
from modellab.knowledge.ollama_transport import endpoint

from . import store
from .context import OUTPOST_REVISION, describe, split
from .outpost_eval import Untranslatable, given_passages, judge, read_questions

MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
CONNECT_SECONDS = 5
READ_SECONDS = 120
VERDICT_GRADES = {"correct": "right", "correct-uncited": "right", "missed": "wrong", "not-retrieved": "wrong",
                  "wrong": "wrong", "refused": "declined", "made-up": "wrong", "failed": None}


def _error(error: Exception) -> dict:
    if isinstance(error, LabError):
        return {"code": error.code, "message": error.message, "hint": error.hint}
    return {"code": "outpost_chat_failed", "message": "The replay could not finish.", "hint": "Try again."}


def not_running(address):
    return LabError("ollama_connection", f"Ollama is not answering at {address}.",
                    "Start Ollama on this Mac (for example, open the Ollama app), then try again.", 502)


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
        event = json.loads(line)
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


class OutpostChat:
    """Case sets and one background comparison at a time."""

    def __init__(self, data_dir, recorder, transport=None):
        self.data_dir = Path(data_dir)
        self.recorder = recorder
        self.transport = transport
        self._lock = threading.Lock()
        # Held while a comparison is registered and while anything is deleted, so a deletion
        # never removes a case set or comparison that a comparison has just started on.
        self._custody = threading.Lock()
        self._active = None
        self._stop = threading.Event()

    # ---- addresses and discovery ----

    @property
    def address(self):
        return endpoint(os.environ.get("MODELLAB_OLLAMA_URL", DEFAULT_URL))

    @property
    def checkout(self) -> Path:
        override = os.environ.get("MODELLAB_OUTPOST_CHECKOUT")
        return Path(override) if override else Path(self.recorder.runtime.source)

    @property
    def model_root(self) -> Path:
        return Path(self.recorder.runtime.model_root)

    def _client(self):
        return httpx.Client(base_url=self.address, transport=self.transport, trust_env=False, follow_redirects=False,
                            timeout=httpx.Timeout(READ_SECONDS, connect=CONNECT_SECONDS),
                            headers={"Accept-Encoding": "identity"})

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
        for item in tags.get("models") or []:
            name = item.get("name")
            # Cloud aliases look like local tags; leave them out, as the knowledge lab does.
            if _local_tag(name) and not _remote_fields(item):
                details = item.get("details") or {}
                models.append({"name": name, "digest": item.get("digest"), "size": item.get("size"),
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
        described = describe(body, capture["metadata"].get("source_revision", ""), self.model_root, exchange.get("usage"),
                             capture["metadata"].get("model_digest"))
        described.update(request_bytes=len(raw), request_sha256=store.sha256(raw), exchange_state=exchange["state"],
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
                record = store.load_run(self.data_dir, name)
            except LabError:
                continue
            found.append({k: record[k] for k in ("id", "set_id", "set_name", "created_at", "state", "models")})
        return sorted(found, key=lambda s: s["created_at"], reverse=True)

    # ---- comparison ----

    def active(self):
        with self._lock:
            return self._active and dict(self._active)

    def start(self, set_id: str, models: list[str], warm_up: bool = False) -> dict:
        # The same operator attestation the knowledge-base lab needs before Ollama generates:
        # an Ollama with cloud features on could send a request off the machine.
        if os.environ.get("MODELLAB_OLLAMA_LOCAL_ONLY") != "1":
            raise LabError("ollama_local_only", "Ollama generation requires local-only configuration.",
                           "Disable cloud features in your daemon and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab.", 403)
        case_set = store.load_set(self.data_dir, set_id)
        if not 1 <= len(models) <= 4 or len(set(models)) != len(models):
            raise LabError("outpost_chat_models", "Choose between one and four different installed models.", status=422)
        if any(not _local_tag(m) for m in models):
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
                self._active = {"id": record["id"], "set_id": set_id, "state": "running", "done": 0,
                                "total": len(models) * len(case_set["cases"])}
                self._stop.clear()
            store.save_run(self.data_dir, record)
        threading.Thread(target=self._run, args=(record, case_set), name="outpost-chat-replay", daemon=True).start()
        return self.active()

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
        store.save_run(self.data_dir, record)
        with self._lock:
            self._active.update(state=record["state"])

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
        raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        store.save_evidence(self.data_dir, record["id"], f"warmup-{n}.request", raw)
        result = {"http_status": None, "total_ms": None, "load_duration_ms": None, "error": None}
        sent = perf_counter()
        received = b""
        try:
            with self._client() as client:
                response = client.post("/api/chat", content=raw, headers={"Content-Type": "application/json"})
                result["http_status"] = response.status_code
                received = response.content[:MAX_RESPONSE_BYTES]
            answer = json.loads(received or b"{}")
            if not isinstance(answer, dict):
                raise ValueError("a warm-up reply that is not an object")
            load = answer.get("load_duration")
            result["load_duration_ms"] = round(load / 1e6, 1) if type(load) is int else None
        except httpx.HTTPError:
            result["error"] = _error(not_running(self.address))
        except ValueError:
            result["error"] = {"code": "ollama_reply", "message": "Ollama's reply to the warm-up could not be read.", "hint": None}
        result["total_ms"] = round((perf_counter() - sent) * 1000, 1)
        store.save_evidence(self.data_dir, record["id"], f"warmup-{n}.response", received)
        return result

    # ---- deleting, always after a preview ----
    #
    # A preview carries a token from the lab's shared deletion helper (modellab/deletion.py):
    # bound to what it listed (each comparison's replies and bytes) and valid for ten minutes.
    # A confirmation must bring that token back, so a comparison that grew after the preview
    # (one previewed while it ran) is refused as stale rather than deleted unseen.

    def _running(self, run_ids=(), set_id=None) -> bool:
        with self._lock:
            active = self._active
            return bool(active and active["state"] in ("running", "stopping")
                        and (active["id"] in run_ids or active.get("set_id") == set_id))

    def _require_idle(self, run_ids=(), set_id=None):
        if self._running(run_ids, set_id):
            raise LabError("outpost_chat_busy", "A comparison of this case set is running.",
                           "Stop it or wait for it to finish, then preview deletion again.", 409)


    def _runs_of(self, set_id):
        return [r for r in self.runs() if r["set_id"] == set_id]

    def _set_listing(self, set_id) -> dict:
        record = store.load_set(self.data_dir, set_id)
        runs = []
        for r in sorted(self._runs_of(set_id), key=lambda r: r["id"]):
            full = store.load_run(self.data_dir, r["id"])
            runs.append({"id": r["id"], "created_at": r["created_at"], "models": [m["name"] for m in r["models"]],
                         "replies": len(full["results"]), "bytes": store.run_bytes(self.data_dir, r["id"])})
        return {"id": set_id, "name": record["name"], "cases": len(record["cases"]),
                "bytes": store.set_bytes(self.data_dir, set_id), "runs": runs}

    def set_deletion_preview(self, set_id) -> dict:
        listing = self._set_listing(set_id)
        running = self._running([r["id"] for r in listing["runs"]], set_id)
        return {**listing, "token": deletion.issue(f"outpost-chat-set/{set_id}", listing), "running": running}

    def delete_set(self, set_id, confirmed_runs: list[str], token: str):
        with self._custody:
            listing = self._set_listing(set_id)
            current = [r["id"] for r in listing["runs"]]
            self._require_idle(current, set_id)
            stale = LabError("outpost_chat_preview_stale", "The comparisons of this case set have changed since the preview.",
                             "Preview deletion again and confirm the listed comparisons.", 409)
            if sorted(confirmed_runs) != current:
                raise stale
            deletion.check(f"outpost-chat-set/{set_id}", listing, token, stale)
            for run_id in current:
                store.delete_run(self.data_dir, run_id)
            store.delete_set(self.data_dir, set_id)

    def _run_listing(self, run_id) -> dict:
        record = store.load_run(self.data_dir, run_id)
        return {"id": run_id, "set_name": record["set_name"], "created_at": record["created_at"],
                "models": [m["name"] for m in record["models"]], "replies": len(record["results"]),
                "bytes": store.run_bytes(self.data_dir, run_id)}

    def run_deletion_preview(self, run_id) -> dict:
        listing = self._run_listing(run_id)
        return {**listing, "token": deletion.issue(f"outpost-chat-run/{run_id}", listing), "running": self._running([run_id])}

    def delete_run(self, run_id, token: str):
        with self._custody:
            listing = self._run_listing(run_id)
            self._require_idle([run_id])
            deletion.check(f"outpost-chat-run/{run_id}", listing, token,
                           LabError("outpost_chat_preview_stale", "This comparison has changed since the preview.",
                                    "Preview deletion again.", 409))
            store.delete_run(self.data_dir, run_id)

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

        def lines(response):
            # Lines as they arrive, so the first text is timed when it reaches the lab.
            pending = b""
            for chunk in response.iter_bytes():
                if result["first_byte_ms"] is None:
                    result["first_byte_ms"] = clock()
                raw.extend(chunk)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise LabError("outpost_chat_large", "Ollama's reply is larger than the lab keeps.", status=502)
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
            with self._client() as client, client.stream("POST", "/api/chat", content=body,
                                                         headers={"Content-Type": "application/json"}) as response:
                result["http_status"] = response.status_code
                result["reply"] = read_stream(lines(response), clock)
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
