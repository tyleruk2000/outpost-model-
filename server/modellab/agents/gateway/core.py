"""The gateway: ``Gateway.handle`` takes one Ollama chat body and does everything.

In order (the design's worked example, stages 1 to 7):

1. **Check** the body (``request.check``) and the caller's name; the model must be the
   route's first model or its fallback. A refused request takes no permit.
2. **Key**: ``request.key`` for the model asked, with its digest from the route.
3. **Limit**: take one permit from the caller's bucket (``bucket.Buckets``), before the
   cache is consulted, so a hit counts against the caller too. None left: 429 at once
   with ``Retry-After``.
4. **Cache**: when on and not skipped, a kept reply is answered as it is (``cached``).
5. **In flight**: at most ``MAX_IN_FLIGHT`` requests may be sending attempts to Ollama at
   once; one more is answered 503 (``full``).
6. **Attempts**: the first model, then the fallback when the first ended in a way a
   second model could help with (``FALL_BACK_ON``). Each attempt gets the smaller of the
   attempt limit and what is left of the overall limit; with less than ``MIN_ATTEMPT_SECONDS``
   left no further attempt is made.
7. **Store** a 200 reply under the key of the model that answered (a fallback's reply under
   the fallback's key, never the first model's), and **log** one line.

Clocks: ``clock`` (monotonic seconds: the bucket, the overall limit and every measured
time) and ``wall`` (seconds since 1970: the cache's expiry, which outlasts a restart, and
each line's ``at``) are given, so a test controls both.

**Keeping things while the files are damaged (phase 2).** A request is answered whatever
happens to the gateway's own files: when its log line, its kept bytes or its cache entry
cannot be written (the log is a folder or a link, the disk is full), the answer still goes
back, with ``x-gateway-log: not-kept`` when the line was lost, and ``damage()`` names each
failure for the page until **Delete the gateway's records** (``reopen`` afterwards) clears it.

**Pausing (phase 2).** ``busy()`` counts the requests being handled now, from the moment
``handle`` is entered to the moment its answer is ready (the log line written), not only
those with Ollama. ``paused()`` holds the gateway closed while its records are deleted: a
request that arrives then is answered 503 ``gateway_paused`` and writes nothing, and the
deletion refuses to start while ``busy()`` is not zero, as the lab's other deletions refuse
while their feature is working.
"""

import hashlib
import json
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime

from modellab.errors import LabError

from .. import store
from ..tasks import check as check_answer
from . import request as requests
from .bucket import Buckets
from .cache import Cache
from .log import Log
from .upstream import Attempt, send

SETTINGS = "settings.json"
MAX_SETTINGS_BYTES = 64 * 1024
MAX_IN_FLIGHT = 8
MIN_ATTEMPT_SECONDS = 1
CAPACITY = range(1, 11)
REFILL_CHOICES = (1, 2, 5, 10, 30, 60)
TTL_CHOICES = (60, 600, 3600, 86400)
ATTEMPT_CHOICES = (2, 5, 10, 20, 60)
OVERALL_CHOICES = (5, 10, 30, 45, 90, 180)
# An experiment may set its own attempt limit (the fallback experiment's 1 s, the time
# limit's 3 s): any whole number of seconds up to the largest overall limit.
MAX_OVERRIDE_SECONDS = 180
DEFAULTS = {"v": 1, "cache": {"on": True, "ttl_seconds": 600}, "limit": {"capacity": 3, "refill_seconds": 10},
            "route": None, "limits": {"attempt_seconds": 20, "overall_seconds": 45}}
# The first attempt's ends after which the fallback is tried (the design's table).
FALL_BACK_ON = {"timed_out", "not_answering", "server_error", "injected"}
CALLER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
# A routed model's name goes back in the reply's x-gateway-model header, so it is printable
# ASCII with no space (as Ollama's names are): no character a header cannot carry.
MODEL_NAME = re.compile(r"[\x21-\x7e]+\Z")
# The caller names the lab's own page and its experiments use: a program sending to the
# front door may not take one, so it cannot spend their permits.
RESERVED_CALLERS = ("page", "experiment", "burst")
SOURCES = ("page", "front_door", "experiment")
# Where a request came from, as the lab's MCP server and chat API record it.
FROM = ("this computer", "network")
CACHE_MODES = (None, "skip")
OUTCOMES = ("answered", "answered_by_fallback", "cached", "limited", "timed_out", "failed", "refused_request", "full")


def _settings_error(what: str) -> LabError:
    return LabError("gateway_settings", f"These gateway settings are not valid: {what}.",
                    "Choose from the values offered and save again.", 422)


def _model(value, what: str) -> dict:
    if not isinstance(value, dict) or set(value) != {"name", "digest"} or not isinstance(value["name"], str) \
            or not 1 <= len(value["name"]) <= requests.MAX_MODEL_CHARACTERS or not MODEL_NAME.fullmatch(value["name"]) \
            or not (value["digest"] is None or (isinstance(value["digest"], str) and len(value["digest"]) <= 128)):
        raise _settings_error(f"{what} must name a model and its digest")
    return {"name": value["name"], "digest": value["digest"]}


def _whole(value, choices) -> bool:
    """A whole number (never a boolean or a float such as 3.0) among ``choices``."""
    return type(value) is int and value in choices


def validate_settings(value) -> dict:
    """The settings as the gateway keeps them, or 422 naming what is wrong."""
    if not isinstance(value, dict) or set(value) != set(DEFAULTS) or not _whole(value["v"], (1,)):
        raise _settings_error("they must give v, cache, limit, route and limits")
    cache, limit, limits, route = value["cache"], value["limit"], value["limits"], value["route"]
    if not isinstance(cache, dict) or set(cache) != {"on", "ttl_seconds"} or not isinstance(cache["on"], bool) \
            or not _whole(cache["ttl_seconds"], TTL_CHOICES):
        raise _settings_error("the cache must be on or off with a time to live of 1, 10 or 60 minutes or 1 day")
    if not isinstance(limit, dict) or set(limit) != {"capacity", "refill_seconds"} \
            or not _whole(limit["capacity"], CAPACITY) or not _whole(limit["refill_seconds"], REFILL_CHOICES):
        raise _settings_error("the bucket holds 1 to 10 permits and gains one every 1, 2, 5, 10, 30 or 60 seconds")
    if not isinstance(limits, dict) or set(limits) != {"attempt_seconds", "overall_seconds"} \
            or not _whole(limits["attempt_seconds"], ATTEMPT_CHOICES) \
            or not _whole(limits["overall_seconds"], OVERALL_CHOICES) \
            or limits["overall_seconds"] < limits["attempt_seconds"]:
        raise _settings_error("the attempt limit is 2, 5, 10, 20 or 60 seconds and the overall limit 5, 10, 30, 45, "
                              "90 or 180 seconds, never less than the attempt limit")
    if route is not None:
        if not isinstance(route, dict) or set(route) != {"first", "fallback"}:
            raise _settings_error("the route must give a first model and a fallback or none")
        first = _model(route["first"], "the first model")
        fallback = None if route["fallback"] is None else _model(route["fallback"], "the fallback")
        if fallback is not None and fallback["name"] == first["name"]:
            raise _settings_error("the fallback must be a different model from the first")
        route = {"first": first, "fallback": fallback}
    return {"v": 1, "cache": dict(cache), "limit": dict(limit), "route": route, "limits": dict(limits)}


@dataclass
class Answer:
    status: int
    body: bytes
    headers: dict
    line: dict = field(default_factory=dict)


def _error_body(error: LabError) -> bytes:
    return json.dumps({"error": {"code": error.code, "message": error.message, "hint": error.hint}},
                      ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _usage(reply: dict | None) -> tuple[dict | None, dict | None, str | None]:
    if not isinstance(reply, dict):
        return None, None, None
    def whole(name):
        value = reply.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    usage = {n: whole(n) for n in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count")}
    timings = {n: whole(n) for n in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")}
    reason = reply.get("done_reason")
    return usage, timings, reason[:32] if isinstance(reason, str) else None


def _reply_text(raw: bytes) -> str | None:
    try:
        message = json.loads(raw).get("message")
        content = message.get("content") if isinstance(message, dict) else None
    except (ValueError, AttributeError, RecursionError):
        return None
    return content if isinstance(content, str) else None


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def folder_bytes(data_dir) -> int:
    """Every byte under ``agents/gateway/``, following no link (a link counts as itself)."""
    def size(source) -> int:
        total = 0
        for entry in source.scan():
            if entry.is_dir(follow_symlinks=False):
                with source.folder(entry.name) as child:
                    total += size(child)
            else:
                total += entry.stat(follow_symlinks=False).st_size
        return total
    try:
        with store.folder(data_dir, "gateway") as folder:
            return size(folder)
    except FileNotFoundError:
        return 0


def _agents_working(lab) -> bool:
    """Whether the Agents lab has a batch going now (its record of the last one stays after it ends)."""
    if lab is None:
        return False
    active = lab.active()
    return bool(active) and active.get("state") in ("running", "stopping")


PAUSED = LabError("gateway_paused", "The gateway's records are being deleted, so it is not taking requests for a moment.",
                  "Send again in a few seconds.", 503)


class Gateway:
    def __init__(self, data_dir, lab=None, *, clock=time.perf_counter, wall=time.time, upstream=send):
        self.data_dir, self.lab, self.clock, self.wall, self.upstream = data_dir, lab, clock, wall, upstream
        self._lock = threading.Lock()
        self.in_flight = 0
        self._handling = 0
        self._paused = False
        self._failures: dict[str, str] = {}
        self.buckets = Buckets(clock, reserved=RESERVED_CALLERS)
        self._open()

    def _open(self) -> None:
        self.settings_damage: str | None = None
        self.settings = self._load_settings()
        self.cache = Cache(self.data_dir, self.wall)
        self.log = Log(self.data_dir)

    # ---- busy, paused, damage ----

    def busy(self) -> int:
        """How many requests are being handled now (with Ollama or not)."""
        with self._lock:
            return self._handling

    @contextmanager
    def paused(self):
        """No new request is taken while this is held (each is answered 503 and writes
        nothing); requests already being handled carry on, so the holder checks ``busy``."""
        with self._lock:
            if self._paused:
                raise RuntimeError("the gateway is already paused")
            self._paused = True
        try:
            yield self
        finally:
            with self._lock:
                self._paused = False

    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def reopen(self, forget_buckets: bool = False) -> None:
        """Read the settings, cache and log again from disk (after their files were deleted),
        clearing every failure recorded. Call it while ``paused`` with nothing ``busy``."""
        with self._lock:
            if self._handling:
                raise RuntimeError("the gateway is still handling requests")
            self._failures = {}
            if forget_buckets:
                self.buckets = Buckets(self.clock, reserved=RESERVED_CALLERS)
            self._open()

    def _failed(self, part: str, message: str) -> None:
        with self._lock:
            self._failures[part] = message

    def clear_failure(self, part: str) -> None:
        """Forget a recorded failure once its cause is gone (the cache emptied)."""
        with self._lock:
            self._failures.pop(part, None)

    def damage(self) -> dict:
        """What is wrong with the gateway's files, part by part (None where nothing is)."""
        with self._lock:
            failures = dict(self._failures)
        return {"settings": self.settings_damage,
                "log": self.log.damage or failures.get("log"),
                "log_unreadable_lines": self.log.damaged,
                "bodies": failures.get("bodies"),
                "cache": self.cache.damage or failures.get("cache"),
                "cache_dropped": list(self.cache.dropped)}

    def close(self) -> None:
        """At shutdown: write the cache's hit counts, which a hit keeps in memory only."""
        try:
            self.cache.flush()
        except OSError:
            pass

    # ---- settings ----

    def _load_settings(self) -> dict:
        try:
            with store.folder(self.data_dir, "gateway") as folder, folder.open(SETTINGS, "rb") as stream:
                raw = stream.read(MAX_SETTINGS_BYTES + 1)
        except FileNotFoundError:
            return json.loads(json.dumps(DEFAULTS))
        except OSError:
            raw = b""
        try:
            if len(raw) > MAX_SETTINGS_BYTES:
                raise ValueError
            return validate_settings(json.loads(raw))
        except (ValueError, LabError, RecursionError):
            self.settings_damage = "The gateway's settings could not be read, so the starting values are used."
            return json.loads(json.dumps(DEFAULTS))

    def save_settings(self, value) -> dict:
        """Validate and write ``settings.json``; contacts nothing."""
        settings = validate_settings(value)
        raw = json.dumps(settings, ensure_ascii=False, indent=2).encode("utf-8")
        with store.folder(self.data_dir, "gateway", create=True) as folder:
            folder.write(SETTINGS, raw, durable=True)
        with self._lock:
            self.settings, self.settings_damage = settings, None
        return settings

    # ---- one request ----

    def handle(self, raw: bytes, caller: str, source: str, experiment: str | None = None,
               cache_mode: str | None = None, check_rule: dict | None = None,
               overrides: dict | None = None, origin: str | None = None,
               refused: LabError | None = None) -> Answer:
        """Answer one request; never raises for anything the request or Ollama did.

        ``cache_mode`` "skip" bypasses the cache for this request, read and write.
        ``overrides`` (experiments only): ``attempt_seconds`` and ``overall_seconds`` (whole
        seconds, 1 to 180), ``first_attempt_seconds`` (the first attempt's limit alone),
        ``fallback`` (False for none), ``inject_failure`` (True: the lab refuses the first
        attempt itself, before sending it) and ``limit`` (False: the request takes no permit).
        ``origin`` is where the request came from (``FROM``), recorded in the line's
        ``from``. ``refused``: a refusal the front door made before the body was read (a
        header it does not accept), answered and logged as ``refused_request``."""
        if source not in SOURCES:
            raise ValueError(f"unknown source {source!r}")
        if origin not in (None, *FROM):
            raise ValueError(f"unknown origin {origin!r}")
        with self._lock:
            if self._paused:
                return Answer(PAUSED.status, _error_body(PAUSED), {})
            self._handling += 1
        try:
            return self._handle(raw, caller, source, experiment, cache_mode, check_rule, overrides, origin, refused)
        finally:
            with self._lock:
                self._handling -= 1

    def _handle(self, raw, caller, source, experiment, cache_mode, check_rule, overrides, origin, refused) -> Answer:
        started = self.clock()
        at = datetime.fromtimestamp(self.wall(), UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        with self._lock:
            settings = self.settings
        line = {"v": 1, "id": self.log.next_id(at), "at": at, "caller": None, "source": source, "from": origin,
                "experiment": experiment, "key": None, "outcome": None, "status": None, "error": None,
                "model_asked": None, "model_answered": None, "bucket": None, "retry_after": None, "cache": None,
                "gateway_ms": None, "check_ms": None, "lookup_ms": None, "attempts": [], "check": None,
                "other_ollama_work": False}
        headers = {"x-gateway-request": line["id"]}

        def finish(status, body, outcome, error=None):
            line["status"], line["outcome"] = status, outcome
            line["error"] = error.code if error is not None else None
            line["gateway_ms"] = _ms(self.clock() - started)
            headers["x-gateway-ms"] = f"{line['gateway_ms']:.1f}"
            headers["x-gateway-attempts"] = str(len(line["attempts"]))
            headers["x-gateway-cache"] = {"hit": "hit", "miss": "miss", "skip": "skip"}.get(line["cache"], "off")
            if line["model_answered"]:
                headers["x-gateway-model"] = line["model_answered"]
            if error is not None:
                body = _error_body(error)
            try:
                self.log.append(line)
            except (OSError, ValueError):
                # The answer still goes back; the page names the damage until it is cleared.
                headers["x-gateway-log"] = "not-kept"
                self._failed("log", "The gateway could not write its request log, so the latest requests "
                                    "are not in it.")
            return Answer(status, body, headers, line)

        # 1. check
        if not isinstance(caller, str) or not CALLER.fullmatch(caller):
            return finish(422, b"", "refused_request", LabError(
                "gateway_caller", "The caller's name must be 1 to 64 letters, digits, dots, dashes or underscores, "
                "starting with a letter or digit.", "Change the x-gateway-caller header.", 422))
        line["caller"] = caller
        if source == "front_door" and caller in RESERVED_CALLERS:
            return finish(422, b"", "refused_request", LabError(
                "gateway_caller", f"The caller name {caller} is kept for the lab's own page and experiments.",
                "Choose another name in the x-gateway-caller header.", 422))
        if refused is not None:
            return finish(refused.status, b"", "refused_request", refused)
        try:
            if cache_mode not in CACHE_MODES:
                raise ValueError(f"unknown cache mode {cache_mode!r}")
            options = self._overrides(overrides or {}, settings)
            checked = requests.check(raw)
            route = settings["route"]
            if route is None:
                raise LabError("gateway_no_route", "The gateway has no models to send to yet.",
                               "Press Connect, choose a first model and save the gateway's settings.", 409)
            line["model_asked"] = checked.model
            chain = [route["first"]]
            if route["fallback"] is not None:
                if checked.model == route["fallback"]["name"]:
                    chain = [route["fallback"]]
                elif options["fallback"]:
                    chain.append(route["fallback"])
            if checked.model != chain[0]["name"]:
                raise LabError("gateway_model", "This gateway does not route that model.",
                               "Name the gateway's first model or its fallback.", 422)
            # 2. key
            key = requests.key(checked, chain[0]["name"], chain[0]["digest"])
            line["key"] = key
        except LabError as error:
            line["check_ms"] = _ms(self.clock() - started)
            return finish(error.status, b"", "refused_request", error)
        line["check_ms"] = _ms(self.clock() - started)

        # [excerpt: gateway_handle]
        # 3. limit (an experiment other than the burst takes no permit: options["limit"] False)
        if options["limit"]:
            limit = settings["limit"]
            taken = self.buckets.take(caller, limit["capacity"], limit["refill_seconds"])
            line["bucket"] = {"before": round(taken.before, 3), "after": round(taken.after, 3),
                              "capacity": limit["capacity"], "refill_seconds": limit["refill_seconds"]}
            if not taken.allowed:
                if taken.reason == "callers":
                    error = LabError("gateway_callers", "The gateway is keeping a bucket for as many callers as it can.",
                                     "Send as one of the callers it knows, or wait until one's bucket is full again.", 429)
                    return finish(429, b"", "limited", error)
                line["retry_after"] = taken.retry_after
                headers["Retry-After"] = str(taken.retry_after)
                return finish(429, b"", "limited", LabError(
                    "gateway_limited", f"This caller has no permit left; the next comes in {taken.retry_after} s.",
                    "Wait for the time in Retry-After and send again.", 429))

        # 4. cache
        looked = self.clock()
        if cache_mode == "skip":
            line["cache"] = "skip"
        elif not settings["cache"]["on"]:
            line["cache"] = "off"
        elif self.cache.damage is not None:
            line["cache"] = "damaged"
        else:
            try:
                kept = self.cache.get(key)
            except OSError:
                kept = None
                self._failed("cache", "The gateway could not read or update its cache's files.")
            line["cache"] = "hit" if kept is not None else "miss"
            line["lookup_ms"] = _ms(self.clock() - looked)
            if kept is not None:
                line["model_answered"] = chain[0]["name"]
                self._check(line, check_rule, kept)
                return finish(200, kept, "cached")
        # [/excerpt]

        # 5. in flight
        with self._lock:
            if self.in_flight >= MAX_IN_FLIGHT:
                full = True
            else:
                full = False
                other = self.in_flight > 0
                self.in_flight += 1
        if full:
            return finish(503, b"", "full", LabError(
                "gateway_full", "The gateway is full: as many requests as it allows are with Ollama now.",
                "Send again when one has finished.", 503))
        try:
            line["other_ollama_work"] = bool(other or _agents_working(self.lab))
            attempt, model = self._attempts(line, checked, chain, options, started)
        finally:
            with self._lock:
                self.in_flight -= 1

        # 7. store and answer
        if attempt is not None and attempt.ended == "ok":
            line["model_answered"] = model["name"]
            if line["cache"] == "miss":
                answered_key = requests.key(checked, model["name"], model["digest"])
                canonical = requests.canonical(checked, model["name"], model["digest"])
                try:
                    self.cache.put(answered_key, {"model": model["name"], "digest": model["digest"],
                                                  "request_sha256": hashlib.sha256(canonical).hexdigest()},
                                   attempt.response, settings["cache"]["ttl_seconds"])
                except OSError:
                    self._failed("cache", "The gateway could not keep a reply in its cache.")
            self._check(line, check_rule, attempt.response)
            return finish(200, attempt.response, "answered" if len(line["attempts"]) == 1 else "answered_by_fallback")
        return finish(*self._failure(attempt, line))

    def _overrides(self, overrides: dict, settings: dict) -> dict:
        unknown = set(overrides) - {"attempt_seconds", "overall_seconds", "first_attempt_seconds", "fallback",
                                    "inject_failure", "limit"}
        if unknown:
            raise ValueError(f"unknown overrides {sorted(unknown)}")
        options = {"attempt_seconds": settings["limits"]["attempt_seconds"],
                   "overall_seconds": settings["limits"]["overall_seconds"], "first_attempt_seconds": None,
                   "fallback": True, "inject_failure": False, "limit": True}
        for name in ("attempt_seconds", "overall_seconds", "first_attempt_seconds"):
            if name in overrides:
                value = overrides[name]
                if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_OVERRIDE_SECONDS:
                    raise ValueError(f"{name} must be a whole number of seconds from 1 to {MAX_OVERRIDE_SECONDS}")
                options[name] = value
        for name in ("fallback", "inject_failure", "limit"):
            if name in overrides:
                if not isinstance(overrides[name], bool):
                    raise ValueError(f"{name} must be true or false")
                options[name] = overrides[name]
        return options

    def _attempts(self, line, checked, chain, options, started):
        """Send the attempts in order; the last attempt made and its model."""
        attempt = model = None
        for n, model in enumerate(chain, start=1):
            left = options["overall_seconds"] - (self.clock() - started)
            if left < MIN_ATTEMPT_SECONDS:
                line["overall_ended"] = True
                break
            limit = options["first_attempt_seconds"] if n == 1 and options["first_attempt_seconds"] else \
                options["attempt_seconds"]
            seconds = min(limit, left)
            begun = self.clock()
            if n == 1 and options["inject_failure"]:
                attempt = Attempt("injected", None, b"", b"", None, 0.0)
            else:
                body = checked.body(model["name"])
                try:
                    attempt = self.upstream(body, seconds)
                except LabError as error:  # the local-only refusal, before anything was sent
                    line["attempts"].append({"n": n, "model": model["name"], "digest": model["digest"],
                                             "limit_s": round(seconds, 3), "started_ms": _ms(begun - started),
                                             "ended_ms": _ms(self.clock() - started), "ended": "refused_by_lab",
                                             "status": None, "usage": None, "timings_ns": None, "done_reason": None,
                                             "request_bytes": 0, "response_bytes": 0,
                                             "request_sha256": None, "response_sha256": None})
                    line["refusal"] = error
                    return None, model
                try:
                    self.log.keep_bodies(line["id"], n, attempt.request, attempt.response)
                except OSError:
                    self._failed("bodies", "The gateway could not keep the exact bytes of its latest attempts.")
            usage, timings, reason = _usage(attempt.reply)
            line["attempts"].append({
                "n": n, "model": model["name"], "digest": model["digest"], "limit_s": round(seconds, 3),
                "started_ms": _ms(begun - started), "ended_ms": _ms(self.clock() - started), "ended": attempt.ended,
                "status": attempt.status, "wall_ms": attempt.wall_ms, "usage": usage, "timings_ns": timings,
                "done_reason": reason, "request_bytes": len(attempt.request), "response_bytes": len(attempt.response),
                "request_sha256": hashlib.sha256(attempt.request).hexdigest() if attempt.request else None,
                "response_sha256": hashlib.sha256(attempt.response).hexdigest() if attempt.response else None})
            if attempt.ended not in FALL_BACK_ON:
                break
        return attempt, model

    def _failure(self, attempt: Attempt | None, line: dict):
        refusal = line.pop("refusal", None)
        overall = line.pop("overall_ended", False)
        if refusal is not None:
            return refusal.status, b"", "failed", refusal
        if attempt is None or attempt.ended == "timed_out" or (overall and attempt.ended in FALL_BACK_ON):
            limit = LabError("gateway_timed_out", "The gateway's time limit ended the request before a model answered.",
                             "Raise the attempt or overall limit, or ask for a shorter answer.", 504)
            return 504, b"", "timed_out", limit
        if attempt.ended == "refused" and attempt.context_overflow:
            return 422, b"", "failed", LabError(
                "gateway_context_overflow", "Ollama refused the prompt because it exceeded the available context.",
                "Choose a larger num_ctx or a shorter prompt.", 422)
        messages = {
            "not_answering": "Ollama is not answering.",
            "refused": f"Ollama refused the request (HTTP {attempt.status}).",
            "server_error": f"Ollama failed with HTTP {attempt.status}.",
            "too_large": "Ollama's reply was larger than the gateway keeps.",
            "bad_reply": "Ollama returned an incomplete or unfamiliar reply.",
            "injected": "The lab refused this attempt itself, before sending it.",
        }
        return 502, b"", "failed", LabError(f"gateway_{attempt.ended}", messages[attempt.ended],
                                             "Check Ollama and the gateway's route, then send again.", 502)

    @staticmethod
    def _check(line: dict, rule: dict | None, raw: bytes) -> None:
        if rule is not None:
            line["check"] = {"rule": rule, "passed": check_answer(rule, _reply_text(raw), [])["passed"]}
