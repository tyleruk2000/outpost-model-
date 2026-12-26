"""The gateway's four experiments, each started by a press and run through ``Gateway.handle``.

One experiment at a time, in a thread named ``agents-gateway-experiment`` (so a data reset
refuses while it runs); a burst's requests run in threads named ``agents-gateway-burst-<k>``,
released together by a ``threading.Barrier``. None starts while an agents run is going or
an agent that sleeps is awake ("its model calls would share Ollama with this one's"), or
without the local-only statement.

What each sends, all of it the worked example's (``fixtures/example.json``):

- **cache**: the example five times, one after another (one miss, then four hits). Its
  kept reply is removed first, so the first is a miss whatever was sent before. Needs the
  cache on and undamaged.
- **burst**: 4, 8 or 12 different questions at once from the caller ``burst``, whose
  bucket starts full. The cache is skipped (read and write), so every admitted request
  goes to the model and a burst run twice measures the model twice.
- **fallback**: first a direct call to the fallback model (the baseline), then the example
  with the first attempt given 1 s (``failure`` "time") or refused by the lab itself before
  it is sent (``failure`` "injected", named as such in the record and the line). Needs a
  fallback. Cache skipped.
- **time_limit**: the long answer (``num_predict`` 512) with a 3 s attempt and overall
  limit and no fallback, then the one-token probe to the same model. Cache skipped.

Only the burst takes permits: the others pass ``limit: False``, so the rate limit does not
hide what they measure (their lines' ``bucket`` is null).

Bounds. Requests: 5, at most 12, 2 and 2. Time: each request ends within its overall limit
(at most 180 s, the gateway's own bound), so an experiment ends within its requests' limits
added up (a burst's run at once). Bytes: each reply at most 2 MiB (``upstream``), kept as
the log keeps any request's; a record at most ``MAX_RECORD_BYTES``; at most ``MAX_KEPT``
records (the oldest goes). **Stop** sends no further request; a request already sent ends
at its limit (a burst, once released, has sent all of its requests).

The record, ``experiments/<id>.json``, holds the kind, its options, the gateway settings at
the start, each step's request id and role, the state (``running``, ``complete``,
``stopped``, ``failed``, or ``interrupted`` when the lab stopped during it) and a summary
the server computes from the steps' log lines, so the page and any evidence made from the
record cannot disagree.
"""

import json
import re
import secrets
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

from .. import store
from . import request as requests

KINDS = ("cache", "burst", "fallback", "time_limit")
BURST_SIZES = (4, 8, 12)
FAILURES = ("time", "injected")
CACHE_HITS = 4
FALLBACK_FIRST_SECONDS = 1
TIME_LIMIT_SECONDS = 3
MAX_KEPT = 50
MAX_RECORD_BYTES = 64 * 1024
BARRIER_SECONDS = 10
THREAD = "agents-gateway-experiment"
# The start to the millisecond, then six random hex digits: ids sort in the order the
# experiments started, which one at a time cannot share a millisecond.
ID = re.compile(r"e-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}\Z")
INJECTED = "The lab refused this attempt itself, before sending it: no model was asked."
EXAMPLE = json.loads((Path(__file__).parent / "fixtures" / "example.json").read_text(encoding="utf-8"))


def _refused(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status)


def _now(wall) -> str:
    return datetime.fromtimestamp(wall(), UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _body(base: dict, model: str) -> bytes:
    return json.dumps(dict(base, model=model), ensure_ascii=False).encode("utf-8")


def _attempt_row(attempt: dict) -> dict:
    timings = attempt.get("timings_ns") or {}
    usage = attempt.get("usage") or {}
    return {"n": attempt["n"], "model": attempt["model"], "limit_s": attempt["limit_s"],
            "started_ms": attempt["started_ms"], "ended_ms": attempt["ended_ms"], "ended": attempt["ended"],
            "status": attempt["status"], "wall_ms": attempt.get("wall_ms"),
            "prompt_eval_count": usage.get("prompt_eval_count"), "eval_count": usage.get("eval_count"),
            "total_duration": timings.get("total_duration"), "load_duration": timings.get("load_duration"),
            "prompt_eval_duration": timings.get("prompt_eval_duration"), "eval_duration": timings.get("eval_duration")}


def _row(role: str, line: dict, **extra) -> dict:
    return {"role": role, "request": line.get("id"), "outcome": line.get("outcome"), "status": line.get("status"),
            "error": line.get("error"), "cache": line.get("cache"), "model_answered": line.get("model_answered"),
            "gateway_ms": line.get("gateway_ms"), "lookup_ms": line.get("lookup_ms"),
            "check": line.get("check"), "bucket": line.get("bucket"), "retry_after": line.get("retry_after"),
            "attempts": [_attempt_row(a) for a in line.get("attempts") or []], **extra}


def _sum(values):
    known = [v for v in values if isinstance(v, (int, float))]
    return sum(known) if known else None


def _round(value):
    return round(value, 1) if value is not None else None


def summarise(kind: str, options: dict, steps: list[dict]) -> dict:
    """The summary the page shows, from the steps' log lines (``steps``: role, line, extra)."""
    rows = [_row(step["role"], step["line"], **step.get("extra", {})) for step in steps]
    attempts = [a for row in rows for a in row["attempts"]]
    spent = {"prompt_eval_count": _sum(a["prompt_eval_count"] for a in attempts),
             "eval_count": _sum(a["eval_count"] for a in attempts),
             "total_duration": _sum(a["total_duration"] for a in attempts),
             "attempts": len(attempts)}
    summary = {"rows": rows, "spent": spent}
    if kind == "cache":
        miss = next((r for r in rows if r["cache"] == "miss"), None)
        hits = [r for r in rows if r["outcome"] == "cached"]
        first = (miss or {}).get("attempts") or [{}]
        summary.update({
            "miss_ms": miss["gateway_ms"] if miss else None,
            "hit_ms": [r["gateway_ms"] for r in hits],
            # No average of fewer than 5 values (the design's rule); four hits are each shown.
            "hit_median_ms": median(r["gateway_ms"] for r in hits) if len(hits) >= 5 else None,
            "estimated_not_spent": {
                "label": "estimated: assumes each hit would have cost what the miss did",
                "hits": len(hits),
                "prompt_eval_count": first[-1].get("prompt_eval_count") * len(hits)
                if first[-1].get("prompt_eval_count") is not None else None,
                "eval_count": first[-1].get("eval_count") * len(hits) if first[-1].get("eval_count") is not None else None,
                "total_duration": first[-1].get("total_duration") * len(hits)
                if first[-1].get("total_duration") is not None else None}})
    elif kind == "burst":
        counted = {o: sum(1 for r in rows if r["outcome"] == o) for o in {r["outcome"] for r in rows}}
        reached = [r for r in rows if r["attempts"]]
        starts = [r["offset_ms"] + r["attempts"][0]["started_ms"] for r in reached]
        ends = [r["offset_ms"] + r["attempts"][-1]["ended_ms"] for r in reached]
        summary.update({
            "size": len(rows), "outcomes": counted,
            "admitted": sum(1 for r in rows if r["bucket"] and r["outcome"] != "limited"),
            "limited": counted.get("limited", 0),
            "parallel": {"span_ms": round(max(ends) - min(starts), 1) if reached else None,
                         "attempt_ms_added": _round(_sum(a["wall_ms"] for r in reached for a in r["attempts"])),
                         "ollama_working_ns_added": _sum(
                             (a["prompt_eval_duration"] or 0) + (a["eval_duration"] or 0)
                             for r in reached for a in r["attempts"]
                             if a["prompt_eval_duration"] is not None or a["eval_duration"] is not None)}})
    elif kind == "fallback":
        main = next((r for r in rows if r["role"] == "fallback"), None)
        baseline = next((r for r in rows if r["role"] == "direct_to_fallback"), None)
        first = main["attempts"][0] if main and main["attempts"] else None
        summary.update({
            "failure": options.get("failure"),
            "injected": INJECTED if first is not None and first["ended"] == "injected" else None,
            "first_answered_in_time": bool(main and main["outcome"] == "answered"),
            "fell_back": bool(main and main["outcome"] == "answered_by_fallback"),
            "time_lost_ms": first["ended_ms"] if first is not None and len(main["attempts"]) > 1 else None,
            "fallback_load_duration": main["attempts"][-1]["load_duration"]
            if main and len(main["attempts"]) > 1 else None,
            "baseline_ms": baseline["gateway_ms"] if baseline else None,
            "with_fallback_ms": main["gateway_ms"] if main else None})
    elif kind == "time_limit":
        long = next((r for r in rows if r["role"] == "long"), None)
        probe = next((r for r in rows if r["role"] == "probe"), None)
        attempt = long["attempts"][0] if long and long["attempts"] else None
        probe_attempt = probe["attempts"][0] if probe and probe["attempts"] else None
        summary.update({
            "limit_s": attempt["limit_s"] if attempt else None,
            "ended_ms": attempt["ended_ms"] if attempt else None,
            "ended": attempt["ended"] if attempt else None,
            "timed_out": bool(long and long["outcome"] == "timed_out"),
            "probe_wall_ms": probe_attempt["wall_ms"] if probe_attempt else None,
            "probe_total_duration": probe_attempt["total_duration"] if probe_attempt else None,
            "probe_load_duration": probe_attempt["load_duration"] if probe_attempt else None})
    return summary


class Experiments:
    def __init__(self, gateway, data_dir, others=lambda: None, wall=time.time):
        """``others()`` names other work sharing Ollama now (an agents run), or None."""
        self.gateway, self.data_dir, self.others, self.wall = gateway, data_dir, others, wall
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._running: dict | None = None
        self._thread: threading.Thread | None = None
        self._settle_left_running()

    # ---- records ----

    def _folder(self, create=False):
        return store.folder(self.data_dir, "gateway", "experiments", create=create)

    def _write(self, record: dict) -> None:
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_RECORD_BYTES:
            record = dict(record, summary=None, state="failed",
                          error={"code": "gateway_experiment_large", "message": "Its summary was larger than the lab keeps."})
            raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        with self._folder(create=True) as folder:
            folder.write(f"{record['id']}.json", raw, durable=True)

    def _read(self, experiment_id: str) -> dict | None:
        try:
            with self._folder() as folder:
                raw = folder.read(f"{experiment_id}.json")
        except (FileNotFoundError, OSError):
            return None
        try:
            record = json.loads(raw) if raw is not None and len(raw) <= MAX_RECORD_BYTES else None
        except (ValueError, RecursionError):
            record = None
        return record if isinstance(record, dict) and record.get("id") == experiment_id else None

    def _ids(self) -> list[str]:
        try:
            with self._folder() as folder:
                names = folder.names()
        except (FileNotFoundError, OSError):
            return []
        return sorted(n[:-5] for n in names if n.endswith(".json") and ID.fullmatch(n[:-5]))

    def _settle_left_running(self) -> None:
        for experiment_id in self._ids():
            record = self._read(experiment_id)
            if record is not None and record.get("state") in ("running", "stopping"):
                record.update(state="interrupted", ended_at=None)
                try:
                    self._write(record)
                except OSError:
                    pass

    def records(self) -> list[dict]:
        """Every record, newest first, without its summary's rows."""
        found = []
        for experiment_id in reversed(self._ids()):
            record = self.one(experiment_id)
            if record is not None:
                found.append({k: v for k, v in record.items() if k != "summary"})
        return found

    def one(self, experiment_id: str) -> dict | None:
        if not isinstance(experiment_id, str) or not ID.fullmatch(experiment_id):
            return None
        with self._lock:
            if self._running is not None and self._running["id"] == experiment_id:
                return json.loads(json.dumps(self._running))
        return self._read(experiment_id)

    def running(self) -> dict | None:
        with self._lock:
            return dict(self._running) if self._running is not None else None

    # ---- start, stop ----

    def start(self, kind: str, size: int | None = None, failure: str | None = None) -> dict:
        if kind not in KINDS:
            raise _refused("gateway_experiment", "Choose one of the gateway's four experiments.",
                           "Choose cache, burst, fallback or time_limit.", 422)
        if (size is not None and (kind != "burst" or size not in BURST_SIZES)) or \
                (failure is not None and (kind != "fallback" or failure not in FAILURES)):
            raise _refused("gateway_experiment", "Only a burst has a size (4, 8 or 12) and only the fallback a "
                           "failure (time or injected).", "Correct the experiment's settings.", 422)
        options = {"size": size or 8} if kind == "burst" else {"failure": failure or "time"} if kind == "fallback" else {}
        ollama.local_only_required()
        settings = json.loads(json.dumps(self.gateway.settings))
        route = settings["route"]
        if route is None:
            raise _refused("gateway_no_route", "The gateway has no models to send to yet.",
                           "Press Connect, choose a first model and save the gateway's settings.")
        if kind == "cache" and not settings["cache"]["on"]:
            raise _refused("gateway_experiment_cache_off", "The cache is off, so there is nothing for this "
                           "experiment to show.", "Turn the cache on and save the settings.")
        if kind == "cache" and self.gateway.cache.damage is not None:
            raise _refused("gateway_experiment_cache_damaged", "The cache's index is damaged, so it keeps nothing.",
                           "Empty the cache first.")
        if kind == "fallback" and route["fallback"] is None:
            raise _refused("gateway_experiment_no_fallback", "The gateway has no fallback model to fall back to.",
                           "Choose a fallback and save the settings.")
        other = self.others()
        with self._lock:
            if self.gateway.is_paused():
                raise _refused("gateway_paused", "The gateway's records are being deleted.", "Start it again in a few seconds.")
            if self._running is not None:
                raise _refused("gateway_experiment_busy", "A gateway experiment is already running.",
                               "Wait for it or stop it.")
            if other:
                raise _refused("gateway_experiment_shared", f"{other}, and its model calls would share Ollama with "
                               "this experiment's.", "Wait for it to finish, then start the experiment.")
            started = self.wall()
            when = datetime.fromtimestamp(started, UTC)
            stamp = when.strftime("%Y%m%d-%H%M%S") + f"{when.microsecond // 1000:03d}"
            record = {"v": 1, "id": f"e-{stamp}-{secrets.token_hex(3)}", "kind": kind, "options": options,
                      "settings": settings, "state": "running", "started_at": _now(self.wall), "ended_at": None,
                      "steps": [], "summary": None, "error": None}
            self._write(record)
            self._running = record
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, args=(record,), name=THREAD, daemon=True)
            self._thread.start()
        self._trim()
        return self.one(record["id"])

    def _trim(self) -> None:
        ids = self._ids()
        running = self.running()
        old = ids[:-MAX_KEPT] if len(ids) > MAX_KEPT else []
        try:
            with self._folder() as folder:
                for experiment_id in old:
                    if running is None or experiment_id != running["id"]:
                        folder.unlink(f"{experiment_id}.json")
        except (FileNotFoundError, OSError):
            pass

    def stop(self, experiment_id: str) -> dict:
        record = self.one(experiment_id)
        if record is None:
            raise LabError("gateway_experiment_missing", "There is no such gateway experiment.",
                           "Refresh the page to see the experiments kept now.", 404)
        with self._lock:
            if self._running is not None and self._running["id"] == experiment_id and self._running["state"] == "running":
                self._running["state"] = "stopping"
                self._stop.set()
        return self.one(experiment_id)

    def shutdown(self, seconds: float = 10) -> None:
        """Stop the running experiment and wait for it a little; requests sent end at their limits."""
        with self._lock:
            thread = self._thread
            if self._running is not None and self._running["state"] == "running":
                self._running["state"] = "stopping"
            self._stop.set()
        if thread is not None:
            thread.join(seconds)

    # ---- the run ----

    def _send(self, record, role, body: bytes, caller="experiment", check=None, extra=None, **kwargs):
        answer = self.gateway.handle(body, caller, "experiment", experiment=record["id"], check_rule=check, **kwargs)
        step = {"role": role, "line": answer.line or {"outcome": "paused", "status": answer.status}, "extra": extra or {}}
        with self._lock:
            record["steps"].append({"role": role, "request": answer.line.get("id"), **(extra or {})})
        return step

    def _run(self, record: dict) -> None:
        steps: list[dict] = []
        state, error = "complete", None
        try:
            route = record["settings"]["route"]
            first, fallback = route["first"]["name"], (route["fallback"] or {}).get("name")
            check = EXAMPLE["check"]
            example = _body(EXAMPLE["body"], first)
            kind = record["kind"]
            if kind == "cache":
                checked = requests.check(example)
                record["removed_first"] = self.gateway.cache.remove(
                    requests.key(checked, first, route["first"]["digest"]))
                for n in range(1 + CACHE_HITS):
                    if self._stop.is_set():
                        state = "stopped"
                        break
                    steps.append(self._send(record, "miss" if n == 0 else "hit", example, check=check,
                                            overrides={"limit": False}))
            elif kind == "burst":
                steps = self._burst(record, first)
                if steps is None:
                    state, steps = "stopped", []
            elif kind == "fallback":
                plans = [("direct_to_fallback", _body(EXAMPLE["body"], fallback), {"limit": False}),
                         ("fallback", example, {"limit": False, **(
                             {"inject_failure": True} if record["options"]["failure"] == "injected"
                             else {"first_attempt_seconds": FALLBACK_FIRST_SECONDS})})]
                for role, body, overrides in plans:
                    if self._stop.is_set():
                        state = "stopped"
                        break
                    steps.append(self._send(record, role, body, check=check, cache_mode="skip", overrides=overrides))
            elif kind == "time_limit":
                plans = [("long", _body(EXAMPLE["long"], first),
                          {"limit": False, "fallback": False, "attempt_seconds": TIME_LIMIT_SECONDS,
                           "overall_seconds": TIME_LIMIT_SECONDS}),
                         ("probe", _body(EXAMPLE["probe"], first), {"limit": False, "fallback": False})]
                for role, body, overrides in plans:
                    if self._stop.is_set():
                        state = "stopped"
                        break
                    steps.append(self._send(record, role, body, cache_mode="skip", overrides=overrides))
            if self._stop.is_set() and state == "complete" and len(steps) < {"cache": 1 + CACHE_HITS, "fallback": 2,
                                                                              "time_limit": 2}.get(kind, 0):
                state = "stopped"
        except Exception as caught:  # recorded, never left running
            state, error = "failed", {"code": getattr(caught, "code", "gateway_experiment_failed"),
                                      "message": getattr(caught, "message", "The experiment could not finish.")}
        summary = summarise(record["kind"], record["options"], steps)
        with self._lock:
            record.update(state=state, error=error, summary=summary, ended_at=_now(self.wall))
            try:
                self._write(record)
            except OSError:
                record["error"] = {"code": "gateway_experiment_unsaved", "message": "Its record could not be written."}
            self._running = None

    def _burst(self, record: dict, first: str) -> list[dict] | None:
        size = record["options"]["size"]
        questions = EXAMPLE["burst"][:size]
        self.gateway.buckets.forget("burst")
        barrier = threading.Barrier(size)
        released: list[float | None] = [None] * size
        steps: list[dict | None] = [None] * size

        def one(k: int) -> None:
            try:
                barrier.wait(BARRIER_SECONDS)
            except threading.BrokenBarrierError:
                return
            released[k] = time.perf_counter()
            question = questions[k]
            steps[k] = self._send(record, "burst", _body(question["body"], first), caller="burst",
                                  check=question["check"], cache_mode="skip", extra={"k": k + 1})

        if self._stop.is_set():
            return None
        threads = [threading.Thread(target=one, args=(k,), name=f"agents-gateway-burst-{k + 1}", daemon=True)
                   for k in range(size)]
        for thread in threads:
            thread.start()
        overall = max(record["settings"]["limits"]["overall_seconds"], 1)
        for thread in threads:
            thread.join(BARRIER_SECONDS + overall + 30)
        if any(r is None for r in released) or any(s is None for s in steps):
            raise LabError("gateway_experiment_burst", "Not every request of the burst was sent together.",
                           "Start the burst again.", 500)
        zero = min(released)
        for k, step in enumerate(steps):
            step["extra"]["offset_ms"] = round((released[k] - zero) * 1000, 3)
        with self._lock:
            for entry in record["steps"]:
                k = entry.get("k")
                if k is not None:
                    entry["offset_ms"] = steps[k - 1]["extra"]["offset_ms"]
        return sorted(steps, key=lambda s: s["extra"]["offset_ms"])
