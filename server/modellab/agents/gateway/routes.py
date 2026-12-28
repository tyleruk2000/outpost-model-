"""`/api/gateway`: the gateway's front door, its settings, its records and its experiments.

Only two routes make the lab contact Ollama, each the direct result of something a person
or a program did: `POST /api/gateway/chat` (the front door, on a miss) and `POST
/api/gateway/experiments` (an experiment's press). Every other route reads or writes the
gateway's files only; opening the page, saving settings and reading the log send nothing.

**Who can reach the gateway.** This computer only (the owner's decision, 28 December 2026):
every route here, and the deletion of the gateway's records, refuses a socket peer that is
not a loopback address, whatever the network mode, bind address, allowed hosts or access
token (`local_only.py`, code `gateway_this_computer_only`). Behind that, as for every `/api`
route, the lab's host and origin checks (a page on another site cannot send to it,
`hosts.py`) and the data reset's gate still apply. In network mode a browser on another
computer, the owner's own included, sees the gateway refused while the rest of the lab works.

**Who the caller is** (each caller has its own bucket of permits):

- the lab's own page (it sends `x-modellab-page: 1`, as on every request): caller `page`;
- any other program, on this computer or another: the name in `x-gateway-caller`, or
  `anonymous`; the names `page`, `experiment` and `burst` are refused from here, so a
  program cannot spend the page's or an experiment's permits;
- an experiment: `experiment`, or `burst` for the burst.

The body must be sent as `content-type: application/json` (415 otherwise), as the Agents
lab's routes read theirs: a form on another site can post text/plain without the browser
asking first, so a browser too old to mark such a request could otherwise reach the door.

A program can send the page's header too; then it is treated as the page, which is no
more than a program on the network could already do with the lab's own API. Each line
records `from`: "this computer" (a loopback address) or "network" (any other), as the
lab's MCP server and chat API record it.
"""

import json
from typing import Annotated, Literal

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict

from modellab.access import loopback
from modellab.catalogue.owner import run_in_threadpool
from modellab.errors import LabError
from modellab.hosts import PAGE_HEADER

from . import bucket, cache, core, experiments, log, request as requests, upstream

router = APIRouter(prefix="/api/gateway")
CALLER_HEADER = "x-gateway-caller"
CACHE_HEADER = "x-gateway-cache"
REPLY_HEADERS = ("x-gateway-request", "x-gateway-cache", "x-gateway-model", "x-gateway-attempts", "x-gateway-ms",
                 "x-gateway-log", "Retry-After")
MAX_PAGE = 200
ID_PATTERN = r"^g-[0-9]{8}-[0-9]{4,9}$"


def _gateway(request: Request) -> core.Gateway:
    return request.app.state.gateway


def _experiments(request: Request) -> experiments.Experiments:
    return request.app.state.gateway_experiments


def _not_during_experiment(request: Request, what: str) -> None:
    if _gateway(request).is_paused():
        raise LabError("gateway_paused", f"The gateway's records are being deleted, so {what} now.",
                       "Try again in a few seconds.", 409)
    if _experiments(request).running() is not None:
        raise LabError("gateway_experiment_busy", f"A gateway experiment is running, so {what} now.",
                       "Wait for it to finish or stop it, then try again.", 409)


def _not_found(what: str) -> LabError:
    return LabError("gateway_not_found", f"There is no {what}.", "Refresh the page to see what the gateway keeps now.", 404)


# ---- the front door ----


async def _bounded(request: Request) -> bytes:
    """The body, read up to one byte past the gateway's bound (the check refuses that)."""
    raw = bytearray()
    async for part in request.stream():
        raw.extend(part)
        if len(raw) > requests.MAX_BODY_BYTES:
            break
    return bytes(raw[:requests.MAX_BODY_BYTES + 1])


def _example_rule(raw: bytes) -> dict | None:
    """The worked example's code check, for a request whose messages are the example's
    (spaces at the end of the question allowed, as the page's "Send with one space added"
    sends), from any caller: the line's `check` then records the agents lab's rule and
    whether the reply passed, as the experiments' lines do. Another question has no known
    answer, so it is not checked. Reads the body only; the gateway's own check refuses
    anything it does not accept."""
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, ValueError, RecursionError):  # as requests.check catches them
        return None
    messages = value.get("messages") if isinstance(value, dict) else None
    example = experiments.EXAMPLE["body"]["messages"]
    if not isinstance(messages, list) or len(messages) != len(example):
        return None
    for sent, wanted in zip(messages, example, strict=True):
        if not isinstance(sent, dict) or sent.get("role") != wanted["role"] or not isinstance(sent.get("content"), str):
            return None
        content = sent["content"].rstrip(" ") if wanted["role"] == "user" else sent["content"]
        if content != wanted["content"]:
            return None
    return dict(experiments.EXAMPLE["check"])


@router.post("/chat")
async def chat(request: Request):
    """The front door: an Ollama chat body in; Ollama's reply bytes, or an error in the lab's
    shape, out, with the gateway's `x-gateway-*` headers. Contacts Ollama on a miss."""
    page = request.headers.get(PAGE_HEADER) == "1"
    peer = request.client.host if request.client else ""
    caller = "page" if page else request.headers.get(CALLER_HEADER, "anonymous")
    refused, cache_mode = None, None
    header = request.headers.get(CACHE_HEADER)
    media = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media != "application/json":
        # As every other model-calling route reads its body as JSON only: a form on another
        # site can post text/plain without asking the browser first, JSON cannot.
        refused = LabError("gateway_content_type", "The gateway takes a JSON body only.",
                           "Send the header content-type: application/json.", 415)
    elif header is not None:
        if header.strip().lower() == "skip":
            cache_mode = "skip"
        else:
            refused = LabError("gateway_cache_header", f"The gateway reads {CACHE_HEADER}: skip and no other value.",
                               "Send skip to bypass the cache for one request, or leave the header out.", 422)
    raw = await _bounded(request)
    answer = await run_in_threadpool(_gateway(request).handle, raw, caller, "page" if page else "front_door",
                                     cache_mode=cache_mode, check_rule=_example_rule(raw),
                                     origin="this computer" if loopback(peer) else "network", refused=refused)
    return Response(answer.body, status_code=answer.status, headers=answer.headers, media_type="application/json")


# ---- the gateway's state and settings ----


@router.get("")
def overview(request: Request):
    """Settings, choices, damage, buckets, what is in flight, the running experiment, counts
    and storage. Reads memory and files only."""
    gateway = _gateway(request)
    settings = gateway.settings
    kept_requests, kept_bytes = gateway.log.bodies_bytes()
    lines = gateway.log.lines()
    try:
        stored = core.folder_bytes(gateway.data_dir)
    except OSError:
        stored = None
    return {
        "settings": settings,
        "choices": {"capacity": list(core.CAPACITY), "refill_seconds": list(core.REFILL_CHOICES),
                    "ttl_seconds": list(core.TTL_CHOICES), "attempt_seconds": list(core.ATTEMPT_CHOICES),
                    "overall_seconds": list(core.OVERALL_CHOICES)},
        "damage": gateway.damage(),
        "buckets": [{"caller": name, "permits": round(level, 3)}
                    for name, level in sorted(gateway.buckets.levels(settings["limit"]["capacity"],
                                                                     settings["limit"]["refill_seconds"]).items())],
        "in_flight": gateway.in_flight, "busy": gateway.busy(),
        "experiment": _experiments(request).running(),
        "log": {"lines": len(lines), "unreadable_lines": gateway.log.damaged},
        "cache": {"entries": len(gateway.cache.entries())},
        "storage": {"bytes": stored, "kept_bodies": {"requests": kept_requests, "bytes": kept_bytes}},
        "limits": {"body_bytes": requests.MAX_BODY_BYTES, "messages": requests.MAX_MESSAGES,
                   "content_characters": requests.MAX_CONTENT_CHARACTERS, "context_choices": list(requests.CONTEXT_CHOICES),
                   "num_predict": requests.MAX_NUM_PREDICT, "callers": bucket.MAX_CALLERS,
                   "in_flight": core.MAX_IN_FLIGHT, "min_attempt_seconds": core.MIN_ATTEMPT_SECONDS,
                   "reply_bytes": upstream.MAX_REPLY_BYTES, "cache_entries": cache.MAX_ENTRIES,
                   "cache_reply_bytes": cache.MAX_REPLY_BYTES, "log_lines": log.MAX_LINES, "log_drop": log.DROP,
                   "kept_bodies": log.KEEP_BODIES, "kept_bodies_bytes": log.MAX_BODIES_BYTES,
                   "burst_sizes": list(experiments.BURST_SIZES), "experiments_kept": experiments.MAX_KEPT},
        "front_door": {"path": "/api/gateway/chat", "caller_header": CALLER_HEADER, "cache_header": CACHE_HEADER,
                       "reserved_callers": list(core.RESERVED_CALLERS), "reply_headers": list(REPLY_HEADERS)},
        "outcomes": list(core.OUTCOMES),
        # The worked example the page starts from (fixtures/example.json): its body and code check.
        "example": {"body": experiments.EXAMPLE["body"], "check": experiments.EXAMPLE["check"]},
    }


@router.put("/settings")
def save_settings(request: Request, body: Annotated[dict, Body()]):
    """Validate and write the settings. Contacts nothing."""
    _not_during_experiment(request, "its settings cannot change")
    return {"settings": _gateway(request).save_settings(body)}


# ---- the request log ----


@router.get("/requests")
def requests_page(request: Request,
                  before: Annotated[str | None, Query(pattern=ID_PATTERN)] = None,
                  limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
                  caller: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")] = None,
                  outcome: Annotated[Literal[core.OUTCOMES] | None, Query()] = None):
    """The log, newest first, `limit` at a time, older than `before` when given."""
    gateway = _gateway(request)
    found = gateway.log.page(before=before, limit=limit + 1, caller=caller, outcome=outcome)
    more = len(found) > limit
    found = found[:limit]
    return {"requests": found, "next": found[-1]["id"] if more else None,
            "unreadable_lines": gateway.log.damaged, "damage": gateway.damage()["log"]}


@router.get("/requests/{request_id}")
def one_request(request_id: str, request: Request):
    """One line, with which attempts' exact bytes are still kept."""
    gateway = _gateway(request)
    line = gateway.log.one(request_id)
    if line is None:
        raise _not_found(f"request {request_id} in the gateway's log")
    kept = {str(a["n"]): {side: gateway.log.body(request_id, a["n"], side) is not None
                          for side in ("request", "response")}
            for a in line["attempts"] if a.get("ended") not in ("injected", "refused_by_lab")}
    return {"request": line, "kept": kept}


@router.get("/requests/{request_id}/attempts/{n}/{side}")
def attempt_bytes(request_id: str, n: int, side: Literal["request", "response"], request: Request):
    """The exact bytes sent to Ollama, or received from it, for one attempt, while kept."""
    raw = _gateway(request).log.body(request_id, n, side)
    if raw is None:
        raise _not_found(f"kept {side} for attempt {n} of request {request_id}: only the newest requests' bytes are kept")
    return Response(raw, media_type="application/json")


# ---- the cache ----


@router.get("/cache")
def cache_entries(request: Request):
    """The kept replies, most recently used first, each marked when its model or digest is
    no longer routed."""
    gateway = _gateway(request)
    route = gateway.settings["route"] or {}
    routed = {(m["name"], m["digest"]) for m in (route.get("first"), route.get("fallback")) if m}
    return {"entries": [dict(e, routed=(e["model"], e["digest"]) in routed) for e in gateway.cache.entries()],
            "damage": gateway.cache.damage, "dropped": list(gateway.cache.dropped),
            "limits": {"entries": cache.MAX_ENTRIES, "reply_bytes": cache.MAX_REPLY_BYTES}}


@router.delete("/cache")
def empty_cache(request: Request):
    """Remove every kept reply, a damaged index included."""
    _not_during_experiment(request, "the cache cannot be emptied")
    gateway = _gateway(request)
    gateway.cache.empty()
    gateway.clear_failure("cache")
    return {"entries": []}


@router.delete("/cache/{key}")
def remove_entry(key: str, request: Request):
    """Remove one kept reply."""
    _not_during_experiment(request, "a kept reply cannot be removed")
    if not cache.KEY.fullmatch(key) or not _gateway(request).cache.remove(key):
        raise _not_found("kept reply with that key")
    return {"removed": key}


# ---- experiments ----


class ExperimentRequest(BaseModel):
    """One experiment: a burst's size and the fallback's failure, for those two only."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["cache", "burst", "fallback", "time_limit"]
    size: Literal[4, 8, 12] | None = None
    failure: Literal["time", "injected"] | None = None


@router.post("/experiments")
def start_experiment(body: ExperimentRequest, request: Request):
    """Start one experiment in the background; 202 with its record. Contacts Ollama."""
    return JSONResponse(_experiments(request).start(body.kind, body.size, body.failure), status_code=202)


@router.get("/experiments")
def list_experiments(request: Request):
    """Every kept experiment, newest first, without its summary."""
    return {"experiments": _experiments(request).records(), "running": _experiments(request).running()}


@router.get("/experiments/{experiment_id}")
def one_experiment(experiment_id: str, request: Request):
    record = _experiments(request).one(experiment_id)
    if record is None:
        raise _not_found(f"gateway experiment {experiment_id}")
    return record


@router.post("/experiments/{experiment_id}/stop")
def stop_experiment(experiment_id: str, request: Request):
    """Send no further request; one already sent ends at its limit."""
    return _experiments(request).stop(experiment_id)
