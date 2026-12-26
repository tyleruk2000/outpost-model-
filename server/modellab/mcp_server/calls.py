"""The MCP server's call log: the last `KEPT` calls to `/mcp` (refusals included), the
switch being turned on or off, and the calls the Agents lab makes in process. Kept in
memory only, one log per running lab, so a restart clears it and nothing is written to
the data folder (design D6).

What an entry holds: when, where from ("this computer", "network" or "agents tab"), the
JSON-RPC method, the tool, the arguments as compact JSON, the outcome ("answered",
"refused", "error", "switched on", "switched off"), the reason in the lab's own words,
the HTTP status, the reply's size in bytes and the milliseconds it took. The method,
tool and arguments are what the caller sent: they are cut to `FIELD_CHARS` and stripped
of characters that are not printable, and the page shows them as text. So is the reason,
which the Agents lab may take from the server's error messages. The request's
id, its headers and anything a tool answered are never kept.

`GET /api/mcp-server` gives the switch's state, the facts the Settings card needs to
say who may call, and the log, newest first. It is an `/api` route, so in network mode
it needs the access token like every other.
"""

import json
import os
import threading
import time
from collections import deque
from datetime import UTC, datetime

from fastapi import APIRouter, Request, Response

KEPT = 100
FIELD_CHARS = {"method": 40, "tool": 64, "arguments": 200, "reason": 300}
ORIGINS = ("this computer", "network", "agents tab")
OUTCOMES = ("answered", "refused", "error", "switched on", "switched off")

router = APIRouter()


def _text(value, most: int) -> str | None:
    if value is None:
        return None
    return "".join(c for c in str(value) if c.isprintable())[:most]


def _arguments(value) -> str | None:
    if value is None:
        return None
    try:
        # ASCII only: every character a caller sent that is not plain ASCII is escaped.
        text = json.dumps(value, ensure_ascii=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError, RecursionError):
        text = "(not readable)"
    return _text(text, FIELD_CHARS["arguments"])


class CallLog:
    def __init__(self):
        self.entries: deque[dict] = deque(maxlen=KEPT)
        self.since = datetime.now(UTC).isoformat(timespec="seconds")
        self._lock = threading.Lock()

    def add(self, *, origin: str, method, tool, arguments, outcome: str, reason: str | None, status: int | None,
            size: int, ms: int) -> None:
        if origin not in ORIGINS or outcome not in OUTCOMES:
            raise ValueError("Not a call the log knows how to show.")
        entry = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "from": origin,
            "method": _text(method, FIELD_CHARS["method"]),
            "tool": _text(tool, FIELD_CHARS["tool"]),
            "arguments": _arguments(arguments),
            "outcome": outcome,
            "reason": _text(reason, FIELD_CHARS["reason"]),
            "status": status,
            "bytes": int(size),
            "ms": int(ms),
        }
        with self._lock:
            self.entries.append(entry)

    def newest_first(self) -> list[dict]:
        with self._lock:
            return list(reversed(self.entries))


_made = threading.Lock()


def log_for(app) -> CallLog:
    """The running lab's log, made at its first use."""
    with _made:
        log = getattr(app.state, "mcp_calls", None)
        if log is None:
            log = app.state.mcp_calls = CallLog()
        return log


def record(app, *, origin: str, method=None, tool=None, arguments=None, outcome: str, reason: str | None = None,
           status: int | None = None, size: int = 0, ms: int = 0) -> None:
    """Add one entry to the running lab's log (the Agents lab records its own calls here)."""
    log_for(app).add(origin=origin, method=method, tool=tool, arguments=arguments, outcome=outcome, reason=reason,
                     status=status, size=size, ms=ms)


def elapsed_ms(started: float) -> int:
    return max(0, round((time.monotonic() - started) * 1000))


def state(app) -> dict:
    """The switch, who may call, and the log: what the Settings card shows (and the Agents
    lab's MCP tab, which shows whether "This lab's records" can be chosen)."""
    from modellab.settings import read_settings

    network = app.state.network.enabled
    log = log_for(app)
    return {
        "enabled": read_settings(app.state.data_dir)["mcp_server"],
        "network": network,
        "token_required": network and app.state.access is not None,
        # In a container (compose.yaml) a program on the host reaches the lab from the
        # container's network, not as this computer, so it is refused.
        "container": os.environ.get("MODELLAB_CONTAINER") == "1",
        "path": "/mcp",
        "kept": KEPT,
        "kept_in_memory": True,
        "since": log.since,
        "calls": log.newest_first(),
    }


@router.get("/api/mcp-server")
def mcp_server_state(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return state(request.app)
