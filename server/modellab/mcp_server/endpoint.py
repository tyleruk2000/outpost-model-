"""`POST /mcp`: the lab's MCP server for other programs, answered by `protocol.handle`
over the lab's own records (`records.LabRecords`), behind the checks below. Its threat
model is in docs/superpowers/specs/2026-12-26-mcp-both-sides-design.md.

Off (the `mcp_server` setting, off by default) the route does not match at all, so `/mcp`
is answered exactly as a path the lab never had: nothing is read, checked or logged (in
network mode `AccessMiddleware` still asks another computer for the token first, as it
does for `/api`, whether the switch is on or off, so that tells it nothing). The
switch is read from `settings.json` on every request, so turning it off in Settings takes
effect at the next request, and it stays as the person left it across a restart.

On, a request is refused, before its body is read, when:

1. a header that decides who may call or what is sent is given twice (400);
2. it carries any forwarding header (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`): where
   it came from cannot then be told (403);
3. it carries any `Origin`, or a `Sec-Fetch-Site` other than `none`: a web page sent it.
   No page of the lab calls `/mcp`, so even the lab's own origin is refused (403);
4. the socket's peer is not this computer (a loopback address), unless the lab is in
   network mode with the access token on and the request sends it as
   `Authorization: Bearer` (403). `AccessMiddleware` checks the token first, as for
   `/api`; it is checked here again so the rule holds without it. The peer is the
   socket's address, never a header;
5. the address has used its allowance (`limits.py`: 20 a burst, then 60 a minute) (429,
   with `Retry-After`);
6. the method is not POST (405, `Allow: POST`; a stateless server has no stream to open
   with GET and no session to end with DELETE);
7. the body is not `application/json` (415): a page on another site cannot send that
   without the browser asking first, and the lab answers no such question;
8. the body is larger than 16 KiB, by its `Content-Length` or as it is read (413), or
   it does not arrive within `BODY_SECONDS` (408);
9. `CONCURRENT` calls are already being answered (503, `Retry-After: 1`).

Then the call runs on a worker thread (tool calls read files), and every call and refusal
is added to the in-memory log (`calls.py`). No cookie is read or set and no CORS header
is ever sent: a browser's preflight gets the 405 above and no permission.

The `Host` header is checked for every request before this, by `hosts.TrustedHostMiddleware`
(a DNS-rebinding page names its own site there), so it is not checked again here.
"""

import hmac
import json
import threading
import time

import anyio
from fastapi import APIRouter, Request
from fastapi.responses import Response
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.routing import Match

from modellab.access import loopback
from modellab.mcp_server import calls
from modellab.mcp_server.limits import address_key, limiter_for
from modellab.mcp_server.protocol import INVALID_REQUEST, MAX_BODY_BYTES, handle
from modellab.mcp_server.records import LabRecords
from modellab.settings import read_settings

PATH = "/mcp"
BODY_SECONDS = 10.0
CONCURRENT = 4
ALL_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]

# Headers that decide who may call or what is answered: each must come at most once.
SINGLE = frozenset({b"host", b"origin", b"sec-fetch-site", b"content-type", b"content-length", b"transfer-encoding",
                    b"authorization", b"mcp-protocol-version", b"mcp-method", b"mcp-name"})
FORWARDING = frozenset({b"forwarded", b"x-real-ip"})

TWICE = "A header that decides who may call was sent more than once."
PROXY = "Requests through a proxy are not accepted here: where they came from cannot be told. Connect to the lab directly."
PAGE = "Requests from web pages are not accepted here. Only programs may call the lab's MCP server."
ONLY_HERE = "Only programs on this computer may call the lab's MCP server."
NO_TOKEN_MODE = ("The lab is in network mode without its access token, so only programs on this computer may call "
                 "its MCP server.")
TOKEN = "Programs on other computers must send the lab's access token as Authorization: Bearer."
POST_ONLY = "Only POST is answered here."
NOT_JSON = "Send the request as application/json."
TOO_LARGE = f"The request is larger than {MAX_BODY_BYTES // 1024} KiB."
TOO_SLOW = f"The request did not arrive within {BODY_SECONDS:g} seconds."
BUSY = f"The lab is already answering {CONCURRENT} MCP calls. Try again in a second."

# What the log says about an answer that is an error, in the lab's words, by JSON-RPC code.
_ERRORS = {
    -32700: "The body was not valid JSON.",
    -32600: "The request was not a valid JSON-RPC request.",
    -32601: "The method is not one the server answers.",
    -32602: "The parameters did not fit the method.",
    -32020: "The MCP headers did not match the body.",
    -32022: "The protocol version is not one the server speaks.",
    -32603: "The server failed while answering.",
}
TOOL_ERROR = "The tool answered with an error."


def switched_on(app) -> bool:
    try:
        return read_settings(app.state.data_dir)["mcp_server"] is True
    except Exception:  # noqa: BLE001 - a setting that cannot be read is the default, off
        return False


class McpRoute(APIRoute):
    """Matches `/mcp` only while the switch is on; off, the router goes on to the routes
    after it, so the path is answered as if it did not exist."""

    def matches(self, scope):
        if scope.get("type") != "http" or scope.get("path") != PATH or not switched_on(scope["app"]):
            return Match.NONE, {}
        return super().matches(scope)


class _Slots:
    def __init__(self, most: int):
        self.most, self.used, self._lock = most, 0, threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if self.used >= self.most:
                return False
            self.used += 1
            return True

    def give(self) -> None:
        with self._lock:
            self.used -= 1


_made = threading.Lock()


def _slots_for(app) -> _Slots:
    with _made:
        slots = getattr(app.state, "mcp_slots", None)
        if slots is None:
            slots = app.state.mcp_slots = _Slots(CONCURRENT)
        return slots


def _json_response(status: int, message: str, **headers: str) -> Response:
    body = json.dumps({"jsonrpc": "2.0", "error": {"code": INVALID_REQUEST, "message": message}}).encode()
    return Response(body, status, headers={"cache-control": "no-store", **headers},
                    media_type="application/json; charset=utf-8")


def _peer_refusal(app, peer: str, authorization: str | None) -> str | None:
    """Why this peer may not call, or None. Loopback always may; another computer only in
    network mode with the access token on, sending it as a bearer token."""
    if loopback(peer):
        return None
    if not app.state.network.enabled:
        return ONLY_HERE
    gate = app.state.access
    if gate is None:
        return NO_TOKEN_MODE
    scheme, _, key = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(key.encode("latin-1", "replace"), gate.token):
        return TOKEN
    return None


async def _read_body(request: Request) -> bytes | None:
    """The body, read as it arrives and given up on past `MAX_BODY_BYTES` (None)."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            return None
    return bytes(body)


def _what(body: bytes) -> tuple:
    """The method, tool and arguments the caller sent, for the log (never its id)."""
    try:
        message = json.loads(body)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None, None, None
    if not isinstance(message, dict) or not isinstance(message.get("method"), str):
        return None, None, None
    method = message["method"]
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if method != "tools/call":
        return method, None, None
    name = params.get("name") if isinstance(params.get("name"), str) else None
    return method, name, params.get("arguments")


def _outcome(status: int, body: bytes) -> tuple[str, str | None]:
    if not body:
        return "answered", None
    try:
        message = json.loads(body)
    except ValueError:
        return "error", _ERRORS[-32603]
    if "error" in message:
        return "error", _ERRORS.get(message["error"].get("code"), _ERRORS[-32603])
    if message.get("result", {}).get("isError") is True:
        return "error", TOOL_ERROR
    return "answered", None


def _answer(app, origin: str, headers: dict, body: bytes, started: float) -> Response:
    """On a worker thread: answer the call and log it."""
    reply = handle("POST", headers, body, LabRecords(app.state.data_dir))
    method, tool, arguments = _what(body)
    outcome, reason = _outcome(reply.status, reply.body)
    calls.record(app, origin=origin, method=method, tool=tool, arguments=arguments, outcome=outcome, reason=reason,
                 status=reply.status, size=len(reply.body), ms=calls.elapsed_ms(started))
    return Response(reply.body, reply.status, headers=reply.headers)


router = APIRouter(route_class=McpRoute)


@router.api_route(PATH, methods=ALL_METHODS, include_in_schema=False)
async def mcp(request: Request) -> Response:
    started = time.monotonic()
    app = request.app
    peer = request.client.host if request.client else ""
    origin = "this computer" if loopback(peer) else "network"

    def refuse(status: int, message: str, **headers: str) -> Response:
        response = _json_response(status, message, **headers)
        calls.record(app, origin=origin, outcome="refused", reason=message, status=status, size=len(response.body),
                     ms=calls.elapsed_ms(started))
        return response

    names = [name.lower() for name, _ in request.scope["headers"]]
    if any(names.count(name) > 1 for name in SINGLE):
        return refuse(400, TWICE)
    if any(name in FORWARDING or name.startswith(b"x-forwarded-") for name in names):
        return refuse(403, PROXY)
    site = request.headers.get("sec-fetch-site")
    if b"origin" in names or (site is not None and site.strip().lower() != "none"):
        return refuse(403, PAGE)
    if problem := _peer_refusal(app, peer, request.headers.get("authorization")):
        return refuse(403, problem)
    if wait := limiter_for(app).take(address_key(peer)):
        return refuse(429, f"Too many requests from this address. Try again in {wait} seconds.",
                      **{"retry-after": str(wait)})
    if request.method != "POST":
        return refuse(405, POST_ONLY, allow="POST")
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        return refuse(415, NOT_JSON)
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.strip().isdecimal() or int(declared) > MAX_BODY_BYTES):
        return refuse(413, TOO_LARGE)
    try:
        with anyio.fail_after(BODY_SECONDS):
            body = await _read_body(request)
    except TimeoutError:
        return refuse(408, TOO_SLOW)
    if body is None:
        return refuse(413, TOO_LARGE)
    slots = _slots_for(app)
    if not slots.take():
        return refuse(503, BUSY, **{"retry-after": "1"})
    try:
        headers = {name: value for name, value in request.headers.items()}
        return await run_in_threadpool(_answer, app, origin, headers, body, started)
    finally:
        slots.give()
