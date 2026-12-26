"""The machine's side of the fleet protocol: verify signed requests, sign every answer.

A lab started with `MODELLAB_FLEET_PEER=1` answers control labs under
`/api/fleet/peer/v1/`. `FleetPeerMiddleware` stands between `TrustedHostMiddleware` (so
the Host, origin and cross-site checks still apply) and `AccessMiddleware` (whose
exemption for these paths skips only the browser credential, not the data folder's
identity check). It follows "Verifying a request, in this order" in
`docs/superpowers/specs/2026-12-26-fleet-protocol-target-binding-design.md` (protocol 2):

1. header syntax, path, query, method, no `Transfer-Encoding`, `Content-Length` within
   the operation's request cap, the target header at most once and 32 hex: refused
   unsigned (`fleet_signature`, `fleet_too_large`);
2. protocol header not `2`: refused unsigned (`fleet_protocol_mismatch`);
3. key id not this machine's: refused unsigned (`fleet_key_rejected`), counted;
4. signature: refused unsigned (`fleet_signature`), counted. From here every answer is
   signed over the request's nonce and signature;
5. target: not this machine's identity, or absent on anything but `POST hello` (an add's
   first hello, sent before the identity is known): `fleet_wrong_machine`;
6. time within 300 s (`fleet_clock`, with `machine_time`);
7. nonce new (`fleet_replay`), or the memory full (`fleet_busy`): admitted only here;
8. body: at most `Content-Length` bytes, hashed as it is read, within a deadline
   (`fleet_body_mismatch`);
9. on to the route, with the verified controller id in `scope["state"]`.

Nothing of the body is read before step 8, and a caller without the key gets no signed
answer and makes the machine do no more than parse headers and compute one HMAC. The
key is held only in `FleetPeer`, whose repr leaves it out; nothing here logs a header.

An operation module (`peer_routes.py`, and tasks 5 and 6's) makes a `PeerRoutes`,
declares each route with its request and answer caps through `PeerRoutes.operation`,
and is listed once in `peer_mount.MODULES`. Inside a route, `controller(request)` is the
verified control lab, `read_json(request)` the verified body, `query(request)` and
`query_integer(request, name)` the signed query, and for a streamed operation
`body_verified(request)` whether its body ended matching its signed hash. A route
answers as any route does (a dict, or `LabError` for a refusal); the middleware signs
whatever it answers.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

import anyio
from fastapi import APIRouter, Request

from modellab import access
from modellab.errors import LabError
from modellab.fleet import protocol
from modellab.fleet.identity import FleetPeer
from modellab.fleet.protocol import (
    FLEET_PROTOCOL, H_BODY, H_CONTROLLER, H_KEY, H_MACHINE, H_NONCE, H_PROTOCOL, H_SIGNATURE, H_TARGET, H_TIME,
    PEER_PREFIX,
)

logger = logging.getLogger("modellab")

NAMESPACE = "/api/fleet/peer"
"""Every path under this is the machine API's: unsigned, it is refused, never routed."""

NONCE_CAPACITY = protocol.NONCE_CAPACITY
"""Read when the middleware is made, so a test can make a small memory."""

BODY_DEADLINE_S = 15.0
"""How long a request body may take to arrive in full: the control lab's own total
deadline for one exchange. Read at each request, so a test can shorten it."""
UPLOAD_DEADLINE_S = 120.0
"""The same for an upload (task 5's dataset export), the control lab's upload deadline."""

MAX_HEADERS = 64
MAX_HEADER_BYTES = 16 * 1024
"""A control lab sends about ten short headers; more, or larger, is refused unsigned."""

DEFAULT_ANSWER_CAP = 4 * 1024
"""The answer cap for a path no operation declares (its answer is the lab's 404)."""

_CONTENT_LENGTH = re.compile(r"0|[1-9][0-9]{0,9}")
_PROTOCOL_VALUE = re.compile(r".*", re.DOTALL)
"""Any value, once: every value other than `2` is the step-2 protocol refusal, as the
design's header table says (header bytes outside ASCII are refused at step 1 first)."""
_DECIMAL = re.compile(r"0|[1-9][0-9]{0,11}")
_SEGMENT = "[a-z0-9-]+"

# The headers a request must carry exactly once, with the alphabet each must fully match.
_REQUIRED = (
    (H_PROTOCOL, _PROTOCOL_VALUE),
    (H_KEY, protocol.SHORT_ID),
    (H_CONTROLLER, protocol.IDENTITY),
    (H_TIME, protocol.TIME),
    (H_NONCE, protocol.NONCE),
    (H_BODY, protocol.HEX64),
    (H_SIGNATURE, protocol.HEX64),
    ("host", protocol.HOST),
)
_WATCHED = frozenset({name for name, _ in _REQUIRED} | {H_TARGET, "content-length", "transfer-encoding"})
_UNBOUND = ("POST", PEER_PREFIX + "hello")
"""The one request a machine accepts without a target: an add's first hello, which reads
only and keeps nothing (`peer_routes.hello`)."""
# Headers of a route's answer the middleware sets itself.
_REPLACED = frozenset({b"content-length", b"content-type", b"transfer-encoding", b"content-encoding"})


def _now() -> int:
    """The machine's clock in whole seconds since 1970 (a test replaces it)."""
    return int(time.time())


# ---------------------------------------------------------------- operations


@dataclass(frozen=True)
class PeerOperation:
    """One operation of the machine API: its method, its path under `PEER_PREFIX` (with
    `{name}` for a path segment), the largest body it accepts and the largest answer it
    may give. A streamed operation reads its body itself (`request.stream()`), hashed
    as it is read; any other gets its body only once the whole of it has been checked."""

    method: str
    path: str
    request_cap: int
    answer_cap: int
    streamed: bool = False
    deadline_s: float | None = None
    pattern: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.method not in protocol.METHODS:
            raise ValueError("a fleet operation's method must be GET, POST or PUT")
        if type(self.request_cap) is not int or self.request_cap < 0 or (self.method == "GET" and self.request_cap):
            raise ValueError("a fleet operation's request cap must be a whole number, and 0 for GET")
        if type(self.answer_cap) is not int or self.answer_cap < 1:
            raise ValueError("a fleet operation's answer cap must be a positive whole number")
        segments = [_SEGMENT if part.startswith("{") else re.escape(part) for part in self.path.split("/")]
        object.__setattr__(self, "pattern", re.compile(re.escape(PEER_PREFIX) + "/".join(segments)))

    def deadline(self) -> float:
        return self.deadline_s if self.deadline_s is not None else BODY_DEADLINE_S

    def matches(self, method: str, path: str) -> bool:
        return method == self.method and self.pattern.fullmatch(path) is not None


_UNDECLARED = {method: PeerOperation(method, "{undeclared}", 0, DEFAULT_ANSWER_CAP) for method in protocol.METHODS}


class PeerRoutes:
    """The routes of one operation module and the caps each declares.

        routes = PeerRoutes()

        @routes.operation("POST", "hello", request_cap=4 * 1024, answer_cap=16 * 1024)
        async def hello(request: Request): ...

    List the module's `routes` once in `peer_mount.MODULES`.
    """

    def __init__(self):
        self.router = APIRouter()
        self.operations: list[PeerOperation] = []

    def operation(self, method: str, path: str, *, request_cap: int, answer_cap: int, streamed: bool = False,
                  deadline_s: float | None = None):
        self.operations.append(PeerOperation(method, path, request_cap, answer_cap, streamed, deadline_s))
        return self.router.api_route(PEER_PREFIX + path, methods=[method], include_in_schema=False)


def find_operation(operations: Sequence[PeerOperation], method: str, path: str) -> PeerOperation:
    for operation in operations:
        if operation.matches(method, path):
            return operation
    return _UNDECLARED[method]


# ---------------------------------------------------------------- what a route reads


def controller(request: Request) -> str:
    """The control lab that signed this request: 32 hex, verified by the middleware."""
    value = (request.scope.get("state") or {}).get("fleet_controller")
    if type(value) is not str or protocol.IDENTITY.fullmatch(value) is None:
        raise RuntimeError("not a verified fleet request")
    return value


def _invalid(detail: str) -> LabError:
    return LabError("invalid_request", f"The request was not valid ({detail}).",
                    "This lab and the control lab may run different versions; update the older one.", status=422)


def body_verified(request: Request) -> bool:
    """For a streamed operation: whether its whole body has been read and matched the
    signed hash. Until then nothing the route has read may be kept or acted on."""
    body = (request.scope.get("state") or {}).get("fleet_body")
    return isinstance(body, _StreamedBody) and body.verified


def query(request: Request) -> dict[str, str]:
    """The signed query's pairs (in the fleet's form, which the middleware has checked)."""
    return protocol.parse_query(request.scope.get("query_string", b"").decode("ascii"))


def query_integer(request: Request, name: str) -> int:
    """A whole number in the query, written in plain decimal without leading zeros."""
    value = query(request).get(name)
    if value is None or _DECIMAL.fullmatch(value) is None:
        raise _invalid(f"{name} must be a whole number without leading zeros")
    return int(value)


def _no_constant(name: str):
    raise ValueError("not a finite number")


async def read_json(request: Request) -> object:
    """The verified body as JSON, whatever its Content-Type (which is not signed);
    `invalid_request` for anything that is not UTF-8 JSON with finite numbers."""
    body = await request.body()
    try:
        return json.loads(body.decode("utf-8"), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _invalid("the body is not JSON") from None


# ---------------------------------------------------------------- the failure limiter


class FailureLimiter:
    """Failed key ids and signatures per client address, with the access token's numbers.

    Each address gets `access.ATTEMPTS` failures per `access.WINDOW_SECONDS`; after that
    it is locked until its window ends, which only makes each further refusal wait
    `access.LOCKED_DELAY_FACTOR` times longer: a right signature is still accepted, as a
    right token is (`access.Access`). At most `access.TRACKED_PEERS` addresses are held.
    Loopback is never limited. Safe to use from several threads.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._attempts: OrderedDict[str, tuple[float, int]] = OrderedDict()  # address -> (until, failures)

    def _expire(self, now: float) -> None:
        while self._attempts and next(iter(self._attempts.values()))[0] <= now:
            self._attempts.popitem(last=False)

    def failed(self, peer: str) -> None:
        if access.loopback(peer):
            return
        with self._lock:
            now = self._clock()
            self._expire(now)
            previous = self._attempts.get(peer)
            if previous is not None:
                if previous[1] < access.ATTEMPTS:
                    self._attempts[peer] = (previous[0], previous[1] + 1)
            elif len(self._attempts) < access.TRACKED_PEERS:
                self._attempts[peer] = (now + access.WINDOW_SECONDS, 1)

    def delay(self, peer: str) -> float:
        """How long a refusal for this address waits: longer while it is locked."""
        if access.loopback(peer):
            return 0.0
        with self._lock:
            self._expire(self._clock())
            previous = self._attempts.get(peer)
        if previous is not None and previous[1] >= access.ATTEMPTS:
            return access.DELAY_SECONDS * access.LOCKED_DELAY_FACTOR
        return access.DELAY_SECONDS

    def tracked(self) -> int:
        with self._lock:
            return len(self._attempts)


# ---------------------------------------------------------------- refusals

_REFUSALS = {
    "fleet_signature": (
        "This machine did not accept the request's fleet signature.",
        f"Check that the control lab holds this machine's fleet key and speaks fleet protocol {FLEET_PROTOCOL}."),
    "fleet_too_large": (
        "The request is larger than this machine accepts for that operation.",
        "Send less at once."),
    "fleet_protocol_mismatch": (
        f"This machine speaks fleet protocol {FLEET_PROTOCOL}.",
        "Update the older lab (git pull, then restart it) and check again."),
    "fleet_wrong_machine": (
        "This request was not signed for this machine.",
        "A different machine answers at this address than the one the control lab added. If that is intended, "
        "remove the machine on the control lab and add it again."),
    "fleet_key_rejected": (
        "This machine does not hold the fleet key the request was signed with.",
        "If the machine's key was replaced, remove the machine and add it again with the new key."),
    "fleet_clock": (
        f"This machine's clock and the control lab's differ by more than {protocol.TIME_WINDOW_S} seconds.",
        "Set the clock of the machine that is wrong, then check again."),
    "fleet_replay": (
        "This machine has already answered a request with this nonce.",
        "Send a new request; a control lab never reuses a nonce."),
    "fleet_busy": (
        "This machine is holding as many recent requests as it can.",
        "Try again in a few minutes."),
    "fleet_body_mismatch": (
        "The request's body is not the one its signature covers.",
        "Send the request again."),
    "fleet_answer_too_large": (
        "This machine's answer was larger than the fleet protocol allows for that operation.",
        "This is a bug in the machine's lab; update it."),
}
_SLOW_BODY = ("The request's body did not arrive in full in time, so it is not the one its signature covers.",
              "Send the request again; on a slow network, send less at once.")


def _error_body(code: str, message: str | None = None, hint: str | None = None, **extra) -> bytes:
    default_message, default_hint = _REFUSALS.get(code, ("", None))
    error = {"code": code, "message": message or default_message, "hint": hint if message else default_hint, **extra}
    return json.dumps({"error": error}).encode()


async def _send_unsigned(send, status: int, code: str, **extra) -> None:
    """A refusal before the signature is known good: fixed words, no fleet header."""
    body = _error_body(code, **extra)
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            (b"cache-control", b"no-store")]})
    await send({"type": "http.response.body", "body": body})


class _BodyRefused(LabError):
    """The body is not the one the signature covers (raised from a streamed body too,
    where the app's own handler turns it into the answer the middleware then signs)."""

    def __init__(self, slow: bool = False):
        message, hint = _SLOW_BODY if slow else _REFUSALS["fleet_body_mismatch"]
        super().__init__("fleet_body_mismatch", message, hint, status=400)


class _Disconnected(Exception):
    """The control lab went away while sending; there is no one to answer."""


# ---------------------------------------------------------------- step 1


@dataclass(frozen=True)
class _Checked:
    method: str
    host: str
    path: str
    query: str
    protocol: str
    key_id: str
    controller: str
    time: str
    nonce: str
    target: str
    """The target header, or empty when it is absent."""
    body: str
    signature: str
    declared: int
    operation: PeerOperation


def _check_syntax(scope, operations) -> _Checked | str:
    """Step 1, from the headers alone: the checked request, or the refusal's code."""
    method = scope.get("method")
    if type(method) is not str or method not in protocol.METHODS:
        return "fleet_signature"
    raw_headers = scope.get("headers") or []
    if len(raw_headers) > MAX_HEADERS:
        return "fleet_signature"
    seen: dict[str, list[str]] = {}
    total = 0
    for name, value in raw_headers:
        total += len(name) + len(value)
        if total > MAX_HEADER_BYTES:
            return "fleet_signature"
        try:
            name_text, value_text = name.decode("ascii").lower(), value.decode("ascii")
        except UnicodeDecodeError:
            return "fleet_signature"
        if name_text in _WATCHED:
            seen.setdefault(name_text, []).append(value_text)
    if "transfer-encoding" in seen:
        return "fleet_signature"
    values = {}
    for name, pattern in _REQUIRED:
        found = seen.get(name, ())
        if len(found) != 1 or pattern.fullmatch(found[0]) is None:
            return "fleet_signature"
        values[name] = found[0]
    raw_path = scope.get("raw_path")
    try:
        path = raw_path.decode("ascii") if type(raw_path) is bytes else None
        query_text = scope.get("query_string", b"").decode("ascii")
        protocol.parse_query(query_text)
    except (UnicodeDecodeError, AttributeError, ValueError):
        return "fleet_signature"
    if path is None or path != scope.get("path") or protocol.PATH.fullmatch(path) is None:
        return "fleet_signature"
    lengths = seen.get("content-length", ())
    if len(lengths) > 1 or (lengths and _CONTENT_LENGTH.fullmatch(lengths[0]) is None):
        return "fleet_signature"
    if not lengths and method != "GET":
        return "fleet_signature"
    declared = int(lengths[0]) if lengths else 0
    if method == "GET" and declared:
        return "fleet_signature"
    targets = seen.get(H_TARGET, ())
    if len(targets) > 1 or (targets and protocol.IDENTITY.fullmatch(targets[0]) is None):
        return "fleet_signature"
    operation = find_operation(operations, method, path)
    if declared > operation.request_cap:
        return "fleet_too_large"
    return _Checked(method=method, host=values["host"], path=path, query=query_text, protocol=values[H_PROTOCOL],
                    key_id=values[H_KEY], controller=values[H_CONTROLLER], time=values[H_TIME], nonce=values[H_NONCE],
                    target=targets[0] if targets else "", body=values[H_BODY], signature=values[H_SIGNATURE], declared=declared, operation=operation)


# ---------------------------------------------------------------- step 7


async def _read_body(receive, declared: int, expected: str, deadline: float) -> bytes:
    """The whole body, at most `declared` bytes, hashed as it arrives within `deadline`."""
    digest = hashlib.sha256()
    chunks = []
    total = 0
    try:
        with anyio.fail_after(deadline):
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    raise _Disconnected
                chunk = message.get("body", b"")
                total += len(chunk)
                if total > declared:
                    raise _BodyRefused
                digest.update(chunk)
                chunks.append(chunk)
                if not message.get("more_body", False):
                    break
    except TimeoutError:
        raise _BodyRefused(slow=True) from None
    if total != declared or not hmac.compare_digest(digest.hexdigest(), expected):
        raise _BodyRefused
    return b"".join(chunks)


def _replay(body: bytes, receive):
    """A receive callable that gives the checked body once, then passes on (a disconnect)."""
    given = False

    async def replay():
        nonlocal given
        if not given:
            given = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


class _StreamedBody:
    """A receive callable for a streamed operation: counts and hashes each chunk as the
    route reads it, within the deadline, and raises `_BodyRefused` (rendered by the
    app's own error handler) as soon as the body is longer than declared, late, or ends
    with another hash. `verified` is true once the whole body has been checked."""

    def __init__(self, receive, declared: int, expected: str, deadline: float):
        self._receive, self._declared, self._expected = receive, declared, expected
        self._until = anyio.current_time() + deadline
        self._digest = hashlib.sha256()
        self._total = 0
        self._done = False
        self.verified = False

    async def __call__(self):
        if self._done:
            return await self._receive()
        try:
            with anyio.fail_after(max(self._until - anyio.current_time(), 0)):
                message = await self._receive()
        except TimeoutError:
            self._done = True
            raise _BodyRefused(slow=True) from None
        if message["type"] != "http.request":
            self._done = True
            return message
        chunk = message.get("body", b"")
        self._total += len(chunk)
        if self._total > self._declared:
            self._done = True
            raise _BodyRefused
        self._digest.update(chunk)
        if not message.get("more_body", False):
            self._done = True
            if self._total != self._declared or not hmac.compare_digest(self._digest.hexdigest(), self._expected):
                raise _BodyRefused
            self.verified = True
        return message


# ---------------------------------------------------------------- signed answers


class _Signer:
    """Signs every answer to one verified request, over its nonce and signature."""

    def __init__(self, peer: FleetPeer, checked: _Checked):
        self._peer, self._checked = peer, checked

    async def send(self, send, status: int, body: bytes, headers=()) -> None:
        digest = protocol.body_hash(body)
        text = protocol.answer_text(machine=self._peer.machine, controller=self._checked.controller,
                                    nonce=self._checked.nonce, request_signature=self._checked.signature,
                                    status=status, body_sha256=digest)
        headers = list(headers)
        if not any(name.lower() == b"cache-control" for name, _ in headers):
            headers.append((b"cache-control", b"no-store"))
        headers += [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
            (H_PROTOCOL.encode(), str(FLEET_PROTOCOL).encode()),
            (H_MACHINE.encode(), self._peer.machine.encode()),
            (H_BODY.encode(), digest.encode()),
            (H_SIGNATURE.encode(), protocol.sign(self._peer.key, text).encode()),
        ]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})

    async def refuse(self, send, status: int, code: str, **extra) -> None:
        await self.send(send, status, _error_body(code, **extra))

    async def answer(self, app, scope, receive, send, streamed: _StreamedBody | None) -> None:
        """Run the route, buffer its answer up to the operation's cap, then sign it."""
        cap = self._checked.operation.answer_cap
        start = None
        chunks: list[bytes] = []
        size = 0
        too_large = False

        async def capture(message):
            nonlocal start, size, too_large
            if message["type"] == "http.response.start":
                start = message
            elif message["type"] == "http.response.body" and not too_large:
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > cap:
                    too_large = True
                    chunks.clear()
                else:
                    chunks.append(chunk)

        try:
            await app(scope, receive, capture)
        except Exception as error:  # a bug in a route: answered, signed, in the lab's error shape
            logger.error("Unexpected error answering a fleet request %s %s", self._checked.method,
                         self._checked.path, exc_info=error)
            await self.refuse(send, 500, "internal_error",
                              message=f"Something went wrong in the lab's server ({type(error).__name__}).",
                              hint="The terminal running the machine's lab shows the details.")
            return
        if start is None:
            return  # nothing to answer (the control lab went away)
        if too_large:
            await self.refuse(send, 500, "fleet_answer_too_large")
            return
        status = start["status"]
        if streamed is not None and status < 400 and not streamed.verified:
            await self.refuse(send, 400, "fleet_body_mismatch")
            return
        headers = [(name, value) for name, value in start.get("headers", [])
                   if name.lower() not in _REPLACED and not name.lower().startswith(b"x-modellab-fleet-")]
        await self.send(send, status, b"".join(chunks), headers)


# ---------------------------------------------------------------- the middleware


def _in_namespace(scope) -> bool:
    """Whether the request is the machine API's, judged on the path as received and on
    the path the router matches (which leaves out a `root_path`), so no server setting
    can route a request to a peer route without it passing the check. Step 1 then
    refuses any request whose raw path is not exactly a peer path."""
    path = scope.get("path", "")
    root = scope.get("root_path") or ""
    paths = (path, path[len(root):]) if root and path.startswith(root) else (path,)
    return any(item == NAMESPACE or item.startswith(NAMESPACE + "/") for item in paths)


class FleetPeerMiddleware:
    """Verify every request under `/api/fleet/peer/` and sign every answer to a verified one.

    Added only when fleet access is on (`peer_mount.add_peer_middleware`); off, it is
    not in the stack at all and every peer path is the lab's ordinary 404.
    """

    def __init__(self, app, *, peer: FleetPeer, nonces: protocol.NonceCache, limiter: FailureLimiter,
                 operations: Sequence[PeerOperation]):
        self.app = app
        self.peer = peer
        self.nonces = nonces
        self.limiter = limiter
        self.operations = tuple(operations)
        self._short_id = peer.short_key_id

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not _in_namespace(scope):
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            await send({"type": "websocket.close", "code": 1008})
            return
        await self._verify(scope, receive, send)

    async def _counted(self, scope, send, code: str) -> None:
        """Steps 3 and 4: count the failure for this address, wait, refuse unsigned."""
        peer = (scope.get("client") or ("unknown",))[0]
        self.limiter.failed(peer)
        delay = self.limiter.delay(peer)
        if delay:
            await asyncio.sleep(delay)
        await _send_unsigned(send, 401, code)

    async def _verify(self, scope, receive, send):
        # 1. Syntax and caps, from the headers alone.
        checked = _check_syntax(scope, self.operations)
        if isinstance(checked, str):
            await _send_unsigned(send, 413 if checked == "fleet_too_large" else 401, checked)
            return
        # 2. Protocol.
        if checked.protocol != str(FLEET_PROTOCOL):
            await _send_unsigned(send, 409, "fleet_protocol_mismatch", machine_protocol=FLEET_PROTOCOL)
            return
        # 3. Key id (public: it only says which key signed).
        if not hmac.compare_digest(checked.key_id, self._short_id):
            await self._counted(scope, send, "fleet_key_rejected")
            return
        # 4. Signature over the request text.
        try:
            text = protocol.request_text(method=checked.method, host=checked.host, path=checked.path,
                                         query=checked.query, time=checked.time, nonce=checked.nonce,
                                         controller=checked.controller, target=checked.target,
                                         body_sha256=checked.body)
        except ValueError:
            text = None
        if text is None or not protocol.verify(self.peer.key, text, checked.signature):
            await self._counted(scope, send, "fleet_signature")
            return
        signer = _Signer(self.peer, checked)
        # 5. Target: a request signed for another machine, or for none, is refused here,
        # before its time, its nonce (so it fills no memory) or a byte of its body.
        if checked.target:
            for_this = hmac.compare_digest(checked.target, self.peer.machine)
        else:
            for_this = (checked.method, checked.path) == _UNBOUND
        if not for_this:
            await signer.refuse(send, 409, "fleet_wrong_machine")
            return
        # 6. Time.
        now = _now()
        if protocol.check_time(int(checked.time), now) is not None:
            await signer.refuse(send, 401, "fleet_clock", machine_time=now)
            return
        # 7. Nonce, admitted only now.
        admitted = self.nonces.admit(checked.nonce)
        if admitted != "new":
            await signer.refuse(send, 401 if admitted == "seen" else 503,
                                "fleet_replay" if admitted == "seen" else "fleet_busy")
            return
        # 8. Body.
        operation = checked.operation
        streamed = None
        if operation.streamed:
            streamed = _StreamedBody(receive, checked.declared, checked.body, operation.deadline())
            inner_receive = streamed
        else:
            try:
                body = await _read_body(receive, checked.declared, checked.body, operation.deadline())
            except _Disconnected:
                return
            except _BodyRefused as refused:
                await signer.refuse(send, 400, "fleet_body_mismatch", message=refused.message, hint=refused.hint)
                return
            inner_receive = _replay(body, receive)
        # 9. On to the route, with the verified controller.
        inner_state = {**(scope.get("state") or {}), "fleet_controller": checked.controller}
        if streamed is not None:
            inner_state["fleet_body"] = streamed  # read by `body_verified`
        inner_scope = {**scope, "state": inner_state}
        await signer.answer(self.app, inner_scope, inner_receive, send, streamed)


# ---------------------------------------------------------------- the access log


class PeerAccessLogFilter(logging.Filter):
    """Leave the query out of uvicorn's access log line for a machine API path.

    The design keeps names and free text out of paths and queries, so the log would
    hold only words, hex ids and numbers; the query is left out anyway, so nothing a
    control lab asks about (which rows, which hashes) stays in the machine's log.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if (isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str)
                and (args[2] == NAMESPACE or args[2].startswith((NAMESPACE + "/", NAMESPACE + "?")))):
            record.args = (*args[:2], args[2].partition("?")[0], *args[3:])
        return True


def install_access_log_filter() -> None:
    """Add `PeerAccessLogFilter` to uvicorn's access logger, once."""
    log = logging.getLogger("uvicorn.access")
    if not any(isinstance(item, PeerAccessLogFilter) for item in log.filters):
        log.addFilter(PeerAccessLogFilter())
