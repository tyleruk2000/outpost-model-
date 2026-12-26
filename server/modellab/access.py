"""Sign in remote peers and browse the folders selected at startup."""
import asyncio
import hmac
import ipaddress
import json
import os
import re
import secrets
import stat
import time
from collections import OrderedDict
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.requests import HTTPConnection

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fleet.protocol import IDENTITY, PEER_PREFIX
from modellab.hosts import refuse
from modellab.path_policy import verify

router = APIRouter()
signin_router = APIRouter()
_TOKEN = "access-token"
_COOKIE = "modellab_access"
MESSAGE = "This computer needs an access token to open the lab."
HINT = "Enter the token from the terminal on the computer running Model lab."
# Brute force: the token is secrets.token_urlsafe(32), 32 random bytes (256 bits),
# and the cookie is an HMAC-SHA256 of it, also 256 bits. Guessing either is the real
# bound: at a million requests a second (3.6e9 an hour) finding one takes about
# 2**223 hours on average. The per-address limit below is defence in depth only.
# Each remote address gets ATTEMPTS refused tries per WINDOW_SECONDS (8 per 30 s);
# after that its address is locked until the window ends. A lock never refuses a
# right token or cookie: the credential is compared first, in constant time, so a
# locked address is answered exactly as an unlocked one would be (right: accepted,
# wrong: refused), and the lock only makes each further refusal wait longer
# (LOCKED_DELAY_FACTOR times DELAY_SECONDS) and stops counting. This matters where many
# devices share one address, as every LAN browser does through Docker Desktop's
# gateway in network mode: a neighbour's wrong guesses must not lock the owner out.
# Only addresses in the table are limited, and the table holds TRACKED_PEERS
# addresses: once it is full, a further address's wrong tokens are refused without
# being recorded. Over a full table, or from many addresses, the bound is the
# server's own request rate, as above. Loopback is never limited: it is already let
# in without a token.
WINDOW_SECONDS = 30
ATTEMPTS = 8
TRACKED_PEERS = 4096
DELAY_SECONDS = 0.1
LOCKED_DELAY_FACTOR = 10


def check_data_directory(data_dir):
    """Retain network data ownership checks even when credentials are disabled."""
    error = LabError("unsafe_access_directory", "Network mode needs a private, owned data folder.",
                     "Use a folder you own that other users cannot write to.")
    try:
        path = Path(data_dir).absolute()
        with Folder.anchored(path.parent.resolve() / path.name) as folder:
            node = folder.stat()
            if node.st_uid != os.geteuid() or node.st_mode & 0o022:
                raise error
    except (OSError, ValueError, RuntimeError) as exc:
        raise error from exc


def load_token(data_dir):
    """Read a checked, owner-only token, or exclusively publish one complete new token."""
    error = LabError("unsafe_access_token", "The lab could not safely open access-token in its data folder.",
                     "Use a plain data folder you own. Its access-token must be a private file with permissions 0600.")
    try:
        path = Path(data_dir).absolute()
        with Folder.anchored(path.parent.resolve() / path.name) as folder:
            directory = folder.stat()
            if directory.st_uid != os.geteuid() or directory.st_mode & 0o022:
                raise error
            created = False
            if folder.lstat(_TOKEN) is None:
                stage = ".access-" + secrets.token_hex(16)
                token = secrets.token_urlsafe(32)
                with folder.open(stage, "xb", permissions=0o600) as target:
                    try:
                        target.write((token + "\n").encode("ascii"))
                        target.flush()
                        os.fsync(target.fileno())
                        folder.rename_exclusive(stage, folder, _TOKEN)
                        folder.fsync(strict=True)
                        created = True
                    except FileExistsError:
                        pass  # another start published its complete token first
                    finally:
                        leftover = folder.lstat(stage)
                        if leftover is not None and os.path.samestat(leftover, os.fstat(target.fileno())):
                            folder.unlink(stage)
            with folder.open(_TOKEN, "rb") as source:
                node = os.fstat(source.fileno())
                if node.st_uid != os.geteuid() or stat.S_IMODE(node.st_mode) != 0o600 or node.st_size not in (43, 44):
                    raise error
                token = source.read(45).removesuffix(b"\n")
                if not re.fullmatch(rb"[A-Za-z0-9_-]{43}", token):
                    raise error
                return token, created
    except (OSError, ValueError, RuntimeError) as exc:
        raise error from exc


def loopback(peer):
    try:
        address = ipaddress.ip_address(peer)
        return (getattr(address, "ipv4_mapped", None) or address).is_loopback
    except ValueError:
        return False


class Access:
    """One credential and a bounded, per-peer budget for remote sign-in attempts."""

    def __init__(self, data_dir):
        self.token, self.created = load_token(data_dir)
        self.cookie = hmac.digest(self.token, b"Model lab browser session", "sha256").hex().encode()
        self.attempts = OrderedDict()

    def allowed(self, peer, credential, expected):
        # Called synchronously from the event loop. Reserve failed attempts before
        # awaiting the delay, so simultaneous requests share the same budget.
        now = time.monotonic()
        while self.attempts and next(iter(self.attempts.values()))[0] <= now:
            self.attempts.popitem(last=False)
        if loopback(peer):
            return credential is not None and hmac.compare_digest(credential, expected)
        if credential is None:
            return False
        # Compared before the lock is looked at: a lock refuses only wrong guesses.
        if hmac.compare_digest(credential, expected):
            return True
        previous = self.attempts.get(peer)
        if previous and previous[1] >= ATTEMPTS:
            return False  # locked: refused, as any wrong guess is, and not counted again
        if previous:
            self.attempts[peer] = (previous[0], previous[1] + 1)
        elif len(self.attempts) < TRACKED_PEERS:
            self.attempts[peer] = (now + WINDOW_SECONDS, 1)
        return False

    def delay(self, peer):
        """How long a refusal for this address waits: longer while it is locked."""
        previous = self.attempts.get(peer)
        if previous and previous[1] >= ATTEMPTS and previous[0] > time.monotonic():
            return DELAY_SECONDS * LOCKED_DELAY_FACTOR
        return DELAY_SECONDS


def _fleet_verified(scope):
    """Whether FleetPeerMiddleware verified this request (it sets the controller id)."""
    controller = (scope.get("state") or {}).get("fleet_controller")
    return type(controller) is str and IDENTITY.fullmatch(controller) is not None


class AccessMiddleware:
    """Authenticate API namespaces before any route or reset operation runs."""

    def __init__(self, app, access, binding, fleet_peer=False):
        self.app, self.access, self.binding = app, access, binding
        self.fleet_peer = fleet_peer

    def authenticated(self, scope, peer, path):
        if self.fleet_peer and path.startswith(PEER_PREFIX) and _fleet_verified(scope):
            # Signed with the fleet key and verified by FleetPeerMiddleware, which refuses
            # every unsigned request under the machine API's prefix. Only the browser
            # credential is skipped: the data folder check below still runs.
            return True
        if self.access is None or loopback(peer) or (path == "/api/access" and scope.get("method") == "POST"):
            return True  # the exchange checks the submitted token in its own handler
        headers = Headers(scope=scope)
        credential = None
        expected = self.access.token
        if "authorization" in headers:
            scheme, _, key = headers["authorization"].partition(" ")
            credential = key.encode("latin-1") if scheme.lower() == "bearer" else b""
        elif path == "/api" or path.startswith("/api/"):
            value = HTTPConnection(scope).cookies.get(_COOKIE)
            credential = value.encode("latin-1") if value is not None else None
            expected = self.access.cookie
        return self.access.allowed(peer, credential, expected)

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        # `/mcp` too (the lab's MCP server, `modellab.mcp_server.endpoint`): with the token
        # as a bearer only, since the cookie below is read for `/api` paths alone.
        if (scope["type"] in ("http", "websocket")
                and (path in {"/api", "/v1", "/mcp"} or path.startswith(("/api/", "/v1/")))):
            peer = (scope.get("client") or ("unknown",))[0]
            if not self.authenticated(scope, peer, path):
                await asyncio.sleep(self.access.delay(peer))
                await refuse(scope, send, 401, "access_required", MESSAGE, HINT)
                return
            try:
                verify(self.binding)
            except LabError as error:
                await refuse(scope, send, error.status, error.code, error.message, error.hint)
                return
        await self.app(scope, receive, send)


@signin_router.post("/api/access")
async def sign_in(request: Request):
    """Set a host-only browser cookie after a bounded, same-origin token exchange."""
    access = request.app.state.access
    if access is None:
        return JSONResponse({"signed_in": True, "access_token_required": False},
                            headers={"Cache-Control": "no-store"})
    body = bytearray()
    credential = b""
    if request.headers.get("content-type", "").partition(";")[0].lower() == "application/json":
        async for chunk in request.stream():
            if len(body) + len(chunk) > 1024:
                break
            body.extend(chunk)
        else:
            try:
                value = json.loads(body)
                if isinstance(value, dict) and isinstance(value.get("token"), str):
                    credential = value["token"].encode("ascii")
            except (ValueError, UnicodeError, RecursionError):
                pass
    peer = request.client.host if request.client else "unknown"
    if not access.allowed(peer, credential, access.token):
        await asyncio.sleep(access.delay(peer))
        raise LabError("access_required", "The token was not accepted.", "Copy the whole token. After several tries, wait 30 seconds.", 401)
    response = JSONResponse({"signed_in": True}, headers={"Cache-Control": "no-store"})
    # A session cookie by design (docs/running-on-another-machine.md): no Expires or
    # Max-Age, so it ends when the browser ends its session. HttpOnly, SameSite=Strict,
    # Path=/, and Secure only over https. Its value is derived from the token, so it
    # stays valid until the token file is replaced.
    response.set_cookie(_COOKIE, access.cookie.decode(), **_cookie_attributes(request))
    return response


def _cookie_attributes(request):
    return {"path": "/", "httponly": True, "samesite": "strict", "secure": request.url.scheme == "https"}


def signed_in_with_cookie(request):
    """Whether this request reached the lab with the sign-in cookie (not loopback or Bearer)."""
    access = request.app.state.access
    peer = request.client.host if request.client else "unknown"
    value = request.cookies.get(_COOKIE)
    return (access is not None and not loopback(peer) and value is not None
            and hmac.compare_digest(value.encode("latin-1"), access.cookie))


@router.post("/api/access/sign-out")
async def sign_out(request: Request):
    """Tell this browser to drop its sign-in cookie. Other browsers stay signed in."""
    response = JSONResponse({"signed_in": False}, headers={"Cache-Control": "no-store"})
    response.delete_cookie(_COOKIE, **_cookie_attributes(request))
    return response


@router.get("/api/roots")
def roots(request: Request):
    """List the folders the operator chose, including any currently disconnected."""
    return {"roots": [str(path) for path in request.app.state.network.roots]}


@router.get("/api/browse")
def browse(request: Request, path: str):
    """List subfolders inside one selected root without following a replaced directory."""
    from modellab.path_policy import confined_path

    state = request.app.state
    if not state.network.enabled:
        raise LabError("path_not_allowed", "Folder browsing is available in network mode.", "Enter the folder path on this computer.", 403)
    target = confined_path(state.data_dir, Path(path))
    data = state.data_dir.resolve()
    if target.is_relative_to(data):
        raise LabError("path_not_allowed", "The lab's own data folder is private.", "Choose a folder of source documents.", 403)
    try:
        with Folder.anchored(target) as directory, directory.scan() as entries:
            folders = sorted(str(target / entry.name) for entry in entries if entry.is_dir(follow_symlinks=False)
                             and not (target / entry.name).is_relative_to(data))
    except (OSError, ValueError) as error:
        raise LabError("folder_unavailable", "This folder is unavailable.", "Reconnect the drive or choose another folder.", 409) from error
    return {"path": str(target), "folders": folders}
