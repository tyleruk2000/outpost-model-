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
from modellab.hosts import refuse
from modellab.path_policy import verify

router = APIRouter()
signin_router = APIRouter()
_TOKEN = "access-token"
_COOKIE = "modellab_access"
MESSAGE = "This computer needs an access token to open the lab."
HINT = "Enter the token from the terminal on the computer running Model lab."
WINDOW_SECONDS = 30
ATTEMPTS = 8
DELAY_SECONDS = 0.1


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
        previous = self.attempts.get(peer)
        if (previous and previous[1] >= ATTEMPTS) or (not previous and len(self.attempts) >= 4096):
            return False
        if credential is None:
            return False
        if hmac.compare_digest(credential, expected):
            return True
        if previous:
            self.attempts[peer] = (previous[0], previous[1] + 1)
        elif len(self.attempts) < 4096:
            self.attempts[peer] = (now + WINDOW_SECONDS, 1)
        return False


class AccessMiddleware:
    """Authenticate API namespaces before any route or reset operation runs."""

    def __init__(self, app, access, binding):
        self.app, self.access, self.binding = app, access, binding

    def authenticated(self, scope, peer, path):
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
        if (scope["type"] in ("http", "websocket")
                and (path in {"/api", "/v1"} or path.startswith(("/api/", "/v1/")))):
            peer = (scope.get("client") or ("unknown",))[0]
            if not self.authenticated(scope, peer, path):
                await asyncio.sleep(DELAY_SECONDS)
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
        await asyncio.sleep(DELAY_SECONDS)
        raise LabError("access_required", "The token was not accepted.", "Copy the whole token. After several tries, wait 30 seconds.", 401)
    response = JSONResponse({"signed_in": True}, headers={"Cache-Control": "no-store"})
    response.set_cookie(_COOKIE, access.cookie.decode(), httponly=True, samesite="strict", secure=request.url.scheme == "https")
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
