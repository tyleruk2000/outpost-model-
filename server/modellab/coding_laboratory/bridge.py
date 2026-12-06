"""Only forward admitted, authenticated browser commands to this launch's socket."""
import asyncio
import json
import secrets
from contextlib import contextmanager

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from modellab.hosts import require_page

from .commands import ACTIONS, fields, one

router = APIRouter(prefix="/api/coding-runner")
PRIVATE_HOST = "127.0.0.1:1"


class Bridge:
    def __init__(self, secret, hosts, path):
        self.secret = secret
        self.hosts = hosts
        self.path = str(path)
        self.busy = set()
        self.active = None
        self.starting = None
        self.cancelled_before_admission = set()

    def admit(self, request, control):
        host = one(request, "host")
        origin = one(request, "origin")
        if (not request.client or request.client.host not in self.hosts.get(host, ()) or
                (control or "origin" in request.headers) and origin != "http://" + host):
            raise HTTPException(403, "Execution is unavailable from this address.")
        if control and not secrets.compare_digest(
                (one(request, "x-modellab-runner-key") or "").encode(), self.secret.encode()):
            raise HTTPException(403, "Enter the current runner key printed on the lab computer.")

    @contextmanager
    def slot(self, action):
        slot = "stop" if action == "stop" else "ordinary"
        if slot in self.busy:
            raise HTTPException(429, "A runner request is in progress.")
        self.busy.add(slot)
        try:
            yield
        finally:
            self.busy.remove(slot)

    async def forward(self, action, command):
        deadline = 15 if action == "stop" else 195
        headers = {"origin": "http://" + PRIVATE_HOST, "authorization": "Bearer " + self.secret}
        try:
            async with asyncio.timeout(deadline), httpx.AsyncClient(
                    transport=httpx.AsyncHTTPTransport(uds=self.path), trust_env=False,
                    base_url="http://" + PRIVATE_HOST, timeout=httpx.Timeout(deadline, connect=2)) as client:
                async with client.stream("POST", "/control/" + action, json=command, headers=headers) as response:
                    body = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(body) + len(chunk) > 262144:
                            raise ValueError
                        body.extend(chunk)
                    data = json.loads(body)
                    if not isinstance(data, dict):
                        raise ValueError
                    if not response.is_success:
                        detail = data.get("detail", "The runner could not complete the request.")
                        raise HTTPException(response.status_code, str(detail)[:512])
                    return data
        except (httpx.HTTPError, OSError, TimeoutError, ValueError, RecursionError):
            raise HTTPException(503, "The coding helper is unavailable. Check its terminal.") from None


@router.get("/status", dependencies=[Depends(require_page)])
async def status(request: Request):
    bridge = getattr(request.app.state, "coding_runner", None)
    result = {"enabled": bool(bridge), "reachable": False, "cleanup_pending": False}
    if bridge:
        bridge.admit(request, False)
        with bridge.slot("status"):
            try:
                info = await bridge.forward("status", {})
                result.update(reachable=True, cleanup_pending=info.get("pending") is True)
            except HTTPException:
                pass
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


@router.post("/control/{action}")
async def control(action: str, request: Request):
    bridge = getattr(request.app.state, "coding_runner", None)
    if not bridge:
        raise HTTPException(403, "The coding runner is disabled.")
    if action not in ACTIONS:
        raise HTTPException(404, "Unknown debugger command.")
    bridge.admit(request, True)
    with bridge.slot(action):
        command = await fields(request, action)
        identity = command.get("session")
        if action == "stop" and identity not in {bridge.starting, bridge.active}:
            # The browser can lose its Run request before it reaches this
            # process. Keep a launch-long cancellation until that Run appears.
            # Never forward an unknown ID to the helper.
            if len(bridge.cancelled_before_admission) >= 64 and identity not in bridge.cancelled_before_admission:
                raise HTTPException(429, "The runner cannot confirm another missing session. Check its terminal.")
            bridge.cancelled_before_admission.add(identity)
            raise HTTPException(409, "The runner has no admitted session for this editor.",
                                headers={"X-Modellab-Runner-State": "unadmitted"})
        if action == "run":
            if identity in bridge.cancelled_before_admission:
                bridge.cancelled_before_admission.remove(identity)
                return JSONResponse({"event": {"kind": "stopped"}, "console": ""},
                                    headers={"Cache-Control": "no-store"})
            if bridge.starting is not None:
                raise HTTPException(409, "Stop the previous run to confirm its outcome.")
            bridge.starting = identity
        try:
            result = await bridge.forward(action, command)
        except HTTPException as error:
            # A lost upstream response can follow a successful Docker start.
            # Retain its ID so a later independent Stop can reconcile it.
            uncertain = error.status_code >= 500 or "cleanup is pending" in str(error.detail).lower()
            if action == "run" and bridge.starting == identity and not uncertain:
                bridge.starting = None
            raise
        kind = result.get("event", {}).get("kind")
        if action == "run" and bridge.starting == identity:
            bridge.starting = None
            if kind == "paused":
                bridge.active = identity
        if kind in {"finished", "stopped", "error"}:
            if bridge.active == identity:
                bridge.active = None
            if bridge.starting == identity:
                bridge.starting = None
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
