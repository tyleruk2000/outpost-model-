"""Serve one authenticated, loopback-only coding laboratory independently of Model lab."""
import asyncio
import sys
import secrets
import socket
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from modellab.paths import REPOSITORY

from .commands import fields, one
from .launcher import supervised

from .session import Session


def application(port: int, secret: str, dist: Path, owner=None, private=False, monitor=None, journal_dir=None):
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"
    active = None
    admission = asyncio.Lock()
    early_stops = {}
    stopped = {"event": {"kind": "stopped"}, "console": ""}

    async def release(session):
        try:
            await session.close()
        except (RuntimeError, OSError, TimeoutError) as exc:
            raise HTTPException(409, "Docker cleanup is pending. Check Docker and retry. "
                                + str(exc)[:768]) from None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal owner
        with (nullcontext(owner) if owner is not None else supervised(journal_dir)) as client:
            owner = client
            if monitor is not None:
                asyncio.get_running_loop().add_reader(0, monitor)
            try:
                yield
            finally:
                if monitor is not None:
                    asyncio.get_running_loop().remove_reader(0)
                if active:
                    await active.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def guard(request, call_next):
        if one(request, "host") != host:
            return JSONResponse({"detail": "Open the printed loopback address."}, 403)
        if request.method == "POST":
            supplied = (one(request, "authorization") or "").encode()
            if (one(request, "origin") != origin or
                not secrets.compare_digest(supplied, f"Bearer {secret}".encode())):
                return JSONResponse({"detail": "Enter the key printed by the local launcher."}, 403)
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "Send a JSON request."}, 415)
        response = await call_next(request)
        response.headers.update({"Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                                 "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                                 "Content-Security-Policy": "default-src 'self'; script-src 'self'; "
                                 "style-src 'self' 'unsafe-inline'; connect-src 'self'; object-src 'none'; "
                                 "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"})
        return response

    @app.get("/")
    async def root():
        return RedirectResponse("/coding-lab.html")

    @app.get("/coding-lab.html")
    async def editor():
        template = (dist / "coding-lab.html").read_text(encoding="utf-8")
        return HTMLResponse(template.replace('name="coding-helper" content="inactive"',
                                             'name="coding-helper" content="active"'))

    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.post("/control/{action}")
    async def command(action: str, request: Request):
        nonlocal active
        if action == "status" and private:
            await fields(request, "unlock")
            return await owner.request("status")
        config = await fields(request, action)
        if action == "unlock":
            return {"ready": True}
        if action == "run":
            async with admission:
                if config["session"] in early_stops:
                    return stopped
                if active and not active.closed:
                    raise HTTPException(409, "A session is already open. Stop it or wait three minutes.")
                if active:
                    # Retry an uncertain removal on the original local engine before
                    # admitting any new source, even if its browser has closed.
                    await release(active)
                if config["session"] in early_stops:
                    return stopped
                active = Session(config["session"], owner)
            payload = {k: v for k, v in config.items() if k != "session"}
        else:
            if action not in {"stop", "continue", "step", "next"}:
                raise HTTPException(404, "Unknown debugger command.")
            if not active or active.identity != config["session"]:
                if private and action == "stop":
                    # The main bridge admits Stop only for a known run. Its
                    # independent connection may arrive before that Run. Keep
                    # the cancellation beyond the longest bridge/body deadline.
                    now = asyncio.get_running_loop().time()
                    for identity in [key for key, expiry in early_stops.items() if expiry <= now]:
                        del early_stops[identity]
                    if len(early_stops) >= 64 and config["session"] not in early_stops:
                        raise HTTPException(429, "Wait before retrying Stop.")
                    early_stops[config["session"]] = now + 210
                    return stopped
                raise HTTPException(409, "Start a new session for this editor.")
            if action == "stop":
                await release(active)
                return {"event": {"kind": "stopped"}, "console": ""}
            payload = {"action": action}
        session = active
        if session.busy.locked():
            raise HTTPException(409, "Wait for the current command or choose Stop.")
        try:
            return await session.exchange(payload)
        except (RuntimeError, OSError, ValueError, TimeoutError) as exc:
            await release(session)
            raise HTTPException(409, str(exc)[:1024] or "Docker did not respond in time.") from None

    return app


def main():
    dist = REPOSITORY / "web/dist"
    private = len(sys.argv) == 2
    if not private and not (dist / "coding-lab.html").is_file():
        raise SystemExit("Build the web editor first: cd web && pnpm build")
    secret = sys.stdin.buffer.readline(128).decode().strip() if private else secrets.token_urlsafe(32)
    if len(secret) < 32:
        raise SystemExit("The launcher did not provide a session key.")
    with supervised() as owner, socket.socket(socket.AF_UNIX if private else socket.AF_INET) as listener:
        if private:
            listener.bind(sys.argv[1])
            port = 1
        else:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            print(f"Open http://127.0.0.1:{port}/coding-lab.html\nLocal session key: {secret}", flush=True)

        def stop():
            server.should_exit = True

        app = application(port, secret, dist, owner, private, stop if private else None)
        config = uvicorn.Config(app, access_log=False, proxy_headers=False, log_level="warning",
                                limit_concurrency=16, timeout_graceful_shutdown=3)
        server = uvicorn.Server(config)
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
