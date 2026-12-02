"""Serve one authenticated, loopback-only coding laboratory independently of Model lab."""
import asyncio
import json
import secrets
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .session import Session


class SessionId(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: UUID


class Run(SessionId):
    source: str = Field(min_length=1, max_length=32768)
    debug: bool
    breakpoints: list[int] = Field(max_length=32)


def application(port: int, secret: str, dist: Path):
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"
    active = None
    admission = asyncio.Lock()

    async def release(session):
        try:
            await session.close()
        except (RuntimeError, OSError, TimeoutError) as exc:
            raise HTTPException(409, "Docker cleanup is pending. Check Docker and retry. "
                                + str(exc)[:768]) from None

    @asynccontextmanager
    async def lifespan(app):
        yield
        if active:
            await active.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def guard(request, call_next):
        if request.headers.get("host") != host:
            return JSONResponse({"detail": "Open the printed loopback address."}, 403)
        if request.method == "POST":
            supplied = request.headers.get("authorization", "").encode()
            if (request.headers.get("origin") != origin or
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
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 210_000:
                raise HTTPException(413, "The submitted code exceeds the limit.")
            body.extend(chunk)
        try:
            data = json.loads(body)
            if action == "unlock" and data == {}:
                return {"ready": True}
            config = (Run if action == "run" else SessionId).model_validate(data)
        except (ValidationError, ValueError, UnicodeError, RecursionError):
            raise HTTPException(422, "Check the session, source and breakpoints.") from None
        if action == "run":
            if (len(config.source.encode("utf-8", errors="surrogatepass")) > 32768 or
                    any(line < 1 or line > len(config.source.splitlines()) for line in config.breakpoints)):
                raise HTTPException(422, "Use up to 32 KiB of Python and breakpoints within the file.")
            async with admission:
                if active and not active.closed:
                    raise HTTPException(409, "A session is already open. Stop it or wait three minutes.")
                if active:
                    # Retry an uncertain removal on the original local engine before
                    # admitting any new source, even if its browser has closed.
                    await release(active)
                active = Session(config.session)
            payload = config.model_dump(exclude={"session"})
        else:
            if action not in {"stop", "continue", "step", "next"}:
                raise HTTPException(404, "Unknown debugger command.")
            if not active or active.identity != config.session:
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
    dist = Path(__file__).resolve().parents[3] / "web/dist"
    if not (dist / "coding-lab.html").is_file():
        raise SystemExit("Build the web editor first: cd web && pnpm build")
    secret = secrets.token_urlsafe(24)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        print(f"Open http://127.0.0.1:{port}/coding-lab.html\nLocal session key: {secret}",
              flush=True)
        config = uvicorn.Config(application(port, secret, dist), access_log=False,
                                proxy_headers=False, log_level="warning", limit_concurrency=16,
                                timeout_graceful_shutdown=5)
        try:
            uvicorn.Server(config).run(sockets=[listener])
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
