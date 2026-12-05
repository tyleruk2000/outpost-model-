import asyncio
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI


def test_runner_checks_peer_origin_key_and_limits_before_forwarding():
    from modellab.coding_laboratory.bridge import Bridge, router

    async def check():
        app = FastAPI()
        app.include_router(router)
        host = "192.168.1.232:8321"
        bridge = Bridge("secret", {"127.0.0.1:8321": {"127.0.0.1"}, host: {"192.168.1.4"}}, "fixture.sock")
        app.state.coding_runner = bridge
        calls = []
        async def forward(action, fields):
            calls.append(action)
            return {"ready": True}
        bridge.forward = forward
        headers = {"origin": "http://" + host, "x-modellab-runner-key": "secret", "content-type": "application/json"}
        async def request(peer, action="unlock", data=b"{}", **extra):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 1234)),
                                         base_url="http://"+host) as client:
                return await client.post("/api/coding-runner/control/"+action, content=data, headers=headers | extra)
        assert (await request("192.168.1.3", **{"x-forwarded-for":"192.168.1.4"})).status_code == 403
        for wrong in ({"origin": "http://"+host+"/"}, {"host":"localhost:8321"}, {"x-modellab-runner-key":"wrong"}):
            assert (await request("192.168.1.4", **wrong)).status_code == 403
        assert (await request("192.168.1.4", "bogus")).status_code == 404
        async def chunks():
            yield b" " * 600
            yield b" " * 600
        assert (await request("192.168.1.4", data=chunks())).status_code == 413
        assert not calls
        assert (await request("192.168.1.4")).status_code == 200
        assert calls == ["unlock"]
    asyncio.run(check())


def test_stop_has_an_independent_slot_for_the_active_id():
    from modellab.coding_laboratory.bridge import Bridge, router
    async def check():
        app = FastAPI()
        app.include_router(router)
        host = "127.0.0.1:8321"
        app.state.coding_runner = bridge = Bridge("secret", {host: {"127.0.0.1"}}, "fixture.sock")
        opened, stopped = asyncio.Event(), asyncio.Event()
        async def forward(action, fields):
            if action == "run":
                opened.set()
                await stopped.wait()
            else:
                stopped.set()
            return {"event": {"kind":"stopped"}, "console":""}
        bridge.forward = forward
        headers = {"origin":"http://"+host, "x-modellab-runner-key":"secret"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://"+host, headers=headers) as client:
            identity = {"session":str(uuid4())}
            base = "/api/coding-runner/control/"
            task = asyncio.create_task(client.post(base+"run", json=identity | {"source":"x=2","breakpoints":[],"debug":True}))
            await asyncio.wait_for(opened.wait(), 2)
            assert (await client.post(base+"unlock", json={})).status_code == 429
            assert (await client.post(base+"stop", json={"session":str(uuid4())})).status_code == 409
            assert (await client.post(base+"stop", json=identity)).is_success
            assert (await task).is_success
    asyncio.run(check())


def test_full_app_requires_both_view_cookie_and_independent_runner_key(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from modellab.app import create_app
    from modellab.coding_laboratory.bridge import Bridge
    host, peer = "192.168.1.232", "192.168.1.4"
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_HOSTS", host)
    monkeypatch.setenv("MODELLAB_ROOTS", str(tmp_path))
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "1")
    data = tmp_path / "lab"
    app = create_app(data)
    bridge = Bridge("runner-only", {host+":8321": {peer}}, "fixture.sock")
    calls = []
    async def unlock(action, fields):
        calls.append(action)
        return {"ready": True}
    bridge.forward = unlock
    app.state.coding_runner = bridge
    origin = "http://"+host+":8321"
    with TestClient(app, base_url=origin, client=(peer, 1234)) as api:
        key = {"x-modellab-runner-key": "runner-only", "origin": origin}
        path = "/api/coding-runner/control/unlock"
        assert api.post(path, headers=key, json={}).status_code == 401
        assert api.post("/api/access", json={"token": (data/"access-token").read_text().strip()}).is_success
        assert api.post(path, headers={"origin":origin}, json={}).status_code == 403
        assert not calls
        assert api.post(path, headers=key, json={}).json() == {"ready": True}
        assert calls == ["unlock"]


def test_lan_editor_without_execution_opt_in_and_duplicate_headers_are_refused():
    from modellab.coding_laboratory.bridge import Bridge, router
    async def check():
        app = FastAPI()
        app.include_router(router)
        app.state.coding_runner = Bridge("key", {"127.0.0.1:8321":{"127.0.0.1"}}, "unused")
        path = "/api/coding-runner/control/unlock"
        for peer, host in [("192.168.1.232","192.168.1.232:8321"), ("127.0.0.1","127.0.0.1:8321")]:
            origin = "http://"+host
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 1234)),
                                         base_url=origin) as api:
                headers = [("origin",origin), ("x-modellab-runner-key","key"), ("content-type","application/json")]
                if peer == "127.0.0.1":
                    for duplicate in headers:
                        response = await api.post(path, headers=[*headers, duplicate], content=b"{}")
                        assert response.status_code in {403,415}
                else:
                    assert (await api.post(path, headers=headers, content=b"{}")).status_code == 403
    asyncio.run(check())


@pytest.mark.parametrize("failure, detail", [(503, "The coding helper is unavailable."),
                                             (409, "Docker cleanup is pending. Check Docker and retry.")])
def test_unconfirmed_run_can_still_be_stopped(failure, detail):
    from modellab.coding_laboratory.bridge import Bridge, router
    from fastapi import HTTPException
    async def check():
        app = FastAPI()
        app.include_router(router)
        host = "127.0.0.1:8321"
        app.state.coding_runner = bridge = Bridge("key", {host: {"127.0.0.1"}}, "fixture")
        issued = []
        async def lost_reply(action, fields):
            issued.append(action)
            if action == "run":
                raise HTTPException(failure, detail)
            return {"event":{"kind":"stopped"}, "console":""}
        bridge.forward = lost_reply
        origin = "http://"+host
        headers = {"origin":origin, "x-modellab-runner-key":"key"}
        base = "/api/coding-runner/control/"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin, headers=headers) as api:
            identity = {"session":str(uuid4())}
            assert (await api.post(base+"run", json=identity | {"source":"x=1","debug":True,"breakpoints":[]})).status_code == failure
            assert (await api.post(base+"stop", json=identity)).is_success
        assert issued == ["run","stop"]
    asyncio.run(check())


def test_private_stop_before_helper_admission_suppresses_the_delayed_run(tmp_path):
    from fastapi.testclient import TestClient
    from modellab.coding_laboratory.helper import application

    class NeverStart:
        async def request(self, *fields):
            raise AssertionError("A stopped run reached the engine.")
    origin = "http://127.0.0.1:1"
    with TestClient(application(1,"key",tmp_path,NeverStart(),private=True), base_url=origin) as api:
        headers = {"origin":origin,"authorization":"Bearer key"}
        identity = {"session":str(uuid4())}
        assert api.post("/control/stop", json=identity, headers=headers).json()["event"]["kind"] == "stopped"
        delayed = api.post("/control/run", json=identity | {"source":"x=1", "debug":True, "breakpoints":[]}, headers=headers)
        assert delayed.json()["event"]["kind"] == "stopped"


def test_stop_for_lost_before_admission_is_terminal_and_delayed_run_never_starts():
    from modellab.coding_laboratory.bridge import Bridge, router
    async def check():
        app = FastAPI()
        app.include_router(router)
        host = "127.0.0.1:8321"
        app.state.coding_runner = Bridge("key", {host: {"127.0.0.1"}}, "must-not-connect")
        origin = "http://"+host
        base = "/api/coding-runner/control/"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin,
                                     headers={"origin":origin, "x-modellab-runner-key":"key"}) as api:
            identity = {"session":str(uuid4())}
            response = await api.post(base+"stop", json=identity)
            assert response.status_code == 409
            assert response.headers["x-modellab-runner-state"] == "unadmitted"
            late = await api.post(base+"run", json=identity | {"source":"x=1","debug":True,"breakpoints":[]})
            assert late.json()["event"]["kind"] == "stopped"
    asyncio.run(check())


def test_runner_key_is_256_bits_and_only_accepted_from_configured_peers(monkeypatch):
    """Why the runner key needs no attempt limit (unlike the access token).

    The key is secrets.token_urlsafe(32): 32 random bytes, 256 bits, new on every
    launch. It is only read from the peers the operator configured (127.0.0.1 alone
    unless MODELLAB_CODING_RUNNER_LAN_PEERS names private addresses in network mode,
    where the access middleware also demands the access token first), and each slot
    takes one request at a time (429 otherwise). Even a million guesses a second,
    about 2**31.7 an hour, would need about 2**223 hours on average, so a limit would
    add only a way to lock the owner out.
    """
    import base64
    from types import SimpleNamespace
    from modellab.coding_laboratory import launcher

    sizes = []
    real = launcher.secrets.token_urlsafe
    monkeypatch.setattr(launcher.secrets, "token_urlsafe", lambda n: sizes.append(n) or real(n))

    class Child:
        stdin = SimpleNamespace(write=lambda data: written.append(data), flush=lambda: None, close=lambda: None)
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def wait(self, timeout=None): return 0

    written = []
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **k: Child())
    monkeypatch.setattr(launcher, "wait_socket", lambda path, child: None)
    monkeypatch.setenv("MODELLAB_CODING_RUNNER", "1")
    monkeypatch.delenv("MODELLAB_CODING_RUNNER_LAN_ORIGIN", raising=False)
    monkeypatch.delenv("MODELLAB_CODING_RUNNER_LAN_PEERS", raising=False)
    with launcher.launch_runner(8321, SimpleNamespace(enabled=True, hosts=())) as bridge:
        assert sizes == [32]
        assert len(base64.urlsafe_b64decode(bridge.secret + "=")) * 8 == 256
        assert written == [bridge.secret.encode() + b"\n"]
        assert bridge.hosts == {"127.0.0.1:8321": {"127.0.0.1"}}
        assert bridge.path.endswith("http.sock")
        key = bridge.secret

    from modellab.coding_laboratory.bridge import router

    async def check():
        app = FastAPI()
        app.include_router(router)
        app.state.coding_runner = bridge
        bridge.forward = lambda action, fields: asyncio.sleep(0, {"ready": True})
        for peer, status in (("192.168.1.4", 403), ("10.0.0.2", 403), ("127.0.0.1", 200)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(peer, 1234)),
                                         base_url="http://127.0.0.1:8321") as client:
                response = await client.post("/api/coding-runner/control/unlock", content=b"{}", headers={
                    "origin": "http://127.0.0.1:8321", "x-modellab-runner-key": key, "content-type": "application/json"})
                assert response.status_code == status, peer
    asyncio.run(check())
