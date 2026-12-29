"""The gateway answers this computer only (the owner's decision, 28 December 2026).

Every route of the gateway, read from the app's own route table rather than listed by
hand, refuses a peer that is not a loopback address, in network mode with and without the
access token, and in the default mode; this computer reaches each one; a route that is not
the gateway's is reached from the network exactly as before."""
import json

from fastapi.testclient import TestClient
import pytest

from modellab.agents.gateway import local_only
from modellab.app import create_app

REMOTE = ("192.0.2.15", "10.0.0.2", "::ffff:192.168.1.20", "testclient")
LOCAL = ("127.0.0.1", "::1", "::ffff:127.0.0.1")


def gateway_routes(app) -> list[tuple[str, str]]:
    """(method, path) for every route the app registers whose path is the gateway's, read from
    its own schema (which lists the routes of every included router), with sample ids filled in."""
    fill = {"{request_id}": "g-20261228-0001", "{n}": "1", "{side}": "request", "{key}": "0" * 64,
            "{experiment_id}": "e-20261228-000000000-abcdef", "{name}": "agent-gateway", "{item_id}": "records"}
    found = []
    for template, methods in app.openapi()["paths"].items():
        if not template.startswith(("/api/gateway", "/api/deletions/{name}")):
            continue
        path = template
        for part, value in fill.items():
            path = path.replace(part, value)
        assert "{" not in path, template
        found += [(method.upper(), path) for method in methods if method in ("get", "post", "put", "delete", "patch")]
    return found


@pytest.fixture
def network(tmp_path, monkeypatch):
    root = tmp_path / "allowed"
    root.mkdir()
    monkeypatch.setenv("MODELLAB_ROOTS", str(root))
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_HOSTS", "lab.test")
    return tmp_path / "lab"


def call(client, method, path, headers=None):
    return client.request(method, path, content=json.dumps({}), headers={"content-type": "application/json", **(headers or {})})


def test_the_routes_found_are_every_gateway_route_and_its_deletion(tmp_path):
    app = create_app(tmp_path / "lab", allowed_hosts=("testserver",))
    with TestClient(app, client=("127.0.0.1", 32001)):
        paths = {path for _, path in gateway_routes(app)}
    assert "/api/gateway/chat" in paths and "/api/gateway" in paths and "/api/gateway/settings" in paths
    assert "/api/deletions/agent-gateway/records" in paths and "/api/deletions/agent-gateway" in paths
    assert all(local_only.is_gateway_path(path) for path in paths)
    assert len(paths) >= 12


@pytest.mark.parametrize("with_token", [True, False])
def test_in_network_mode_another_computer_is_refused_on_every_gateway_route(network, monkeypatch, with_token):
    if not with_token:
        monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(network)
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 32001)):
        pass  # starts and stops the lab once, which writes the token
    token = (network / "access-token").read_text().strip() if with_token else None
    routes = gateway_routes(app)
    for peer in REMOTE:
        with TestClient(app, base_url="http://lab.test", client=(peer, 32001)) as remote:
            auth = {"Authorization": f"Bearer {token}"} if token else {}
            for method, path in routes:
                reply = call(remote, method, path, auth)
                assert reply.status_code == 403, (peer, method, path, reply.status_code)
                assert reply.json()["error"]["code"] == local_only.CODE, (peer, method, path)
            # A route that is not the gateway's is reached as before: with the token, or with none required.
            other = remote.get("/api/agents", headers=auth)
            assert other.status_code == 200, peer


def test_a_forwarded_header_does_not_make_another_computer_this_one(network, monkeypatch):
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(network)
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as remote:
        for header in ({"X-Forwarded-For": "127.0.0.1"}, {"X-Real-IP": "127.0.0.1"}, {"Forwarded": "for=127.0.0.1"},
                       {"Host": "127.0.0.1"}):
            reply = remote.get("/api/gateway", headers=header)
            assert reply.status_code in (400, 403), header
            if reply.status_code == 403:
                assert reply.json()["error"]["code"] == local_only.CODE


def test_this_computer_reaches_every_gateway_route_in_network_mode(network):
    app = create_app(network)
    for peer in LOCAL:
        with TestClient(app, base_url="http://lab.test", client=(peer, 32001)) as local:
            for method, path in gateway_routes(app):
                reply = call(local, method, path)
                # Reached: whatever the route then says about the body or the id, it is not this refusal.
                body = reply.json() if reply.headers.get("content-type", "").startswith("application/json") else None
                code = body.get("error", {}).get("code") if isinstance(body, dict) and isinstance(body.get("error"), dict) else None
                assert code != local_only.CODE, (peer, method, path)
            assert local.get("/api/gateway").status_code == 200


def test_in_the_default_mode_too_only_this_computer_reaches_the_gateway(tmp_path):
    app = create_app(tmp_path / "lab", allowed_hosts=("testserver",))
    with TestClient(app, client=("192.0.2.15", 32001)) as remote:
        reply = remote.get("/api/gateway")
        assert reply.status_code == 403 and reply.json()["error"]["code"] == local_only.CODE
        assert reply.json()["error"]["message"].startswith("The gateway answers this computer only")
        assert remote.get("/api/agents").status_code == 200
    with TestClient(app, client=("127.0.0.1", 32001)) as local:
        assert local.get("/api/gateway").status_code == 200


@pytest.mark.parametrize("path, gateway", [
    ("/api/gateway", True), ("/api/gateway/", True), ("/api/gateway/chat", True), ("/api/deletions/agent-gateway", True),
    ("/api/deletions/agent-gateway/records", True), ("/api/gatewayx", False), ("/api/deletions/agent-gateways", False),
    ("/api/deletions/agent-safety/x", False), ("/api/agents", False),
])
def test_which_paths_are_the_gateway_s(path, gateway):
    assert local_only.is_gateway_path(path) is gateway


def every_route(app) -> list[tuple[str, set[str]]]:
    """(path, methods) for every route in the app's own route table, schema or not (a route left
    out of the schema, a websocket, a mount), with included routers' prefixes added up."""
    found, routes = [], [("", route) for route in app.routes]
    while routes:
        prefix, route = routes.pop()
        if hasattr(route, "original_router"):
            routes.extend((prefix + route.include_context.prefix, child) for child in route.original_router.routes)
            continue
        if hasattr(route, "path"):
            found.append((prefix + route.path, set(getattr(route, "methods", None) or {"WEBSOCKET"})))
    return found


def test_every_route_in_the_table_that_names_the_gateway_is_one_the_rule_covers(tmp_path):
    """Not only the schema's: any route whose path names the gateway is under a refused prefix,
    so a route added later outside /api/gateway (a /v1 door, say) fails here until it is covered."""
    app = create_app(tmp_path / "lab", allowed_hosts=("testserver",))
    routes = every_route(app)
    assert len(routes) > 100
    named = [path for path, _ in routes if "gateway" in path.lower()]
    assert named and all(local_only.is_gateway_path(path) for path in named), named
    # The shared deletion routes are the gateway's only when their kind is (checked below by path).
    assert {"/api/deletions/{name}", "/api/deletions/{name}/{item_id}"} <= {path for path, _ in routes}


def test_a_remote_caller_without_the_token_gets_the_lab_s_usual_refusal_and_learns_nothing_more(network):
    app = create_app(network)
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as remote:
        for method, path in gateway_routes(app):
            reply = call(remote, method, path)
            assert reply.status_code == 401, (method, path)
            assert reply.json()["error"]["code"] == "access_required", (method, path)
            assert local_only.CODE not in reply.text and "gateway" not in reply.text.lower(), (method, path)
        # A CORS preflight from another computer is answered the same way: no route, no headers.
        preflight = remote.options("/api/gateway/chat", headers={"Origin": "http://lab.test", "Access-Control-Request-Method": "POST"})
        assert preflight.status_code == 401 and "access-control-allow-origin" not in preflight.headers


def test_a_cors_preflight_from_another_site_is_refused_before_the_gateway(network, monkeypatch):
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(network)
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 32001)) as local:
        reply = local.options("/api/gateway/chat", headers={"Origin": "http://elsewhere.test", "Access-Control-Request-Method": "POST"})
        assert reply.status_code == 403 and local_only.CODE not in reply.text
        assert "access-control-allow-origin" not in reply.headers


@pytest.mark.parametrize("client", [None, ("",  0), ("::127.0.0.1", 1), ("0.0.0.0", 1), ("fe80::1", 1), ("localhost", 1)])
def test_a_client_the_socket_does_not_name_as_loopback_is_refused(client):
    """`client` None is what uvicorn gives for a Unix socket: refused, never taken for this computer.
    `::127.0.0.1` (IPv4-compatible, not IPv4-mapped) is not loopback either, nor is a name."""
    import asyncio

    reached, sent = [], []

    async def inner(scope, receive, send):
        reached.append(scope["path"])

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": "/api/gateway/chat", "method": "POST", "headers": [], "client": client}
    asyncio.run(local_only.GatewayLocalOnlyMiddleware(inner)(scope, None, send))
    assert not reached and sent[0]["status"] == 403
    assert local_only.CODE in sent[1]["body"].decode()


def test_a_websocket_to_a_gateway_path_from_another_computer_is_closed():
    import asyncio

    reached, sent = [], []

    async def inner(scope, receive, send):
        reached.append(scope["path"])

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": "/api/gateway", "headers": [], "client": ("192.0.2.15", 1)}
    asyncio.run(local_only.GatewayLocalOnlyMiddleware(inner)(scope, None, send))
    assert not reached and sent == [{"type": "websocket.close", "code": 1008}]


def test_in_container_mode_the_refusal_says_what_a_browser_on_the_docker_host_meets(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    monkeypatch.setenv("MODELLAB_BIND", "0.0.0.0")
    app = create_app(tmp_path / "lab", allowed_hosts=("testserver",))
    with TestClient(app, client=("172.17.0.1", 32001)) as docker_host:
        reply = docker_host.get("/api/gateway")
        assert reply.status_code == 403 and reply.json()["error"]["code"] == local_only.CODE
        hint = reply.json()["error"]["hint"]
        assert hint == local_only.CONTAINER_HINT and "Docker host" in hint and "not tried in a container" in hint
    with TestClient(app, client=("127.0.0.1", 32001)) as inside:
        assert inside.get("/api/gateway").status_code == 200


# ---- the lab-wide reset deletes the gateway's records (the owner's decision, 29 December 2026) ----

RESET = (("GET", "/api/settings/reset-preview"), ("POST", "/api/settings/reset"))


def test_every_route_that_deletes_the_gateway_s_records_is_refused_to_another_computer_by_this_rule(tmp_path):
    """The routes that delete what is under agents/gateway/: the gateway's own (its cache), the
    shared deletion of its records (the Storage page's and the Gateway tab's "Delete the gateway's
    records"), and the lab-wide reset, whose allowlist includes the whole agents folder."""
    from modellab import reset_data

    assert "agents" in reset_data.COLLECTIONS and "gateway" in reset_data.COLLECTIONS["agents"]
    for method, path in [("DELETE", "/api/gateway/cache"), ("DELETE", "/api/gateway/cache/" + "0" * 64),
                         ("POST", "/api/deletions/agent-gateway/records"), *RESET]:
        assert local_only.refusal(path) is not None, (method, path)
    # The reset's routes are the only others: routes near them are not refused.
    for path in ("/api/settings", "/api/settings/reset/x", "/api/settings/resetx", "/api/deletions/agent-run/x"):
        assert local_only.refusal(path) is None, path
    app = create_app(tmp_path / "lab", allowed_hosts=("testserver",))
    table = {path for path, _ in every_route(app)}
    assert {path for _, path in RESET} <= table


@pytest.mark.parametrize("with_token", [True, False])
def test_in_network_mode_another_computer_cannot_reset_the_lab_s_data_and_nothing_is_deleted(network, monkeypatch, with_token):
    if not with_token:
        monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(network)
    # One running lab; the other computers' clients share it (no `with`, so the lab starts once).
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 32001)) as local:
        from modellab.agents.gateway import core
        app.state.gateway.save_settings(core.DEFAULTS)  # the gateway's records exist to be deleted
        plan = local.get("/api/settings/reset-preview").json()
        token = (network / "access-token").read_text().strip() if with_token else None
        auth = {"Authorization": f"Bearer {token}"} if token else {}
        before = sorted(p.relative_to(network) for p in network.rglob("*"))
        assert (network / "agents" / "gateway") in [network / p for p in before]
        for peer in REMOTE:
            remote = TestClient(app, base_url="http://lab.test", client=(peer, 32001))
            preview = remote.get("/api/settings/reset-preview", headers=auth)
            reset = remote.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]}, headers=auth)
            for reply in (preview, reset):
                assert reply.status_code == 403, (peer, reply.status_code, reply.text)
                error = reply.json()["error"]
                assert error["code"] == local_only.RESET_CODE
                assert error["message"] == local_only.RESET_MESSAGE and "gateway" in error["message"]
                assert error["hint"] == local_only.RESET_HINT and "Nothing was deleted" in error["hint"]
            assert remote.get("/api/settings", headers=auth).status_code == 200  # the rest of Settings as before
        assert sorted(p.relative_to(network) for p in network.rglob("*")) == before
        # This computer still previews and resets: the refusals took no preview of its.
        done = local.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]})
        assert done.status_code == 200, done.text
    assert not (network / "agents" / "gateway").exists()


def test_a_remote_caller_without_the_token_gets_the_usual_refusal_at_the_reset_too(network):
    app = create_app(network)
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as remote:
        for method, path in RESET:
            reply = call(remote, method, path)
            assert reply.status_code == 401 and reply.json()["error"]["code"] == "access_required", (method, path)


def test_in_the_default_mode_and_a_container_only_this_computer_resets(tmp_path, monkeypatch):
    app = create_app(tmp_path / "lab", allowed_hosts=("testserver",))
    with TestClient(app, client=("192.0.2.15", 32001)) as remote:
        reply = remote.get("/api/settings/reset-preview")
        assert reply.status_code == 403 and reply.json()["error"]["code"] == local_only.RESET_CODE
    with TestClient(app, client=("127.0.0.1", 32001)) as local:
        assert local.get("/api/settings/reset-preview").status_code == 200
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    monkeypatch.setenv("MODELLAB_BIND", "0.0.0.0")
    app = create_app(tmp_path / "box", allowed_hosts=("testserver",))
    with TestClient(app, client=("172.17.0.1", 32001)) as docker_host:
        reply = docker_host.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": "x"})
        assert reply.status_code == 403 and reply.json()["error"]["hint"] == local_only.RESET_CONTAINER_HINT
    assert "not tried in a container" in local_only.RESET_CONTAINER_HINT and "Nothing was deleted" in local_only.RESET_CONTAINER_HINT


def test_in_network_mode_in_a_container_the_refusals_still_say_what_the_docker_host_meets(network, monkeypatch):
    """compose.yaml sets MODELLAB_CONTAINER=1 in both modes, so the lab knows it is in a container in
    network mode too: the plain hint ("from the computer the lab runs on, at 127.0.0.1") would send a
    person on the Docker host to an address that is refused there as well."""
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    app = create_app(network)
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 32001)) as local:
        assert local.get("/api/settings/reset-preview").status_code == 200
    token = (network / "access-token").read_text().strip()
    remote = TestClient(app, base_url="http://lab.test", client=("172.17.0.1", 32001))
    auth = {"Authorization": f"Bearer {token}"}
    reset = remote.get("/api/settings/reset-preview", headers=auth)
    assert reset.status_code == 403 and reset.json()["error"]["hint"] == local_only.RESET_CONTAINER_HINT
    gateway = remote.get("/api/gateway", headers=auth)
    assert gateway.status_code == 403 and gateway.json()["error"]["hint"] == local_only.CONTAINER_HINT
