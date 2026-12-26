"""The lab's MCP endpoint, `/mcp` (`mcp_server/endpoint.py`), through the real app: the
switch (off by default; off, the path is as if it did not exist), who may call it, the
browser and proxy refusals, the bounds, and the in-memory call log at `GET /api/mcp-server`.

Every row of the design's threat model ("The server: tools, privacy and threat model") has
a test here; the protocol itself is tested in `test_mcp_protocol.py` and the projection in
`test_mcp_records.py`.
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from modellab import access
from modellab.app import create_app
from modellab.mcp_server import calls, endpoint, limits
from modellab.settings import SETTINGS_FILE, read_settings
from test_access import network, remote  # noqa: F401 - the network-mode fixture and its remote client
from test_mcp_records import MARK, _marked_lab, _snapshot

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}


def body_of(method="tools/list", params=None, id=1) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": id, "method": method,
                       "params": {**(params or {}), "_meta": META}}).encode()


def headers_of(method="tools/list", name=None, **extra) -> dict:
    headers = {"Content-Type": "application/json", "MCP-Protocol-Version": "2026-07-28", "Mcp-Method": method}
    if name is not None:
        headers["Mcp-Name"] = name
    return {**headers, **extra}


LIST_BODY = body_of()
LIST_HEADERS = headers_of()


def local(app) -> TestClient:
    """A client on this computer: the socket's peer is loopback (the default test peer is not)."""
    return TestClient(app, client=("127.0.0.1", 50123))


def switch(client, on: bool) -> None:
    assert client.put("/api/settings", json={"mcp_server": on}).json()["mcp_server"] is on


def call_tool(client, name, arguments, **headers):
    return client.post("/mcp", content=body_of("tools/call", {"name": name, "arguments": arguments}),
                       headers=headers_of("tools/call", name=name, **headers))


def log_of(client) -> list[dict]:
    reply = client.get("/api/mcp-server")
    assert reply.status_code == 200
    return reply.json()["calls"]


@pytest.fixture
def on(lab):
    """A lab with the MCP server switched on, and a loopback client."""
    client = local(lab.app)
    switch(client, True)
    return client


# --- The switch -------------------------------------------------------------------------------


def test_off_by_default_on_a_fresh_data_folder(lab):
    assert lab.client.get("/api/settings").json()["mcp_server"] is False
    assert read_settings(lab.data_dir)["mcp_server"] is False
    assert not (lab.data_dir / SETTINGS_FILE).exists()


def test_off_after_an_upgrade_from_a_settings_file_without_it(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / SETTINGS_FILE).write_text(json.dumps({"openai_api": True}))
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS), client=("127.0.0.1", 50123)) as client:
        assert client.get("/api/settings").json() == {"openai_api": True, "mcp_server": False}
        assert client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 405


def nowhere(client, method, path, **kwargs):
    reply = client.request(method, path, **kwargs)
    return reply.status_code, reply.headers.get("content-type"), reply.content


@pytest.mark.parametrize("method", ["POST", "GET", "DELETE", "PUT", "OPTIONS"])
def test_off_the_path_answers_as_if_it_did_not_exist(lab, tmp_path, method):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("shell")
    app = create_app(lab.data_dir, web_dist=dist, allowed_hosts=TEST_HOSTS)
    client = local(app)
    kwargs = {"content": LIST_BODY, "headers": {**LIST_HEADERS, "Origin": "http://evil.example"}}
    # The same answer as a path the lab has never had, even for a request it would refuse when on.
    assert nowhere(client, method, "/mcp", **kwargs) == nowhere(client, method, "/mcq", **kwargs)
    assert nowhere(client, method, "/mcp", content=LIST_BODY, headers=LIST_HEADERS) == \
        nowhere(client, method, "/mcq", content=LIST_BODY, headers=LIST_HEADERS)


def test_off_does_no_work_and_logs_nothing(lab, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("the MCP server did work while switched off")

    monkeypatch.setattr(endpoint, "handle", unexpected)
    monkeypatch.setattr(endpoint, "LabRecords", unexpected)
    monkeypatch.setattr(limits.RateLimit, "take", unexpected)
    client = local(lab.app)
    for _ in range(30):
        assert client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 405
    assert client.post("/mcp", content=b"x" * 100_000, headers=LIST_HEADERS).status_code == 405
    assert log_of(client) == []


def test_on_answers_this_computer(on):
    reply = on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)
    assert reply.status_code == 200
    assert [tool["name"] for tool in reply.json()["result"]["tools"]] == [
        "list_runs", "get_run", "list_datasets", "get_dataset"]
    assert reply.headers["cache-control"] == "no-store"


def test_switching_off_again_takes_effect_on_the_next_request(on):
    assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200
    switch(on, False)
    assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 405


def test_the_switch_survives_a_restart(lab, tmp_path):
    switch(local(lab.app), True)
    assert json.loads((lab.data_dir / SETTINGS_FILE).read_text())["mcp_server"] is True
    with TestClient(create_app(lab.data_dir, web_dist=tmp_path / "web", allowed_hosts=TEST_HOSTS),
                    client=("127.0.0.1", 50124)) as client:
        assert client.get("/api/settings").json()["mcp_server"] is True
        assert client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200
        # The log does not: it is kept in memory only, so it holds only the call just made.
        assert [entry["outcome"] for entry in client.get("/api/mcp-server").json()["calls"]] == ["answered"]


def test_the_settings_route_takes_only_true_or_false(lab):
    for value in ("yes", 1, None, "true"):
        reply = lab.client.put("/api/settings", json={"mcp_server": value})
        assert reply.status_code == (200 if value is None else 422), value
    assert lab.client.get("/api/settings").json()["mcp_server"] is False


def test_the_data_reset_turns_it_off(on, lab):
    from test_reset_data import reset

    assert reset(lab).status_code == 200
    assert lab.client.get("/api/settings").json()["mcp_server"] is False
    assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 405


def test_no_tool_call_changes_the_switch_or_any_setting(on, lab):
    before = (lab.data_dir / SETTINGS_FILE).read_bytes()
    for name, arguments in [("list_runs", {}), ("get_run", {"run_id": "x"}), ("set_setting", {"mcp_server": False}),
                            ("put_settings", {"mcp_server": False})]:
        call_tool(on, name, arguments)
    on.post("/mcp", content=body_of("settings/put", {"mcp_server": False}), headers=headers_of("settings/put"))
    assert (lab.data_dir / SETTINGS_FILE).read_bytes() == before


# --- Browsers and proxies ---------------------------------------------------------------------


@pytest.mark.parametrize("extra", [
    {"Origin": "http://testserver"}, {"Origin": "http://127.0.0.1:8000"}, {"Origin": "null"},
    {"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "same-site"}, {"Sec-Fetch-Site": "cross-site"},
    {"X-Forwarded-For": "10.0.0.2"}, {"Forwarded": "for=1.2.3.4"}, {"X-Real-IP": "127.0.0.1"},
    {"X-Forwarded-Host": "testserver"}, {"X-Forwarded-Proto": "https"},
])
def test_browser_and_proxy_requests_are_refused(on, extra):
    reply = on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, **extra})
    assert reply.status_code == 403 and "id" not in reply.json()
    # A foreign Origin is refused already by the Host and Origin check in front of every
    # route (`hosts.py`, code "bad_origin"); everything else by the endpoint itself.
    assert reply.json()["error"]["code"] == ("bad_origin" if extra.get("Origin", "").endswith(("8000", "null"))
                                             else -32600)
    assert not any(name.lower().startswith("access-control-") for name in reply.headers)


def test_the_address_bars_sec_fetch_site_none_is_accepted(on):
    assert on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Sec-Fetch-Site": "none"}).status_code == 200


def test_a_host_the_lab_is_not_served_under_is_refused(on):
    # A DNS-rebinding page names its own site in Host: refused before any route.
    assert on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Host": "evil.example"}).status_code == 400
    assert on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Host": "127.0.0.1:8321"}).status_code == 200


def raw_request(app, headers: list[tuple[bytes, bytes]], chunks=(LIST_BODY,), peer="127.0.0.1", method="POST",
                path="/mcp"):
    """Send one request straight to the ASGI app, with headers exactly as given (repeats
    included) and the body in the given chunks; returns status, headers, body and how many
    body bytes the app took."""
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": [(b"host", b"testserver"), *headers], "client": (peer, 50123), "server": ("testserver", 80)}
    chunks = iter(chunks)
    taken = 0
    sent: dict = {"body": b""}

    async def receive():
        nonlocal taken
        chunk = next(chunks, None)
        if chunk is None:
            return {"type": "http.request", "body": b"", "more_body": False}
        if chunk == "stall":
            await asyncio.sleep(3600)
        taken += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": True}

    async def send(message):
        if message["type"] == "http.response.start":
            sent["status"], sent["headers"] = message["status"], message.get("headers", [])
        elif message["type"] == "http.response.body":
            sent["body"] += message.get("body", b"")

    asyncio.run(app(scope, receive, send))
    return sent["status"], sent["headers"], sent["body"], taken


JSON = (b"content-type", b"application/json")
MODERN = [(b"mcp-protocol-version", b"2026-07-28"), (b"mcp-method", b"tools/list")]


@pytest.mark.parametrize("repeated", [
    [JSON, JSON], [(b"origin", b"http://testserver"), (b"origin", b"http://testserver")],
    [(b"sec-fetch-site", b"none"), (b"sec-fetch-site", b"none")],
    [(b"mcp-protocol-version", b"2026-07-28")], [(b"mcp-method", b"tools/list")],
    [(b"authorization", b"Bearer a"), (b"authorization", b"Bearer b")],
    [(b"content-length", b"10"), (b"content-length", b"10")],
])
def test_a_security_header_sent_twice_is_refused(on, lab, repeated):
    headers = [JSON, *MODERN, *repeated] if repeated[0] != JSON else [*repeated, *MODERN]
    status, _, body, _ = raw_request(lab.app, headers)
    # Refused by the endpoint (a JSON-RPC error) or, for Origin, already by the Host and Origin check.
    assert status in (400, 403), body
    assert json.loads(body)["error"]["code"] in (-32600, "bad_origin")


def test_a_duplicated_host_is_refused(on, lab):
    status, _, _, _ = raw_request(lab.app, [(b"host", b"testserver"), JSON, *MODERN])
    assert status == 400


@pytest.mark.parametrize("kind", ["text/plain", "application/x-www-form-urlencoded", "multipart/form-data", "",
                                  "application/jsonp", "application/json-seq"])
def test_only_json_is_taken(on, kind):
    headers = {**LIST_HEADERS, "Content-Type": kind}
    assert on.post("/mcp", content=LIST_BODY, headers=headers).status_code == 415


def test_json_with_a_charset_is_taken(on):
    headers = {**LIST_HEADERS, "Content-Type": "Application/JSON; charset=utf-8"}
    assert on.post("/mcp", content=LIST_BODY, headers=headers).status_code == 200


@pytest.mark.parametrize("method", ["GET", "DELETE", "PUT", "PATCH", "OPTIONS", "HEAD"])
def test_methods_other_than_post_are_405_with_no_cors(on, method):
    reply = on.request(method, "/mcp", headers={"Access-Control-Request-Method": "POST"})
    assert reply.status_code == 405 and reply.headers["allow"] == "POST"
    assert not any(name.lower().startswith("access-control-") for name in reply.headers)


def test_no_cookie_is_set_and_no_cors_header_is_sent(on):
    reply = on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Cookie": "modellab_access=x"})
    assert reply.status_code == 200
    assert "set-cookie" not in reply.headers
    assert not any(name.lower().startswith("access-control-") for name in reply.headers)


# --- Who may call -----------------------------------------------------------------------------


def test_another_machine_is_refused_when_the_lab_is_not_in_network_mode(on, lab):
    for peer in ("192.168.1.20", "10.0.0.2", "testclient", "::ffff:192.168.1.20"):
        client = TestClient(lab.app, client=(peer, 40000))
        reply = client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)
        assert reply.status_code == 403, peer
    for peer in ("127.0.0.1", "::1", "127.0.0.2", "::ffff:127.0.0.1"):
        assert TestClient(lab.app, client=(peer, 40000)).post("/mcp", content=LIST_BODY,
                                                              headers=LIST_HEADERS).status_code == 200


def test_this_computer_is_decided_from_the_socket_never_a_header(on, lab):
    client = TestClient(lab.app, client=("192.168.1.20", 40000))
    for header in ({"Host": "127.0.0.1"}, {"X-Forwarded-For": "127.0.0.1"}, {"X-Real-IP": "127.0.0.1"},
                   {"Forwarded": "for=127.0.0.1"}):
        assert client.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, **header}).status_code == 403


def token_of(data) -> str:
    return (data / "access-token").read_text().strip()


def test_network_mode_needs_the_token_exactly_where_api_does(network, monkeypatch):  # noqa: F811
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    _, data = network
    app = create_app(data)
    with remote(app) as api:
        bearer = {"Authorization": "Bearer " + token_of(data)}
        # Off: refused without the token as /api is; with it, as if the path did not exist.
        assert api.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 401
        assert api.get("/api/system").status_code == 401
        assert api.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, **bearer}).status_code == 405
        assert api.put("/api/settings", json={"mcp_server": True}, headers=bearer).status_code == 200
        for wrong in ({}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic " + token_of(data)},
                      {"Authorization": token_of(data)}):
            reply = api.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, **wrong})
            assert (reply.status_code, reply.json()["error"]["code"]) == (401, "access_required"), wrong
        assert api.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, **bearer}).status_code == 200
        # The sign-in cookie opens /api, never /mcp: bearer only.
        assert api.post("/api/access", json={"token": token_of(data)}).status_code == 200
        assert api.get("/api/system").status_code == 200
        assert api.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 401
        assert log_of(api)[0]["from"] == "network"
    with remote(create_app(data), "127.0.0.1") as api:
        # This computer needs no token, as for /api.
        assert api.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200
        assert log_of(api)[0]["from"] == "this computer"


def test_network_mode_without_the_token_refuses_other_machines(network, monkeypatch):  # noqa: F811
    _, data = network
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app = create_app(data)
    with remote(app) as api:
        assert api.put("/api/settings", json={"mcp_server": True}).status_code == 200
        reply = api.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)
        assert reply.status_code == 403 and "this computer" in reply.json()["error"]["message"]
        assert api.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Authorization": "Bearer x"}
                        ).status_code == 403
    with remote(create_app(data), "127.0.0.1") as api:
        assert api.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200


def test_other_machines_need_a_token_the_endpoint_checks_itself(network, monkeypatch):  # noqa: F811
    """Defence in depth: were the access check ever not in front of /mcp, a peer that is
    not this computer still needs the token."""
    _, data = network
    app = create_app(data)
    with remote(app, "127.0.0.1") as api:
        switch(api, True)
        plain = TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001))
        monkeypatch.setattr(access.AccessMiddleware, "authenticated", lambda self, scope, peer, path: True)
        assert plain.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 403
        bearer = {"Authorization": "Bearer " + token_of(data)}
        assert plain.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, **bearer}).status_code == 200


# --- Bounds -----------------------------------------------------------------------------------


def test_a_body_over_16_kib_is_refused_with_or_without_content_length(on):
    big = b" " * (endpoint.MAX_BODY_BYTES + 1)
    assert on.post("/mcp", content=big, headers=LIST_HEADERS).status_code == 413
    assert on.post("/mcp", content=iter([big[:9000], big[9000:]]), headers=LIST_HEADERS).status_code == 413
    padded = LIST_BODY + b" " * (endpoint.MAX_BODY_BYTES - len(LIST_BODY))
    assert on.post("/mcp", content=padded, headers=LIST_HEADERS).status_code == 200


def test_the_body_is_capped_while_it_is_read(on, lab):
    # A chunked body that never ends: the endpoint stops reading just past the cap.
    endless = (b"x" * 1000 for _ in range(10**6))
    status, _, _, taken = raw_request(lab.app, [JSON, *MODERN], chunks=endless)
    assert status == 413 and taken <= endpoint.MAX_BODY_BYTES + 1000
    # A Content-Length that lies (small) does not let more be read.
    status, _, _, taken = raw_request(lab.app, [JSON, *MODERN, (b"content-length", b"10")],
                                      chunks=(b"x" * 1000 for _ in range(10**6)))
    assert status == 413 and taken <= endpoint.MAX_BODY_BYTES + 1000
    # A Content-Length over the cap is refused before anything is read.
    status, _, _, taken = raw_request(lab.app, [JSON, *MODERN, (b"content-length", b"999999")],
                                      chunks=(b"x" * 1000 for _ in range(10**6)))
    assert status == 413 and taken == 0


def test_a_stalled_body_is_given_up_on(on, lab, monkeypatch):
    monkeypatch.setattr(endpoint, "BODY_SECONDS", 0.2)
    status, _, body, _ = raw_request(lab.app, [JSON, *MODERN], chunks=[b'{"jsonrpc"', "stall"])
    assert status == 408 and json.loads(body)["error"]["code"] == -32600


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_burst_of_20_then_60_a_minute(on, lab):
    clock = Clock()
    limits.limiter_for(lab.app).clock = clock
    for _ in range(limits.BURST):
        assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200
    reply = on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)
    assert reply.status_code == 429 and reply.headers["retry-after"] == "1"
    assert reply.json()["error"]["code"] == -32600
    clock.now += 1.0  # one more a second: 60 a minute
    assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200
    assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 429
    clock.now += 60.0
    for _ in range(limits.BURST):
        assert on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200
    # Each address has its own allowance.
    other = TestClient(lab.app, client=("::1", 40000))
    assert other.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200


def test_rate_limit_unit():
    clock = Clock()
    rate = limits.RateLimit(clock=clock)
    assert [rate.take("a") for _ in range(21)] == [0] * 20 + [1]
    clock.now += 0.5
    assert rate.take("a") == 1
    clock.now += 0.5
    assert rate.take("a") == 0 and rate.take("b") == 0
    small = limits.RateLimit(clock=clock, addresses=2)
    for key in ("a", "b", "c"):
        small.take(key)
    assert len(small.buckets) == 2 and "a" not in small.buckets


def test_tool_calls_run_off_the_event_loop_and_at_most_four_at_once(on, lab, monkeypatch):
    import threading

    on_loop = []
    running, most = [0], [0]
    gate = threading.Event()
    lock = threading.Lock()
    real = endpoint.handle

    def slow(*args):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        gate.wait(5)
        with lock:
            running[0] -= 1
        return real(*args)

    monkeypatch.setattr(endpoint, "handle", slow)

    async def many():
        results = []

        async def one():
            status, _, _, _ = await asyncio.to_thread(raw_request, lab.app, [JSON, *MODERN])
            results.append(status)

        tasks = [asyncio.create_task(one()) for _ in range(6)]
        # Until four are held in the tool call and the other two have been answered (busy),
        # however slow the machine; then let the four finish.
        for _ in range(400):
            if running[0] == endpoint.CONCURRENT and len(results) == 2:
                break
            await asyncio.sleep(0.05)
        gate.set()
        await asyncio.gather(*tasks)
        return results

    results = asyncio.run(many())
    assert sorted(results) == [200] * 4 + [503] * 2
    assert most[0] == endpoint.CONCURRENT
    assert on_loop == [False] * 4


# --- The call log -----------------------------------------------------------------------------


def test_every_call_and_refusal_is_logged_newest_first(on):
    on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)
    call_tool(on, "get_run", {"run_id": "nope"})
    # The lab's own origin passes the Host and Origin check in front of every route, and
    # is refused here; a foreign one is refused there, before any route, and not logged.
    on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Origin": "http://testserver"})
    on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Content-Type": "text/plain"})
    entries = log_of(on)
    assert [e["outcome"] for e in entries[:4]] == ["refused", "refused", "error", "answered"]
    answered, error = entries[3], entries[2]
    assert set(answered) == {"at", "from", "method", "tool", "arguments", "outcome", "reason", "status", "bytes", "ms"}
    assert (answered["from"], answered["method"], answered["tool"], answered["status"]) == (
        "this computer", "tools/list", None, 200)
    assert answered["bytes"] > 100 and answered["ms"] >= 0
    assert (error["method"], error["tool"], error["arguments"]) == ("tools/call", "get_run", '{"run_id":"nope"}')
    assert error["reason"] == "The tool answered with an error."
    assert "web page" in entries[1]["reason"] and entries[1]["status"] == 403 and entries[1]["method"] is None
    assert entries[0]["status"] == 415
    # The last entry is the switch being turned on, from the Settings page.
    assert entries[-1]["outcome"] == "switched on"


def test_the_log_holds_the_last_100(on):
    for _ in range(105):
        on.post("/mcp", content=b"{", headers={**LIST_HEADERS, "Content-Type": "text/plain"})
    reply = on.get("/api/mcp-server").json()
    assert len(reply["calls"]) == calls.KEPT == 100 and reply["kept"] == 100


def test_the_log_keeps_nothing_a_caller_controls_unescaped_or_long(on):
    import base64

    long_name = "<script>" + "n" * 500 + "\u202e\x00\x1b"
    arguments = {"run_id": "<img src=x onerror=alert(1)>" + "a" * 1000, "\x07": "\u2028"}
    sentinel = "=?base64?" + base64.b64encode(long_name.encode()).decode() + "?="
    on.post("/mcp", content=body_of("tools/call", {"name": long_name, "arguments": arguments}),
            headers=headers_of("tools/call", name=sentinel))
    on.post("/mcp", content=json.dumps({"jsonrpc": "2.0", "id": "SECRET-ID-123", "method": "m" * 300,
                                        "params": {"_meta": META}}).encode(),
            headers=headers_of("m" * 300))
    text = on.get("/api/mcp-server").text
    assert "SECRET-ID-123" not in text
    entries = log_of(on)
    for entry in entries[:2]:
        for key in ("method", "tool", "arguments"):
            value = entry[key]
            assert value is None or (len(value) <= calls.FIELD_CHARS[key] and value.isprintable()), (key, value)
    assert entries[1]["tool"].startswith("<script>")  # kept as text; the page shows it as text
    # The reason is the lab's own words, never the caller's.
    assert "<" not in entries[1]["reason"] and "m" * 50 not in entries[0]["reason"]


def test_the_log_is_cleared_on_restart_and_says_so(on, lab, tmp_path):
    on.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)
    reply = on.get("/api/mcp-server").json()
    assert reply["enabled"] is True and reply["network"] is False and reply["token_required"] is False
    assert reply["kept_in_memory"] is True and reply["since"]
    again = create_app(lab.data_dir, web_dist=tmp_path / "web", allowed_hosts=TEST_HOSTS)
    assert local(again).get("/api/mcp-server").json()["calls"] == []


def test_the_log_route_is_behind_the_token_in_network_mode(network, monkeypatch):  # noqa: F811
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    _, data = network
    with remote(create_app(data)) as api:
        assert api.get("/api/mcp-server").status_code == 401
        state = api.get("/api/mcp-server", headers={"Authorization": "Bearer " + token_of(data)}).json()
        assert (state["network"], state["token_required"], state["enabled"]) == (True, True, False)


def test_the_agents_tab_records_its_own_calls(lab):
    calls.record(lab.app, origin="agents tab", method="tools/list", tool=None, arguments=None,
                 outcome="answered", reason=None, status=200, size=1234, ms=3)
    entry = log_of(lab.client)[0]
    assert entry["from"] == "agents tab" and entry["bytes"] == 1234


# --- Nothing is written, nothing private is served --------------------------------------------


def test_no_answer_through_the_route_holds_private_or_text_fields_and_nothing_is_written(tmp_path):
    data_dir, run_ids, dataset_ids = _marked_lab(tmp_path)
    app = create_app(data_dir, allowed_hosts=TEST_HOSTS)
    with TestClient(app, client=("127.0.0.1", 50125)) as client:
        switch(client, True)
        before = _snapshot(data_dir)
        replies = [client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS)]
        limits.limiter_for(app).clock = Clock()  # the many calls below are not limited
        for name, arguments in [("list_runs", {}), ("list_datasets", {}),
                                *[("get_run", {"run_id": i}) for i in run_ids],
                                *[("get_dataset", {"dataset_id": i}) for i in dataset_ids],
                                ("get_run", {"run_id": f"{MARK}id"}), ("get_dataset", {"dataset_id": f"{MARK}id"})]:
            replies.append(call_tool(client, name, arguments))
        assert all(reply.status_code == 200 for reply in replies)
        assert sum(not reply.json()["result"]["isError"] for reply in replies[1:]) == 2 + len(run_ids) + len(dataset_ids)
        every = "".join(reply.text for reply in replies)
        assert MARK not in every and MARK.lower() not in every.lower()
        assert _snapshot(data_dir) == before
        # The log holds the arguments the caller sent (two marked ids) and nothing a tool answered.
        logged = log_of(client)
        assert MARK not in json.dumps([{k: v for k, v in e.items() if k != "arguments"} for e in logged])
        assert sum(MARK in (e["arguments"] or "") for e in logged) == 2


# --- What a page in the person's browser can send (review, lab-lsz.7 phase 2) -----------------


@pytest.mark.parametrize("headers", [
    # What a form post or `fetch(..., {mode: "no-cors"})` may send: a body that is JSON
    # under a simple content type, with or without the markers some browsers leave out.
    [(b"content-type", b"text/plain;charset=UTF-8")],
    [(b"content-type", b"text/plain;application/json")],
    [(b"content-type", b"application/x-www-form-urlencoded")],
    [(b"content-type", b"multipart/form-data; boundary=x")],
    [],
    [(b"content-type", b"text/plain"), (b"sec-fetch-site", b"cross-site")],
    [JSON, (b"sec-fetch-site", b"same-origin")],
    [JSON, (b"sec-fetch-site", b"")],
    [JSON, (b"origin", b"null")],
    [JSON, (b"Origin", b"http://testserver")],
])
def test_no_request_a_page_can_send_calls_a_tool(on, lab, headers):
    status, _, body, taken = raw_request(lab.app, [*headers, *MODERN])
    assert status in (403, 415) and taken == 0, body
    assert all(entry["outcome"] in ("refused", "switched on") for entry in log_of(on))


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8321", "localhost.evil.example", "127.0.0.1.nip.io",
                                  "0.0.0.0", "127.1", "2130706433", "localhost..", "127.0.0.1:"])
def test_a_rebinding_host_is_refused_on_loopback(on, host):
    assert on.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Host": host}).status_code == 400


@pytest.mark.parametrize("token", ["1", "0"])
def test_a_rebinding_host_is_refused_in_network_mode_with_or_without_the_token(network, monkeypatch, token):  # noqa: F811
    """Network mode widens the names the lab answers to only by the ones the operator gave
    (MODELLAB_HOSTS) or the machine's own; a page whose name points at 127.0.0.1 is still
    refused, so in network mode without a token a page on this computer cannot call either."""
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", token)
    _, data = network
    with TestClient(create_app(data), base_url="http://lab.test", client=("127.0.0.1", 50126)) as client:
        switch(client, True)
        for host in ("evil.example", "evil.example:8321", "0.0.0.0"):
            assert client.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Host": host}).status_code == 400
            assert client.put("/api/settings", json={"mcp_server": False}, headers={"Host": host}).status_code == 400
        assert client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 200


def test_no_request_a_page_can_send_switches_it_on(lab):
    """`PUT /api/settings` needs a JSON body, so a page on another site must ask the browser
    first (a preflight carrying its Origin, refused); a request that carries a foreign
    Origin, a cross-site marker or another site's Host is refused before the route."""
    client = local(lab.app)
    on = json.dumps({"mcp_server": True})
    for headers, content in (
        ({"Content-Type": "application/json", "Origin": "http://evil.example"}, on),
        ({"Content-Type": "application/json", "Origin": "null"}, on),
        ({"Content-Type": "application/json", "Origin": "http://localhost:3000"}, on),
        ({"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"}, on),
        ({"Content-Type": "application/json", "Sec-Fetch-Site": "same-site"}, on),
        ({"Content-Type": "application/json", "Host": "evil.example"}, on),
        ({"Content-Type": "text/plain"}, on),
        ({"Content-Type": "application/x-www-form-urlencoded"}, "mcp_server=true"),
        ({"Content-Type": "multipart/form-data; boundary=x"}, on),
        ({}, on),
    ):
        assert client.put("/api/settings", content=content, headers=headers).status_code in (400, 403, 422), headers
    for method in ("POST", "PATCH", "GET"):
        client.request(method, "/api/settings", content=on, headers={"Content-Type": "text/plain"})
    client.post("/api/settings?_method=PUT", content=on,
                headers={"Content-Type": "text/plain", "X-HTTP-Method-Override": "PUT"})
    assert read_settings(lab.data_dir)["mcp_server"] is False
    assert log_of(client) == []


def test_a_change_made_with_the_archive_folder_is_logged_too(lab):
    client = local(lab.app)
    reply = client.put("/api/settings", json={"archive_dir": None, "mcp_server": True})
    assert reply.status_code == 200 and reply.json()["mcp_server"] is True
    assert [entry["outcome"] for entry in log_of(client)] == ["switched on"]


# --- Who the caller is, and paths near /mcp (review) ------------------------------------------


@pytest.mark.parametrize("peer", ["0.0.0.0", "::", "", "unix", "127.0.0.1%lo0", "::ffff:0:127.0.0.1", "fe80::1",
                                  # Docker's bridge gateway: how a host-side program reaches a lab in a container.
                                  "172.17.0.1", "192.168.65.1"])
def test_a_peer_that_is_not_plainly_loopback_is_refused(on, lab, peer):
    status, _, _, taken = raw_request(lab.app, [JSON, *MODERN], peer=peer)
    assert status == 403 and taken == 0


def _without_a_client(app, host=b"testserver"):
    sent: dict = {}
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/mcp", "raw_path": b"/mcp", "query_string": b"", "root_path": "",
             "headers": [(b"host", host), JSON, *MODERN], "client": None, "server": None}
    given = []

    async def receive():
        if given:
            return {"type": "http.disconnect"}
        given.append(True)
        return {"type": "http.request", "body": LIST_BODY, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            sent["status"] = message["status"]

    asyncio.run(app(scope, receive, send))
    return sent["status"]


def test_a_request_with_no_peer_address_is_refused(on, lab):
    assert _without_a_client(lab.app) == 403


@pytest.mark.parametrize("token", ["1", "0"])
def test_a_request_with_no_peer_address_is_refused_in_network_mode(network, monkeypatch, token):  # noqa: F811
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", token)
    _, data = network
    app = create_app(data)
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 50127)) as client:
        switch(client, True)
    assert _without_a_client(app, b"lab.test") == (401 if token == "1" else 403)


def test_the_bearer_token_is_read_strictly_and_never_logged(network, monkeypatch):  # noqa: F811
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    _, data = network
    with remote(create_app(data)) as api:
        token = token_of(data)
        bearer = {"Authorization": "Bearer " + token}
        api.put("/api/settings", json={"mcp_server": True}, headers=bearer)
        for wrong in ("Bearer  " + token, " Bearer " + token, "Bearer\t" + token, "Bearer " + token + "x",
                      "Bearer " + token[:-1], "Token " + token):
            assert api.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Authorization": wrong}
                            ).status_code == 401, wrong
        assert api.post(f"/mcp?access_token={token}&token={token}", content=LIST_BODY,
                        headers=LIST_HEADERS).status_code == 401
        assert api.post("/mcp", content=LIST_BODY, headers={**LIST_HEADERS, "Authorization": "bearer " + token}
                        ).status_code == 200
        assert token not in api.get("/api/mcp-server", headers=bearer).text


NEAR = ["/mcp/", "//mcp", "/MCP", "/mcp;x", "/mcp.", "/mcp%2f", "/./mcp", "/mcp/."]


@pytest.mark.parametrize("path", NEAR)
def test_a_path_near_mcp_never_reaches_the_endpoint(on, lab, path):
    # On, each is answered as the same path one letter off; none is read or logged.
    near = raw_request(lab.app, [JSON, *MODERN], path=path)
    other = raw_request(lab.app, [JSON, *MODERN], path=path.replace("mcp", "mcq").replace("MCP", "MCQ"))
    assert near[0] == other[0] and near[2] == other[2] and near[3] == 0
    assert [entry["outcome"] for entry in log_of(on)] == ["switched on"]


def test_a_path_near_mcp_does_not_pass_the_token_check_in_network_mode(network, monkeypatch):  # noqa: F811
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    _, data = network
    app = create_app(data)
    with remote(app, "127.0.0.1") as here:
        switch(here, True)
    with remote(app) as api:
        for path in NEAR:
            reply = api.post(path, content=LIST_BODY, headers=LIST_HEADERS)
            assert reply.status_code != 200 or "jsonrpc" not in reply.text, path
        assert api.post("/%6dcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 401


def test_off_every_header_but_the_date_is_that_of_a_missing_path(lab, tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("shell")
    client = local(create_app(lab.data_dir, web_dist=dist, allowed_hosts=TEST_HOSTS))

    def seen(path):
        reply = client.post(path, content=LIST_BODY, headers=LIST_HEADERS)
        return reply.status_code, sorted((k, v) for k, v in reply.headers.items() if k != "date"), reply.content

    assert seen("/mcp") == seen("/mcq")


def test_a_failing_call_gives_back_its_slot(on, lab, monkeypatch):
    def broken(*args):
        raise RuntimeError("the records could not be read")

    monkeypatch.setattr(endpoint, "handle", broken)
    client = TestClient(lab.app, client=("127.0.0.1", 50128), raise_server_exceptions=False)
    for _ in range(endpoint.CONCURRENT + 2):
        assert client.post("/mcp", content=LIST_BODY, headers=LIST_HEADERS).status_code == 500
    assert endpoint._slots_for(lab.app).used == 0


def test_the_state_says_whether_the_lab_runs_in_a_container(lab, monkeypatch):
    # In a container a program on the host arrives from the bridge, not loopback, and is
    # refused (test_a_peer_that_is_not_plainly_loopback_is_refused): the card says so.
    assert lab.client.get("/api/mcp-server").json()["container"] is False
    monkeypatch.setenv("MODELLAB_CONTAINER", "1")
    assert lab.client.get("/api/mcp-server").json()["container"] is True


def test_a_reason_recorded_by_another_part_of_the_lab_is_cut_and_cleaned(lab):
    # The Agents tab records the server's own error messages, which quote (cleaned) what was sent.
    calls.record(lab.app, origin="agents tab", outcome="error", reason="Unknown tool: " + "x" * 5000 + "‮\x00")
    reason = log_of(lab.client)[0]["reason"]
    assert len(reason) <= calls.FIELD_CHARS["reason"] and reason.isprintable()
