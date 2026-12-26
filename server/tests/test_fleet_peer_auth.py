"""A machine's API: signed requests verified in the design's order, signed answers, the
failure limiter, and the first operations (hello, status, have).

Task 3 of `docs/superpowers/plans/2026-12-20-fleet-of-machines.md`; the design's section
"The signature" is normative. Requests are signed with `fleet_signing.py` (the test
helper) from `modellab.fleet.protocol` alone, never with the control lab's client. Every
lab here has its own temporary data folder; nothing opens a port.
"""

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from fleet_signing import answer_is_signed, is_unsigned, sign_request
from modellab import access
from modellab.app import create_app
from modellab.fleet import peer_auth, peer_mount, protocol
from modellab.fleet.identity import KEY_FILE, MACHINE_FILE
from modellab.fleet.peer_auth import FailureLimiter, PeerRoutes
from modellab.fleet.protocol import H_SIGNATURE, PEER_PREFIX

VECTORS = json.loads((Path(__file__).parent / "fleet_vectors.json").read_text(encoding="utf-8"))
LOCAL = ("127.0.0.1", 50000)
REMOTE = ("192.168.1.5", 50000)
OTHER_CONTROLLER = "d1" * 16
HELLO = json.dumps({"controller_name": "Laptop"}).encode()
HELLO_FIELDS = {"machine", "name", "protocol", "lab_version", "torch_version", "operating_system", "container",
                "devices", "memory_bytes", "free_disk_bytes", "max_dataset_bytes", "queue_room", "kinds", "time"}
STATUS_FIELDS = {"time", "free_disk_bytes", "memory_bytes", "devices", "queued", "active"}
ACTIVE_FIELDS = {"kind", "status", "step", "total_steps", "device", "sent_by_you", "run_id"}


@dataclass
class Machine:
    app: object
    client: TestClient
    data_dir: Path
    key: str
    machine: str

    def hello(self, **kwargs):
        request = sign_request(self.key, target=self.machine, method="POST", op="hello", body=HELLO, **kwargs)
        return request, request.send(self.client)

    def signed(self, response, request) -> bool:
        return answer_is_signed(response, key=self.key, machine=self.machine, request=request)


_ENV = ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS",
        "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN")


@pytest.fixture
def fleet_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    return monkeypatch


def _data(tmp_path, name="data") -> Path:
    folder = tmp_path / name
    folder.mkdir(mode=0o700)
    return folder


def _machine(data, client=LOCAL, **kwargs):
    app = create_app(data, allowed_hosts=TEST_HOSTS, **kwargs)
    return app, TestClient(app, client=client)


@pytest.fixture
def machine(fleet_env, tmp_path):
    app, client = _machine(_data(tmp_path))
    with client:
        yield Machine(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine)


@pytest.fixture
def network_machine(fleet_env, tmp_path):
    """Network mode with the access token required and fleet access on, seen from another computer."""
    root = tmp_path / "allowed"
    root.mkdir()
    fleet_env.setenv("MODELLAB_NETWORK", "1")
    fleet_env.setenv("MODELLAB_ROOTS", str(root))
    fleet_env.setenv("MODELLAB_HOSTS", "lab.test")
    data = tmp_path / "lab"
    app = create_app(data)
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as client:
        yield Machine(app, client, data, app.state.fleet.key, app.state.fleet.machine)


def _code(response) -> str:
    return response.json()["error"]["code"]


def _last_byte_changed(body: bytes) -> bytes:
    """`body` with its last byte made different, always: replacing it with a fixed byte
    (`body[:-1] + b"!"`) left random bytes as they were once in 256 draws, and that body
    verified, as it should."""
    return body[:-1] + bytes([body[-1] ^ 1])


def _test_routes(monkeypatch, routes: PeerRoutes) -> None:
    """Mount a test-only route module beside the real ones (before the app is made)."""
    monkeypatch.setattr(peer_mount, "MODULES", (*peer_mount.MODULES, routes))


def _raw(client, *, method, path, headers, receive, raw_path=None, query=b"", peer=LOCAL, root_path=""):
    """Call the app's ASGI entry directly, so a test controls every message it receives."""
    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": (raw_path if raw_path is not None else path).encode(), "root_path": root_path,
             "query_string": query, "headers": [(k.lower().encode(), v if isinstance(v, bytes) else v.encode())
                                                for k, v in headers],
             "client": peer, "server": ("testserver", 80), "state": {}}

    async def call():
        await client.app(scope, receive, send)

    client.portal.call(call)
    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return start["status"], {k.decode(): v.decode() for k, v in start["headers"]}, body


class _RawAnswer:
    """Enough of an httpx response for `answer_is_signed`."""

    def __init__(self, status, headers, body):
        self.status_code, self.headers, self.content = status, headers, body

    def json(self):
        return json.loads(self.content)


def _counting_receive(chunks, *, hang=False):
    """A receive callable that hands out `chunks` and counts how often it was asked;
    after them it says the client went away, or with `hang` it never answers again."""
    asked = []

    async def receive():
        asked.append(1)
        if len(asked) <= len(chunks):
            body, more = chunks[len(asked) - 1]
            return {"type": "http.request", "body": body, "more_body": more}
        if hang:
            await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    return receive, asked


def _tree(folder: Path) -> list[tuple[str, int]]:
    return sorted((str(path.relative_to(folder)), path.stat().st_size if path.is_file() else -1)
                  for path in folder.rglob("*"))


# ---------------------------------------------------------------- unsigned refusals


def test_unsigned_request_is_refused_and_answer_is_unsigned(machine):
    response = machine.client.post(PEER_PREFIX + "hello", content=HELLO)
    assert (response.status_code, _code(response)) == (401, "fleet_signature")
    assert is_unsigned(response)
    assert response.json()["error"].keys() == {"code", "message", "hint"}


def test_loopback_does_not_bypass_signature(machine):
    assert machine.client.get(PEER_PREFIX + "status").status_code == 401
    with TestClient(machine.app, client=("::1", 50000)) as client:
        assert client.get(PEER_PREFIX + "status").status_code == 401


@pytest.mark.parametrize("value", ["1", "3", "02", "2.0", "x", "v2", "", "1234567"])
def test_another_protocol_is_refused_with_machine_protocol(machine, value):
    # Any value other than `2` is the protocol refusal (protocol 2's design).
    request = sign_request(machine.key, target=machine.machine, op="status", protocol_header=value)
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (409, "fleet_protocol_mismatch")
    assert response.json()["error"]["machine_protocol"] == 2
    assert is_unsigned(response)


def test_a_protocol_1_request_is_refused_with_words_to_update(machine):
    """What a lab on the older version sends: protocol 1, no target header, signed over
    protocol 1's ten fields. It is refused before its key id or signature is looked at,
    unsigned, with the machine's protocol and words that say to update the older lab."""
    now = str(int(time.time()))
    nonce = protocol.new_nonce()
    digest = protocol.body_hash(b"")
    old_text = "\n".join(["modellab-fleet-request", "1", "GET", "testserver", PEER_PREFIX + "status", "", now, nonce,
                          "c0" * 16, digest]).encode()
    headers = {protocol.H_PROTOCOL: "1", protocol.H_KEY: protocol.short_key_id(machine.key),
               protocol.H_CONTROLLER: "c0" * 16, protocol.H_TIME: now, protocol.H_NONCE: nonce,
               protocol.H_BODY: digest, protocol.H_SIGNATURE: protocol.sign(machine.key, old_text)}
    response = machine.client.get(PEER_PREFIX + "status", headers=headers)
    assert (response.status_code, _code(response)) == (409, "fleet_protocol_mismatch")
    assert is_unsigned(response)
    error = response.json()["error"]
    assert error["machine_protocol"] == 2
    assert error["message"] == "This machine speaks fleet protocol 2."
    assert error["hint"].startswith("Update the older lab (git pull, then restart it)")


def test_wrong_key_id_is_key_rejected(machine):
    other = "ab" * 32
    response = sign_request(other, target=machine.machine, op="status").send(machine.client)
    assert (response.status_code, _code(response)) == (401, "fleet_key_rejected")
    assert is_unsigned(response)


def test_right_key_id_with_a_wrong_key_is_a_signature_refusal(machine):
    request = sign_request("ab" * 32, target=machine.machine, op="status", key_id=protocol.short_key_id(machine.key))
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (401, "fleet_signature")
    assert is_unsigned(response)


def test_bad_signature_with_bad_time_gets_no_signed_answer(machine):
    stale = int(time.time()) - 400
    good = sign_request(machine.key, target=machine.machine, op="status", time=stale)
    forged = sign_request("ab" * 32, target=machine.machine, op="status", time=stale, nonce=good.nonce,
                          key_id=protocol.short_key_id(machine.key))
    response = forged.send(machine.client)
    # No oracle: the clock is never compared for a caller whose signature fails.
    assert (response.status_code, _code(response)) == (401, "fleet_signature")
    assert is_unsigned(response)
    # And its nonce was not admitted: the same nonce with a good signature and time works.
    fresh = sign_request(machine.key, target=machine.machine, op="status", nonce=good.nonce)
    answer = fresh.send(machine.client)
    assert answer.status_code == 200 and machine.signed(answer, fresh)


def test_unsigned_refusals_are_identical_whatever_failed(machine):
    good = sign_request(machine.key, target=machine.machine, op="status")
    variants = [
        {},  # no headers at all
        {**good.headers, protocol.H_NONCE: "A" * 32},
        {**good.headers, protocol.H_SIGNATURE: "0" * 64},
        {**good.headers, protocol.H_TIME: "01"},
    ]
    bodies = set()
    for headers in variants:
        response = machine.client.get(PEER_PREFIX + "status", headers=headers)
        assert response.status_code == 401 and is_unsigned(response)
        bodies.add(response.content)
    assert len(bodies) == 1


@pytest.mark.parametrize("change", [
    "two_nonces", "nonce_with_newline", "upper_case_nonce", "upper_case_signature", "time_with_leading_zero",
    "missing_controller", "two_hosts", "space_in_host", "percent_in_path", "query_leading_zero_is_signable",
    "query_twice", "query_with_name_in_digits", "head_method", "delete_method", "trailing_slash", "other_version_path",
])
def test_duplicate_or_malformed_headers_are_refused(machine, change):
    method, op, query = "GET", "status", ""
    if change == "query_twice":
        query = "a=1&a=2"
    if change == "query_with_name_in_digits":
        query = "sha256=1"
    request = sign_request(machine.key, target=machine.machine, method="GET", op=op) if not query else None
    headers = list((request or sign_request(machine.key, target=machine.machine, op=op)).headers.items())
    url = PEER_PREFIX + op
    replace = {
        "nonce_with_newline": (protocol.H_NONCE, "ab" * 16 + "\n"),
        "upper_case_nonce": (protocol.H_NONCE, "AB" * 16),
        "upper_case_signature": (protocol.H_SIGNATURE, "AB" * 32),
        "time_with_leading_zero": (protocol.H_TIME, "0" + str(int(time.time()))),
    }
    if change in replace:
        name, value = replace[change]
        headers = [(n, value if n == name else v) for n, v in headers]
    if change == "two_nonces":
        headers.append((protocol.H_NONCE, protocol.new_nonce()))
    if change == "missing_controller":
        headers = [(n, v) for n, v in headers if n != protocol.H_CONTROLLER]
    if change == "two_hosts":
        headers += [("host", "testserver"), ("host", "testserver")]
    if change == "space_in_host":
        headers.append(("host", "test server"))
    if change in ("query_twice", "query_with_name_in_digits"):
        url += "?" + query
    if change == "query_leading_zero_is_signable":
        # `after=01` is in the query alphabet (hex), so it can be signed: the route
        # refuses it (see test_query_integer_refuses_leading_zeros); here an unsigned
        # change of the query after signing is refused.
        url += "?after=01"
    if change == "head_method":
        method = "HEAD"
    if change == "delete_method":
        method = "DELETE"
    if change == "trailing_slash":
        url += "/"
    if change == "other_version_path":
        url = "/api/fleet/peer/v2/status"
    if change == "percent_in_path":
        url = PEER_PREFIX + "stat%75s"
    response = machine.client.request(method, url, headers=headers)
    assert response.status_code in (400, 401), (change, response.status_code)
    if response.status_code == 400:  # a Host the outer check refuses first
        assert _code(response) == "bad_host"
    else:
        assert response.content == b"" if method == "HEAD" else _code(response) == "fleet_signature"
    assert is_unsigned(response)


def test_percent_encoded_raw_path_is_refused(machine):
    request = sign_request(machine.key, target=machine.machine, op="status")
    receive, asked = _counting_receive([(b"", False)])
    status, headers, body = _raw(machine.client, method="GET", path=PEER_PREFIX + "status",
                                 raw_path=PEER_PREFIX + "st%61tus", headers=request.header_list() + [("host", "testserver")],
                                 receive=receive)
    assert (status, json.loads(body)["error"]["code"]) == (401, "fleet_signature")
    assert asked == []


@pytest.mark.parametrize("operation", ["hello", "have", "status"])
def test_a_root_path_cannot_route_a_request_around_the_check(machine, operation):
    # Starlette routes on the path without `root_path`; an unsigned request whose path
    # carries one must still meet the check, never reach a peer route unverified.
    body = HELLO if operation == "hello" else json.dumps({"pairs": [{"train": "1" * 64, "validation": "2" * 64,
                                                                     "tokeniser": "3" * 64}]}).encode()
    method = "GET" if operation == "status" else "POST"
    if method == "GET":
        body = b""
    receive, asked = _counting_receive([(body, False)])
    path = "/lab" + PEER_PREFIX + operation
    status, headers, answer = _raw(machine.client, method=method, path=path, root_path="/lab", receive=receive,
                                   headers=[("host", "testserver"), ("content-length", str(len(body)))])
    assert status == 401, (status, answer[:200])
    assert json.loads(answer)["error"]["code"] == "fleet_signature"
    assert not any(name.startswith("x-modellab-fleet-") for name in headers)
    assert asked == []


@pytest.mark.parametrize("operation", ["hello", "have", "status"])
def test_every_peer_route_refuses_a_request_the_middleware_did_not_verify(machine, operation):
    # Defence in depth: should a request ever reach a peer route around the middleware,
    # the route fails rather than answering.
    from starlette.requests import Request as StarletteRequest

    from modellab.fleet import peer_routes

    async def receive():
        return {"type": "http.request", "body": b'{"controller_name":"x"}', "more_body": False}

    scope = {"type": "http", "method": "POST", "path": PEER_PREFIX + operation, "headers": [], "query_string": b"",
             "app": machine.app, "state": {}}
    request = StarletteRequest(scope, receive)

    async def call():
        result = getattr(peer_routes, operation)(request)
        return await result if asyncio.iscoroutine(result) else result

    with pytest.raises(RuntimeError, match="not a verified fleet request"):
        machine.client.portal.call(call)


def test_the_route_is_chosen_by_the_path_that_was_signed(test_machine):
    # The signature covers the raw path; routing uses the decoded one. Should the two
    # ever differ (another server, or something between them), the request is refused
    # rather than routed somewhere its signature does not cover.
    machine, seen = test_machine
    request = sign_request(machine.key, target=machine.machine, op="echo/signed")
    receive, asked = _counting_receive([(b"", False)])
    status, _, body = _raw(machine.client, method="GET", path=PEER_PREFIX + "echo/routed",
                           raw_path=PEER_PREFIX + "echo/signed", headers=request.header_list() + [("host", "testserver")],
                           receive=receive)
    assert (status, json.loads(body)["error"]["code"]) == (401, "fleet_signature")
    assert "controller" not in seen
    assert asked == []


def test_non_ascii_header_bytes_are_refused(machine):
    request = sign_request(machine.key, target=machine.machine, op="status")
    receive, asked = _counting_receive([(b"", False)])
    headers = request.header_list() + [("host", "testserver"), ("user-agent", b"caf\xc3\xa9")]
    status, _, body = _raw(machine.client, method="GET", path=PEER_PREFIX + "status", headers=headers, receive=receive)
    assert (status, json.loads(body)["error"]["code"]) == (401, "fleet_signature")
    headers = [(n, (v.encode() + b"\xe9") if n == protocol.H_CONTROLLER else v) for n, v in request.header_list()]
    status, _, body = _raw(machine.client, method="GET", path=PEER_PREFIX + "status",
                           headers=headers + [("host", "testserver")], receive=receive)
    assert status == 401
    assert asked == []


def test_oversized_headers_are_refused(machine):
    request = sign_request(machine.key, target=machine.machine, op="status")
    response = machine.client.get(PEER_PREFIX + "status", headers=[*request.header_list(), ("x-padding", "a" * 20_000)])
    assert (response.status_code, _code(response)) == (401, "fleet_signature")
    many = [*request.header_list(), *((f"x-extra-{index}", "a") for index in range(100))]
    response = machine.client.get(PEER_PREFIX + "status", headers=many)
    assert (response.status_code, _code(response)) == (401, "fleet_signature")


def test_chunked_or_oversized_requests_are_refused(machine):
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=HELLO)
    chunked = machine.client.post(PEER_PREFIX + "hello", content=iter([HELLO]), headers=request.headers)
    assert chunked.request.headers.get("transfer-encoding") == "chunked"
    assert (chunked.status_code, _code(chunked)) == (401, "fleet_signature")
    big = b'{"controller_name":"' + b"a" * 5000 + b'"}'
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=big)
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (413, "fleet_too_large")
    assert is_unsigned(response)


def test_absent_content_length_on_a_post_is_refused(machine):
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=HELLO)
    receive, asked = _counting_receive([(HELLO, False)])
    status, _, body = _raw(machine.client, method="POST", path=PEER_PREFIX + "hello",
                           headers=request.header_list() + [("host", "testserver")], receive=receive)
    assert (status, json.loads(body)["error"]["code"]) == (401, "fleet_signature")
    assert asked == []


def test_a_get_with_a_body_is_refused(machine):
    request = sign_request(machine.key, target=machine.machine, op="status", body=b"{}")
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (401, "fleet_signature")


def test_unsigned_upload_is_refused_before_the_body_is_read(machine):
    before = _tree(machine.data_dir)
    forged = sign_request("ab" * 32, target=machine.machine, method="PUT", op="datasets/" + "0" * 32, body=b"x",
                          key_id=protocol.short_key_id(machine.key))
    for declared in (4000, 50_000_000):
        for path, request in ((PEER_PREFIX + "hello", forged), (PEER_PREFIX + "datasets/" + "0" * 32, forged)):
            receive, asked = _counting_receive([(b"x" * 1024, True)] * 100)
            headers = [(n, v) for n, v in request.header_list()] + [("host", "testserver"),
                                                                     ("content-length", str(declared))]
            status, answer_headers, body = _raw(machine.client, method="POST" if "hello" in path else "PUT",
                                                path=path, headers=headers, receive=receive)
            assert status in (401, 413)
            assert asked == [], (path, declared)
            assert not any(name.startswith("x-modellab-fleet-") for name in answer_headers)
    assert _tree(machine.data_dir) == before


# ---------------------------------------------------------------- signed answers


def test_signed_hello_answers_with_identity_and_signed_answer(machine):
    request, response = machine.hello()
    assert response.status_code == 200, response.text
    assert machine.signed(response, request)
    assert response.headers["content-type"] == "application/json"
    answer = response.json()
    assert answer.keys() == HELLO_FIELDS
    assert answer["machine"] == machine.machine
    assert answer["protocol"] == 2 and answer["kinds"] == ["gpt"]
    assert answer["queue_room"] == 10
    assert answer["max_dataset_bytes"] == 50_000_000
    assert abs(answer["time"] - time.time()) < 5
    assert answer["devices"][-1] == "cpu"


def test_answer_signature_binds_the_request(machine):
    first, answer = machine.hello()
    second, _ = machine.hello()
    assert machine.signed(answer, first)
    assert not machine.signed(answer, second)
    shifted = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=HELLO, nonce=first.nonce)
    shifted.signature = second.signature
    assert not machine.signed(answer, shifted)
    other = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=HELLO, nonce=first.nonce, controller=OTHER_CONTROLLER)
    other.signature = first.signature
    assert not machine.signed(answer, other)


def _private(path: Path, text: str) -> None:
    path.write_text(text + "\n")
    path.chmod(0o600)


@pytest.mark.parametrize("which", [0, 3], ids=["request A, no target", "request C, for machine a1a1"])
def test_vectors_a_and_c_are_accepted_byte_for_byte(fleet_env, tmp_path, monkeypatch, which):
    """The design's hello vectors, sent with their own headers, verify on a machine holding
    their key whose identity is the one request C names."""
    vector = VECTORS[which]
    assert vector["kind"] == "request" and vector["fields"]["path"].endswith("/hello")
    data = _data(tmp_path)
    _private(data / KEY_FILE, vector["key"])
    _private(data / MACHINE_FILE, VECTORS[1]["fields"]["machine"])
    fields = vector["fields"]
    monkeypatch.setattr(peer_auth, "_now", lambda: int(fields["time"]))
    app = create_app(data, allowed_hosts=(*TEST_HOSTS, "192.168.1.20"))
    body = bytes.fromhex(vector["body_hex"])
    headers = {
        protocol.H_PROTOCOL: "2", protocol.H_KEY: protocol.short_key_id(vector["key"]),
        protocol.H_CONTROLLER: fields["controller"], protocol.H_TIME: fields["time"],
        protocol.H_NONCE: fields["nonce"], protocol.H_BODY: protocol.body_hash(body),
        protocol.H_SIGNATURE: vector["signature"]}
    if fields["target"]:
        headers[protocol.H_TARGET] = fields["target"]
    with TestClient(app, base_url="http://192.168.1.20:8321", client=LOCAL) as client:
        assert app.state.fleet.machine == VECTORS[1]["fields"]["machine"]
        response = client.post(fields["path"], content=body, headers=headers)
        assert response.request.headers["host"] == fields["host"]
        assert response.status_code == 200, response.text
        text = protocol.answer_text(machine=app.state.fleet.machine, controller=fields["controller"],
                                    nonce=fields["nonce"], request_signature=vector["signature"], status=200,
                                    body_sha256=protocol.body_hash(response.content))
        assert protocol.verify(vector["key"], text, response.headers[H_SIGNATURE])


def test_replayed_request_is_refused(machine):
    request, first = machine.hello()
    assert first.status_code == 200
    again = request.send(machine.client)
    assert (again.status_code, _code(again)) == (401, "fleet_replay")
    assert machine.signed(again, request)


# ---------------------------------------------------------------- the target (protocol 2)


@pytest.fixture
def twins(fleet_env, tmp_path):
    """Two machines, A and B, holding the same fleet key, each with its own identity."""
    first, second = _data(tmp_path, "a"), _data(tmp_path, "b")
    app_a, client_a = _machine(first)
    with client_a:
        _private(second / KEY_FILE, app_a.state.fleet.key)
        app_b, client_b = _machine(second)
        with client_b:
            a = Machine(app_a, client_a, app_a.state.data_dir, app_a.state.fleet.key, app_a.state.fleet.machine)
            b = Machine(app_b, client_b, app_b.state.data_dir, app_b.state.fleet.key, app_b.state.fleet.machine)
            assert a.key == b.key and a.machine != b.machine
            yield a, b


def test_a_request_signed_for_machine_a_is_refused_by_machine_b_with_the_same_key(twins):
    a, b = twins
    for method, op, body in (("GET", "status", b""), ("POST", "hello", HELLO),
                             ("POST", "have", json.dumps({"pairs": [{"train": "1" * 64, "validation": "2" * 64,
                                                                     "tokeniser": "3" * 64}]}).encode())):
        request = sign_request(a.key, target=a.machine, method=method, op=op, body=body)
        refused = request.send(b.client)
        assert (refused.status_code, _code(refused)) == (409, "fleet_wrong_machine"), op
        # Signed by B, so the control lab sees which identity answered.
        assert b.signed(refused, request) and refused.headers[protocol.H_MACHINE] == b.machine
        # B did not admit the nonce: the same nonce, signed for B, is accepted there.
        assert sign_request(b.key, target=b.machine, method=method, op=op, body=body,
                            nonce=request.nonce).send(b.client).status_code == 200, op
        # And A, which the request was signed for, accepts it as before.
        accepted = request.send(a.client)
        assert accepted.status_code == 200 and a.signed(accepted, request), op


def test_a_replay_to_the_right_machine_inside_the_window_is_refused_as_before(twins):
    a, b = twins
    request = sign_request(a.key, target=a.machine, op="status", time=int(time.time()) - 200)
    assert request.send(a.client).status_code == 200
    again = request.send(a.client)
    assert (again.status_code, _code(again)) == (401, "fleet_replay") and a.signed(again, request)
    moved = request.send(b.client)
    assert (moved.status_code, _code(moved)) == (409, "fleet_wrong_machine") and b.signed(moved, request)


def test_a_request_without_a_target_is_accepted_only_as_hello(machine):
    hello = sign_request(machine.key, target=None, method="POST", op="hello", body=HELLO)
    assert protocol.H_TARGET not in hello.headers
    answer = hello.send(machine.client)
    assert answer.status_code == 200 and machine.signed(answer, hello)
    assert answer.json()["machine"] == machine.machine
    for method, op, body in (("GET", "status", b""), ("POST", "have", b"{}"), ("GET", "runs/0a1b2c3d4e5f", b""),
                             ("GET", "nothing", b"")):
        request = sign_request(machine.key, target=None, method=method, op=op, body=body)
        refused = request.send(machine.client)
        assert (refused.status_code, _code(refused)) == (409, "fleet_wrong_machine"), op
        assert machine.signed(refused, request)
        error = refused.json()["error"]
        assert error["message"] == "This request was not signed for this machine."


@pytest.mark.parametrize("sent", ["A1" * 16, "a1" * 15, "", " " + "a1" * 16])
def test_a_malformed_target_header_is_refused_unsigned(machine, sent):
    request = sign_request(machine.key, target=machine.machine, op="status", target_header=sent)
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (401, "fleet_signature") and is_unsigned(response)


def test_a_repeated_target_header_is_refused_unsigned(machine):
    request = sign_request(machine.key, target=machine.machine, op="status")
    request.extra_headers.append((protocol.H_TARGET, machine.machine))
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (401, "fleet_signature") and is_unsigned(response)


def test_a_target_header_other_than_the_one_signed_fails_the_signature(twins):
    a, b = twins
    # Signed for A, the header changed to name B: the signature no longer covers it.
    request = sign_request(a.key, target=a.machine, op="status", target_header=b.machine)
    response = request.send(b.client)
    assert (response.status_code, _code(response)) == (401, "fleet_signature") and is_unsigned(response)
    # Signed for A, the header left out: the same.
    request = sign_request(a.key, target=a.machine, op="status", target_header=None)
    response = request.send(a.client)
    assert (response.status_code, _code(response)) == (401, "fleet_signature") and is_unsigned(response)


def test_an_upload_for_another_machine_is_refused_before_its_body_is_read(twins):
    a, b = twins
    before = _tree(b.data_dir)
    request = sign_request(a.key, target=a.machine, method="PUT", op="datasets/" + "0" * 32, body=b"x" * 4000)
    receive, asked = _counting_receive([(b"x" * 1000, True)] * 3 + [(b"x" * 1000, False)])
    headers = [*request.header_list(), ("host", "testserver"), ("content-length", "4000")]
    status, answer_headers, body = _raw(b.client, method="PUT", path=PEER_PREFIX + "datasets/" + "0" * 32,
                                        headers=headers, receive=receive)
    answer = _RawAnswer(status, answer_headers, body)
    assert (status, answer.json()["error"]["code"]) == (409, "fleet_wrong_machine")
    assert b.signed(answer, request)
    assert asked == []
    assert _tree(b.data_dir) == before


@pytest.mark.parametrize("offset", [-400, 400])
def test_clock_refusal_is_signed_and_names_the_difference(machine, offset):
    now = int(time.time())
    request = sign_request(machine.key, target=machine.machine, op="status", time=now + offset)
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (401, "fleet_clock")
    assert machine.signed(response, request)
    assert abs(response.json()["error"]["machine_time"] - now) < 5
    # A clock refusal admits no nonce: the same nonce at the right time is accepted.
    again = sign_request(machine.key, target=machine.machine, op="status", nonce=request.nonce).send(machine.client)
    assert again.status_code == 200


def test_time_inside_the_window_is_accepted(machine):
    request = sign_request(machine.key, target=machine.machine, op="status", time=int(time.time()) - 290)
    assert request.send(machine.client).status_code == 200


@pytest.mark.parametrize(("offset", "accepted"), [(-301, False), (-300, True), (300, True), (301, False)])
def test_the_time_window_at_its_edges(machine, monkeypatch, offset, accepted):
    now = 1_766_232_000
    monkeypatch.setattr(peer_auth, "_now", lambda: now)
    request = sign_request(machine.key, target=machine.machine, op="status", time=now + offset)
    response = request.send(machine.client)
    assert machine.signed(response, request)
    if accepted:
        assert response.status_code == 200
    else:
        assert (response.status_code, _code(response)) == (401, "fleet_clock")
        assert response.json()["error"]["machine_time"] == now


def test_changed_body_fails(machine):
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=b'{"a":1}', signed_body=b"{}")
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (400, "fleet_body_mismatch")
    assert machine.signed(response, request)


@pytest.mark.parametrize("chunks", [
    [(HELLO[:10], True), (HELLO[10:], True), (b"extra", False)],  # longer than declared
    [(HELLO[:10], False)],  # shorter than declared
])
def test_a_body_shorter_or_longer_than_declared_is_refused(machine, chunks):
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=HELLO)
    receive, _ = _counting_receive(chunks)
    headers = request.header_list() + [("host", "testserver"), ("content-length", str(len(HELLO)))]
    status, answer_headers, body = _raw(machine.client, method="POST", path=PEER_PREFIX + "hello",
                                        headers=headers, receive=receive)
    answer = _RawAnswer(status, answer_headers, body)
    assert (status, answer.json()["error"]["code"]) == (400, "fleet_body_mismatch")
    assert machine.signed(answer, request)


def test_a_slow_body_is_cut_off_at_the_deadline(machine, monkeypatch):
    monkeypatch.setattr(peer_auth, "BODY_DEADLINE_S", 0.3)
    from modellab.fleet import peer_routes

    called = []
    monkeypatch.setattr(peer_routes, "hello_answer", lambda *args: called.append(args))
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=HELLO)
    receive, asked = _counting_receive([(HELLO[:5], True)], hang=True)  # then never another byte
    headers = request.header_list() + [("host", "testserver"), ("content-length", str(len(HELLO)))]
    threads = threading.active_count()
    started = time.monotonic()
    status, answer_headers, body = _raw(machine.client, method="POST", path=PEER_PREFIX + "hello",
                                        headers=headers, receive=receive)
    assert time.monotonic() - started < 3
    answer = _RawAnswer(status, answer_headers, body)
    assert (status, answer.json()["error"]["code"]) == (400, "fleet_body_mismatch")
    assert machine.signed(answer, request)
    assert called == []  # the route (which runs on a worker thread) was never reached
    assert threading.active_count() <= threads


def test_nonce_cache_full_refuses_with_busy(fleet_env, tmp_path, monkeypatch):
    monkeypatch.setattr(peer_auth, "NONCE_CAPACITY", 2)
    app, client = _machine(_data(tmp_path))
    with client:
        key, machine = app.state.fleet.key, app.state.fleet.machine
        for _ in range(2):
            assert sign_request(key, target=machine, op="status").send(client).status_code == 200
        request = sign_request(key, target=machine, op="status")
        response = request.send(client)
        assert (response.status_code, _code(response)) == (503, "fleet_busy")
        assert answer_is_signed(response, key=key, machine=machine, request=request)


def test_one_nonce_is_admitted_once_under_threads(machine):
    request = sign_request(machine.key, target=machine.machine, op="status")
    statuses = []
    barrier = threading.Barrier(12)

    def send():
        barrier.wait()
        statuses.append(request.send(machine.client).status_code)

    threads = [threading.Thread(target=send) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [200] + [401] * 11


# ---------------------------------------------------------------- the limiter


def test_failed_signatures_are_rate_limited_per_address(fleet_env, tmp_path, monkeypatch):
    monkeypatch.setattr(access, "DELAY_SECONDS", 0.01)
    monkeypatch.setattr(access, "LOCKED_DELAY_FACTOR", 30)
    slept = []
    real_sleep = asyncio.sleep

    async def sleep(seconds):
        slept.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(peer_auth.asyncio, "sleep", sleep)
    app, client = _machine(_data(tmp_path), client=REMOTE)
    with client:
        key, identity = app.state.fleet.key, app.state.fleet.machine
        forged_id = protocol.short_key_id(key)
        for _ in range(access.ATTEMPTS):
            assert sign_request("ab" * 32, target=identity, op="status", key_id=forged_id).send(client).status_code == 401
        assert slept[0] == 0.01
        slept.clear()
        assert sign_request("cd" * 32, target=identity, op="status").send(client).status_code == 401  # a wrong key id counts too
        assert slept == [0.01 * 30]
        # A right signature from the locked address is still accepted, without waiting.
        slept.clear()
        request = sign_request(key, target=identity, op="status")
        assert request.send(client).status_code == 200
        assert slept == []
        # Another address has its own budget.
        with TestClient(app, client=("192.168.1.6", 50000)) as other:
            slept.clear()
            sign_request("ab" * 32, target=identity, op="status", key_id=forged_id).send(other)
            assert slept == [0.01]


def test_loopback_failures_are_not_limited(fleet_env, tmp_path, monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(peer_auth.asyncio, "sleep", sleep)
    app, client = _machine(_data(tmp_path))
    with client:
        for _ in range(access.ATTEMPTS + 3):
            sign_request("ab" * 32, target=app.state.fleet.machine, op="status").send(client)
    assert all(seconds == 0 for seconds in slept)


def test_failure_limiter_counts_under_threads():
    limiter = FailureLimiter()
    barrier = threading.Barrier(40)

    def fail(peer):
        barrier.wait()
        limiter.failed(peer)

    threads = [threading.Thread(target=fail, args=(f"192.0.2.{index % 2}",)) for index in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert limiter.delay("192.0.2.0") == access.DELAY_SECONDS * access.LOCKED_DELAY_FACTOR
    assert limiter.delay("192.0.2.1") == access.DELAY_SECONDS * access.LOCKED_DELAY_FACTOR
    assert limiter.delay("192.0.2.2") == access.DELAY_SECONDS
    limiter.failed("127.0.0.1")
    assert limiter.delay("127.0.0.1") == 0


def test_failure_limiter_forgets_after_its_window_and_bounds_its_table(monkeypatch):
    now = [1000.0]
    limiter = FailureLimiter(clock=lambda: now[0])
    for _ in range(access.ATTEMPTS):
        limiter.failed("192.0.2.9")
    assert limiter.delay("192.0.2.9") > access.DELAY_SECONDS
    now[0] += access.WINDOW_SECONDS + 1
    assert limiter.delay("192.0.2.9") == access.DELAY_SECONDS
    monkeypatch.setattr(access, "TRACKED_PEERS", 3)
    for index in range(10):
        limiter.failed(f"198.51.100.{index}")
    assert limiter.tracked() <= 3


# ---------------------------------------------------------------- the rest of the lab's protections


def test_peer_routes_are_404_when_fleet_access_is_off(fleet_env, tmp_path):
    fleet_env.delenv("MODELLAB_FLEET_PEER")
    app, client = _machine(_data(tmp_path))
    with client:
        assert app.state.fleet is None
        assert not any(entry.cls is peer_auth.FleetPeerMiddleware for entry in app.user_middleware)
        key = "ab" * 32
        for method, op, body in (("POST", "hello", HELLO), ("GET", "status", b""), ("POST", "have", b"{}"),
                                 ("GET", "nothing", b"")):
            response = sign_request(key, target="a1" * 16, method=method, op=op, body=body).send(client)
            assert (response.status_code, _code(response)) == (404, "not_found"), op
            assert is_unsigned(response)
        assert client.get("/api/fleet/peer").status_code == 404


def test_cookie_or_bearer_does_not_open_peer_routes(network_machine):
    token = (network_machine.data_dir / "access-token").read_text().strip()
    client = network_machine.client
    assert client.post("/api/access", json={"token": token}).status_code == 200  # the cookie is now set
    assert client.get("/api/runs").status_code == 200
    response = client.get(PEER_PREFIX + "status")
    assert (response.status_code, _code(response)) == (401, "fleet_signature")
    response = client.get(PEER_PREFIX + "status", headers={"Authorization": f"Bearer {token}"})
    assert (response.status_code, _code(response)) == (401, "fleet_signature")


def test_signed_requests_work_from_another_computer_without_the_access_token(network_machine):
    request = sign_request(network_machine.key, target=network_machine.machine, op="status", host="lab.test")
    response = request.send(network_machine.client)
    assert response.status_code == 200, response.text
    assert network_machine.signed(response, request)


def test_access_token_still_guards_everything_else_with_fleet_on(network_machine):
    client = network_machine.client
    for path in ("/api/runs", "/api/system", "/api/fleet", "/api/fleet/peer-not", "/api/fleet/peerv1/status"):
        response = client.get(path)
        assert (response.status_code, _code(response)) == (401, "access_required"), path
    # A signature does not open the browser API either.
    request = sign_request(network_machine.key, target=network_machine.machine, path="/api/fleet/peer/v1/status", host="lab.test")
    response = client.get("/api/runs", headers=request.headers)
    assert (response.status_code, _code(response)) == (401, "access_required")


def test_data_folder_check_still_runs_for_peer_routes(network_machine):
    data = network_machine.data_dir
    moved = data.with_name("original-data")
    data.rename(moved)
    data.mkdir()
    try:
        request = sign_request(network_machine.key, target=network_machine.machine, op="status", host="lab.test")
        response = request.send(network_machine.client)
        assert (response.status_code, _code(response)) == (403, "path_not_allowed")
        assert network_machine.signed(response, request)
    finally:
        data.rmdir()
        moved.rename(data)


def test_host_and_cross_site_checks_still_apply(machine):
    request = sign_request(machine.key, target=machine.machine, op="status", host="evil.example")
    response = machine.client.get(PEER_PREFIX + "status", headers=request.headers)
    assert (response.status_code, _code(response)) == (400, "bad_host")
    assert is_unsigned(response)
    for extra, code in (({"Sec-Fetch-Site": "cross-site"}, "cross_site_request"),
                        ({"Origin": "http://evil.example"}, "bad_origin")):
        request = sign_request(machine.key, target=machine.machine, op="status")
        response = machine.client.get(PEER_PREFIX + "status", headers={**request.headers, **extra})
        assert (response.status_code, _code(response)) == (403, code)
        assert is_unsigned(response)
        # Refused outside the fleet check: the nonce was never admitted.
        assert request.send(machine.client).status_code == 200


def test_websocket_on_a_peer_path_is_closed(machine):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with machine.client.websocket_connect(PEER_PREFIX + "status") as socket:
            socket.receive_text()


# ---------------------------------------------------------------- what the operations answer


def test_hello_and_status_hide_data_dir_roots_and_own_run_names(machine):
    from test_runs_api import sample_config, wait_for

    config = sample_config(machine, steps=100_000, warmup_steps=1, eval_interval=100_000)
    # A local run has no name of its own; what could identify it is its id and its data.
    run = machine.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert run.status_code == 200, run.text
    run_id = run.json()["id"]
    try:
        wait_for(lambda: machine.client.get(f"/api/runs/{run_id}").json()["status"] == "running", timeout=60)
        request = sign_request(machine.key, target=machine.machine, op="status")
        response = request.send(machine.client)
        assert response.status_code == 200 and machine.signed(response, request)
        status = response.json()
        assert status.keys() == STATUS_FIELDS
        assert status["active"].keys() == ACTIVE_FIELDS
        assert status["active"]["kind"] == "gpt" and status["active"]["status"] == "running"
        assert status["active"]["sent_by_you"] is False and status["active"]["run_id"] is None
        assert status["active"]["total_steps"] == 100_000
        assert status["active"]["device"] in status["devices"]
        assert status["queued"] == 0
        _, hello = machine.hello()
        for answer in (response, hello):
            text = answer.text
            for secret in (run_id, str(machine.data_dir), "data_dir", "roots", "Sample",
                           config["dataset_id"], config["tokeniser_id"]):
                assert secret not in text, secret
    finally:
        machine.client.post(f"/api/runs/{run_id}/stop")
        wait_for(lambda: machine.client.get(f"/api/runs/{run_id}").json()["status"] not in ("running", "queued"),
                 timeout=60)


def test_status_with_nothing_running(machine):
    request = sign_request(machine.key, target=machine.machine, op="status")
    status = request.send(machine.client).json()
    assert status["active"] is None and status["queued"] == 0
    assert isinstance(status["free_disk_bytes"], int) and isinstance(status["memory_bytes"], int)


def test_hello_cleans_and_bounds_the_controller_name(machine):
    for name in ("a‮b\nc", "x" * 200, ""):
        body = json.dumps({"controller_name": name}).encode()
        request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=body)
        assert request.send(machine.client).status_code == 200


@pytest.mark.parametrize("body", [b"", b"[]", b"not json", b'{"controller_name": 3}', b'{"controller_name": "a", "x": 1}',
                                  b'{"controller_name": NaN}', b"\xff\xfe"])
def test_hello_refuses_a_body_of_the_wrong_shape(machine, body):
    request = sign_request(machine.key, target=machine.machine, method="POST", op="hello", body=body)
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (422, "invalid_request")
    assert machine.signed(response, request)


def _ready_dataset(machine, **body) -> str:
    from test_runs_api import wait_for

    made = machine.client.post("/api/datasets", json={"name": "Sample", **body})
    assert made.status_code == 200, made.text
    dataset_id = made.json()["id"]
    wait_for(lambda: machine.client.get(f"/api/datasets/{dataset_id}").json()["status"] == "ready", timeout=60)
    return dataset_id


def _char_tokeniser(machine, dataset_id) -> tuple[str, str]:
    from conftest import wait_for_tokeniser
    from modellab.tokenisers.store import tokeniser_sha256

    tokeniser = machine.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char"}).json()
    wait_for_tokeniser(machine, tokeniser["id"])
    return tokeniser["id"], tokeniser_sha256(machine.data_dir, tokeniser["id"])


def _split_hashes(machine, dataset_id) -> tuple[str, str]:
    from modellab.datasets.store import get_dataset, split_text_sha256

    info = get_dataset(machine.data_dir, dataset_id)
    return split_text_sha256(machine.data_dir, info, "train"), split_text_sha256(machine.data_dir, info, "val")


def _have(machine, pairs):
    body = json.dumps({"pairs": pairs}).encode()
    request = sign_request(machine.key, target=machine.machine, method="POST", op="have", body=body)
    response = request.send(machine.client)
    assert machine.signed(response, request)
    return response


def test_have_is_per_pair_and_in_order(machine):
    sample = _ready_dataset(machine)
    other = _ready_dataset(machine, sources=[{"type": "text", "title": "Fox",
                                              "text": "The quick brown fox jumps over the lazy dog. " * 300}])
    _, sample_tokeniser = _char_tokeniser(machine, sample)
    _, other_tokeniser = _char_tokeniser(machine, other)
    assert sample_tokeniser != other_tokeniser
    train, validation = _split_hashes(machine, sample)
    other_train, other_validation = _split_hashes(machine, other)
    unknown = "0" * 64
    pairs = [
        {"train": train, "validation": validation, "tokeniser": sample_tokeniser},
        # The right tokeniser hash, but fitted on another dataset: not this pair's.
        {"train": train, "validation": validation, "tokeniser": other_tokeniser},
        {"train": other_train, "validation": other_validation, "tokeniser": other_tokeniser},
        {"train": unknown, "validation": validation, "tokeniser": sample_tokeniser},
        {"train": validation, "validation": train, "tokeniser": sample_tokeniser},
    ]
    response = _have(machine, pairs)
    assert response.status_code == 200, response.text
    assert response.json() == {"pairs": [
        {"dataset": True, "tokeniser": True},
        {"dataset": True, "tokeniser": False},
        {"dataset": True, "tokeniser": True},
        {"dataset": False, "tokeniser": False},
        {"dataset": False, "tokeniser": False},
    ]}


def test_have_with_nothing_held(machine):
    response = _have(machine, [{"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}])
    assert response.json() == {"pairs": [{"dataset": False, "tokeniser": False}]}


@pytest.mark.parametrize("pairs", [
    [],
    [{"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}] * 17,
    [{"train": "1" * 64, "validation": "2" * 64}],
    [{"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64, "dataset_id": "x"}],
    [{"train": "A" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}],
    [{"train": "1" * 63, "validation": "2" * 64, "tokeniser": "3" * 64}],
    "not a list",
])
def test_have_refuses_a_body_of_the_wrong_shape(machine, pairs):
    response = _have(machine, pairs)
    assert (response.status_code, _code(response)) == (422, "invalid_request")


# ---------------------------------------------------------------- what an operation module can rely on


@pytest.fixture
def test_machine(fleet_env, tmp_path, monkeypatch):
    """A machine with test-only operations, mounted the way task 5 and 6 mount theirs."""
    routes = PeerRoutes()
    seen = {}

    @routes.operation("GET", "echo/{word}", request_cap=0, answer_cap=4096)
    def echo(request: Request, word: str):
        seen["controller"] = peer_auth.controller(request)
        return {"word": word, "query": peer_auth.query(request)}

    @routes.operation("GET", "pages", request_cap=0, answer_cap=4096)
    def pages(request: Request):
        return {"after": peer_auth.query_integer(request, "after")}

    @routes.operation("GET", "large", request_cap=0, answer_cap=64)
    def large():
        return {"text": "a" * 100}

    @routes.operation("GET", "broken", request_cap=0, answer_cap=4096)
    def broken():
        raise RuntimeError("a bug")

    @routes.operation("PUT", "upload", request_cap=1_000_000, answer_cap=4096, streamed=True, deadline_s=5)
    async def upload(request: Request):
        digest = hashlib.sha256()
        async for chunk in request.stream():
            digest.update(chunk)
        seen["upload"] = digest.hexdigest()
        return {"received": True}

    @routes.operation("PUT", "checked", request_cap=1_000_000, answer_cap=4096, streamed=True)
    async def checked(request: Request):
        seen["verified"] = [peer_auth.body_verified(request)]
        try:
            async for _ in request.stream():
                seen["verified"].append(peer_auth.body_verified(request))
        finally:
            seen["verified"].append(peer_auth.body_verified(request))
        return {"received": True}

    @routes.operation("PUT", "lazy", request_cap=1_000_000, answer_cap=4096, streamed=True)
    async def lazy(request: Request):
        return {"received": True}  # answers success without reading the body

    _test_routes(monkeypatch, routes)
    app, client = _machine(_data(tmp_path))
    with client:
        yield Machine(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine), seen


def test_a_verified_request_reaches_its_route_with_the_controller_and_query(test_machine):
    machine, seen = test_machine
    request = sign_request(machine.key, target=machine.machine, op="echo/abc-1", query="after=40&b=ff", controller=OTHER_CONTROLLER)
    response = request.send(machine.client)
    assert response.status_code == 200 and machine.signed(response, request)
    assert response.json() == {"word": "abc-1", "query": {"after": "40", "b": "ff"}}
    assert seen["controller"] == OTHER_CONTROLLER


@pytest.mark.parametrize(("query", "expected"), [("after=0", 0), ("after=40", 40), ("after=01", None),
                                                 ("after=a", None), ("", None), ("after=" + "9" * 20, None)])
def test_query_integer_refuses_leading_zeros(test_machine, query, expected):
    machine, _ = test_machine
    request = sign_request(machine.key, target=machine.machine, op="pages", query=query)
    response = request.send(machine.client)
    assert machine.signed(response, request)
    if expected is None:
        assert (response.status_code, _code(response)) == (422, "invalid_request")
    else:
        assert response.json() == {"after": expected}


def test_an_answer_over_its_cap_is_a_signed_500(test_machine):
    machine, _ = test_machine
    request = sign_request(machine.key, target=machine.machine, op="large")
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (500, "fleet_answer_too_large")
    assert machine.signed(response, request)
    assert "a" * 100 not in response.text


def test_an_unexpected_error_is_a_signed_500(test_machine, caplog):
    machine, _ = test_machine
    request = sign_request(machine.key, target=machine.machine, op="broken")
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (500, "internal_error")
    assert machine.signed(response, request)
    assert "a bug" not in response.text
    assert machine.key not in caplog.text


def test_an_unknown_operation_is_a_signed_404_for_a_key_holder(test_machine):
    machine, _ = test_machine
    request = sign_request(machine.key, target=machine.machine, op="nothinghere")
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (404, "not_found")
    assert machine.signed(response, request)
    body = sign_request(machine.key, target=machine.machine, method="POST", op="nothinghere", body=b"{}")
    response = body.send(machine.client)
    assert (response.status_code, _code(response)) == (413, "fleet_too_large")  # no body without a declared cap


def test_a_streamed_body_is_hashed_as_it_is_read(test_machine):
    machine, seen = test_machine
    content = os.urandom(300_000)
    request = sign_request(machine.key, target=machine.machine, method="PUT", op="upload", body=content)
    response = request.send(machine.client)
    assert response.status_code == 200 and machine.signed(response, request)
    assert seen["upload"] == hashlib.sha256(content).hexdigest()
    seen.clear()
    request = sign_request(machine.key, target=machine.machine, method="PUT", op="upload", body=content, signed_body=_last_byte_changed(content))
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (400, "fleet_body_mismatch")
    assert machine.signed(response, request)
    assert "upload" not in seen  # the route saw the stream fail before it ended


def test_a_streamed_route_can_ask_whether_its_body_was_verified(test_machine):
    machine, seen = test_machine
    content = os.urandom(200_000)
    request = sign_request(machine.key, target=machine.machine, method="PUT", op="checked", body=content)
    assert request.send(machine.client).status_code == 200
    assert seen["verified"][0] is False and seen["verified"][-1] is True
    request = sign_request(machine.key, target=machine.machine, method="PUT", op="checked", body=content, signed_body=_last_byte_changed(content))
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (400, "fleet_body_mismatch")
    assert True not in seen["verified"]
    # Outside a streamed operation (or outside the machine API) it is never true.
    assert peer_auth.body_verified(Request({"type": "http", "state": {}})) is False


def test_a_streamed_route_cannot_succeed_without_reading_the_body(test_machine):
    machine, _ = test_machine
    request = sign_request(machine.key, target=machine.machine, method="PUT", op="lazy", body=b"x" * 100, signed_body=b"y" * 100)
    response = request.send(machine.client)
    assert (response.status_code, _code(response)) == (400, "fleet_body_mismatch")
    assert machine.signed(response, request)


# ---------------------------------------------------------------- the key stays secret


def test_key_never_in_any_reply_or_log(machine, caplog):
    from test_fleet_identity import _reachable_get_routes

    caplog.set_level(logging.DEBUG)
    key = machine.key
    assert key not in repr(machine.app.user_middleware)
    assert key not in repr(machine.app.state.fleet)
    with pytest.raises(TypeError):
        json.dumps(machine.app.state.fleet)
    replies = []
    for path in _reachable_get_routes(machine.app):
        try:
            replies.append(machine.client.get(path))
        except Exception:
            continue
    replies += [machine.hello()[1], sign_request(machine.key, target=machine.machine, op="status").send(machine.client),
                _have(machine, [{"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}])]
    # And every kind of refusal.
    target = machine.machine
    replies += [sign_request("ab" * 32, target=target, op="status").send(machine.client),
                sign_request("ab" * 32, target=target, op="status", key_id=protocol.short_key_id(key)).send(machine.client),
                sign_request(key, target=target, op="status", time=1).send(machine.client),
                sign_request(key, target=target, method="POST", op="hello", body=b"{}",
                             signed_body=b"[]").send(machine.client),
                sign_request(key, target=target, op="status", protocol_header="1").send(machine.client),
                sign_request(key, target="b2" * 16, op="status").send(machine.client)]
    request, _ = machine.hello()
    replies.append(request.send(machine.client))
    assert any(reply.request.url.path == PEER_PREFIX + "status" for reply in replies)
    for reply in replies:
        assert key not in reply.text
        assert all(key not in value for value in reply.headers.values())
    assert key not in caplog.text
    for record in caplog.records:
        assert key not in record.getMessage()


def test_the_access_log_records_no_query_for_peer_paths():
    record = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                               ("127.0.0.1:5000", "GET", PEER_PREFIX + "runs/0a1b2c3d4e5f/metrics?after=40", "1.1", 200),
                               None)
    assert peer_auth.PeerAccessLogFilter().filter(record) is True
    assert "after=40" not in record.getMessage()
    assert PEER_PREFIX + "runs/0a1b2c3d4e5f/metrics" in record.getMessage()
    other = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                              ("127.0.0.1:5000", "GET", "/api/runs?x=1", "1.1", 200), None)
    assert peer_auth.PeerAccessLogFilter().filter(other) is True
    assert "/api/runs?x=1" in other.getMessage()


def test_start_up_with_fleet_access_installs_the_access_log_filter(fleet_env, tmp_path, monkeypatch, capsys):
    import modellab.__main__ as entry
    from test_fleet_identity import _no_runner

    monkeypatch.setenv("MODELLAB_DATA", str(_data(tmp_path)))
    monkeypatch.setenv("PORT", "18360")
    monkeypatch.setattr(entry.LabServer, "run", lambda self, *args, **kwargs: None)
    monkeypatch.setattr("modellab.coding_laboratory.launcher.launch_runner", _no_runner)
    logger = logging.getLogger("uvicorn.access")
    before = list(logger.filters)
    try:
        entry.main()
        assert any(isinstance(item, peer_auth.PeerAccessLogFilter) for item in logger.filters)
    finally:
        logger.filters[:] = before
