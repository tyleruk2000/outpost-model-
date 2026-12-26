"""The fake machine refuses what the real machine refuses, with the same status and code.

Task 8, step 0, from the task 3 security review: `fleet_fake_peer.FakeMachine` was more
lenient than the real machine (a POST without `Content-Length`, too many or too large
headers, non-ASCII bytes, a body over the operation's cap, the order of the Host and key
checks), so a test against the fake could pass where the real machine would refuse.
Each request below is sent byte for byte to both: to the real app through its ASGI
entry (loopback, fleet access on) and to the fake over a socket on 127.0.0.1.
"""

import json
import socket

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from fleet_fake_peer import MACHINE, OTHER_MACHINE, FakeMachine
from fleet_signing import sign_request
from modellab import access
from modellab.app import create_app
from modellab.fleet.identity import MACHINE_FILE

HOST = "127.0.0.1:18421"
HELLO = json.dumps({"controller_name": "Laptop"}).encode()
RUN = "0a1b2c3d4e5f"


def _request(key, *, method="POST", op="hello", body=HELLO, host=HOST, length=True, target=MACHINE, **kwargs):
    signed = sign_request(key, target=target, method=method, op=op, body=body, host=host, **kwargs)
    headers = [(name.lower().encode(), value.encode()) for name, value in signed.headers.items() if name.lower() != "host"]
    headers.append((b"host", host.encode()))
    if length and (method != "GET" or body):
        headers.append((b"content-length", str(len(body)).encode()))
    return method, signed.path, signed.query, headers, body


def _replace(request, name: bytes, value: bytes | None):
    method, path, query, headers, body = request
    headers = [(n, v) for n, v in headers if n != name] + ([(name, value)] if value is not None else [])
    return method, path, query, headers, body


def _add(request, *extra):
    method, path, query, headers, body = request
    return method, path, query, headers + list(extra), body


VARIANTS = {
    "good_hello": (lambda key: _request(key), (200, None)),
    "good_status": (lambda key: _request(key, method="GET", op="status", body=b""), (200, None)),
    "post_without_content_length": (lambda key: _request(key, length=False), (401, "fleet_signature")),
    "too_many_headers": (lambda key: _add(_request(key), *[(f"x-pad-{n}".encode(), b"1") for n in range(60)]),
                         (401, "fleet_signature")),
    "headers_too_large": (lambda key: _add(_request(key), (b"x-pad", b"a" * 17_000)), (401, "fleet_signature")),
    "non_ascii_header": (lambda key: _add(_request(key), (b"x-note", "café".encode())), (401, "fleet_signature")),
    "length_with_leading_zero": (lambda key: _replace(_request(key), b"content-length", b"0" + str(len(HELLO)).encode()),
                                 (401, "fleet_signature")),
    "get_with_a_body": (lambda key: _request(key, method="GET", op="status", body=b"{}"), (401, "fleet_signature")),
    "chunked": (lambda key: _add(_request(key), (b"transfer-encoding", b"chunked")), (401, "fleet_signature")),
    "delete_method": (lambda key: ("DELETE", *_request(key, method="GET", op="status", body=b"")[1:]),
                      (401, "fleet_signature")),
    "hello_over_its_cap": (lambda key: _request(key, body=b'{"controller_name":"' + b"a" * 5000 + b'"}'),
                           (413, "fleet_too_large")),
    "undeclared_path_with_a_body": (lambda key: _request(key, op="nothing", body=b"{}"), (413, "fleet_too_large")),
    "stop_with_a_body": (lambda key: _request(key, op=f"runs/{RUN}/stop", body=b"{}"), (413, "fleet_too_large")),
    "wrong_key_id_and_no_length": (lambda key: _request(key, key_id="0" * 12, length=False), (401, "fleet_signature")),
    "wrong_protocol_and_bad_length": (lambda key: _replace(_request(key, protocol_header="1"), b"content-length", b"x"),
                                      (401, "fleet_signature")),
    "wrong_protocol": (lambda key: _request(key, protocol_header="1"), (409, "fleet_protocol_mismatch")),
    # The target (protocol 2): both machines have the identity MACHINE.
    "hello_without_a_target": (lambda key: _request(key, target=None), (200, None)),
    "status_without_a_target": (lambda key: _request(key, method="GET", op="status", body=b"", target=None),
                                (409, "fleet_wrong_machine")),
    "for_another_machine": (lambda key: _request(key, method="GET", op="status", body=b"", target=OTHER_MACHINE),
                            (409, "fleet_wrong_machine")),
    "for_another_machine_at_an_old_time": (lambda key: _request(key, target=OTHER_MACHINE, time=1),
                                           (409, "fleet_wrong_machine")),
    "malformed_target": (lambda key: _request(key, target=MACHINE, target_header=MACHINE.upper()),
                         (401, "fleet_signature")),
    "target_not_the_signed_one": (lambda key: _request(key, target=MACHINE, target_header=OTHER_MACHINE),
                                  (401, "fleet_signature")),
    "two_targets": (lambda key: _add(_request(key), (b"x-modellab-fleet-target", MACHINE.encode())),
                    (401, "fleet_signature")),
    "wrong_key_id": (lambda key: _request(key, key_id="0" * 12), (401, "fleet_key_rejected")),
    "bad_signature": (lambda key: _replace(_request(key), b"x-modellab-fleet-signature", b"0" * 64),
                      (401, "fleet_signature")),
    "other_host_and_wrong_key_id": (lambda key: _request(key, key_id="0" * 12, host="evil.example:18421"),
                                    (400, "bad_host")),
    "no_host": (lambda key: _replace(_request(key), b"host", None), (400, "bad_host")),
    "two_hosts": (lambda key: _add(_request(key), (b"host", HOST.encode())), (400, "bad_host")),
    "old_time": (lambda key: _request(key, time=1), (401, "fleet_clock")),
    # Signed requests whose hello body is not {"controller_name": text} (security review of task 8).
    "hello_not_json": (lambda key: _request(key, body=b"nope"), (422, "invalid_request")),
    "hello_a_list": (lambda key: _request(key, body=b"[]"), (422, "invalid_request")),
    "hello_empty_object": (lambda key: _request(key, body=b"{}"), (422, "invalid_request")),
    "hello_name_not_text": (lambda key: _request(key, body=b'{"controller_name": 5}'), (422, "invalid_request")),
    "hello_unknown_field": (lambda key: _request(key, body=b'{"controller_name": "L", "x": 1}'),
                            (422, "invalid_request")),
    "body_differs_from_the_signed_one": (
        lambda key: (*_request(key)[:4], HELLO.replace(b"Laptop", b"Laptoq")), (400, "fleet_body_mismatch")),
}


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        for name in ("MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS", "MODELLAB_HOSTS"):
            patch.delenv(name, raising=False)
        patch.setenv("MODELLAB_FLEET_PEER", "1")
        patch.setattr(access, "DELAY_SECONDS", 0)
        data = tmp_path_factory.mktemp("parity") / "machine"
        data.mkdir(mode=0o700)
        (data / MACHINE_FILE).write_text(MACHINE + "\n")  # the fake's identity, so one request suits both
        (data / MACHINE_FILE).chmod(0o600)
        app = create_app(data, allowed_hosts=TEST_HOSTS)
        with TestClient(app) as client:
            yield client, app.state.fleet.key


@pytest.fixture(scope="module")
def fake():
    with FakeMachine(allowed_hosts=TEST_HOSTS) as machine:
        yield machine


def _to_real(client, request) -> tuple[int, str | None]:
    method, path, query, headers, body = request
    sent = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "root_path": "", "query_string": query.encode(),
             "headers": headers, "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 18421), "state": {}}

    async def call():
        await client.app(scope, receive, send)

    client.portal.call(call)
    status = next(m for m in sent if m["type"] == "http.response.start")["status"]
    answer = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, _code(answer)


def _to_fake(fake, request) -> tuple[int, str | None]:
    method, path, query, headers, body = request
    target = path + (f"?{query}" if query else "")
    head = f"{method} {target} HTTP/1.1\r\n".encode() + b"".join(n + b": " + v + b"\r\n" for n, v in headers) + b"\r\n"
    with socket.create_connection(("127.0.0.1", fake.port), timeout=5) as connection:
        connection.sendall(head + body)
        connection.shutdown(socket.SHUT_WR)
        received = b""
        while chunk := connection.recv(65536):
            received += chunk
    status_line, _, rest = received.partition(b"\r\n")
    answer = rest.partition(b"\r\n\r\n")[2]
    return int(status_line.split()[1]), _code(answer)


def _code(answer: bytes) -> str | None:
    try:
        value = json.loads(answer)
    except ValueError:
        return None
    return value["error"]["code"] if isinstance(value, dict) and isinstance(value.get("error"), dict) else None


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_the_fake_refuses_as_the_real_machine_does(real, fake, name):
    build, expected = VARIANTS[name]
    client, key = real
    assert _to_real(client, build(key)) == expected, "real machine"
    assert _to_fake(fake, build(fake.key)) == expected, "fake machine"
