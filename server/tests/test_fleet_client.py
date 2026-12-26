"""The control lab's signed client against the fake machine (lab-166, task 7).

Every test talks to `fleet_fake_peer.FakeMachine` on 127.0.0.1 on a port the system
chose, or to an in-process `httpx.MockTransport`; none uses the real network. The fake
verifies requests and signs answers with the T1 module, so a good exchange here proves
the client signs what it sends, and each hostile mode proves an answer is verified
before any of its content is used.
"""

import hashlib
import json
import logging
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest

from fleet_fake_peer import BIDI, KEY, MACHINE, OTHER_MACHINE, SCRIPT, FakeMachine
from modellab.fleet import addresses, client, protocol, schemas
from modellab.fleet.addresses import Address
from modellab.fleet.client import FleetClient
from modellab.fleet.errors import FleetError

CONTROLLER = "c0" * 16
OWN_PORT = 18_399
RUN = "0a1b2c3d4e5f"
HASHES = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}


@pytest.fixture
def fake():
    with FakeMachine() as machine:
        yield machine


def make_client(fake, *, machine=MACHINE, key=KEY, address=None, transport=None):
    return FleetClient(address or fake.address, key, CONTROLLER, machine=machine, own_port=OWN_PORT,
                       transport=transport)


def error_of(call) -> FleetError:
    with pytest.raises(FleetError) as caught:
        call()
    return caught.value


# --- An honest machine -----------------------------------------------------------------


def test_hello_pins_the_identity_at_add_time(fake):
    fleet = make_client(fake, machine=None)
    hello = fleet.hello("Laptop")
    assert hello.machine == MACHINE and fleet.machine == MACHINE
    assert hello.protocol == 2 and hello.devices == ("cpu",) and hello.kinds == ("gpt",)
    assert fleet.last_address.kind == "loopback"


def test_only_hello_is_sent_before_an_identity_is_pinned(fake):
    fleet = make_client(fake, machine=None)
    with pytest.raises(ValueError):
        fleet.status()
    assert fake.requests == []


def test_every_operation_round_trips_against_an_honest_machine(fake, tmp_path):
    fleet = make_client(fake)
    assert fleet.status().queued == 0
    assert fleet.have([HASHES]) == (schemas.Held(False, False),)
    announced = fleet.announce_dataset(train=HASHES["train"], validation=HASHES["validation"], name="Sample",
                                       private=False, size=10, controller_name="Laptop")
    assert announced.dataset_id is None and protocol.IDENTITY.fullmatch(announced.upload)
    export = tmp_path / "export.zip"
    export.write_bytes(b"PK" + bytes(range(256)) * 40)
    dataset_id = fleet.upload_dataset(announced.upload, export)
    assert fleet.dataset_status(dataset_id).status == "ready"
    raw = b'{"model": {"type": "char"}}'
    sha = hashlib.sha256(raw).hexdigest()
    assert schemas.LOCAL_ID.fullmatch(fleet.put_tokeniser(sha, HASHES["train"], HASHES["validation"], raw))
    request_id = protocol.new_nonce()
    data = {**HASHES, "tokeniser": sha}
    created = fleet.create_run(request_id=request_id, name="Tiny", controller_name="Laptop", settings={"steps": 40},
                               data=data)
    assert created.status == "queued"
    again = fleet.create_run(request_id=request_id, name="Tiny", controller_name="Laptop", settings={"steps": 40},
                             data=data)
    assert again.run_id == created.run_id
    report = fleet.run(created.run_id)
    assert report.trained_on["tokeniser_sha256"] == sha
    page = fleet.metrics(created.run_id, 0)
    assert len(page.rows) == 2000 and page.next == 2000 and page.more is True
    last = fleet.metrics(created.run_id, page.next)
    assert len(last.rows) == 500 and last.next == 2500 and last.more is False
    assert fleet.hardware(created.run_id, 0).rows[0]["type"] == "run.hardware"
    assert fleet.stop(created.run_id).status == "stopped"
    upload = next(r for r in fake.requests if r["method"] == "PUT" and "/datasets/" in r["path"])
    headers = {name.lower(): value for name, value in upload["headers"]}
    assert "transfer-encoding" not in headers
    assert headers["content-length"] == str(export.stat().st_size)
    assert upload["body"] == export.read_bytes()


def test_request_headers_are_as_the_protocol_says(fake):
    make_client(fake).status()
    (received,) = fake.requests
    names = [name.lower() for name, _ in received["headers"]]
    headers = {name.lower(): value for name, value in received["headers"]}
    for name in (protocol.H_PROTOCOL, protocol.H_KEY, protocol.H_CONTROLLER, protocol.H_TIME, protocol.H_NONCE,
                 protocol.H_BODY, protocol.H_SIGNATURE, "host"):
        assert names.count(name) == 1, name
    assert headers["accept-encoding"] == "identity"
    assert headers[protocol.H_KEY] == protocol.short_key_id(KEY)
    assert headers[protocol.H_CONTROLLER] == CONTROLLER
    assert headers[protocol.H_BODY] == protocol.body_hash(b"")
    assert "content-length" not in headers and "transfer-encoding" not in headers
    assert KEY not in json.dumps(received["headers"])
    assert received["path"] == "/api/fleet/peer/v1/status"


def test_host_header_is_name_and_port_as_signed(fake, monkeypatch):
    calls = []

    def lookup(host, port, family=0, type=0, proto=0, flags=0):
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port))]

    monkeypatch.setattr(addresses.socket, "getaddrinfo", lookup)
    fleet = make_client(fake, address=Address("machine.test", fake.port))
    fleet.status()
    fleet.status()
    hosts = [value for request in fake.requests for name, value in request["headers"] if name.lower() == "host"]
    # The fake verified the signature over the Host it received: the name and port, as typed.
    assert hosts == [f"machine.test:{fake.port}"] * 2
    # One resolution of the name per exchange; the connection itself was made to the
    # numeric address it gave (the socket library looks that up only as a number).
    assert calls == ["machine.test", "127.0.0.1", "machine.test", "127.0.0.1"]


def test_the_connection_goes_only_to_the_checked_address(fake, monkeypatch):
    # A name that resolves to a refused address is never connected to, whatever a
    # second lookup at connect time would say.
    answers = iter([[(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("169.254.169.254", 80))]])
    monkeypatch.setattr(addresses.socket, "getaddrinfo", lambda *a, **k: next(answers))
    error = error_of(make_client(fake, address=Address("rebinding.test", fake.port)).status)
    assert error.code == "fleet_address_refused"
    assert fake.requests == []


def test_the_next_checked_address_is_tried_when_one_refuses(fake, monkeypatch):
    # "localhost" often resolves to ::1 first while a lab listens on 127.0.0.1 only.
    real = socket.getaddrinfo

    def lookup(host, port, *args, **kwargs):
        if host != "localhost":
            return real(host, port, *args, **kwargs)  # the numeric look-ups of the connection itself
        return [(socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("::1", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port))]

    monkeypatch.setattr(addresses.socket, "getaddrinfo", lookup)
    fleet = make_client(fake, address=Address("localhost", fake.port))
    assert fleet.status().queued == 0
    assert fleet.last_address.ips == ("::1", "127.0.0.1")
    hosts = [value for name, value in fake.requests[0]["headers"] if name.lower() == "host"]
    assert hosts == [f"localhost:{fake.port}"]


def test_the_checked_backend_refuses_any_other_address():
    backend = client._CheckedBackend(("127.0.0.1",), 18421, time.monotonic() + 5)
    with pytest.raises(client.httpcore.ConnectError):
        backend.connect_tcp("169.254.169.254", 18421)
    with pytest.raises(client.httpcore.ConnectError):
        backend.connect_tcp("127.0.0.1", 18422)


def test_refused_addresses_are_refused_before_any_connection(fake):
    for text in ("http://169.254.169.254:80", "http://[fe80::1]:8321", "http://224.0.0.1:1", "http://0.0.0.0:8321",
                 f"http://127.0.0.1:{OWN_PORT}"):
        address = addresses.parse_address(text)
        error = error_of(lambda: make_client(fake, address=address).status())
        assert error.code == "fleet_address_refused"
    assert fake.requests == []


def test_no_proxy_from_environment(fake, monkeypatch):
    with FakeMachine() as proxy:
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        make_client(fake).status()
        assert proxy.requests == []
    assert len(fake.requests) == 1


def test_construction_and_import_contact_nothing(fake):
    make_client(fake)
    make_client(fake, machine=None)
    assert fake.requests == []
    source = Path(client.__file__).read_text(encoding="utf-8")
    for word in ("Timer(", "Thread(", "sched", "create_task", "atexit", "retries=1"):
        assert word not in source, word


# --- What the T1 vectors pin -------------------------------------------------------------


def _vector_transport(seen: list, *, answer_body: bytes, machine: str = "a1" * 16):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        headers = request.headers
        signature = protocol.sign(KEY, protocol.answer_text(
            machine=machine, controller=headers[protocol.H_CONTROLLER], nonce=headers[protocol.H_NONCE],
            request_signature=headers[protocol.H_SIGNATURE], status=200, body_sha256=protocol.body_hash(answer_body)))
        return httpx.Response(200, content=answer_body, headers={
            protocol.H_PROTOCOL: str(protocol.FLEET_PROTOCOL), protocol.H_MACHINE: machine, protocol.H_BODY: protocol.body_hash(answer_body),
            protocol.H_SIGNATURE: signature})

    return httpx.MockTransport(handle)


@pytest.fixture
def fixed_time_and_nonce(monkeypatch):
    monkeypatch.setattr(client, "_wall_clock", lambda: 1766232000)
    monkeypatch.setattr(client, "_new_nonce", lambda: "0123456789abcdef0123456789abcdef")


def test_request_a_is_signed_as_the_vector_says(fixed_time_and_nonce):
    seen = []
    transport = _vector_transport(seen, answer_body=b'{"ok":true}')
    fleet = FleetClient(Address("192.168.1.20", 8321), KEY, CONTROLLER, machine=None, own_port=OWN_PORT,
                        transport=transport)
    # The answer vector verifies, so the client reads on and finds it is not a hello.
    error = error_of(lambda: fleet.hello("Laptop"))
    assert error.code == "fleet_answer_invalid"
    (request,) = seen
    assert request.content == b'{"controller_name":"Laptop"}'
    assert request.headers["host"] == "192.168.1.20:8321"
    assert request.headers[protocol.H_SIGNATURE] == "9d4dc1fbacdc8e419e334f24fcf6ce8963342d58d1026aa306b1db2237e551ca"
    assert protocol.H_TARGET not in request.headers  # an add's first hello: the identity is not known yet
    assert protocol.sign(KEY, protocol.answer_text(
        machine="a1" * 16, controller=CONTROLLER, nonce="0123456789abcdef0123456789abcdef",
        request_signature=request.headers[protocol.H_SIGNATURE], status=200,
        body_sha256=protocol.body_hash(b'{"ok":true}'))) == "7df3f93d9c02f2a6152f96a04fe2d9b1072c640bc1e3edbe828bd848a3cef6b4"


def test_request_b_is_signed_as_the_vector_says(fixed_time_and_nonce):
    seen = []
    page = json.dumps({"rows": [], "next": 40, "more": False}).encode()
    fleet = FleetClient(Address("127.0.0.1", 18421), KEY, CONTROLLER, machine="a1" * 16, own_port=OWN_PORT,
                        transport=_vector_transport(seen, answer_body=page))
    assert fleet.metrics(RUN, 40).next == 40
    (request,) = seen
    assert request.url.raw_path == b"/api/fleet/peer/v1/runs/0a1b2c3d4e5f/metrics?after=40"
    assert request.headers["host"] == "127.0.0.1:18421"
    assert request.headers[protocol.H_SIGNATURE] == "812d017d126248f5eb5ad6246ecde53a89ace2dc1b0f437cfc5139b7a4ad9a36"
    assert request.headers[protocol.H_TARGET] == "a1" * 16


# --- Unsigned answers: mapped to plain states, their text never trusted ----------------------


@pytest.mark.parametrize(
    ("mode", "code"),
    [
        ("unsigned", "fleet_not_a_lab"),
        ("access_off_404", "fleet_access_off"),
        ("not_a_lab_html", "fleet_not_a_lab"),
        ("key_rejected", "fleet_key_rejected"),
        ("unsigned_lies", "fleet_key_rejected"),
        ("protocol_1", "fleet_protocol_mismatch"),
        ("redirect", "fleet_not_a_lab"),
    ],
)
def test_unsigned_answers_map_to_plain_states(fake, mode, code):
    fake.mode = mode
    error = error_of(make_client(fake).status)
    assert error.code == code
    rendered = json.dumps(error.as_body())
    assert SCRIPT not in rendered and "evil" not in rendered


@pytest.mark.parametrize(("value", "claimed"), [(b"\xb2", None), ("١".encode(), None), (b"1", 1), (b"0001", 1), (b"3", 3)])
def test_a_protocol_header_in_other_digits_is_a_plain_state(value, claimed):
    # Anyone at the address can send these, with no key: "²" passes str.isdigit but
    # not int(), and "١" (Arabic-Indic one) passes both, so only ASCII digits count.
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, content=b"{}", headers=[(protocol.H_PROTOCOL.encode(), value), (protocol.H_MACHINE.encode(), b"x")]))
    fleet = FleetClient(Address("127.0.0.1", 18421), KEY, CONTROLLER, machine=MACHINE, own_port=OWN_PORT,
                        transport=transport)
    error = error_of(fleet.status)
    assert error.code == "fleet_protocol_mismatch"
    assert error.detail["machine_protocol"] == claimed and error.detail["verified"] is False


@pytest.mark.parametrize(
    "headers", [{"content-type": "text/html"}, {"content-type": "text/html", "content-encoding": "gzip"}])
def test_an_unsigned_large_or_encoded_page_is_not_a_lab(headers):
    # A web server at a mistyped port: no fleet header, so "not a Model lab", never
    # "check that both labs run the same version".
    import gzip

    page = b"<html>" + b"x" * (32 * 1024) + b"</html>"
    if "content-encoding" in headers:
        page = gzip.compress(page)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=page, headers=headers))
    fleet = FleetClient(Address("127.0.0.1", 18421), KEY, CONTROLLER, machine=None, own_port=OWN_PORT,
                        transport=transport)
    error = error_of(lambda: fleet.hello("Laptop"))
    assert error.code == "fleet_not_a_lab" and error.detail == {"status": 200}


def test_a_long_unsigned_body_is_not_parsed(monkeypatch):
    # Without the key, anyone at the address could otherwise make this lab parse a
    # metrics page's worth (4 MiB) of tiny JSON objects, a few hundred MB in memory.
    parsed = []
    real = schemas.load_json
    monkeypatch.setattr(schemas, "load_json", lambda raw: parsed.append(len(raw)) or real(raw))
    body = b'{"error": {"code": "fleet_key_rejected", "message": "x", "x": [' + b"{}," * 400_000 + b"{}]}}"
    transport = httpx.MockTransport(lambda request: httpx.Response(401, content=body))
    fleet = FleetClient(Address("127.0.0.1", 18421), KEY, CONTROLLER, machine=MACHINE, own_port=OWN_PORT,
                        transport=transport)
    error = error_of(lambda: fleet.metrics(RUN, 0))
    assert error.code == "fleet_not_a_lab" and error.detail == {"status": 401}
    assert parsed == []


def test_protocol_mismatch_is_marked_as_the_machines_unverified_claim(fake):
    fake.mode = "protocol_1"
    error = error_of(make_client(fake).status)
    assert error.detail == {"machine_protocol": 1, "lab_protocol": 2, "verified": False}
    assert "not signed" in error.message
    # A machine on the older version: the words say which lab to update.
    assert error.hint == "Update the lab on that machine (git pull, then restart it) and check again."


def test_a_wrong_key_is_refused_by_the_machine(fake):
    error = error_of(make_client(fake, key="ff" * 32).status)
    assert error.code == "fleet_key_rejected"


def test_redirects_are_not_followed():
    with FakeMachine() as target, FakeMachine("redirect") as fake:
        fake.redirect_to = f"http://127.0.0.1:{target.port}/api/fleet/peer/v1/status"
        error = error_of(make_client(fake).status)
        assert error.code == "fleet_not_a_lab"
        assert target.requests == []


# --- Signed answers that are not this request's, or not this machine's -------------------------


@pytest.mark.parametrize("mode", ["bad_signature", "replayed_answer", "body_changed", "missing_header",
                                  "duplicate_signature"])
def test_answers_that_do_not_verify_are_not_used(fake, mode):
    fake.mode = mode
    fleet = make_client(fake)
    for _ in range(2):  # the replayed answer is signed for the request before it
        error = error_of(fleet.status)
        assert error.code == "fleet_answer_unsigned"


def test_a_bad_signature_is_found_before_the_content_is_read(fake):
    # The body is not JSON, but the signature is checked first: unsigned, not invalid.
    fake.mode = "bad_signature"
    fleet = make_client(fake)
    fake.mode = "bad_signature"
    assert error_of(fleet.status).code == "fleet_answer_unsigned"


def test_another_identity_with_a_good_signature_stops_all_work(fake):
    fake.mode = "other_identity"
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_identity_changed"
    assert error.detail == {"pinned": MACHINE, "answered": OTHER_MACHINE}
    hello_error = error_of(lambda: make_client(fake).hello("Laptop"))
    assert hello_error.code == "fleet_identity_changed"


# --- Signed but hostile content -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "call", "field"),
    [
        ("bad_identity", lambda c: c.hello("Laptop"), "machine"),
        ("not_json", lambda c: c.status(), "json"),
        ("nan", lambda c: c.status(), "not_finite"),
        ("duplicate_keys", lambda c: c.status(), "duplicate_key"),
        ("bad_cursor", lambda c: c.metrics(RUN, 0), "next"),
        ("wrong_status", None, "status"),
    ],
)
def test_hostile_content_is_invalid(fake, tmp_path, mode, call, field):
    fleet = make_client(fake)
    if mode in ("bad_cursor",):
        fleet.create_run(request_id="ab" * 16, name="x", controller_name="y", settings={}, data=HASHES)
        run_id = next(iter(fake.runs))
        call = lambda c: c.metrics(run_id, 0)  # noqa: E731
    if mode == "wrong_status":
        upload = fleet.announce_dataset(train=HASHES["train"], validation=HASHES["validation"], name="n",
                                        private=False, size=1, controller_name="y").upload
        (tmp_path / "e.zip").write_bytes(b"PK")
        call = lambda c: c.upload_dataset(upload, tmp_path / "e.zip")  # noqa: E731
    fake.mode = mode
    error = error_of(lambda: call(fleet))
    assert error.code == "fleet_answer_invalid"
    assert error.detail == {"field": field}


def test_a_hostile_run_id_never_reaches_a_path(fake):
    fleet = make_client(fake)
    fake.mode = "bad_run_id"
    error = error_of(lambda: fleet.create_run(request_id="cd" * 16, name="x", controller_name="y", settings={},
                                              data=HASHES))
    assert error.code == "fleet_answer_invalid" and error.detail == {"field": "run_id"}
    with pytest.raises(ValueError):
        fleet.run("../../x")
    with pytest.raises(ValueError):
        fleet.metrics("../../x", 0)


def test_a_signed_hello_saying_protocol_3_is_a_verified_mismatch(fake):
    fake.mode = "protocol_answer_3"
    error = error_of(lambda: make_client(fake, machine=None).hello("Laptop"))
    assert error.code == "fleet_protocol_mismatch"
    assert error.detail["verified"] is True and error.detail["machine_protocol"] == 3
    # A newer machine than this lab: this lab is the one to update.
    assert error.hint == "Update this lab (git pull, then restart it) and check again."


def _target_of(received: dict) -> list[str]:
    return [value for name, value in received["headers"] if name.lower() == protocol.H_TARGET]


def test_every_request_names_the_pinned_machine_and_only_an_adds_hello_names_none(fake):
    adding = make_client(fake, machine=None)
    adding.hello("Laptop")
    assert _target_of(fake.requests[-1]) == []
    # Once pinned by that hello, the same client names the machine in every request.
    adding.hello("Laptop")
    adding.status()
    pinned = make_client(fake)
    pinned.hello("Laptop")
    pinned.status()
    assert [_target_of(received) for received in fake.requests[1:]] == [[fake.machine]] * 4


def test_a_machine_with_another_identity_answering_a_bound_request_is_identity_changed(fake):
    # The address now leads to a machine holding the same key but with another identity:
    # it refuses the request signed for the pinned one, and signs its refusal itself.
    changed = []
    fleet = make_client(fake, machine=OTHER_MACHINE)
    fleet.identity_changed = changed.append
    error = error_of(fleet.status)
    assert error.code == "fleet_identity_changed"
    assert error.detail == {"pinned": OTHER_MACHINE, "answered": fake.machine}
    assert changed == [fake.machine]
    assert _target_of(fake.requests[-1]) == [OTHER_MACHINE]


@pytest.mark.parametrize(
    ("mode", "name"),
    [("long_strings", "L" * 80), ("bidi_strings", "Deskpotname"), ("script_strings", SCRIPT)],
)
def test_machine_text_is_cleaned_and_cut_and_kept_literal(fake, mode, name):
    fake.mode = mode
    hello = make_client(fake, machine=None).hello("Laptop")
    assert hello.name == name
    assert len(hello.operating_system) <= schemas.SYSTEM_LIMIT and len(hello.lab_version) <= schemas.VERSION_LIMIT
    assert BIDI not in hello.name and "\n" not in hello.name and "‮" not in hello.name


def test_endless_pages_are_one_page_per_call(fake):
    fleet = make_client(fake)
    fleet.create_run(request_id="ef" * 16, name="x", controller_name="y", settings={}, data=HASHES)
    run_id = next(iter(fake.runs))
    fake.mode = "endless_pages"
    after = 0
    for _ in range(3):
        page = fleet.metrics(run_id, after)
        assert page.more is True
        after = page.next
    # Each call is one exchange; the copy's caps that stop paging belong to the caller.
    assert sum(1 for r in fake.requests if r["path"].endswith("/metrics")) == 3


def test_a_signed_refusal_is_relayed_cleaned_and_labelled(fake):
    fleet = make_client(fake)
    error = error_of(lambda: fleet.run("ffffffffffff"))
    assert error.code == "fleet_refused"
    assert error.detail["machine_code"] == "fleet_not_yours"
    assert error.detail["machine_status"] == 404
    assert error.message == "The machine refused the request."


def test_a_signed_server_error_is_a_refusal_with_its_status(fake):
    fake.mode = "server_error"
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_refused" and error.detail["machine_status"] == 500
    assert error.detail["machine_code"] == "internal_error"


def test_client_reports_clock_difference_in_seconds(fake):
    fake.mode = "clock_ahead_400"
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_clock"
    assert 399 <= error.detail["difference_s"] <= 401
    assert "ahead of" in error.message and "set its clock" in error.hint.lower()


# --- Size and time ---------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["oversized", "oversized_undeclared"])
def test_oversized_answers_are_not_read_past_the_cap(fake, mode):
    fake.mode = mode
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_answer_too_large"
    assert error.detail == {"limit": client.ANSWER_CAPS["status"]}


def test_an_encoded_answer_is_refused_unread(fake, monkeypatch):
    read = []
    real = client._read

    def counting(response, cap, deadline):
        try:
            return real(response, cap, deadline)
        finally:
            read.append(response.num_bytes_downloaded)

    monkeypatch.setattr(client, "_read", counting)
    fake.mode = "gzip_bomb"
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_answer_invalid" and error.detail == {"field": "content_encoding"}
    assert read == [0]


def test_the_cap_counts_raw_bytes_never_decoded_ones():
    # Even through a transport that would decode, the cap and hash see raw bytes.
    import gzip

    bomb = gzip.compress(b"0" * (8 * 1024 * 1024))
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, content=bomb, headers={"content-encoding": "gzip", protocol.H_MACHINE: MACHINE}))
    fleet = FleetClient(Address("127.0.0.1", 18421), KEY, CONTROLLER, machine=MACHINE, own_port=OWN_PORT,
                        transport=transport)
    assert error_of(fleet.status).code == "fleet_answer_invalid"


@pytest.mark.parametrize("mode", ["slow_drip", "slow_headers"])
def test_a_dripping_machine_is_cut_off_at_the_total_deadline(fake, monkeypatch, mode):
    monkeypatch.setattr(client, "TOTAL_S", 1.0)
    fake.drip_s = 0.05  # every read gets a byte well inside the 10 s read timeout
    fake.mode = mode
    started = time.monotonic()
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_unreachable" and error.detail == {"reason": "timeout"}
    assert time.monotonic() - started < 2.0


def test_a_silent_machine_times_out_per_read(fake, monkeypatch):
    monkeypatch.setattr(client, "READ_S", 0.3)
    fake.mode = "silent"
    started = time.monotonic()
    error = error_of(make_client(fake).status)
    assert error.detail == {"reason": "timeout"}
    assert time.monotonic() - started < 2.0


def test_a_connection_closed_mid_answer_is_dropped(fake):
    fake.mode = "close_early"
    error = error_of(make_client(fake).status)
    assert error.code == "fleet_unreachable" and error.detail == {"reason": "dropped"}


def test_nobody_listening_is_refused():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    fleet = FleetClient(Address("127.0.0.1", port), KEY, CONTROLLER, machine=MACHINE, own_port=OWN_PORT)
    error = error_of(fleet.status)
    assert error.code == "fleet_unreachable" and error.detail == {"reason": "refused"}


def test_at_most_eight_exchanges_at_once(fake):
    fake.mode = "hold"
    results: list = []

    def call():
        try:
            results.append(make_client(fake).status())
        except FleetError as error:
            results.append(error)

    threads = [threading.Thread(target=call) for _ in range(client.MAX_CONCURRENT)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 10
    while fake.waiting < client.MAX_CONCURRENT and time.monotonic() < deadline:
        time.sleep(0.01)
    assert fake.waiting == client.MAX_CONCURRENT
    started = time.monotonic()
    busy = error_of(make_client(fake).status)
    assert busy.code == "fleet_busy_here" and busy.status == 503
    assert client.BUSY_WAIT_S - 0.1 <= time.monotonic() - started < client.BUSY_WAIT_S + 1
    assert fake.waiting == client.MAX_CONCURRENT
    fake.release.set()
    for thread in threads:
        thread.join(10)
    assert all(isinstance(result, schemas.Status) for result in results)
    fake.mode = "good"
    make_client(fake).status()  # every place was given back


def test_places_are_given_back_after_errors(fake):
    fake.mode = "bad_signature"
    for _ in range(client.MAX_CONCURRENT * 2):
        error_of(make_client(fake).status)
    fake.mode = "good"
    assert make_client(fake).status().queued == 0


def test_bodies_over_their_caps_are_not_sent(fake, tmp_path):
    fleet = make_client(fake)
    error = error_of(lambda: fleet.create_run(request_id="ab" * 16, name="x", controller_name="y",
                                              settings={"big": "x" * 70_000}, data=HASHES))
    assert error.code == "fleet_request_too_large" and error.status == 413
    error = error_of(lambda: fleet.put_tokeniser("3" * 64, HASHES["train"], HASHES["validation"],
                                                 b"x" * (client.MAX_TOKENISER_BYTES + 1)))
    assert error.code == "fleet_request_too_large"
    assert fake.requests == []


# --- Secrets -------------------------------------------------------------------------------------

ALL_MODES = [
    "good", "unsigned", "access_off_404", "not_a_lab_html", "protocol_1", "key_rejected", "unsigned_lies",
    "bad_signature", "replayed_answer", "body_changed", "other_identity", "missing_header", "duplicate_signature",
    "bad_identity", "bad_run_id", "not_json", "nan", "duplicate_keys", "long_strings", "bidi_strings",
    "script_strings", "endless_pages", "bad_cursor", "server_error", "protocol_answer_3", "clock_ahead_400",
    "oversized", "oversized_undeclared", "gzip_bomb", "close_early",
]


def test_key_never_in_error_text_or_repr(fake, caplog):
    caplog.set_level(logging.DEBUG)
    seen = []
    for mode in ALL_MODES:
        fake.mode = mode
        fleet = make_client(fake, machine=None)
        seen.append(repr(fleet))
        for call in (lambda: fleet.hello("Laptop"), lambda: make_client(fake).status()):
            try:
                seen.append(repr(call()))
            except FleetError as error:
                seen += [repr(error), str(error), json.dumps(error.as_body()), str(error.hint), repr(error.__cause__),
                         repr(error.__context__)]
    text = "\n".join(seen) + caplog.text
    assert KEY not in text and KEY[:16] not in text
    assert "001020304050607" not in text
    with pytest.raises(TypeError):
        import pickle

        pickle.dumps(make_client(fake))


def test_a_malformed_key_is_refused_without_showing_it(fake):
    for bad in ("", KEY.upper(), KEY[:63], KEY + "\n"):
        with pytest.raises(ValueError) as caught:
            make_client(fake, key=bad)
        assert KEY[:16] not in str(caught.value).lower()


# --- The strict readers ------------------------------------------------------------------------


def invalid_field(call) -> str:
    error = error_of(call)
    assert error.code == "fleet_answer_invalid"
    return error.detail["field"]


@pytest.mark.parametrize(
    "raw",
    [b'{"a": 1, "a": 2}', b'{"a": NaN}', b'{"a": Infinity}', b'{"a": -Infinity}', b'{"a": 1e999}',
     b'{"a": ' + b"1" * 50 + b"}", b"[" * 100_000 + b"]" * 100_000, b"\xff\xfe{}", b'{"a": "\xc3"}', b"", b"{} x"],
)
def test_load_json_refuses_what_a_machine_cannot_mean(raw):
    invalid_field(lambda: schemas.load_json(raw))


HELLO = {"machine": MACHINE, "name": "Pi", "protocol": 1, "lab_version": "0.1.0", "torch_version": "2.9.0",
         "operating_system": "Linux", "container": False, "devices": ["cpu"], "memory_bytes": 1, "free_disk_bytes": 1,
         "max_dataset_bytes": 1, "queue_room": 10, "kinds": ["gpt"], "time": 1}


@pytest.mark.parametrize(
    "changes",
    [
        {"memory_bytes": True},
        {"memory_bytes": -1},
        {"memory_bytes": 1.5},
        {"protocol": "1"},
        {"container": 1},
        {"devices": ["cpu"] * 17},
        {"devices": ["CUDA"]},
        {"devices": ["cuda:0/../x"]},
        {"kinds": ["gpt", "../x"]},
        {"machine": "A1" * 16},
        {"time": 10**13},
        {"queue_room": 10**6},
        {"extra": 1},
        {"name": 5},
    ],
)
def test_hello_reader_refuses_wrong_types_ranges_and_fields(changes):
    assert schemas.hello(HELLO).name == "Pi"
    invalid_field(lambda: schemas.hello({**HELLO, **changes}))


def test_hello_reader_refuses_a_missing_field():
    missing = dict(HELLO)
    del missing["kinds"]
    invalid_field(lambda: schemas.hello(missing))


def test_status_names_a_run_only_when_this_controller_sent_it():
    active = {"kind": "gpt", "status": "running", "step": 3, "total_steps": 200, "device": "cpu",
              "sent_by_you": False, "run_id": RUN}
    body = {"time": 1, "free_disk_bytes": 1, "memory_bytes": 1, "devices": ["cpu"], "queued": 0, "active": active}
    assert invalid_field(lambda: schemas.status(body)) == "active.run_id"
    body["active"] = {**active, "sent_by_you": True}
    assert schemas.status(body).active.run_id == RUN
    body["active"] = {**active, "status": "exploded"}
    invalid_field(lambda: schemas.status(body))


def test_have_must_answer_every_pair_asked():
    assert invalid_field(lambda: schemas.have({"pairs": [{"dataset": True, "tokeniser": False}]}, asked=2)) == "pairs"


def _report(**changes):
    base = {"run_id": RUN, "status": "finished", "step": 200, "total_steps": 200,
            "error": {"code": "run_failed", "message": "Out of ‮memory\n", "hint": None, "other": [1]},
            "losses": {"train_loss": 1.2, "val_loss": None},
            "hardware_summary": {"peak_rss_bytes": 10**9, "peak_gpu_bytes": None, "mean_tokens_per_s": 1000.5,
                                 "duration_s": 12.0, "device": "cpu"},
            "environment": {"version": 1, "lab_version": "0.1.0", "fleet_protocol": 1, "torch_version": "2.9.0",
                            "python_version": "3.13.1", "operating_system": "Linux", "machine": "pi",
                            "devices": ["cpu"], "threads": 2, "recorded_at": "2026-12-21T10:00:00+00:00",
                            "when": "admitted"},
            "trained_on": {"text_sha256": {"train": "1" * 64, "validation": "2" * 64}, "tokeniser_sha256": "3" * 64,
                           "dataset_private": False}}
    return {**base, **changes}


def test_run_report_reads_a_full_report_and_cleans_its_text():
    report = schemas.run_report(_report(), run_id=RUN)
    assert report.error.message == "Out of memory" and report.error.code == "run_failed"
    assert report.environment["threads"] == 2 and report.hardware_summary["mean_tokens_per_s"] == 1000.5


@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": "ffffffffffff"},
        {"run_id": "../../x"},
        {"status": "Finished"},
        {"step": -1},
        {"error": {"code": "Not A Code", "message": "x"}},
        {"losses": {"train_loss": "1.2"}},
        {"hardware_summary": {"peak_rss_bytes": -5, "peak_gpu_bytes": None, "mean_tokens_per_s": None,
                              "duration_s": None, "device": None}},
        {"environment": {"version": 1}},
        {"trained_on": {"text_sha256": {"train": "1" * 64}, "tokeniser_sha256": "3" * 64, "dataset_private": False}},
        {"trained_on": {"text_sha256": {"train": "../x", "validation": "2" * 64}, "tokeniser_sha256": "3" * 64,
                        "dataset_private": False}},
    ],
)
def test_run_report_refuses_what_does_not_fit(changes):
    invalid_field(lambda: schemas.run_report(_report(**changes), run_id=RUN))


def _page(rows, after=0, **changes):
    return {"rows": rows, "next": after + len(rows), "more": False, **changes}


def test_pages_keep_rows_checked_and_text_cleaned():
    rows = [
        {"type": "run.step", "run_id": RUN, "step": 1, "loss": 3.5, "step_duration_s": 0.01, "tokens_per_s": 100.0,
         "input_tokens": 256, "layer_grad_norms": {"blocks.0.attn": 0.5}},
        {"type": "run.eval", "run_id": RUN, "step": 1, "train_loss": 3.4, "val_loss": 3.6,
         "sample": "line one\nline ‮two\x1b[31m", "layers": [{"name": "wte", "weight_hist": {"counts": [1, 2]}}]},
    ]
    page = schemas.metrics_page(_page(rows, after=10), after=10, run_id=RUN)
    assert page.next == 12
    assert page.rows[1]["sample"] == "line one\nline two[31m"
    assert page.rows[0]["layer_grad_norms"] == {"blocks.0.attn": 0.5}
    spaced = {"type": "run.step", "step": 1, "layer_grad_norms": {"block 1": 0.5, "final layer norm": 0.25}}
    assert list(schemas.metrics_page(_page([spaced]), after=0, run_id=RUN).rows) == [spaced]


@pytest.mark.parametrize(
    "row",
    [
        {"type": "run.step", "run_id": "ffffffffffff", "step": 1},
        {"type": "step", "step": 1},
        {"type": "run.step"},
        {"type": "run.step", "step": -1},
        {"type": "run.step", "step": 1, "tokens_per_s": -1.0},
        {"type": "run.step", "step": 1, "loss": "3.5"},
        {"type": "run.step", "step": 1, "input_tokens": 2.5},
        {"type": "run.step", "step": 1, "../x": 1},
        # Spaces only as the lab writes them ("final layer norm"): never at an end or two
        # together, so a key cannot pass for another ("loss " for "loss").
        {"type": "run.step", "step": 1, "loss ": 1.0},
        {"type": "run.step", "step": 1, " loss": 1.0},
        {"type": "run.step", "step": 1, "layer_grad_norms": {"block  1": 0.5}},
        {"type": "run.step", "step": 1, "layer_grad_norms": {" ": 0.5}},
        {"type": "run.step", "step": 1, "layer_grad_norms": {"block\t1": 0.5}},
        {"type": "run.step", "step": 1, "layer_grad_norms": {"block\u00a01": 0.5}},
        {"type": "run.step", "step": 1, "__proto__": {"polluted": 1}},
        {"type": "run.step", "step": 1, "phases": {"constructor": {"prototype": 1}}},
        {"type": "run.step", "step": 1, "deep": [[[[[[[[[[1]]]]]]]]]]},
        {"type": "run.step", "step": 1, "many": list(range(5000))},
        "not an object",
    ],
)
def test_pages_refuse_rows_that_do_not_fit(row):
    invalid_field(lambda: schemas.metrics_page(_page([row]), after=0, run_id=RUN))


def test_hardware_pages_read_rows_as_the_lab_writes_them():
    # Shapes from hardware.HardwareSampler and training/timing.py: `session` is a hex
    # string there, not a count.
    hardware_row = {"type": "run.hardware", "run_id": RUN, "step": 12, "elapsed_s": 3.5, "session": "0123456789ab",
                    "t": 1766232000.25, "cpu_percent": None, "threads": 9, "torch_threads": 4, "logical_cores": 8,
                    "physical_cores": 4, "rss_bytes": 10**9, "system_free_bytes": 2 * 10**9,
                    "system_total_bytes": 8 * 10**9, "gpu": None, "disk_free_bytes": 10**11, "run_bytes": 10**6}
    phases_row = {"type": "run.phases", "run_id": RUN, "session": "0123456789abcdef0123456789abcdef", "start_step": 1,
                  "step": 12, "steps": 12, "seconds": {"data": 0.1, "forward": 0.5}, "elapsed_s": 3.5, "device": "cpu",
                  "location_name": None, "read_mode": "memory", "logical_bytes": 4096, "logical_mb_per_s": None}
    page = schemas.hardware_page(_page([hardware_row, phases_row]), after=0, run_id=RUN)
    assert [row["session"] for row in page.rows] == ["0123456789ab", "0123456789abcdef0123456789abcdef"]


def test_pages_are_bounded_and_their_cursor_exact():
    row = {"type": "run.hardware", "step": 1}
    invalid_field(lambda: schemas.hardware_page(_page([row] * 2001), after=0, run_id=RUN))
    assert invalid_field(lambda: schemas.hardware_page(_page([row], next=3), after=1, run_id=RUN)) == "next"
    assert invalid_field(lambda: schemas.hardware_page(
        _page([{"type": "run.step", "step": 1}]), after=0, run_id=RUN)) == "rows.type"
    assert invalid_field(lambda: schemas.hardware_page({**_page([row]), "extra": 1}, after=0, run_id=RUN)) == "page"


def test_ids_from_answers_fully_match_before_use():
    assert invalid_field(lambda: schemas.announced({"upload": "../../" + "a" * 26})) == "upload"
    assert invalid_field(lambda: schemas.announced({"dataset_id": "abc", "status": "ready"})) == "dataset_id"
    assert invalid_field(lambda: schemas.announced({"dataset_id": "a" * 12, "status": "building"})) == "status"
    assert invalid_field(lambda: schemas.upload_accepted({"dataset_id": "a" * 12 + "\n", "status": "building"}))
    assert invalid_field(lambda: schemas.tokeniser_received({"tokeniser_id": "A" * 12})) == "tokeniser_id"
    assert invalid_field(lambda: schemas.dataset_status(
        {"status": "ready", "error": None, "train": "x", "validation": None})) == "train"
    assert invalid_field(lambda: schemas.run_state({"run_id": "a" * 12, "status": "queued"}, run_id="b" * 12))
