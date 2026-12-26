"""The control lab's REAL client against a REAL machine (lab-166, task 8, step 0).

The task 3 security review found the fake machine more lenient than the real one, so
these tests drive `FleetClient` against an app made by `create_app` with fleet access
on, in process: the client's `transport=` is the Starlette test client's, so every
request passes through the machine's whole middleware stack (Host and origin checks,
the fleet middleware, the access check) exactly as over a socket. Nothing opens a port.

Each refusal a person can cause must reach the person as a distinct, true state.
"""

import time

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS
from modellab import access
from modellab.app import create_app
from modellab.fleet import peer_auth, peer_mount, schemas
from modellab.fleet.addresses import Address
from modellab.fleet.client import ANSWER_CAPS, FleetClient
from modellab.fleet.errors import FleetError
from modellab.fleet.protocol import PEER_PREFIX

CONTROLLER = "c0" * 16
OWN_PORT = 18372
LOOPBACK = Address("127.0.0.1", 18421)
LAN = Address("192.168.1.20", 18421)
HASHES = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}
_ENV = ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS",
        "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN")


@pytest.fixture
def env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    return monkeypatch


def _data(tmp_path, name="machine"):
    folder = tmp_path / name
    folder.mkdir(mode=0o700)
    return folder


@pytest.fixture
def machine(env, tmp_path):
    """A loopback lab with fleet access on."""
    env.setenv("MODELLAB_FLEET_PEER", "1")
    app = create_app(_data(tmp_path), allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        yield app, client


def _network_lab(env, tmp_path, *, fleet: bool):
    """Network mode with the access token on, reached from another computer at LAN."""
    root = tmp_path / "shared"
    root.mkdir()
    env.setenv("MODELLAB_NETWORK", "1")
    env.setenv("MODELLAB_ROOTS", str(root))
    env.setenv("MODELLAB_HOSTS", LAN.name)
    if fleet:
        env.setenv("MODELLAB_FLEET_PEER", "1")
    return create_app(tmp_path / "lab")


def fleet(client: TestClient, key: str, *, address: Address = LOOPBACK, machine: str | None = None) -> FleetClient:
    return FleetClient(address, key, CONTROLLER, machine=machine, own_port=OWN_PORT, transport=client._transport)


def refusal(call) -> FleetError:
    with pytest.raises(FleetError) as caught:
        call()
    return caught.value


# --- What works ------------------------------------------------------------------------


def test_hello_status_and_have_against_a_real_machine(machine):
    app, client = machine
    peer = app.state.fleet
    adding = fleet(client, peer.key)
    hello = adding.hello("Laptop")
    assert hello.machine == peer.machine and adding.machine == peer.machine
    assert hello.protocol == 2 and hello.kinds == ("gpt",)
    pinned = fleet(client, peer.key, machine=peer.machine)
    status = pinned.status()
    assert isinstance(status, schemas.Status) and status.queued == 0 and status.active is None
    assert pinned.have([HASHES]) == (schemas.Held(False, False),)


def test_hello_works_in_network_mode_with_the_token_on(env, tmp_path):
    app = _network_lab(env, tmp_path, fleet=True)
    with TestClient(app, client=("192.0.2.15", 32001)) as client:
        hello = fleet(client, app.state.fleet.key, address=LAN).hello("Laptop")
    assert hello.machine == app.state.fleet.machine


def test_system_names_this_machine_and_its_short_key_id_never_the_key(machine):
    app, client = machine
    answer = client.get("/api/system")
    peer = app.state.fleet
    assert answer.json()["fleet"] == {"peer": True, "machine": peer.machine, "short_key_id": peer.short_key_id}
    assert peer.key not in answer.text


# --- Each refusal a person can cause ------------------------------------------------------


def test_wrong_key_is_key_rejected(machine):
    _, client = machine
    error = refusal(lambda: fleet(client, "ab" * 32).hello("Laptop"))
    assert error.code == "fleet_key_rejected"


def test_fleet_access_off_on_loopback_is_access_off(env, tmp_path):
    app = create_app(_data(tmp_path), allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        error = refusal(lambda: fleet(client, "ab" * 32).hello("Laptop"))
    assert error.code == "fleet_access_off"
    assert "MODELLAB_FLEET_PEER" in error.hint or "fleet access on" in error.hint


def test_fleet_access_off_in_network_mode_with_the_token_is_access_off(env, tmp_path):
    """The access check answers first (unsigned 401 `access_required`): with fleet access
    on, a peer path never reaches it unverified, so that answer means fleet access is off."""
    app = _network_lab(env, tmp_path, fleet=False)
    with TestClient(app, client=("192.0.2.15", 32001)) as client:
        error = refusal(lambda: fleet(client, "ab" * 32, address=LAN).hello("Laptop"))
    assert error.code == "fleet_access_off"


def test_a_host_the_machine_does_not_allow_is_its_own_state(machine):
    app, client = machine
    key = app.state.fleet.key
    error = refusal(lambda: fleet(client, key, address=LAN).hello("Laptop"))
    assert error.code == "fleet_host_refused"
    assert error.status == 502
    assert "192.168.1.20" in error.message
    assert "MODELLAB_HOSTS" in error.hint
    assert error.detail == {"host": LAN.host}


def test_clock_too_far_out_names_the_difference(machine, monkeypatch):
    app, client = machine
    monkeypatch.setattr(peer_auth, "_now", lambda: int(time.time()) + 400)
    error = refusal(lambda: fleet(client, app.state.fleet.key).hello("Laptop"))
    assert error.code == "fleet_clock"
    assert 395 <= error.detail["difference_s"] <= 405


def test_protocol_mismatch_names_both_versions(machine, monkeypatch):
    app, client = machine
    monkeypatch.setattr(peer_auth, "FLEET_PROTOCOL", 1)  # a machine on the older version
    error = refusal(lambda: fleet(client, app.state.fleet.key).hello("Laptop"))
    assert error.code == "fleet_protocol_mismatch"
    assert error.detail == {"machine_protocol": 1, "lab_protocol": 2, "verified": False}
    assert error.hint == "Update the lab on that machine (git pull, then restart it) and check again."


def test_wrong_method_is_the_machines_signed_refusal(machine):
    """The client's methods never send one; if one were sent, the machine's signed answer
    is relayed as its own refusal, not mistaken for a key or access problem."""
    app, client = machine
    pinned = fleet(client, app.state.fleet.key, machine=app.state.fleet.machine)
    error = refusal(lambda: pinned._exchange("PUT", "status", body=b"", cap=ANSWER_CAPS["small"]))
    assert error.code == "fleet_refused"
    assert (error.detail["machine_status"], error.detail["machine_code"]) == (404, "not_found")


def test_every_refusal_is_distinct(env, tmp_path, monkeypatch):
    """One table: the code each refusal a person can cause reaches the page as."""
    env.setenv("MODELLAB_FLEET_PEER", "1")
    app = create_app(_data(tmp_path, "on"), allowed_hosts=TEST_HOSTS)
    codes = {}
    with TestClient(app) as client:
        key = app.state.fleet.key
        codes["wrong key"] = refusal(lambda: fleet(client, "ab" * 32).hello("Laptop")).code
        codes["host"] = refusal(lambda: fleet(client, key, address=LAN).hello("Laptop")).code
        with monkeypatch.context() as patch:
            patch.setattr(peer_auth, "_now", lambda: int(time.time()) + 400)
            codes["clock"] = refusal(lambda: fleet(client, key).hello("Laptop")).code
        with monkeypatch.context() as patch:
            patch.setattr(peer_auth, "FLEET_PROTOCOL", 1)
            codes["protocol"] = refusal(lambda: fleet(client, key).hello("Laptop")).code
    env.delenv("MODELLAB_FLEET_PEER")
    plain = create_app(_data(tmp_path, "plain"), allowed_hosts=TEST_HOSTS)
    with TestClient(plain) as client:
        codes["access off"] = refusal(lambda: fleet(client, "ab" * 32).hello("Laptop")).code
    assert codes == {"wrong key": "fleet_key_rejected", "host": "fleet_host_refused", "clock": "fleet_clock",
                     "protocol": "fleet_protocol_mismatch", "access off": "fleet_access_off"}
    assert len(set(codes.values())) == len(codes)


def test_no_client_operation_trips_the_machines_header_checks(machine, tmp_path):
    """Step 1 of the machine's checks (header syntax, counts, Content-Length, caps) is
    refused unsigned as `fleet_signature`, which the client shows as a refused key. The
    client never sends such a request: every operation reaches a signed answer (an
    operation a later task has not built yet is the machine's signed 404)."""
    app, client = machine
    pinned = fleet(client, app.state.fleet.key, machine=app.state.fleet.machine)
    export = tmp_path / "export.zip"
    export.write_bytes(b"PK" + bytes(range(256)) * 4)
    run = "0a1b2c3d4e5f"
    calls = [
        ("POST", "datasets", lambda: pinned.announce_dataset(
            train=HASHES["train"], validation=HASHES["validation"], name="Sample", private=False, size=10,
            controller_name="Laptop")),
        ("PUT", "datasets/" + "0" * 32, lambda: pinned.upload_dataset("0" * 32, export)),
        ("GET", "datasets/" + run, lambda: pinned.dataset_status(run)),
        ("PUT", "tokenisers", lambda: pinned.put_tokeniser(HASHES["tokeniser"], HASHES["train"], HASHES["validation"],
                                                           b"{}")),
        ("POST", "runs", lambda: pinned.create_run(request_id="1" * 32, name="Run", controller_name="Laptop",
                                                   settings={}, data=HASHES)),
        ("GET", f"runs/{run}", lambda: pinned.run(run)),
        ("GET", f"runs/{run}/metrics", lambda: pinned.metrics(run, 0)),
        ("GET", f"runs/{run}/hardware", lambda: pinned.hardware(run, 0)),
        ("POST", f"runs/{run}/stop", lambda: pinned.stop(run)),
    ]
    declared = peer_mount.operations()
    for method, path, call in calls:
        try:
            call()
        except FleetError as error:
            # A body sent to an operation this checkout's machine does not declare yet
            # (tasks 5 and 6) is over that path's cap of 0 bytes: the unsigned 413.
            undeclared = not any(operation.matches(method, PEER_PREFIX + path) for operation in declared)
            if undeclared and error.code == "fleet_not_a_lab" and error.detail == {"status": 413}:
                continue
            assert error.code in {"fleet_refused", "fleet_answer_invalid"}, (path, error.code)
