"""The control lab's registry of machines: add, list, check, remove (lab-166, task 8).

The control lab is an in-process app (`conftest.lab`, loopback, fleet access off). The
machine is the fake machine on 127.0.0.1 (`fleet_fake_peer.FakeMachine`, as strict as
the real one, `test_fleet_fake_parity.py`) or, where named, a real app with fleet
access on joined in process through `controller_routes._client`. The control lab's own
port is the test client's, 80, which no fake listens on.
"""

import json
import logging
import os
import stat
import threading
import time

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS, running_lab
from fleet_fake_peer import KEY, MACHINE, OTHER_MACHINE, FakeMachine
from modellab import access
from modellab.app import create_app
from modellab.fleet import client as client_module
from modellab.fleet import controller_routes, machines, protocol, schemas
from modellab.fleet.addresses import Address
from modellab.fleet.client import FleetClient
from modellab.fleet.errors import FleetError
from modellab.fleet.identity import KEY_FILE, MACHINE_FILE
from modellab.hosts import PAGE_HEADER

PAGE = {PAGE_HEADER: "1"}
PHRASE = "DELETE MODEL LAB DATA"


@pytest.fixture
def fake():
    with FakeMachine() as machine:
        yield machine


@pytest.fixture
def events(lab):
    seen = []
    lab.app.state.bus.listen(seen.append)
    return seen


def add(lab, fake, *, name="Desk", key=KEY, address=None, **headers):
    body = {"name": name, "address": address or fake.address.text, "key": key}
    return lab.client.post("/api/fleet/machines", json=body, headers={"X-Modellab-Page": "1", **(headers or {})})


def code(response) -> str:
    return response.json()["error"]["code"]


def fleet_dir(lab):
    return lab.data_dir / "fleet"


# --- Adding ------------------------------------------------------------------------------


def test_add_stores_identity_and_key_separately(lab, fake):
    response = add(lab, fake)
    assert response.status_code == 200, response.text
    record = fleet_dir(lab) / "machines" / f"{MACHINE}.json"
    key_file = fleet_dir(lab) / "keys" / f"{MACHINE}.key"
    assert key_file.read_text() == KEY + "\n"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(record.stat().st_mode) == 0o600
    for folder in (fleet_dir(lab), fleet_dir(lab) / "machines", fleet_dir(lab) / "keys"):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    stored = json.loads(record.read_text())
    assert KEY not in record.read_text()
    assert stored["machine"] == MACHINE and stored["address"] == fake.address.text
    assert stored["short_key_id"] == protocol.short_key_id(KEY)
    assert [request["path"] for request in fake.requests] == [protocol.PEER_PREFIX + "hello"]


def test_add_answers_without_the_key(lab, fake):
    response = add(lab, fake)
    assert KEY not in response.text
    shown = response.json()
    assert shown["machine"] == MACHINE and shown["name"] == "Desk"
    assert shown["short_key_id"] == protocol.short_key_id(KEY) and shown["protocol"] == 1
    assert shown["reported"]["operating_system"] == "Linux" and shown["last_state"] == "reachable"
    assert "key" not in shown


def test_no_fleet_file_is_made_at_start_or_by_listing(lab):
    assert lab.client.get("/api/fleet/machines").json() == []
    assert lab.client.get("/api/system").json()["fleet"] == {"peer": False, "machine": None, "short_key_id": None}
    assert not (lab.data_dir / MACHINE_FILE).exists() and not fleet_dir(lab).exists()


def test_add_makes_the_control_labs_identity_once(lab, fake):
    assert add(lab, fake).status_code == 200
    identity = (lab.data_dir / MACHINE_FILE).read_text().strip()
    assert protocol.IDENTITY.fullmatch(identity)
    assert lab.client.get("/api/system").json()["fleet"]["machine"] == identity
    with FakeMachine(machine=OTHER_MACHINE) as other:
        assert add(lab, other, name="Pi").status_code == 200
        controllers = {dict(request["headers"])[protocol.H_CONTROLLER] for request in fake.requests + other.requests}
    assert controllers == {identity}
    assert (lab.data_dir / MACHINE_FILE).read_text().strip() == identity
    assert not (lab.data_dir / KEY_FILE).exists()


def test_adding_the_same_identity_twice_is_refused(lab, fake):
    assert add(lab, fake).status_code == 200
    with FakeMachine() as same:  # the same identity at another address
        refused = add(lab, same, name="Again")
    assert (refused.status_code, code(refused)) == (409, "fleet_machine_known")
    assert "Desk" in refused.json()["error"]["message"]
    assert len(lab.client.get("/api/fleet/machines").json()) == 1


def test_the_same_address_twice_is_refused_before_connecting(lab, fake):
    assert add(lab, fake).status_code == 200
    asked = len(fake.requests)
    refused = add(lab, fake, name="Again")
    assert (refused.status_code, code(refused)) == (409, "fleet_address_taken")
    assert len(fake.requests) == asked


def test_add_refuses_refused_addresses_before_connecting(lab, fake):
    for address, expected in (("http://169.254.169.254:80", "fleet_address_refused"),
                              ("http://127.0.0.1:80", "fleet_address_refused"),  # this lab's own port
                              ("https://192.168.1.20:8321", "fleet_address"),
                              ("http://192.168.1.20:8321/api", "fleet_address")):
        refused = add(lab, fake, address=address)
        assert (refused.status_code, code(refused)) == (400, expected), address
        assert "problem" in refused.json()["error"] or "rule" in refused.json()["error"]
    assert fake.requests == []
    assert not fleet_dir(lab).exists()


def test_a_key_that_is_not_a_key_is_refused_without_repeating_it(lab, fake):
    for key in ("not-a-key-at-all", "AB" * 32, "ab" * 31, "ab" * 33):
        refused = add(lab, fake, key=key)
        assert (refused.status_code, code(refused)) == (422, "fleet_key_format")
        assert key not in refused.text
    secret = "cd" * 32
    for body in ({"name": "Desk", "address": fake.address.text, "key": secret, "extra": 1},
                 {"name": 5, "address": fake.address.text, "key": secret},
                 {"name": "Desk", "address": fake.address.text, "key": [secret]}):
        refused = lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=body)
        assert (refused.status_code, code(refused)) == (422, "invalid_request")
        assert secret not in refused.text
    assert fake.requests == []


def test_a_key_copied_with_its_newline_is_accepted(lab, fake):
    assert add(lab, fake, key=KEY + "\n").status_code == 200


def test_names_are_cleaned_and_cut(lab, fake):
    response = add(lab, fake, name="‮Desk\n" + "x" * 200)
    shown = response.json()
    assert shown["name"].startswith("Desk") and len(shown["name"]) <= 80 and "‮" not in shown["name"]
    for name in ("", "   ", "‮​"):
        refused = add(lab, fake, name=name)
        assert (refused.status_code, code(refused)) == (422, "fleet_name_needed")


def test_names_a_machine_reports_are_cleaned(lab, fake):
    fake.mode = "bidi_strings"
    shown = add(lab, fake).json()
    assert "‮" not in shown["reported"]["name"] and "\n" not in shown["reported"]["name"]


def test_the_number_of_machines_is_limited_before_connecting(lab, fake, monkeypatch):
    monkeypatch.setattr(machines, "MAX_MACHINES", 1)
    assert add(lab, fake).status_code == 200
    with FakeMachine(machine=OTHER_MACHINE) as other:
        refused = add(lab, other, name="Pi")
        assert (refused.status_code, code(refused)) == (409, "fleet_too_many_machines")
        assert other.requests == []


def test_every_refusal_of_the_machine_reaches_the_page_with_its_detail(lab, fake):
    for mode, expected, status in (("key_rejected", "fleet_key_rejected", 502),
                                   ("access_off_404", "fleet_access_off", 502),
                                   ("not_a_lab_html", "fleet_not_a_lab", 502),
                                   ("protocol_2", "fleet_protocol_mismatch", 409),
                                   ("clock_ahead_400", "fleet_clock", 409),
                                   ("bad_identity", "fleet_answer_invalid", 502)):
        fake.mode = mode
        refused = add(lab, fake)
        assert (refused.status_code, code(refused)) == (status, expected), mode
        assert KEY not in refused.text
    clock = None
    fake.mode = "clock_ahead_400"
    clock = add(lab, fake).json()["error"]
    assert 395 <= clock["difference_s"] <= 405
    assert lab.client.get("/api/fleet/machines").json() == []


def test_a_silent_machine_is_given_up_within_the_deadline(lab, fake, monkeypatch):
    monkeypatch.setattr(client_module, "TOTAL_S", 1.0)
    fake.mode = "silent"
    started = time.monotonic()
    refused = add(lab, fake)
    assert time.monotonic() - started < 5
    assert (refused.status_code, code(refused)) == (502, "fleet_unreachable")
    assert refused.json()["error"]["reason"] == "timeout"
    assert lab.client.get("/api/fleet/machines").json() == []


# --- Against a real machine --------------------------------------------------------------


@pytest.fixture
def real_machine(tmp_path, monkeypatch):
    """A real lab with fleet access on, reached by the control lab in process."""
    for name in ("MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS", "MODELLAB_HOSTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "machine"
    data.mkdir(mode=0o700)
    app = create_app(data, allowed_hosts=TEST_HOSTS)
    monkeypatch.delenv("MODELLAB_FLEET_PEER")
    with TestClient(app) as machine_client:
        def joined(address, key, controller, *, machine, own_port):
            return FleetClient(address, key, controller, machine=machine, own_port=own_port,
                               transport=machine_client._transport)

        monkeypatch.setattr(controller_routes, "_client", joined)
        yield app


def test_add_and_check_a_real_machine(lab, real_machine):
    peer = real_machine.state.fleet
    added = lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json={"name": "Desk", "address": "http://127.0.0.1:18421",
                                                          "key": peer.key})
    assert added.status_code == 200, added.text
    assert added.json()["machine"] == peer.machine
    checked = lab.client.get(f"/api/fleet/machines/{peer.machine}/check", headers=PAGE)
    assert checked.status_code == 200
    answer = checked.json()
    assert answer["state"] == "reachable" and answer["detail"] is None
    assert answer["status"]["queued"] == 0 and answer["status"]["active"] is None
    assert answer["machine"]["last_status"]["heard_at"] == answer["checked_at"]


def test_adding_this_lab_itself_is_refused(tmp_path, monkeypatch):
    """A lab that is also a machine, reached at an address that is not its own port (a
    tunnel back to itself): its own identity answers, and it is refused."""
    for name in ("MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS", "MODELLAB_HOSTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "both"
    data.mkdir(mode=0o700)
    app = create_app(data, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as both:
        monkeypatch.setattr(controller_routes, "_client", lambda address, key, controller, *, machine, own_port:
                            FleetClient(address, key, controller, machine=machine, own_port=own_port,
                                        transport=both._transport))
        refused = both.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json={"name": "Me", "address": "http://127.0.0.1:18421",
                                                         "key": app.state.fleet.key})
        assert (refused.status_code, code(refused)) == (400, "fleet_own_lab")
        assert both.get("/api/fleet/machines").json() == []


# --- Listing and checking ------------------------------------------------------------------


def test_list_makes_no_outbound_request(lab, fake):
    add(lab, fake)
    asked = len(fake.requests)
    listed = lab.client.get("/api/fleet/machines").json()
    assert [shown["machine"] for shown in listed] == [MACHINE]
    assert len(fake.requests) == asked


def test_check_needs_the_labs_own_page(lab, fake):
    add(lab, fake)
    asked = len(fake.requests)
    refused = lab.client.get(f"/api/fleet/machines/{MACHINE}/check")
    assert (refused.status_code, code(refused)) == (403, "page_request_required")
    assert len(fake.requests) == asked
    checked = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE)
    assert checked.json()["state"] == "reachable"
    assert [request["path"] for request in fake.requests[asked:]] == [protocol.PEER_PREFIX + "hello",
                                                                       protocol.PEER_PREFIX + "status"]


def test_cross_site_add_and_check_are_refused(lab, fake):
    refused = add(lab, fake, **{"Sec-Fetch-Site": "cross-site"})
    assert (refused.status_code, code(refused)) == (403, "cross_site_request")
    assert fake.requests == []
    assert not fleet_dir(lab).exists() and not (lab.data_dir / MACHINE_FILE).exists()
    add(lab, fake)
    asked = len(fake.requests)
    for headers in ({"Sec-Fetch-Site": "cross-site", **PAGE}, {"Origin": "https://evil.example", **PAGE}):
        refused = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=headers)
        assert refused.status_code == 403
    assert len(fake.requests) == asked


def test_machine_path_parameter_must_be_hex(lab, fake):
    add(lab, fake)
    for bad in ("..", "%2e%2e", "A" * 32, "a" * 31, "a" * 33, MACHINE.upper(), OTHER_MACHINE):
        response = lab.client.get(f"/api/fleet/machines/{bad}/check", headers=PAGE)
        assert response.status_code == 404, bad
        response = lab.client.get(f"/api/deletions/fleet-machine/{bad}")
        assert response.status_code == 404, bad


def test_a_check_keeps_the_last_state_with_its_time(lab, fake, monkeypatch):
    clock = [1_800_000_000]
    monkeypatch.setattr(controller_routes, "_now", lambda: clock[0])
    add(lab, fake)
    clock[0] += 60
    reachable = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).json()
    assert reachable["checked_at"] == clock[0] and reachable["machine"]["last_heard_at"] == clock[0]
    heard = clock[0]
    clock[0] += 60
    fake.mode = "access_off_404"
    off = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).json()
    assert off["state"] == "fleet_access_off" and off["status"] is None
    shown = off["machine"]
    assert shown["last_state"] == "fleet_access_off" and shown["last_checked_at"] == clock[0]
    assert shown["last_heard_at"] == heard and shown["last_status"]["heard_at"] == heard
    assert lab.client.get("/api/fleet/machines").json()[0] == shown


def test_changed_identity_stops_sending(lab, fake):
    add(lab, fake)
    fake.mode = "other_identity"
    changed = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).json()
    assert changed["state"] == "fleet_identity_changed"
    assert changed["detail"]["pinned"] == MACHINE and changed["detail"]["answered"] == OTHER_MACHINE
    assert changed["machine"]["identity_changed"]["answered"] == OTHER_MACHINE
    # Never re-pinned, and nothing is sent again, even if the first machine answers again.
    fake.mode = "good"
    asked = len(fake.requests)
    again = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).json()
    assert again["state"] == "fleet_identity_changed"
    assert len(fake.requests) == asked
    with pytest.raises(FleetError) as refused:
        machines.client(lab.data_dir, MACHINE, controller="c0" * 16, own_port=80)
    assert refused.value.code == "fleet_identity_changed"
    assert machines.get(lab.data_dir, MACHINE)["machine"] == MACHINE
    # Adding it again needs the old one removed first.
    refused = add(lab, fake, name="Again")
    assert code(refused) == "fleet_address_taken"


def test_a_pinned_client_uses_the_stored_key_and_identity(lab, fake):
    add(lab, fake)
    client = machines.client(lab.data_dir, MACHINE, controller="c0" * 16, own_port=80)
    assert client.machine == MACHINE and client.short_key_id == protocol.short_key_id(KEY)
    assert KEY not in repr(client)
    assert client.status().queued == 0


# --- Keys at rest ----------------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["mode", "link", "text", "upper", "missing", "hard_link", "folder_mode"])
def test_a_key_file_not_as_made_is_refused_and_not_repaired(lab, fake, damage, tmp_path):
    add(lab, fake)
    key_file = fleet_dir(lab) / "keys" / f"{MACHINE}.key"
    if damage == "mode":
        key_file.chmod(0o644)
    elif damage == "link":
        outside = tmp_path / "outside.key"
        outside.write_text(KEY + "\n")
        outside.chmod(0o600)
        key_file.unlink()
        key_file.symlink_to(outside)
    elif damage == "text":
        key_file.write_text("x" * 64 + "\n")
    elif damage == "upper":
        key_file.write_text(KEY.upper() + "\n")
    elif damage == "missing":
        key_file.unlink()
    elif damage == "hard_link":
        os.link(key_file, tmp_path / "second-name")
    elif damage == "folder_mode":
        (fleet_dir(lab) / "keys").chmod(0o777)
    before = sorted((path.name, path.lstat().st_mode) for path in (fleet_dir(lab) / "keys").iterdir())
    asked = len(fake.requests)
    refused = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE)
    assert (refused.status_code, code(refused)) == (409, "unsafe_fleet_store")
    assert len(fake.requests) == asked
    assert sorted((path.name, path.lstat().st_mode) for path in (fleet_dir(lab) / "keys").iterdir()) == before
    (fleet_dir(lab) / "keys").chmod(0o700)


def test_a_linked_fleet_folder_is_refused(lab, fake, tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir(mode=0o700)
    (lab.data_dir / "fleet").symlink_to(outside, target_is_directory=True)
    refused = add(lab, fake)
    assert (refused.status_code, code(refused)) == (409, "unsafe_fleet_store")
    assert list(outside.iterdir()) == []


def test_two_adds_at_once_leave_one_machine(lab, fake):
    with FakeMachine() as same:
        barrier = threading.Barrier(2)
        answers = []

        def adding(target, name):
            barrier.wait()
            answers.append(add(lab, target, name=name))

        threads = [threading.Thread(target=adding, args=(target, name)) for target, name in ((fake, "A"), (same, "B"))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert sorted(answer.status_code for answer in answers) == [200, 409]
    assert sorted(path.name for path in (fleet_dir(lab) / "machines").iterdir()) == [f"{MACHINE}.json"]
    assert sorted(path.name for path in (fleet_dir(lab) / "keys").iterdir()) == [f"{MACHINE}.key"]


def test_many_adds_at_once_each_stored_whole(lab):
    hello = schemas.hello({"machine": "0" * 32, "name": "M", "protocol": 1, "lab_version": "1", "torch_version": "2",
                           "operating_system": "Linux", "container": False, "devices": ["cpu"], "memory_bytes": 1,
                           "free_disk_bytes": 1, "max_dataset_bytes": 1, "queue_room": 1, "kinds": ["gpt"],
                           "time": 1})
    barrier = threading.Barrier(8)
    errors = []

    def adding(number):
        machine = f"{number:032x}"
        barrier.wait()
        try:
            machines.add(lab.data_dir, name=f"M{number}", address=Address("192.168.1.20", 9000 + number),
                         key=f"{number:064x}", hello=schemas.Hello(**{**hello.__dict__, "machine": machine}),
                         now=number)
        except Exception as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=adding, args=(number,)) for number in range(1, 9)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    listed = machines.list_machines(lab.data_dir)
    assert len(listed) == 8
    for shown in listed:
        number = int(shown["machine"], 16)
        assert machines.key(lab.data_dir, shown["machine"]) == f"{number:064x}"


def test_an_add_cut_short_after_its_key_leaves_nothing_listed_and_can_be_redone(lab, fake, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(machines, "_write_record", fail)
    refused = add(lab, fake)
    assert (refused.status_code, code(refused)) == (409, "unsafe_fleet_store")
    assert lab.client.get("/api/fleet/machines").json() == []
    assert list((fleet_dir(lab) / "keys").iterdir()) == []
    monkeypatch.undo()
    assert add(lab, fake).status_code == 200


# --- Removing ------------------------------------------------------------------------------


def test_remove_previews_then_deletes_both_files(lab, fake):
    add(lab, fake)
    preview = lab.client.get(f"/api/deletions/fleet-machine/{MACHINE}")
    assert preview.status_code == 200, preview.text
    listing = preview.json()
    assert KEY not in preview.text
    assert sorted(item["path"] for item in listing["items"]) == [f"fleet/keys/{MACHINE}.key",
                                                                  f"fleet/machines/{MACHINE}.json"]
    assert listing["noun"] == "machine" and not listing["blocked"]
    asked = len(fake.requests)
    done = lab.client.post(f"/api/deletions/fleet-machine/{MACHINE}", json={"token": listing["token"]})
    assert done.status_code == 200, done.text
    assert KEY not in done.text
    assert lab.client.get("/api/fleet/machines").json() == []
    assert list((fleet_dir(lab) / "keys").iterdir()) == [] and list((fleet_dir(lab) / "machines").iterdir()) == []
    assert len(fake.requests) == asked  # removing tells the machine nothing
    assert add(lab, fake).status_code == 200


def test_a_removal_after_an_add_changed_the_listing_is_stale(lab, fake):
    add(lab, fake)
    listing = lab.client.get(f"/api/deletions/fleet-machine/{MACHINE}").json()
    lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE)  # rewrites the record
    stale = lab.client.post(f"/api/deletions/fleet-machine/{MACHINE}", json={"token": listing["token"]})
    assert (stale.status_code, code(stale)) == (409, "deletion_preview_stale")
    assert len(lab.client.get("/api/fleet/machines").json()) == 1


def test_a_check_finishing_after_a_removal_does_not_bring_it_back(lab, fake):
    add(lab, fake)
    listing = lab.client.get(f"/api/deletions/fleet-machine/{MACHINE}").json()
    assert lab.client.post(f"/api/deletions/fleet-machine/{MACHINE}", json={"token": listing["token"]}).status_code == 200
    assert machines.remember(lab.data_dir, MACHINE, now=1, state="reachable") is None
    assert lab.client.get("/api/fleet/machines").json() == []


def test_delete_lab_data_removes_fleet_folder_and_keeps_identity_files(lab, fake):
    add(lab, fake)
    (lab.data_dir / KEY_FILE).write_text("ab" * 32 + "\n")  # as if this lab were also a machine
    (lab.data_dir / KEY_FILE).chmod(0o600)
    identity = (lab.data_dir / MACHINE_FILE).read_text()
    preview = lab.client.get("/api/settings/reset-preview").json()
    assert any(entry["path"] == "fleet" and "Machines added to this lab with their keys" in entry["label"]
               for entry in preview["entries"])
    done = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": preview["token"]})
    assert done.status_code == 200, done.text
    assert not fleet_dir(lab).exists()
    assert (lab.data_dir / MACHINE_FILE).read_text() == identity
    assert (lab.data_dir / KEY_FILE).read_text() == "ab" * 32 + "\n"
    assert lab.client.get("/api/fleet/machines").json() == []


# --- The key goes nowhere ----------------------------------------------------------------------


def test_key_absent_from_every_response_event_and_log(lab, fake, events, caplog):
    caplog.set_level(logging.DEBUG)
    bodies = [add(lab, fake).text, lab.client.get("/api/fleet/machines").text,
              lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).text,
              lab.client.get("/api/system").text, lab.client.get("/api/storage").text,
              lab.client.get("/api/settings/reset-preview").text]
    fake.mode = "key_rejected"
    bodies.append(lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).text)
    preview = lab.client.get(f"/api/deletions/fleet-machine/{MACHINE}")
    bodies += [preview.text, lab.client.post(f"/api/deletions/fleet-machine/{MACHINE}",
                                             json={"token": preview.json()["token"]}).text]
    for body in bodies:
        assert KEY not in body
    assert KEY not in json.dumps(events)
    assert KEY not in caplog.text
    storage = json.loads(bodies[4])
    assert any(row["id"] == "fleet" and row["name"].startswith("Machines added to this lab") for row in storage["rest"])


def test_with_fleet_access_off_and_no_machine_nothing_changes(lab):
    """No fleet folder, no identity; every listed route answers as an empty registry."""
    assert lab.client.get("/api/fleet/machines").json() == []
    assert lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).status_code == 404
    assert lab.client.get(f"/api/deletions/fleet-machine/{MACHINE}").status_code == 404
    assert not fleet_dir(lab).exists() and not (lab.data_dir / MACHINE_FILE).exists()


def test_in_network_mode_the_registry_needs_the_access_token(tmp_path, monkeypatch, fake):
    root = tmp_path / "shared"
    root.mkdir()
    for name in ("MODELLAB_FLEET_PEER", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_REQUIRE_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_ROOTS", str(root))
    monkeypatch.setenv("MODELLAB_HOSTS", "lab.test")
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    app = create_app(tmp_path / "control")
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as remote:
        body = {"name": "Desk", "address": fake.address.text, "key": KEY}
        refused = remote.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=body)
        assert (refused.status_code, code(refused)) == (401, "access_required")
        assert remote.get("/api/fleet/machines").status_code == 401
        assert fake.requests == []
        token = app.state.access.token.decode()
        allowed = remote.post("/api/fleet/machines", json=body, headers={"X-Modellab-Page": "1", "Authorization": f"Bearer {token}"})
        assert allowed.status_code == 200, allowed.text


def test_a_fresh_lab_on_a_copied_folder_reads_the_same_registry(lab, fake, tmp_path):
    """The design's note for copies: a copied data folder carries this registry, its keys
    and this lab's identity, so the copy can act as the same control lab (the guide says
    to delete `fleet-machine-id` and the fleet folder on a copy)."""
    add(lab, fake)
    with running_lab(lab.data_dir) as second:
        assert [shown["machine"] for shown in second.client.get("/api/fleet/machines").json()] == [MACHINE]
