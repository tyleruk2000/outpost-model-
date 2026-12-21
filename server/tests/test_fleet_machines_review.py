"""Security review of the control lab's registry of machines (lab-166, task 8).

Each test pins a property the review found missing or weak, or proves one the builder's
tests did not reach: the add body must be JSON (as the lab's other hand-read bodies
are), a data folder that other users can write to is named as the problem, an address
already added is recognised however it is spelt, an unsigned `bad_host` is reported as
what the address answered, and no answer of the lab, on any route, carries a key.
"""

import json
import os

import pytest

from fleet_fake_peer import KEY, MACHINE, FakeMachine
from modellab.fleet import machines
from modellab.fleet.addresses import Address
from modellab.fleet.client import FleetClient
from modellab.fleet.errors import FleetError
from modellab.hosts import PAGE_HEADER

PAGE = {PAGE_HEADER: "1"}


@pytest.fixture
def fake():
    with FakeMachine() as machine:
        yield machine


def _body(fake, key=KEY) -> dict:
    return {"name": "Desk", "address": fake.address.text, "key": key}


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded",
                                          "multipart/form-data; boundary=x", None])
def test_an_add_that_is_not_sent_as_json_is_refused_before_connecting(lab, fake, content_type):
    """A form on another page can send `text/plain` with no preflight: a body crafted to
    be JSON would otherwise add a machine of that page's choosing if a browser left out
    `Origin` and `Sec-Fetch-Site`. The lab's own page sends `application/json`."""
    headers = {} if content_type is None else {"Content-Type": content_type}
    answer = lab.client.post("/api/fleet/machines", content=json.dumps(_body(fake)).encode(), headers={"X-Modellab-Page": "1", **(headers or {})})
    assert (answer.status_code, answer.json()["error"]["code"]) == (415, "json_required")
    assert fake.requests == []
    assert KEY not in answer.text
    assert not (lab.data_dir / "fleet").exists()


def test_json_with_a_charset_is_accepted(lab, fake):
    answer = lab.client.post("/api/fleet/machines", content=json.dumps(_body(fake)).encode(),
                             headers={"X-Modellab-Page": "1", "Content-Type": "application/json; charset=utf-8"})
    assert answer.status_code == 200, answer.text


def test_a_data_folder_others_can_write_to_is_named_as_the_problem(lab, fake):
    """Ubuntu's usual umask 002 makes the data folder group-writable; the lab must say
    that the data folder itself is what to fix, not only the fleet folder."""
    os.chmod(lab.data_dir, 0o775)
    answer = lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=_body(fake))
    assert (answer.status_code, answer.json()["error"]["code"]) == (409, "unsafe_fleet_store")
    assert "data folder" in answer.json()["error"]["hint"]
    assert "chmod" in answer.json()["error"]["hint"]
    assert fake.requests == []


def test_folders_are_made_private_under_umask_002(lab, fake):
    previous = os.umask(0o002)
    try:
        assert lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=_body(fake)).status_code == 200
    finally:
        os.umask(previous)
    fleet = lab.data_dir / "fleet"
    for folder in (fleet, fleet / "machines", fleet / "keys"):
        assert folder.stat().st_mode & 0o777 == 0o700
    assert (fleet / "keys" / f"{MACHINE}.key").stat().st_mode & 0o777 == 0o600
    assert (fleet / "machines" / f"{MACHINE}.json").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("stored, typed", [
    ("fd00::1", "fd00:0:0::1"),
    ("fd00::1", "fd00:0000::0001"),
    ("::ffff:7f00:1", "::ffff:127.0.0.1"),
])
def test_an_address_already_added_is_recognised_in_another_spelling(lab, stored, typed):
    record = {"machine": "a" * 32, "address": Address(stored, 8321).text, "name": "Desk", "version": 1}
    with pytest.raises(Exception) as refused:
        machines._refuse_add([record], Address(typed, 8321))
    assert getattr(refused.value, "code", None) == "fleet_address_taken"


def test_a_different_port_is_a_different_address(lab):
    record = {"machine": "a" * 32, "address": Address("fd00::1", 8321).text, "name": "Desk", "version": 1}
    machines._refuse_add([record], Address("fd00::1", 8322))


def test_an_unsigned_bad_host_is_reported_as_what_the_address_answered():
    """Anything at the address can send `400 {"error": {"code": "bad_host"}}` unsigned:
    the words say what it answered, not that a lab is there, and the host is the typed one."""
    from modellab.fleet import client as client_module

    error = client_module._unsigned(400, json.dumps({"error": {"code": "bad_host"}}).encode(), "desk.local:8321")
    assert error.code == "fleet_host_refused"
    assert error.detail == {"host": "desk.local:8321"}
    assert error.message.startswith("The address answered")
    assert "not signed" in error.message


# --- The key goes nowhere: every route, after an add, a check and every failed add ------------------


def _every_get_path(app) -> list[str]:
    """Every GET route under /api without a path parameter, but the event stream (which
    never ends; the events are checked by `test_fleet_machines`)."""
    paths, routes = set(), list(app.routes)
    while routes:
        route = routes.pop()
        if hasattr(route, "original_router"):
            routes.extend(route.original_router.routes)
            continue
        path = getattr(route, "path", "")
        if "GET" in (getattr(route, "methods", None) or set()) and path.startswith("/api/") and "{" not in path \
                and path != "/api/events":
            paths.add(path)
    return sorted(paths)


def test_no_get_route_answers_a_key_after_adds_checks_and_refusals(lab, fake):
    assert lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=_body(fake)).status_code == 200
    other = "b" * 64
    # Refused adds with a key in every field and every shape of mistake.
    tries = [
        {"name": "Desk", "address": f"http://{other}:1", "key": other},
        {"name": "Desk", "address": other, "key": other},
        {"name": "", "address": fake.address.text, "key": other},
        {"name": "Desk", "address": fake.address.text, "key": other.upper()},
        {"name": "Desk", "address": fake.address.text, "key": other + "0"},
        {"name": "Desk", "address": fake.address.text, "key": other, "extra": other},
        {"name": "Desk", "address": fake.address.text, "key": [other]},
    ]
    texts = []
    for body in tries:
        texts.append(lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=body).text)
    texts.append(lab.client.post("/api/fleet/machines", content=b'{"key": "' + other.encode() + b'", ',
                                 headers={"X-Modellab-Page": "1", "Content-Type": "application/json"}).text)
    texts.append(lab.client.post("/api/fleet/machines", content=b"x" * 5000 + other.encode(),
                                 headers={"X-Modellab-Page": "1", "Content-Type": "application/json"}).text)
    texts.append(lab.client.post(f"/api/fleet/machines?key={other}", json={"key": other}).text)
    texts.append(lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).text)
    fake.mode = "key_rejected"
    texts.append(lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).text)
    paths = _every_get_path(lab.app)
    assert "/api/fleet/machines" in paths and "/api/system" in paths and "/api/storage" in paths
    for path in paths:
        # Without the page header: a lookup that connects out is refused, not made.
        texts.append(lab.client.get(path).text)
    for text in texts:
        assert KEY not in text and other not in text and other.upper() not in text


def test_the_client_never_sends_the_key(fake):
    client = FleetClient(fake.address, KEY, "c" * 32, machine=MACHINE, own_port=1)
    client.hello("Desk")
    client.status()
    assert fake.requests
    for request in fake.requests:
        assert KEY not in json.dumps(request, default=str)


def test_a_check_refused_here_for_lack_of_room_is_not_kept_as_the_machines_state(lab, fake, monkeypatch):
    """`fleet_busy_here` says this lab had no free place for a request: the machine was
    not asked, so its last state and time stay what the last real check found."""
    import threading

    from modellab.fleet import client as client_module

    assert lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=_body(fake)).status_code == 200
    before = lab.client.get("/api/fleet/machines").json()[0]
    monkeypatch.setattr(client_module, "_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(client_module, "BUSY_WAIT_S", 0)
    client_module._slots.acquire()
    answer = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE).json()
    assert answer["state"] == "fleet_busy_here"
    after = lab.client.get("/api/fleet/machines").json()[0]
    assert (after["last_state"], after["last_checked_at"]) == (before["last_state"], before["last_checked_at"])
    assert len(fake.requests) == 1  # the add's hello only


@pytest.mark.parametrize("place", ["fleet", "fleet/machines", "fleet/keys"])
@pytest.mark.parametrize("damage", ["group_writable", "link"])
def test_every_registry_folder_not_as_made_is_refused_and_not_repaired(lab, fake, tmp_path, place, damage):
    assert lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=_body(fake)).status_code == 200
    target = lab.data_dir / place
    if damage == "group_writable":
        os.chmod(target, 0o770)
    else:
        moved = tmp_path / "elsewhere"
        target.rename(moved)
        target.symlink_to(moved, target_is_directory=True)
    before = sorted(str(p) for p in (lab.data_dir / "fleet").rglob("*"))
    for answer in (lab.client.get("/api/fleet/machines"),
                   lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE),
                   lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json={**_body(fake), "name": "Again"}),
                   lab.client.get(f"/api/deletions/fleet-machine/{MACHINE}")):
        assert answer.status_code == 409, answer.text
        assert answer.json()["error"]["code"] == "unsafe_fleet_store"
    assert sorted(str(p) for p in (lab.data_dir / "fleet").rglob("*")) == before
    assert len(fake.requests) == 1
    if damage == "group_writable":
        assert target.stat().st_mode & 0o777 == 0o770
    else:
        assert target.is_symlink()


@pytest.mark.parametrize("damage", ["mode_0644", "link", "hard_link", "uppercase", "short"])
def test_a_record_or_key_not_as_made_never_reaches_a_client(lab, fake, tmp_path, damage):
    assert lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json=_body(fake)).status_code == 200
    key = lab.data_dir / "fleet" / "keys" / f"{MACHINE}.key"
    if damage == "mode_0644":
        os.chmod(key, 0o644)
    elif damage == "link":
        real = tmp_path / "real.key"
        real.write_text(KEY + "\n")
        os.chmod(real, 0o600)
        key.unlink()
        key.symlink_to(real)
    elif damage == "hard_link":
        os.link(key, tmp_path / "second")
    elif damage == "uppercase":
        key.write_text(KEY.upper() + "\n")
    else:
        key.write_text(KEY[:-1] + "\n")
    with pytest.raises(Exception) as refused:
        machines.key(lab.data_dir, MACHINE)
    assert getattr(refused.value, "code", None) == "unsafe_fleet_store"
    answer = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE)
    assert answer.json()["error"]["code"] == "unsafe_fleet_store"
    assert len(fake.requests) == 1


def test_the_unsafe_store_hint_gives_the_command_that_works():
    """Fleet decision 4: `chmod go-w` on the data folder alone leaves a group-writable
    `fleet` folder refused; the screen (`fleetWords.ts`) and the hint name both commands."""
    hint = machines.unsafe_store().hint
    assert "chmod go-w <data folder> && chmod -R go-w <data folder>/fleet" in hint


@pytest.mark.parametrize("headers", [{}, {"Origin": "http://evil.example"}])
def test_an_add_without_the_page_header_connects_nowhere(lab, fake, headers):
    """Adding connects out (a signed hello), so, like every other route that does, it
    needs the lab's own page header; JSON from anything else is refused unsent."""
    answer = lab.client.post("/api/fleet/machines", json=_body(fake), headers=headers)
    assert answer.status_code == 403
    assert fake.requests == []
    assert KEY not in answer.text
    assert not (lab.data_dir / "fleet").exists()
