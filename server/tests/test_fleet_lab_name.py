"""The name a lab gives itself to other labs (fleet decision 2, 21 December 2026).

A control lab sends its name in `hello`, the dataset announcement and each run it sends
(`controller_name`); a machine answers `hello` with its own `name`. Both used to be the
computer's host name, which on a Mac often holds a person's first name or a network
address, and which crosses the network readable. Now a lab is "Model lab" unless the
person who starts it names it with `MODELLAB_LAB_NAME`, cleaned and cut to 80 characters.
The host name is in no fleet request or answer.
"""

import socket
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS, running_lab
from modellab import access, config
from modellab.app import create_app
from modellab.fleet import controller_routes
from modellab.fleet.client import FleetClient
from test_fleet_send import ADDRESS, PAGE, _ENV, _settle, advance_until_ended, make_run

HOST = "Tylers-MacBook-9f3e.local"


def test_the_default_name_is_neutral(monkeypatch):
    monkeypatch.delenv("MODELLAB_LAB_NAME", raising=False)
    monkeypatch.setattr(socket, "gethostname", lambda: HOST)
    assert config.lab_name() == "Model lab"


@pytest.mark.parametrize(("given", "named"), [
    ("Desk in the hall", "Desk in the hall"),
    ("  Spare Pi  ", "Spare Pi"),
    ("Pi‮\nkitchen", "Pikitchen"),
    ("x" * 200, "x" * 80),
    ("", "Model lab"),
    ("   ", "Model lab"),
    ("‮​", "Model lab"),
])
def test_a_name_the_person_set_is_cleaned_and_cut(monkeypatch, given, named):
    monkeypatch.setenv("MODELLAB_LAB_NAME", given)
    assert config.lab_name() == named


class Recording(httpx.BaseTransport):
    """The machine's test transport, keeping every request and answer as bytes."""

    def __init__(self, inner):
        self.inner = inner
        self.wire: list[bytes] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        self.wire.append(str(request.url).encode() + b"\n" + b"\n".join(
            f"{name}: {value}".encode() for name, value in request.headers.items()) + b"\n" + body)
        response = self.inner.handle_request(request)
        answer = response.read()
        self.wire.append(b"\n".join(f"{name}: {value}".encode() for name, value in response.headers.items())
                         + b"\n" + answer)
        return httpx.Response(response.status_code, headers=response.headers, content=answer)


@pytest.mark.parametrize("named", [None, "Lab on the desk"])
def test_the_host_name_is_in_no_fleet_request_or_answer(tmp_path, monkeypatch, named):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    if named is None:
        monkeypatch.delenv("MODELLAB_LAB_NAME", raising=False)
    else:
        monkeypatch.setenv("MODELLAB_LAB_NAME", named)
    monkeypatch.setattr(socket, "gethostname", lambda: HOST)
    monkeypatch.setattr(socket, "getfqdn", lambda *args: HOST)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "machine"
    data.mkdir(mode=0o700)
    machine_app = create_app(data, allowed_hosts=TEST_HOSTS)
    monkeypatch.delenv("MODELLAB_FLEET_PEER")
    control_data = tmp_path / "control"
    control_data.mkdir(mode=0o700)
    with TestClient(machine_app) as machine_client, running_lab(control_data) as control:
        assert machine_app.state.network.machine == HOST  # the patch reached the lab
        transport = Recording(machine_client._transport)

        def joined(address, key, controller, *, machine, own_port):
            return FleetClient(address, key, controller, machine=machine, own_port=own_port, transport=transport)

        monkeypatch.setattr(controller_routes, "_client", joined)
        added = control.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"},
                                    json={"name": "Desk", "address": ADDRESS, "key": machine_app.state.fleet.key})
        assert added.status_code == 200, added.text
        machine = machine_app.state.fleet.machine
        assert control.client.get(f"/api/fleet/machines/{machine}/check", headers=PAGE).json()["state"] == "reachable"
        run_id = make_run(control)
        shown = control.client.post(f"/api/fleet/machines/{machine}/send-preview", json={"run": run_id},
                                    headers=PAGE).json()
        body = {"request_id": shown["request_id"], "confirmation": shown["confirmation"], "device": "auto",
                "send_data": True, "confirm_private": False}
        assert control.client.post("/api/fleet/sends", json=body, headers=PAGE).status_code == 200
        ended = advance_until_ended(SimpleNamespace(client=control.client), shown["request_id"])
        assert ended["state"] == "done", ended
        remote = ended["remote_run"]["run_id"]
        for _ in range(3):
            control.client.get(f"/api/fleet/runs/{machine}/{remote}/progress", headers=PAGE)

        wire = b"\n".join(transport.wire)
        assert len(transport.wire) >= 12
        assert HOST.encode() not in wire and HOST.split(".")[0].encode() not in wire
        expected = (named or "Model lab").encode()
        assert b'"controller_name":"' + expected + b'"' in wire
        assert b'"name":"' + expected + b'"' in wire  # the machine's own name in hello
        # What the control lab shows of the machine, and what the machine shows of the sender.
        listed = control.client.get("/api/fleet/machines").json()[0]
        assert listed["reported"]["name"] == (named or "Model lab")
        sent = [run for run in machine_client.get("/api/runs").json() if run["id"] == remote][0]
        assert sent["sent_by"] == {"name": named or "Model lab"}
        _settle(machine_client)
        _settle(control.client)


def test_the_lab_name_is_registered_with_the_other_start_up_settings():
    from importlib import util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "environment_variables.py"
    spec = util.spec_from_file_location("environment_variables", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "MODELLAB_LAB_NAME" in module.VARIABLES
