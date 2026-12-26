"""Sending a run to a machine, following it, stopping it, and the copy kept here (task 9
of `docs/superpowers/plans/2026-12-20-fleet-of-machines.md`).

Two real apps are joined in process: the control lab (`conftest.running_lab`, fleet
access off) and a machine (`create_app` with `MODELLAB_FLEET_PEER=1`), reached through
`controller_routes._client` with the machine's test client as the `FleetClient`'s
transport, so every exchange passes the machine's whole middleware stack and the real
signed protocol, and the machine trains a real tiny run on the CPU. A counting transport
records every exchange, so a test can see that nothing leaves without the person's page.
The follow path is also driven against the fake machine (`fleet_fake_peer.py`) in its
hostile modes. Nothing opens a port but the fake's on 127.0.0.1.
"""

import json
import os
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS, TINY_RUN_CONFIG, running_lab
from fleet_fake_peer import KEY, MACHINE, FakeMachine
from modellab import access
from modellab.app import create_app
from modellab.fleet import client as client_module
from modellab.fleet import controller_routes, remote_runs, schemas, send
from modellab.fleet.client import FleetClient
from modellab.hosts import PAGE_HEADER
from shared_deletion import delete_item
from test_runs_api import wait_for, wait_for_status

PAGE = {PAGE_HEADER: "1"}
ADDRESS = "http://127.0.0.1:18421"
SHORT = {"steps": 4, "batch_size": 4, "eval_interval": 2, "checkpoint_interval": 2, "warmup_steps": 1}
_ENV = ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS",
        "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN")


class Counting(httpx.BaseTransport):
    """The machine's test transport, recording each exchange; `lose` drops the answer of
    the next request to a path ending so (after the machine has acted on it)."""

    def __init__(self, inner, seen: list[str]):
        self.inner = inner
        self.seen = seen
        self.lose: str | None = None
        self.refuse_all = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if self.refuse_all:
            raise httpx.ConnectError("refused")
        path = request.url.path.removeprefix("/api/fleet/peer/v1/")
        self.seen.append(f"{request.method} {path}")
        response = self.inner.handle_request(request)
        if self.lose is not None and path.endswith(self.lose):
            self.lose = None
            response.read()
            raise httpx.ReadTimeout("the answer was lost")
        return response


@dataclass
class Pair:
    control: object
    machine_app: object
    machine_client: TestClient
    machine: str
    transport: Counting
    seen: list[str] = field(default_factory=list)

    @property
    def client(self) -> TestClient:
        return self.control.client

    def exchanges(self) -> list[str]:
        return list(self.seen)


@pytest.fixture
def pair(tmp_path, monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    data = tmp_path / "machine"
    data.mkdir(mode=0o700)
    machine_app = create_app(data, allowed_hosts=TEST_HOSTS)
    monkeypatch.delenv("MODELLAB_FLEET_PEER")
    control_data = tmp_path / "control"
    control_data.mkdir(mode=0o700)
    with TestClient(machine_app) as machine_client, running_lab(control_data) as control:
        seen: list[str] = []
        transport = Counting(machine_client._transport, seen)

        def joined(address, key, controller, *, machine, own_port):
            return FleetClient(address, key, controller, machine=machine, own_port=own_port, transport=transport)

        monkeypatch.setattr(controller_routes, "_client", joined)
        peer = machine_app.state.fleet
        added = control.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json={"name": "Desk", "address": ADDRESS, "key": peer.key})
        assert added.status_code == 200, added.text
        seen.clear()
        yield Pair(control, machine_app, machine_client, peer.machine, transport, seen)
        _settle(machine_client)
        _settle(control.client)


def _settle(client: TestClient) -> None:
    for run in client.get("/api/runs").json():
        if run["status"] in ("queued", "running", "paused"):
            client.post(f"/api/runs/{run['id']}/stop")
    for run in client.get("/api/runs").json():
        wait_for_status(client, run["id"], "finished", "stopped", "failed", "interrupted")


def make_run(lab, *, private: bool = False, **change) -> str:
    """A finished tiny GPT run on the sample dataset with a character tokeniser."""
    dataset = lab.client.post("/api/datasets", json={"name": "Sample", "private": private}).json()
    wait_for(lambda: lab.client.get(f"/api/datasets/{dataset['id']}").json().get("status") == "ready")
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait_for(lambda: lab.client.get(f"/api/tokenisers/{tokeniser['id']}").json().get("status") == "ready")
    config = {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"], **SHORT, **change}
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 200, response.text
    run_id = response.json()["id"]
    wait_for_status(lab.client, run_id, "finished", "failed")
    return run_id


def preview(pair: Pair, run_id: str, **headers):
    return pair.client.post(f"/api/fleet/machines/{pair.machine}/send-preview", json={"run": run_id},
                            headers={**PAGE, **headers})


def confirm(pair: Pair, shown: dict, **change):
    body = {"request_id": shown["request_id"], "confirmation": shown["confirmation"], "device": "auto",
            "send_data": True, "confirm_private": False, **change}
    return pair.client.post("/api/fleet/sends", json=body, headers=PAGE)


def advance(pair: Pair, request_id: str):
    response = pair.client.post(f"/api/fleet/sends/{request_id}/advance", headers=PAGE)
    assert response.status_code == 200, response.text
    return response.json()


def advance_until_ended(pair: Pair, request_id: str, *, limit: int = 400) -> dict:
    shown = advance(pair, request_id)
    for _ in range(limit):
        if shown["state"] != "confirmed":
            return shown
        time.sleep(0.02)
        shown = advance(pair, request_id)
    raise AssertionError(f"the send did not end: {shown}")


def send_run(pair: Pair, run_id: str, **change) -> dict:
    shown = preview(pair, run_id).json()
    assert confirm(pair, shown, **change).status_code == 200
    return advance_until_ended(pair, shown["request_id"])


def code(response) -> str:
    return response.json()["error"]["code"]


def machine_runs(pair: Pair) -> list[dict]:
    return pair.machine_client.get("/api/runs").json()


def files_under(folder: Path) -> set[Path]:
    return {path for path in folder.rglob("*")} if folder.exists() else set()


# ---------------------------------------------------------------- the whole flow


def test_a_run_sent_with_its_data_trains_there_and_is_followed_here(pair):
    run_id = make_run(pair.control)
    local = pair.client.get(f"/api/runs/{run_id}").json()

    shown = preview(pair, run_id)
    assert shown.status_code == 200, shown.text
    shown = shown.json()
    assert pair.exchanges() == ["POST hello", "POST have"]
    assert shown["state"] == "preview" and shown["needs"] == {"dataset": True, "tokeniser": True}
    leaving = {item["what"]: item for item in shown["leaving"]}
    assert leaving["dataset"]["name"] == "Sample" and leaving["dataset"]["private"] is False
    assert leaving["dataset"]["bytes"] > 0 and leaving["dataset"]["passages"] > 0
    assert leaving["dataset"]["documents"] >= 1 and leaving["dataset"]["sources"]
    assert leaving["tokeniser"]["kind"] == "char" and leaving["tokeniser"]["bytes"] > 0
    assert leaving["settings"]["name"] == f"Run {run_id}"
    assert shown["address"] == ADDRESS and shown["address_kind"] == "loopback"
    assert "can read what is sent" in shown["plain_http"] and "signs" in shown["plain_http"]
    assert shown["settings"]["n_layer"] == 2 and "dataset_id" not in shown["settings"]
    assert {"dataset_id", "tokeniser_id", "trained_on"} <= set(shown["not_sent"])
    assert shown["devices"] and shown["lab_versions"]["there"]

    outbox = pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]
    assert stat.S_IMODE(outbox.stat().st_mode) == 0o700
    assert stat.S_IMODE((outbox / "dataset.zip").stat().st_mode) == 0o600
    assert [path.name for path in outbox.iterdir()] == ["dataset.zip"]
    assert (outbox / "dataset.zip").stat().st_size == leaving["dataset"]["bytes"]

    confirmed = confirm(pair, shown)
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["state"] == "confirmed" and confirmed.json()["step"] == "announce"
    assert pair.exchanges() == ["POST hello", "POST have"]  # confirming sends nothing

    before = len(pair.exchanges())
    first = advance(pair, shown["request_id"])
    assert len(pair.exchanges()) == before + 1 and first["step"] == "upload"
    done = advance_until_ended(pair, shown["request_id"])
    assert done["state"] == "done", done
    assert done["left_on_machine"] == ["dataset", "tokeniser"]
    steps = [entry.split(" ")[1].split("/")[0] for entry in pair.exchanges()[2:]]
    assert steps[:2] == ["datasets", "datasets"] and steps[-2:] == ["tokenisers", "runs"]
    assert not outbox.exists()

    remote = done["remote_run"]
    sent = [run for run in machine_runs(pair) if run["id"] == remote["run_id"]]
    assert len(sent) == 1 and sent[0]["sent_by"]["name"]
    wait_for_status(pair.machine_client, remote["run_id"], "finished", "failed")

    def followed():
        answer = pair.client.get(f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/progress", headers=PAGE)
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body["error"] is None, body
        copy = body["run"]["copy"]
        return body if body["run"]["settled"] and not any(body["more"].values()) and copy["metrics_rows"] \
            and copy["metrics_rows"] == _lines(pair, remote["run_id"], "metrics.jsonl") else None

    body = wait_for(followed, timeout=60, interval=0.1)
    view = body["run"]
    assert view["status"] == "finished" and view["step"] == 4 and view["machine_name"] == "Desk"
    assert view["trained_on"]["text_sha256"] == local["config"]["trained_on"]["text_sha256"]
    assert view["trained_on"]["tokeniser_sha256"] == local["config"]["trained_on"]["tokeniser_sha256"]
    assert view["from_run"] == run_id and view["private"] is False and view["lab_version"]
    copy = pair.client.get(f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/copy").json()
    steps = [entry["row"]["step"] for entry in copy["rows"] if entry["row"]["type"] == "run.step"]
    assert steps == [1, 2, 3, 4]
    assert all(type(entry["fetched_at"]) is int for entry in copy["rows"])
    assert copy["next"]["metrics"] == view["copy"]["metrics_rows"]
    listed = pair.client.get("/api/fleet/runs").json()
    assert [(item["machine"], item["run_id"]) for item in listed] == [(pair.machine, remote["run_id"])]
    key = pair.machine_app.state.fleet.key
    for path in ("/api/fleet/runs", "/api/fleet/sends", f"/api/fleet/sends/{shown['request_id']}",
                 f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/copy"):
        assert key not in pair.client.get(path).text
    assert key not in json.dumps([shown, done, body])
    for path in files_under(pair.control.data_dir / "fleet"):
        if path.is_file() and path.parent.name != "keys":
            assert key not in path.read_text(errors="replace"), path


def _lines(pair: Pair, run_id: str, name: str) -> int:
    path = pair.machine_app.state.data_dir / "runs" / run_id / name
    return sum(1 for line in path.read_text().splitlines() if line.strip()) if path.exists() else 0


def test_nothing_leaves_when_the_machine_has_the_data(pair):
    run_id = make_run(pair.control)
    assert send_run(pair, run_id)["state"] == "done"
    pair.seen.clear()
    shown = preview(pair, run_id).json()
    assert shown["needs"] == {"dataset": False, "tokeniser": False}
    assert [item["what"] for item in shown["leaving"]] == ["settings"]
    assert not (pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]).exists()
    assert confirm(pair, shown, send_data=False).json()["step"] == "run"
    done = advance(pair, shown["request_id"])
    assert done["state"] == "done" and done["left_on_machine"] == []
    assert pair.exchanges() == ["POST hello", "POST have", "POST runs"]
    assert len(machine_runs(pair)) == 2


def test_send_does_not_advance_without_a_page_request(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    asked = len(pair.exchanges())
    time.sleep(0.5)
    assert len(pair.exchanges()) == asked
    without = pair.client.post(f"/api/fleet/sends/{shown['request_id']}/advance")
    assert (without.status_code, code(without)) == (403, "page_request_required")
    assert len(pair.exchanges()) == asked
    assert pair.client.get(f"/api/fleet/sends/{shown['request_id']}").json()["step"] == "announce"


def test_every_route_that_connects_needs_the_labs_page(pair):
    run_id = make_run(pair.control)
    refused = pair.client.post(f"/api/fleet/machines/{pair.machine}/send-preview", json={"run": run_id})
    assert (refused.status_code, code(refused)) == (403, "page_request_required")
    remote = send_run(pair, run_id)["remote_run"]
    pair.seen.clear()
    for method, path in (("GET", f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/progress"),
                         ("POST", f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/stop")):
        refused = pair.client.request(method, path)
        assert (refused.status_code, code(refused)) == (403, "page_request_required")
        crossed = pair.client.request(method, path, headers={**PAGE, "Sec-Fetch-Site": "cross-site"})
        assert crossed.status_code == 403
    assert pair.exchanges() == []
    for path in ("/api/fleet/runs", "/api/fleet/sends", f"/api/fleet/runs/{pair.machine}/{remote['run_id']}",
                 f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/copy"):
        assert pair.client.get(path).status_code == 200
    assert pair.exchanges() == []


# ---------------------------------------------------------------- the confirmation


def test_send_refuses_private_without_confirmation(pair):
    run_id = make_run(pair.control, private=True)
    shown = preview(pair, run_id).json()
    assert shown["private_needed"] is True
    assert {item["what"]: item["private"] for item in shown["leaving"]} == {
        "dataset": True, "tokeniser": True, "settings": False}
    refused = confirm(pair, shown)
    assert (refused.status_code, code(refused)) == (409, "private_dataset")
    assert "Desk" in refused.json()["error"]["message"]
    assert pair.client.get(f"/api/fleet/sends/{shown['request_id']}").json()["state"] == "preview"
    accepted = confirm(pair, shown, confirm_private=True)
    assert accepted.status_code == 200 and accepted.json()["confirm_private"] is True
    done = advance_until_ended(pair, shown["request_id"])
    assert done["state"] == "done"
    view = pair.client.get(f"/api/fleet/runs/{pair.machine}/{done['remote_run']['run_id']}").json()
    assert view["private"] is True
    # The confirmation is never remembered: the next send of the same data asks again.
    pair.seen.clear()
    again = preview(pair, run_id).json()
    assert again["needs"] == {"dataset": False, "tokeniser": False} and again["private_needed"] is False


def test_tokeniser_of_private_dataset_needs_private_confirmation(pair):
    """The machine holds the dataset (sent once) but not this tokeniser, fitted on private text."""
    run_id = make_run(pair.control, private=True)
    first = preview(pair, run_id).json()
    confirm(pair, first, confirm_private=True)
    advance_until_ended(pair, first["request_id"])
    local = pair.client.get(f"/api/runs/{run_id}").json()["config"]
    other = pair.client.post("/api/tokenisers", json={"dataset_id": local["dataset_id"], "type": "bpe",
                                                      "vocab_size": 300}).json()
    wait_for(lambda: pair.client.get(f"/api/tokenisers/{other['id']}").json().get("status") in ("ready", "failed"))
    config = {**local, "tokeniser_id": other["id"]}
    config.pop("trained_on", None)
    second = pair.client.post("/api/runs", json={"kind": "gpt", "config": {
        key: value for key, value in config.items() if key in {*TINY_RUN_CONFIG, *SHORT}}})
    assert second.status_code == 200, second.text
    wait_for_status(pair.client, second.json()["id"], "finished", "failed")
    shown = preview(pair, second.json()["id"]).json()
    assert shown["needs"] == {"dataset": False, "tokeniser": True}
    tokeniser = next(item for item in shown["leaving"] if item["what"] == "tokeniser")
    assert tokeniser["private"] is True and shown["private_needed"] is True
    refused = confirm(pair, shown)
    assert code(refused) == "private_dataset"
    # Only the tokeniser leaves: the words say what it carries, not "its original writing".
    assert "vocabulary" in refused.json()["error"]["message"]


def test_a_changed_dataset_or_machine_between_preview_and_send_is_refused(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    wrong = confirm(pair, shown, confirmation="0" * 64)
    assert (wrong.status_code, code(wrong)) == (409, "fleet_send_changed")
    # The dataset's private mark changes after the preview.
    dataset_id = pair.client.get(f"/api/runs/{run_id}").json()["config"]["dataset_id"]
    info_path = pair.control.data_dir / "datasets" / dataset_id / "info.json"
    info = json.loads(info_path.read_text())
    info["private"] = True
    info_path.write_text(json.dumps(info))
    changed = confirm(pair, shown, confirm_private=True)
    assert (changed.status_code, code(changed)) == (409, "fleet_send_changed")
    info["private"] = False
    info_path.write_text(json.dumps(info))
    # The machine is removed and added again (another key id or time): refused too.
    record_path = pair.control.data_dir / "fleet" / "machines" / f"{pair.machine}.json"
    record = json.loads(record_path.read_text())
    record["address"] = "http://127.0.0.1:18422"
    record_path.write_text(json.dumps(record))
    moved = confirm(pair, shown)
    assert (moved.status_code, code(moved)) == (409, "fleet_send_changed")
    assert pair.exchanges() == ["POST hello", "POST have"]


def test_only_a_few_previews_keep_their_exports(pair, monkeypatch):
    monkeypatch.setattr(send, "MAX_OPEN_PREVIEWS", 2)
    run_id = make_run(pair.control)
    shown = [preview(pair, run_id).json() for _ in range(3)]
    outbox = pair.control.data_dir / "fleet" / "outbox"
    assert sorted(path.name for path in outbox.iterdir()) == sorted(item["request_id"] for item in shown[1:])
    refused = confirm(pair, shown[0])
    assert (refused.status_code, code(refused)) == (404, "fleet_send_unknown")


def test_a_preview_expires(pair, monkeypatch):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    monkeypatch.setattr(send, "PREVIEW_SECONDS", -1)
    refused = confirm(pair, shown)
    assert (refused.status_code, code(refused)) == (409, "fleet_preview_expired")


def test_data_must_be_chosen_and_the_device_reported(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    refused = confirm(pair, shown, send_data=False)
    assert (refused.status_code, code(refused)) == (409, "fleet_data_needed")
    refused = confirm(pair, shown, device="cuda")
    assert (refused.status_code, code(refused)) == (422, "fleet_device_unavailable")
    for body in ({"request_id": shown["request_id"]},
                 {"request_id": shown["request_id"], "confirmation": shown["confirmation"], "device": "auto",
                  "send_data": "yes", "confirm_private": False},
                 {"request_id": shown["request_id"], "confirmation": shown["confirmation"], "device": "auto",
                  "send_data": True, "confirm_private": False, "machine": "x"}):
        assert pair.client.post("/api/fleet/sends", json=body, headers=PAGE).status_code == 422


def test_a_double_confirmation_is_one_send_and_one_run(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    assert confirm(pair, shown).status_code == 200
    again = confirm(pair, shown)
    assert again.status_code == 200 and again.json()["state"] == "confirmed"
    other = confirm(pair, shown, device="cpu")
    assert (other.status_code, code(other)) == (409, "fleet_send_confirmed")
    done = advance_until_ended(pair, shown["request_id"])
    assert done["state"] == "done"
    assert advance(pair, shown["request_id"])["state"] == "done"
    assert len(machine_runs(pair)) == 1


def test_only_ordinary_gpt_runs_with_recorded_data_are_sent(pair):
    run_id = make_run(pair.control)
    config_path = pair.control.data_dir / "runs" / run_id / "config.json"
    stored = json.loads(config_path.read_text())
    original = json.dumps(stored)
    stored["config"]["tiny_laboratory"] = {"x": 1}
    config_path.write_text(json.dumps(stored))
    refused = preview(pair, run_id)
    assert (refused.status_code, code(refused)) == (409, "fleet_kind_unsupported")
    stored = json.loads(original)
    del stored["config"]["trained_on"]
    config_path.write_text(json.dumps(stored))
    refused = preview(pair, run_id)
    assert (refused.status_code, code(refused)) == (409, "fleet_data_unrecorded")
    stored = json.loads(original)
    stored["config"]["trained_on"]["tokeniser_sha256"] = "0" * 64
    config_path.write_text(json.dumps(stored))
    refused = preview(pair, run_id)
    assert (refused.status_code, code(refused)) == (409, "fleet_data_changed")
    assert pair.exchanges() == []


def test_only_the_listed_settings_are_sent_and_the_machine_refusal_is_shown(pair, monkeypatch):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    assert set(shown["settings"]) <= send.SEND_SETTINGS
    from modellab.fleet import peer_run_routes

    # The machine takes fewer settings than this lab sends (an older machine): its own
    # refusal reaches the page, in its words, and the send ends there.
    monkeypatch.setattr(peer_run_routes, "SETTINGS", peer_run_routes.SETTINGS - {"sample_prompt"})
    confirm(pair, shown)
    done = advance_until_ended(pair, shown["request_id"])
    assert done["state"] == "refused" and done["step"] == "refused"
    assert done["error"]["machine_code"] == "invalid_request"
    assert "settings.sample_prompt" in done["error"]["machine_message"]
    assert done["left_on_machine"] == ["dataset", "tokeniser"]
    assert machine_runs(pair) == []


def test_send_settings_are_the_gpt_kinds_less_the_data_and_storage():
    from modellab.kinds.gpt_kind import FIELDS

    names = {field["name"] for field in FIELDS}
    local = {"dataset_id", "tokeniser_id", "token_location_id", "checkpoint_location_id", "token_read_mode"}
    assert send.SEND_SETTINGS == names - local


# ---------------------------------------------------------------- half-finished sends


def test_half_failed_send_reports_data_left_on_machine(pair):
    run_id = make_run(pair.control)
    worker = pair.machine_app.state.worker
    original = worker.check_queue_room

    def full():
        from modellab.errors import LabError

        raise LabError("queue_full", "The queue is full (10 runs are waiting).", "Wait for one to finish.", 409)

    worker.check_queue_room = full
    try:
        done = send_run(pair, run_id)
    finally:
        worker.check_queue_room = original
    assert done["state"] == "refused" and done["error"]["machine_code"] == "queue_full"
    assert done["left_on_machine"] == ["dataset", "tokeniser"]
    assert machine_runs(pair) == []


def test_lost_answer_then_check_finds_the_queued_run(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    for _ in range(200):
        state = advance(pair, shown["request_id"])
        if state["step"] == "run":
            break
        time.sleep(0.02)
    pair.transport.lose = "runs"
    lost = advance(pair, shown["request_id"])
    assert lost["state"] == "confirmed" and lost["step"] == "run" and lost["create_tried"] is True
    assert lost["error"]["code"] == "fleet_unreachable"
    assert len(machine_runs(pair)) == 1  # the machine did queue it
    checked = advance(pair, shown["request_id"])
    assert checked["state"] == "done"
    assert len(machine_runs(pair)) == 1
    assert checked["remote_run"]["run_id"] == machine_runs(pair)[0]["id"]


def test_a_send_can_be_abandoned_and_says_where_it_stopped(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    advance(pair, shown["request_id"])  # announced
    gone = pair.client.post(f"/api/fleet/sends/{shown['request_id']}/abandon", headers=PAGE)
    assert gone.status_code == 200
    assert gone.json()["state"] == "abandoned" and gone.json()["abandoned_at_step"] == "upload"
    assert not (pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]).exists()
    asked = len(pair.exchanges())
    assert advance(pair, shown["request_id"])["state"] == "abandoned"
    assert len(pair.exchanges()) == asked


def _lost_once_built(dataset_id: str):
    """The machine's answer for a dataset it no longer holds, given only once its build has
    ended, as on a real machine: a dataset is lost after it was built (its person deleted
    it) or with the build (a restart). Answered while the build still ran, the resend's
    announcement would meet that build (`fleet_dataset_building`) and the send would end
    refused, a state no machine is in; under load the build outlasts the first status."""
    from modellab.errors import LabError
    from modellab.fleet import peer_receive

    wait_for(lambda: not peer_receive._building(dataset_id), timeout=60)
    return LabError("fleet_dataset_unknown", "This machine holds no dataset with that id received from you.",
                    "Send the dataset again.", 404)


def test_the_machine_losing_the_data_is_sent_it_again_a_few_times(pair):
    """A received dataset its person deleted answers 404 `fleet_dataset_unknown` (a
    refused one is remembered only in memory, so after a restart it answers the same):
    the send sends the data again, at most `MAX_RESENDS` times."""
    from modellab.fleet import peer_receive

    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    original = peer_receive.dataset_status

    def forgotten(data_dir, asking, dataset_id):
        raise _lost_once_built(dataset_id)

    held = peer_receive.ready_holders
    peer_receive.dataset_status = forgotten
    peer_receive.ready_holders = lambda data_dir, wanted: {}  # so each announce asks for an upload
    try:
        done = advance_until_ended(pair, shown["request_id"])
    finally:
        peer_receive.dataset_status = original
        peer_receive.ready_holders = held
    assert done["state"] == "refused" and done["error"]["code"] == "fleet_data_lost"
    assert done["resends"] == send.MAX_RESENDS
    uploads = [entry for entry in pair.exchanges() if entry.startswith("PUT datasets/")]
    assert len(uploads) == send.MAX_RESENDS + 1


def test_a_dataset_forgotten_once_is_sent_again_and_the_send_finishes(pair):
    from modellab.fleet import peer_receive

    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    original = peer_receive.dataset_status
    calls = []

    def once(data_dir, asking, dataset_id):
        calls.append(dataset_id)
        if len(calls) == 1:
            raise _lost_once_built(dataset_id)
        return original(data_dir, asking, dataset_id)

    peer_receive.dataset_status = once
    try:
        done = advance_until_ended(pair, shown["request_id"])
    finally:
        peer_receive.dataset_status = original
    assert done["state"] == "done" and done["resends"] == 1
    assert len(machine_runs(pair)) == 1


def test_private_data_the_machine_lost_is_never_sent_again_without_asking(pair):
    """Private text leaves only on the person's confirmation of that send: when the machine
    loses a private dataset, the send stops and asks again rather than resending it."""
    from modellab.fleet import peer_receive

    run_id = make_run(pair.control, private=True)
    shown = preview(pair, run_id).json()
    assert confirm(pair, shown, confirm_private=True).status_code == 200
    original = peer_receive.dataset_status

    def forgotten(data_dir, asking, dataset_id):
        from modellab.errors import LabError

        raise LabError("fleet_dataset_unknown", "This machine holds no dataset with that id received from you.",
                       "Send the dataset again.", 404)

    held = peer_receive.ready_holders
    peer_receive.dataset_status = forgotten
    peer_receive.ready_holders = lambda data_dir, wanted: {}
    try:
        done = advance_until_ended(pair, shown["request_id"])
    finally:
        peer_receive.dataset_status = original
        peer_receive.ready_holders = held
    assert done["state"] == "refused" and done["error"]["code"] == "fleet_private_resend"
    assert done["resends"] == 0
    assert "Nothing was sent again" in done["error"]["message"] and "Desk" in done["error"]["message"]
    uploads = [entry for entry in pair.exchanges() if entry.startswith("PUT datasets/")]
    assert len(uploads) == 1
    assert not (pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]).exists()
    assert machine_runs(pair) == []


@pytest.mark.parametrize("private", [True, False])
def test_a_tokeniser_the_machine_lost_is_sent_again_only_if_not_private(private):
    """The tokeniser alone was needed (the machine held the dataset) and the machine lost
    it: a private one stops the send and asks again; another is sent again."""
    from modellab.fleet.errors import FleetError

    record = {"machine_name": "Desk", "needs": {"dataset": False, "tokeniser": True}, "private_needed": private,
              "state": "confirmed", "step": "run", "resends": 0, "left_on_machine": ["tokeniser"],
              "dataset": {"private": False}, "tokeniser": {"private": private}}
    lost = FleetError("fleet_refused", "The machine refused the request.", status=409,
                      detail={"machine_code": "fleet_data_missing", "machine_status": 409})
    send._failed(record, lost)
    if private:
        assert record["state"] == "refused" and record["error"]["code"] == "fleet_private_resend"
        assert record["resends"] == 0
    else:
        assert record["state"] == "confirmed" and record["step"] == "tokeniser" and record["resends"] == 1


def test_data_mismatch_on_the_machine_is_shown_and_nothing_trains(pair):
    from modellab.fleet import peer_receive

    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    original = peer_receive.dataset_status

    def refused(data_dir, asking, dataset_id):
        return {"status": "refused", "error": peer_receive._mismatch(), "train": None, "validation": None}

    peer_receive.dataset_status = refused
    try:
        done = advance_until_ended(pair, shown["request_id"])
    finally:
        peer_receive.dataset_status = original
    assert done["state"] == "refused" and done["error"]["code"] == "fleet_data_mismatch"
    assert "deleted there" in done["error"]["message"]
    assert machine_runs(pair) == []


def test_too_large_dataset_is_refused_before_sending(pair, monkeypatch):
    run_id = make_run(pair.control)
    monkeypatch.setattr(client_module, "MAX_UPLOAD_BYTES", 1000)
    shown = preview(pair, run_id)
    assert shown.status_code == 200
    shown = shown.json()
    assert shown["state"] == "refused" and shown["refusal"]["code"] == "fleet_data_too_large"
    assert shown["refusal"]["limit"] == 1000 and shown["refusal"]["bytes"] > 1000
    assert shown.get("confirmation") is None
    assert not (pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]).exists()
    assert pair.exchanges() == ["POST hello", "POST have"]
    refused = pair.client.post("/api/fleet/sends", json={
        "request_id": shown["request_id"], "confirmation": "0" * 64, "device": "auto", "send_data": True,
        "confirm_private": False}, headers=PAGE)
    assert (refused.status_code, code(refused)) == (409, "fleet_data_too_large")


def test_a_run_too_large_for_the_machine_is_refused_in_the_preview(pair, monkeypatch):
    """The control lab checks a machine's limits on sent runs against the memory the
    machine reported, before any export is made or anything but hello and have leaves."""
    from modellab.fleet import run_limits

    run_id = make_run(pair.control)
    monkeypatch.setattr(run_limits, "MAX_STEPS", 3)
    shown = preview(pair, run_id).json()
    assert shown["state"] == "refused" and shown["refusal"]["code"] == "fleet_run_too_large"
    assert "4 steps" in shown["refusal"]["message"] and shown["refusal"]["hint"] == "Send a run with fewer steps."
    assert shown.get("confirmation") is None
    assert not (pair.control.data_dir / "fleet" / "outbox" / shown["request_id"]).exists()
    assert pair.exchanges() == ["POST hello", "POST have"]
    # The memory check uses the machine's own report.
    monkeypatch.setattr(run_limits, "MAX_STEPS", 20_000)
    monkeypatch.setattr(run_limits, "reported_memory_bytes", lambda: 64 * 1024)
    shown = preview(pair, run_id).json()
    assert shown["refusal"]["code"] == "fleet_run_too_large" and "half its memory" in shown["refusal"]["message"]


def test_the_machine_refuses_a_run_too_large_that_a_control_lab_did_not_check(pair, monkeypatch):
    """An older control lab checks nothing: the machine's own check refuses the run before
    it queues, and its words reach the send screen."""
    from modellab.fleet import run_limits

    run_id = make_run(pair.control)
    monkeypatch.setattr(send, "_size_refusal", lambda local, hello: None)
    monkeypatch.setattr(run_limits, "MAX_STEPS", 3)
    done = send_run(pair, run_id)
    assert done["state"] == "refused" and done["error"]["machine_code"] == "fleet_run_too_large"
    assert "4 steps" in done["error"]["machine_message"]
    assert done["left_on_machine"] == ["dataset", "tokeniser"]
    assert machine_runs(pair) == []


def test_an_export_gone_after_a_restart_is_made_again_with_the_same_text(pair):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    confirm(pair, shown)
    send.clear_outbox(pair.control.data_dir)  # what a restart does
    done = advance_until_ended(pair, shown["request_id"])
    assert done["state"] == "done"


def test_outbox_is_removed_after_upload_on_refusal_and_at_start(pair, tmp_path):
    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    outbox = pair.control.data_dir / "fleet" / "outbox"
    assert (outbox / shown["request_id"]).exists()
    pair.client.post(f"/api/fleet/sends/{shown['request_id']}/abandon", headers=PAGE)
    assert not (outbox / shown["request_id"]).exists()
    # A lab starting on a data folder with an export left in its outbox removes it.
    data = tmp_path / "restarted"
    left = data / "fleet" / "outbox" / ("ab" * 16)
    left.mkdir(parents=True, mode=0o700)
    data.chmod(0o700)
    (data / "fleet").chmod(0o700)
    (left / "dataset.zip").write_bytes(b"PK")
    with running_lab(data) as restarted:
        assert not (data / "fleet" / "outbox").exists()
        assert restarted.client.get("/api/fleet/sends").json() == []


# ---------------------------------------------------------------- following and stopping


def test_stop_reaches_the_machine_and_when_unreachable_says_the_run_continues(pair):
    run_id = make_run(pair.control)
    occupied = pair.machine_client.post("/api/runs", json={"kind": "gpt", "config": {
        **TINY_RUN_CONFIG, **_machine_data(pair), "steps": 100_000, "eval_interval": 100_000,
        "checkpoint_interval": 100_000, "save_initial": False, "batch_size": 2, "n_layer": 1, "n_embd": 16,
        "n_head": 1, "block_size": 16}})
    assert occupied.status_code == 200, occupied.text
    wait_for_status(pair.machine_client, occupied.json()["id"], "running")
    remote = send_run(pair, run_id)["remote_run"]
    path = f"/api/fleet/runs/{pair.machine}/{remote['run_id']}/stop"
    pair.transport.refuse_all = True
    failed = pair.client.post(path, headers=PAGE).json()
    assert failed["error"]["code"] == "fleet_unreachable"
    assert failed["outcome"] == "Could not reach Desk; the run continues there."
    assert failed["run"]["stop_asked_at"] and failed["run"]["last_state"] == "fleet_unreachable"
    assert pair.machine_client.get(f"/api/runs/{remote['run_id']}").json()["status"] == "queued"
    pair.transport.refuse_all = False
    stopped = pair.client.post(path, headers=PAGE).json()
    assert stopped["error"] is None and stopped["run"]["status"] == "stopped"
    assert pair.machine_client.get(f"/api/runs/{remote['run_id']}").json()["status"] == "stopped"


def _machine_data(pair: Pair) -> dict:
    datasets = pair.machine_client.get("/api/datasets").json()
    if not datasets:
        dataset = pair.machine_client.post("/api/datasets", json={"name": "Sample"}).json()
    else:
        dataset = datasets[0]
    wait_for(lambda: pair.machine_client.get(f"/api/datasets/{dataset['id']}").json().get("status") == "ready")
    tokeniser = pair.machine_client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait_for(lambda: pair.machine_client.get(f"/api/tokenisers/{tokeniser['id']}").json().get("status") == "ready")
    return {"dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]}


def test_run_deleted_on_the_machine_keeps_the_copy_labelled(pair):
    run_id = make_run(pair.control)
    remote = send_run(pair, run_id)["remote_run"]["run_id"]
    wait_for_status(pair.machine_client, remote, "finished", "failed")
    progress = f"/api/fleet/runs/{pair.machine}/{remote}/progress"
    first = pair.client.get(progress, headers=PAGE).json()
    rows = first["run"]["copy"]["metrics_rows"]
    assert rows > 0
    delete_item(pair.machine_client, "run", remote)
    second = pair.client.get(progress, headers=PAGE).json()
    assert second["error"]["code"] == "fleet_refused" and second["error"]["machine_code"] == "fleet_run_deleted"
    view = second["run"]
    assert view["last_state"] == "fleet_run_deleted" and view["deleted_on_machine_at"]
    assert view["copy"]["metrics_rows"] == rows and view["heard_at"] == first["run"]["heard_at"]
    assert view["status"] == "finished"


def test_remote_run_never_appears_in_local_runs_and_is_not_busy(pair):
    run_id = make_run(pair.control)
    local_runs = pair.client.get("/api/runs").json()
    remote = send_run(pair, run_id)["remote_run"]["run_id"]
    assert pair.client.get("/api/runs").json() == local_runs
    assert pair.client.get(f"/api/runs/{remote}").status_code == 404
    assert pair.client.get("/api/system").json()["activity"]["busy"] is False
    assert not (pair.control.data_dir / "runs" / remote).exists()


def test_forgetting_a_copy_leaves_the_run_on_the_machine(pair):
    run_id = make_run(pair.control)
    remote = send_run(pair, run_id)["remote_run"]["run_id"]
    item = f"{pair.machine}-{remote}"
    shown = pair.client.get(f"/api/deletions/fleet-remote-run/{item}").json()
    assert "stays on “Desk” and is not stopped" in shown["items"][0]["name"]
    assert pair.exchanges()[-1] == "POST runs"
    asked = len(pair.exchanges())
    done = pair.client.post(f"/api/deletions/fleet-remote-run/{item}", json={"token": shown["token"]})
    assert done.status_code == 200, done.text
    assert pair.client.get("/api/fleet/runs").json() == []
    assert len(pair.exchanges()) == asked
    assert pair.machine_client.get(f"/api/runs/{remote}").status_code == 200
    assert pair.client.get(f"/api/deletions/fleet-remote-run/{'0' * 32}-{'0' * 12}").status_code == 404
    assert pair.client.get("/api/deletions/fleet-remote-run/..").status_code == 404


def test_removing_a_machine_keeps_its_copies_marked(pair):
    run_id = make_run(pair.control)
    remote = send_run(pair, run_id)["remote_run"]["run_id"]
    delete_item(pair.client, "fleet-machine", pair.machine)
    listed = pair.client.get("/api/fleet/runs").json()
    assert [item["run_id"] for item in listed] == [remote]
    assert listed[0]["machine_removed"] is True and listed[0]["machine_name"] == "Desk"
    asked = len(pair.exchanges())
    answer = pair.client.get(f"/api/fleet/runs/{pair.machine}/{remote}/progress", headers=PAGE).json()
    assert answer["error"]["code"] == "fleet_machine_unknown"
    assert answer["run"]["last_state"] == "fleet_machine_unknown"
    assert len(pair.exchanges()) == asked


def test_delete_lab_data_removes_sends_copies_and_exports(pair):
    run_id = make_run(pair.control)
    send_run(pair, run_id)
    preview(pair, run_id)
    fleet = pair.control.data_dir / "fleet"
    assert (fleet / "runs").exists() and (fleet / "sends").exists() and (fleet / "outbox").exists()
    # Both labs share this test's process, and Delete lab data waits for every writer
    # thread in it: the machine's training of the sent run too.
    _settle(pair.machine_client)
    wait_for(lambda: pair.client.get("/api/tasks").json()["tasks"] == []
             and pair.machine_client.get("/api/tasks").json()["tasks"] == [], timeout=30)
    shown = pair.client.get("/api/settings/reset-preview").json()
    assert any(entry["path"] == "fleet" and "copies of results fetched from them" in entry["label"]
               for entry in shown["entries"])
    done = pair.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA",
                                                          "token": shown["token"]})
    assert done.status_code == 200, done.text
    assert not fleet.exists()
    assert pair.client.get("/api/fleet/runs").json() == [] and pair.client.get("/api/fleet/sends").json() == []


def test_storage_counts_the_fleet_folder(pair):
    run_id = make_run(pair.control)
    send_run(pair, run_id)
    items = pair.client.get("/api/storage").json()
    found = json.dumps(items)
    assert "Machines added to this lab with their keys, copies of results fetched from them" in found


# ---------------------------------------------------------------- against the fake machine


@pytest.fixture
def fake_pair(lab):
    with FakeMachine() as fake:
        added = lab.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json={"name": "Fake", "address": fake.address.text, "key": KEY})
        assert added.status_code == 200, added.text
        run_id = "0a1b2c3d4e5f"
        fake.runs[run_id] = {"status": "running", "controller": _controller(lab),
                             "data": {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}}
        remote_runs.create(lab.data_dir, machine=MACHINE, machine_name="Fake", run_id=run_id, from_run="f" * 12,
                           request_id="e" * 32, settings={"steps": 200}, data=fake.runs[run_id]["data"],
                           private=False, sent_at=1)
        fake.requests.clear()
        yield lab, fake, run_id


def _controller(lab) -> str:
    return (lab.data_dir / "fleet-machine-id").read_text().strip()


def _progress(lab, run_id):
    answer = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}/progress", headers=PAGE)
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_progress_appends_copy_with_fetched_at_and_pages_join(fake_pair):
    lab, fake, run_id = fake_pair
    first = _progress(lab, run_id)
    assert first["error"] is None and len(first["rows"]) == 2000 and first["more"]["metrics"] is True
    second = _progress(lab, run_id)
    assert len(second["rows"]) == 500 and second["more"]["metrics"] is False
    assert second["run"]["copy"]["metrics_rows"] == 2500
    asked = [request["query"] for request in fake.requests if request["path"].endswith("/metrics")]
    assert asked == ["after=0", "after=1999"]  # one row before the copy's end, to join
    copy = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}/copy?after=2490").json()
    assert [entry["row"]["step"] for entry in copy["rows"]] == list(range(2491, 2501))
    assert all(type(entry["fetched_at"]) is int for entry in copy["rows"])


def test_rows_rewritten_on_the_machine_are_fetched_again_from_the_start(fake_pair):
    lab, fake, run_id = fake_pair
    _progress(lab, run_id)
    # The machine's person carried the run on from step 1500: rows after it are rewritten.
    fake.metric_rows = fake.metric_rows[:1500] + [{**row, "loss": 9.0} for row in fake.metric_rows[1500:]]
    diverged = _progress(lab, run_id)
    assert diverged["diverged"] is True and diverged["rows"] == []
    assert diverged["run"]["copy"]["diverged_at"] and diverged["run"]["copy"]["refetches"] == 1
    again = _progress(lab, run_id)
    assert again["run"]["copy"]["metrics_rows"] == 2000
    _progress(lab, run_id)
    copy = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}/copy?after=1999").json()
    assert copy["rows"][0]["row"]["loss"] == 9.0


def test_a_report_whose_step_went_backwards_refetches(fake_pair, monkeypatch):
    lab, fake, run_id = fake_pair
    report = fake._report
    monkeypatch.setattr(fake, "_report", lambda rid, run: {**report(rid, run), "step": 300})
    _progress(lab, run_id)
    monkeypatch.setattr(fake, "_report", lambda rid, run: {**report(rid, run), "step": 100})
    assert _progress(lab, run_id)["diverged"] is True


def test_the_copy_stops_at_its_cap(fake_pair, monkeypatch):
    lab, fake, run_id = fake_pair
    monkeypatch.setattr(remote_runs, "MAX_METRIC_ROWS", 2100)
    fake.mode = "endless_pages"
    first = _progress(lab, run_id)
    second = _progress(lab, run_id)
    assert second["run"]["copy"]["metrics_rows"] == 2100 and second["run"]["copy"]["full"] is True
    asked = len(fake.requests)
    third = _progress(lab, run_id)
    assert third["rows"] == [] and third["run"]["copy"]["metrics_rows"] == 2100
    assert all(not request["path"].endswith(("/metrics", "/hardware")) for request in fake.requests[asked:])
    assert first["run"]["copy"]["full"] is False


def test_the_copy_is_bounded_in_bytes(fake_pair, monkeypatch):
    lab, fake, run_id = fake_pair
    monkeypatch.setattr(remote_runs, "MAX_COPY_BYTES", 50_000)
    shown = _progress(lab, run_id)["run"]["copy"]
    assert shown["full"] is True and shown["bytes"] <= 50_000
    path = lab.data_dir / "fleet" / "runs" / MACHINE / run_id
    assert sum(item.stat().st_size for item in path.glob("*.jsonl")) <= 50_000


def test_bad_cursor_is_refused_and_nothing_appended(fake_pair):
    lab, fake, run_id = fake_pair
    fake.mode = "bad_cursor"
    answer = _progress(lab, run_id)
    assert answer["error"]["code"] == "fleet_answer_invalid"
    assert answer["run"]["copy"]["metrics_rows"] == 0
    assert answer["run"]["last_state"] == "fleet_answer_invalid"


@pytest.mark.parametrize(("mode", "expected"), [
    ("other_identity", "fleet_identity_changed"),
    ("replayed_answer", "fleet_answer_unsigned"),
    ("bad_signature", "fleet_answer_unsigned"),
    ("oversized", "fleet_answer_too_large"),
    ("bad_run_id", "fleet_answer_invalid"),
    ("nan", "fleet_answer_invalid"),
    ("not_json", "fleet_answer_invalid"),
    ("server_error", "fleet_refused"),
    ("key_rejected", "fleet_key_rejected"),
    ("clock_ahead_400", "fleet_clock"),
    ("access_off_404", "fleet_access_off"),
    ("not_a_lab_html", "fleet_not_a_lab"),
    ("gzip_bomb", "fleet_answer_invalid"),
])
def test_hostile_answers_leave_a_true_labelled_copy(fake_pair, mode, expected):
    lab, fake, run_id = fake_pair
    good = _progress(lab, run_id)
    heard = good["run"]["heard_at"]
    rows = good["run"]["copy"]["metrics_rows"]
    fake.mode = mode
    answer = _progress(lab, run_id)
    assert answer["error"]["code"] == expected, answer["error"]
    view = answer["run"]
    assert view["last_state"] == expected and view["heard_at"] == heard
    assert view["copy"]["metrics_rows"] == rows and view["status"] == "running"
    assert KEY not in json.dumps(answer)
    assert _outside_fleet(lab) == set()


def test_a_changed_identity_found_while_following_stops_every_later_request(fake_pair):
    # Following, not a Check, is what found it: the machine is marked as a Check marks it,
    # so nothing more is sent to the address (not the run's id, not a signed request).
    from fleet_fake_peer import OTHER_MACHINE

    lab, fake, run_id = fake_pair
    _progress(lab, run_id)
    fake.mode = "other_identity"
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    machine = lab.client.get("/api/fleet/machines").json()[0]
    assert machine["identity_changed"]["answered"] == OTHER_MACHINE
    fake.requests.clear()
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    stopped = lab.client.post(f"/api/fleet/runs/{MACHINE}/{run_id}/stop", headers=PAGE)
    assert stopped.json()["error"]["code"] == "fleet_identity_changed"
    checked = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE)
    assert checked.json()["state"] == "fleet_identity_changed"
    assert fake.requests == []


def _record_change_elsewhere(lab):
    """What a Check or another page's request does on finding another identity."""
    from fleet_fake_peer import OTHER_MACHINE

    from modellab.fleet import machines

    machines.remember(lab.data_dir, MACHINE, now=int(time.time()), state="fleet_identity_changed",
                      answered=OTHER_MACHINE)


def test_a_request_racing_with_the_change_being_found_is_not_sent(fake_pair):
    # The client was made (the record still showed the pinned identity) before another
    # request found the change: its first exchange is refused before it connects.
    lab, fake, run_id = fake_pair

    def connect():
        client = controller_routes.pinned(lab.app.state, MACHINE, own_port=1)
        _record_change_elsewhere(lab)
        return client

    answer = remote_runs.follow(lab.data_dir, MACHINE, run_id, connect, now=lambda: int(time.time()))
    assert answer["error"]["code"] == "fleet_identity_changed"
    assert fake.requests == []


def test_a_change_found_between_two_exchanges_stops_the_second(fake_pair):
    # The run's report came back, then the change was found elsewhere: the page of rows
    # that would have followed is not asked for.
    lab, fake, run_id = fake_pair

    def connect():
        client = controller_routes.pinned(lab.app.state, MACHINE, own_port=1)
        asked = client.run

        def run(run):
            report = asked(run)
            _record_change_elsewhere(lab)
            return report

        client.run = run
        return client

    answer = remote_runs.follow(lab.data_dir, MACHINE, run_id, connect, now=lambda: int(time.time()))
    assert answer["error"]["code"] == "fleet_identity_changed"
    assert [request["path"].rsplit("/", 2)[-2:] for request in fake.requests] == [["runs", run_id]]


def _follow_with_record_changed(pair, change):
    """Follow with a client made while the record was as added, `change` applied to the
    record after the client was made and before its first exchange."""
    lab, fake, run_id = pair

    def connect():
        client = controller_routes.pinned(lab.app.state, MACHINE, own_port=1)
        change(lab)
        return client

    return remote_runs.follow(lab.data_dir, MACHINE, run_id, connect, now=lambda: int(time.time())), fake


def _record_path(lab) -> Path:
    return lab.data_dir / "fleet" / "machines" / f"{MACHINE}.json"


def test_a_machine_removed_after_its_client_was_made_is_sent_nothing(fake_pair):
    # Removing a machine is the person's act: a request already holding a client for it
    # sends nothing more (as `pinned` refuses a removed machine), even with the key in hand.
    answer, fake = _follow_with_record_changed(fake_pair, lambda lab: _record_path(lab).unlink())
    assert answer["error"]["code"] == "fleet_machine_unknown"
    assert fake.requests == []


def test_a_record_damaged_after_its_client_was_made_is_sent_nothing(fake_pair):
    # Once the record cannot be read, whether a changed identity was found cannot be read
    # either: nothing is sent, as `pinned` sends nothing for a damaged record.
    answer, fake = _follow_with_record_changed(fake_pair, lambda lab: _record_path(lab).write_text("{"))
    assert answer["error"]["code"] == "unsafe_fleet_store"
    assert fake.requests == []


def test_a_change_met_when_the_store_cannot_be_written_is_still_refused(fake_pair, monkeypatch):
    from modellab.fleet import machines

    lab, fake, run_id = fake_pair
    fake.mode = "other_identity"

    def unwritable(folder, record):
        raise OSError("read-only")

    monkeypatch.setattr(machines, "_write_record", unwritable)
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    assert len(fake.requests) == 1


def test_a_change_the_store_could_not_keep_still_stops_every_later_request(fake_pair, monkeypatch):
    # The store cannot be written (read-only or full disk): the change is kept in memory
    # for the life of the lab, so Fetch, Stop, Check and each send step behave as they
    # would had the record been written, and nothing more reaches the address.
    from fleet_fake_peer import OTHER_MACHINE

    from modellab.fleet import machines

    lab, fake, run_id = fake_pair
    fake.mode = "other_identity"

    def unwritable(folder, record):
        raise OSError("read-only")

    monkeypatch.setattr(machines, "_write_record", unwritable)
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    assert lab.client.get("/api/fleet/machines").json()[0]["identity_changed"]["answered"] == OTHER_MACHINE
    fake.mode = "ok"
    fake.requests.clear()
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    stopped = lab.client.post(f"/api/fleet/runs/{MACHINE}/{run_id}/stop", headers=PAGE)
    assert stopped.json()["error"]["code"] == "fleet_identity_changed"
    checked = lab.client.get(f"/api/fleet/machines/{MACHINE}/check", headers=PAGE)
    assert checked.json()["state"] == "fleet_identity_changed"
    previewed = lab.client.post(f"/api/fleet/machines/{MACHINE}/send-preview", json={"run": "f" * 12},
                                headers=PAGE)
    assert previewed.json()["error"]["code"] == "fleet_identity_changed"
    with pytest.raises(Exception) as refused:  # what each send step connects through
        controller_routes.pinned(lab.app.state, MACHINE, own_port=1)
    assert refused.value.code == "fleet_identity_changed"
    assert fake.requests == []


def test_a_change_kept_in_memory_is_written_by_the_next_write_and_cleared_by_removal(fake_pair, monkeypatch):
    from fleet_fake_peer import OTHER_MACHINE

    from modellab.fleet import machines

    lab, fake, run_id = fake_pair
    fake.mode = "other_identity"
    written = machines._write_record
    monkeypatch.setattr(machines, "_write_record", lambda folder, record: (_ for _ in ()).throw(OSError("full")))
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    monkeypatch.setattr(machines, "_write_record", written)
    # The next write the store takes keeps the change, as the record would have held it.
    machines.remember(lab.data_dir, MACHINE, now=int(time.time()), state="fleet_refused")
    stored = json.loads(_record_path(lab).read_text())
    assert stored["identity_changed"]["answered"] == OTHER_MACHINE
    # Removing the machine clears it: added again, it is asked again.
    delete_item(lab.client, "fleet-machine", MACHINE)
    fake.mode = "ok"
    added = lab.client.post("/api/fleet/machines", headers=PAGE,
                            json={"name": "Fake", "address": fake.address.text, "key": KEY})
    assert added.status_code == 200, added.text
    assert added.json()["identity_changed"] is None
    assert _progress(lab, run_id)["error"] is None


def test_a_mark_kept_in_memory_is_dropped_when_the_machine_is_removed_and_added_again(fake_pair, monkeypatch):
    from modellab.fleet import machines

    lab, fake, run_id = fake_pair
    fake.mode = "other_identity"
    monkeypatch.setattr(machines, "_write_record", lambda folder, record: (_ for _ in ()).throw(OSError("full")))
    assert _progress(lab, run_id)["error"]["code"] == "fleet_identity_changed"
    monkeypatch.undo()
    delete_item(lab.client, "fleet-machine", MACHINE)
    fake.mode = "ok"
    added = lab.client.post("/api/fleet/machines", headers=PAGE,
                            json={"name": "Fake", "address": fake.address.text, "key": KEY})
    assert added.status_code == 200, added.text
    assert lab.client.get("/api/fleet/machines").json()[0]["identity_changed"] is None
    fake.requests.clear()
    assert _progress(lab, run_id)["error"] is None
    assert fake.requests


def test_a_change_the_store_could_not_keep_stops_a_confirmed_send_before_its_next_step(pair, monkeypatch):
    # A send already announced: the change, found elsewhere while the store could not be
    # written, ends it at the next advance without another exchange.
    from fleet_fake_peer import OTHER_MACHINE

    from modellab.fleet import machines

    run_id = make_run(pair.control)
    shown = preview(pair, run_id).json()
    assert confirm(pair, shown).status_code == 200
    assert advance(pair, shown["request_id"])["step"] == "upload"
    monkeypatch.setattr(machines, "_write_record", lambda folder, record: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(Exception) as unwritten:
        machines.remember(pair.control.data_dir, pair.machine, now=int(time.time()),
                          state="fleet_identity_changed", answered=OTHER_MACHINE)
    assert unwritten.value.code == "unsafe_fleet_store"
    asked = len(pair.exchanges())
    ended = advance(pair, shown["request_id"])
    assert ended["error"]["code"] == "fleet_identity_changed", ended
    assert len(pair.exchanges()) == asked


def test_an_answer_with_a_bad_signature_does_not_mark_the_machine(fake_pair):
    # Only an answer signed with the machine's key can say another identity answers: one
    # who does not hold the key cannot stop the lab following the real machine.
    lab, fake, run_id = fake_pair
    fake.mode = "bad_signature"
    assert _progress(lab, run_id)["error"]["code"] == "fleet_answer_unsigned"
    assert lab.client.get("/api/fleet/machines").json()[0]["identity_changed"] is None
    fake.mode = "ok"
    fake.requests.clear()
    assert _progress(lab, run_id)["error"] is None
    assert fake.requests


def test_every_pinned_client_the_lab_makes_is_kept_pinned():
    # The two hooks are optional on `FleetClient`, so a new caller that made a pinned
    # client without `machines.keep_pinned` would be silently unguarded: every client made
    # in the lab's own code with an identity pinned is passed straight to it.
    import ast

    from modellab.fleet import client as fleet_client

    root = Path(fleet_client.__file__).parents[1]
    unguarded = []
    for source in root.rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        wrapped = {id(call.args[0]) for call in ast.walk(tree) if isinstance(call, ast.Call)
                   and getattr(call.func, "attr", getattr(call.func, "id", None)) == "keep_pinned" and call.args}
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "attr", getattr(call.func, "id", None))
            if name not in {"FleetClient", "_client"}:
                continue
            machine = next((keyword.value for keyword in call.keywords if keyword.arg == "machine"), None)
            unpinned = isinstance(machine, ast.Constant) and machine.value is None
            if machine is None or unpinned or id(call) in wrapped:
                continue
            if source.name == "controller_routes.py" and _enclosing(tree, call) == "_client":
                continue  # the one place a route makes a client; its callers wrap it
            unguarded.append(f"{source.relative_to(root)}:{call.lineno}")
    assert unguarded == []


def _enclosing(tree, node) -> str | None:
    import ast

    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef) and any(child is node for child in ast.walk(function)):
            return function.name
    return None


def _outside_fleet(lab) -> set[str]:
    allowed = {"fleet", "fleet-machine-id"}
    return {path.name for path in lab.data_dir.iterdir()} - allowed - _ORDINARY


_ORDINARY = {"runs", "datasets", "tokenisers", "settings.json", "access-token", "downloads", "locations", "tasks",
             "uploads", "notes", "events", "knowledge", "models", "agents"}


@pytest.mark.parametrize("mode", ["long_strings", "script_strings", "bidi_strings"])
def test_row_text_from_a_machine_is_cleaned_and_cut(fake_pair, mode):
    lab, fake, run_id = fake_pair
    from fleet_fake_peer import BIDI, SCRIPT

    text = {"long_strings": "x" * 50_000, "script_strings": SCRIPT, "bidi_strings": BIDI}[mode]
    fake.metric_rows = [{**row, "sample": text, "a key": 1} for row in fake.metric_rows[:3]]
    _progress(lab, run_id)
    copy = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}/copy").json()
    sample = copy["rows"][0]["row"]["sample"]
    assert len(sample) <= schemas.ROW_TEXT_LIMIT and "‮" not in sample
    assert copy["rows"][0]["row"]["a key"] == 1
    if mode == "script_strings":
        assert sample == SCRIPT  # kept as text; the page shows it as text


def test_slow_drip_is_cut_off_and_labelled(fake_pair, monkeypatch):
    lab, fake, run_id = fake_pair
    monkeypatch.setattr(client_module, "TOTAL_S", 1.0)
    fake.mode = "slow_drip"
    started = time.monotonic()
    answer = _progress(lab, run_id)
    assert time.monotonic() - started < 6
    assert answer["error"]["code"] == "fleet_unreachable" and answer["run"]["last_state"] == "fleet_unreachable"


def test_a_run_another_lab_owns_is_labelled_not_yours(fake_pair):
    lab, fake, run_id = fake_pair
    fake.runs[run_id]["controller"] = "d1" * 16
    answer = _progress(lab, run_id)
    assert answer["error"]["machine_code"] == "fleet_not_yours"
    assert answer["run"]["last_state"] == "fleet_not_yours" and answer["run"]["not_yours_at"]


def test_a_damaged_copy_line_is_not_given_to_the_page(fake_pair):
    lab, fake, run_id = fake_pair
    _progress(lab, run_id)
    path = lab.data_dir / "fleet" / "runs" / MACHINE / run_id / "metrics.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    lines[2] = b'{"fetched_at": 1, "row": {"type": "<b>", "step": 1}}' + b" " * (len(lines[2]) - 52) + b"\n"
    path.write_bytes(b"".join(lines))
    copy = lab.client.get(f"/api/fleet/runs/{MACHINE}/{run_id}/copy").json()
    assert len(copy["rows"]) == 2 and copy["damaged"] is True


def test_ids_from_paths_must_be_hex(lab):
    for path in (f"/api/fleet/runs/{'A' * 32}/{'0' * 12}", f"/api/fleet/runs/{'0' * 32}/..%2f",
                 f"/api/fleet/runs/{'0' * 32}/{'0' * 12}/copy", "/api/fleet/sends/xyz"):
        assert lab.client.get(path).status_code == 404, path
    assert lab.client.get("/api/fleet/runs").json() == []
    assert lab.client.get("/api/fleet/sends").json() == []
    assert not (lab.data_dir / "fleet").exists()


def test_pages_are_parsed_one_at_a_time(monkeypatch):
    """A signed 4 MiB page can cost about 200 MB to parse: several followed runs must not
    parse at once, whatever the number of exchanges in flight."""
    import threading

    with FakeMachine(metric_rows=50) as fake:
        fake.runs["0a1b2c3d4e5f"] = {"status": "running", "controller": "c0" * 16,
                                     "data": {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}}
        parsing = []
        most = []
        guard = threading.Lock()
        original = schemas.metrics_page

        def slow(value, *, after, run_id):
            with guard:
                parsing.append(1)
                most.append(len(parsing))
            time.sleep(0.1)
            with guard:
                parsing.pop()
            return original(value, after=after, run_id=run_id)

        monkeypatch.setattr(schemas, "metrics_page", slow)

        def fetch():
            FleetClient(fake.address, KEY, "c0" * 16, machine=MACHINE, own_port=1).metrics("0a1b2c3d4e5f", 0)

        threads = [threading.Thread(target=fetch) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert len(most) == 4 and max(most) == 1
