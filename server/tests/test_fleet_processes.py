"""The same tiny run on two machines, with real lab processes (task 9 of the fleet plan).

Three `python -m modellab` processes on spare loopback ports, each with its own
temporary data folder (`fleet_processes.LabProcess`, never 8321 or 8399): a control lab
and two machines with fleet access on. The control lab makes the sample dataset, a
character tokeniser and a Tiny run of 40 steps; adds both machines with the keys read
from their data folders; sends the run to each with its data, advancing each send from
"the page" until done; follows both until finished; and checks each copy against the
local run. A third send waits in a busy machine's queue and is stopped there. Every
exchange crosses a real socket, signed. If a process cannot start, the test is skipped
with the reason; it never fails for that.
"""

from pathlib import Path

import pytest

from conftest import TINY_RUN_CONFIG
from fleet_processes import PAGE, LabProcess, StartFailed, wait

STEPS = 40
SETTLED = ("finished", "stopped", "failed", "interrupted")


@pytest.fixture
def labs(tmp_path):
    started = []
    try:
        try:
            for name, fleet in (("control", False), ("desk", True), ("pi", True)):
                process = LabProcess(tmp_path / name, fleet=fleet)
                started.append(process)
                process.start()
        except StartFailed as error:
            pytest.skip(f"a lab process could not start here: {error}")
        yield started
    finally:
        # Every process, also when a later one failed to start or the run was interrupted.
        for process in started:
            process.stop()


def _ready(client, path: str) -> bool:
    status = client.get(path).json().get("status")
    assert status != "failed", client.get(path).json()
    return status == "ready"


def _local_run(control) -> dict:
    client = control.client
    dataset = client.post("/api/datasets", json={"name": "Sample"}).json()
    wait(lambda: _ready(client, f"/api/datasets/{dataset['id']}"), timeout=120, what="the sample dataset")
    tokeniser = client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait(lambda: _ready(client, f"/api/tokenisers/{tokeniser['id']}"), timeout=120, what="the tokeniser")
    config = {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"], "steps": STEPS,
              "batch_size": 8, "eval_interval": 20, "checkpoint_interval": STEPS, "warmup_steps": 5}
    response = client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 200, response.text
    run_id = response.json()["id"]
    wait(lambda: client.get(f"/api/runs/{run_id}").json()["status"] in SETTLED, timeout=180, what="the local run")
    run = client.get(f"/api/runs/{run_id}").json()
    assert run["status"] == "finished", run
    return run


def _add(control, machine, name: str) -> str:
    added = control.client.post("/api/fleet/machines", headers={"X-Modellab-Page": "1"}, json={"name": name, "address": machine.url,
                                                             "key": machine.key()})
    assert added.status_code == 200, added.text
    return added.json()["machine"]


def _send(control, machine_id: str, run_id: str) -> dict:
    client = control.client
    shown = client.post(f"/api/fleet/machines/{machine_id}/send-preview", json={"run": run_id}, headers=PAGE)
    assert shown.status_code == 200, shown.text
    shown = shown.json()
    confirmed = client.post("/api/fleet/sends", json={
        "request_id": shown["request_id"], "confirmation": shown["confirmation"], "device": "auto",
        "send_data": True, "confirm_private": False}, headers=PAGE)
    assert confirmed.status_code == 200, confirmed.text

    def advanced():
        answer = client.post(f"/api/fleet/sends/{shown['request_id']}/advance", headers=PAGE)
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body["state"] in ("confirmed", "done"), body
        return body if body["state"] == "done" else None

    return {"preview": shown, "done": wait(advanced, timeout=180, interval=0.3, what="the send")}


def _follow(control, machine_id: str, run_id: str) -> dict:
    client = control.client

    def followed():
        answer = client.get(f"/api/fleet/runs/{machine_id}/{run_id}/progress", headers=PAGE)
        assert answer.status_code == 200, answer.text
        body = answer.json()
        assert body["error"] is None, body
        return body if body["run"]["settled"] and not any(body["more"].values()) else None

    return wait(followed, timeout=180, interval=0.5, what="the remote run to finish")["run"]


@pytest.mark.serial
def test_same_tiny_run_on_two_machines(labs):
    control, desk, pi = labs
    run = _local_run(control)
    machines = {"Desk": (_add(control, desk, "Desk"), desk), "Pi": (_add(control, pi, "Pi"), pi)}
    recorded = run["config"]["trained_on"]
    sent = {}
    for name, (machine_id, _) in machines.items():
        result = _send(control, machine_id, run["id"])
        preview = result["preview"]
        assert preview["needs"] == {"dataset": True, "tokeniser": True} and preview["address_kind"] == "loopback"
        assert result["done"]["left_on_machine"] == ["dataset", "tokeniser"]
        sent[name] = result["done"]["remote_run"]["run_id"]
    for name, (machine_id, process) in machines.items():
        view = _follow(control, machine_id, sent[name])
        assert view["status"] == "finished" and view["step"] == STEPS and view["machine_name"] == name
        assert view["trained_on"]["text_sha256"] == recorded["text_sha256"]
        assert view["trained_on"]["tokeniser_sha256"] == recorded["tokeniser_sha256"]
        copy = control.client.get(f"/api/fleet/runs/{machine_id}/{sent[name]}/copy").json()
        steps = [entry["row"]["step"] for entry in copy["rows"] if entry["row"]["type"] == "run.step"]
        assert steps == list(range(1, STEPS + 1))
        there = process.client.get(f"/api/runs/{sent[name]}").json()
        assert there["sent_by"] is not None and there["status"] == "finished"

    # A third send waits in a busy machine's queue, and is stopped there from here.
    desk_id = machines["Desk"][0]
    held = desk.client.get("/api/datasets").json()[0]["id"]
    tokeniser = desk.client.get("/api/tokenisers").json()[0]["id"]
    busy = desk.client.post("/api/runs", json={"kind": "gpt", "config": {
        **TINY_RUN_CONFIG, "dataset_id": held, "tokeniser_id": tokeniser, "steps": 100_000,
        "eval_interval": 100_000, "checkpoint_interval": 100_000, "save_initial": False, "batch_size": 2,
        "n_layer": 1, "n_embd": 16, "n_head": 1, "block_size": 16}})
    assert busy.status_code == 200, busy.text
    wait(lambda: desk.client.get(f"/api/runs/{busy.json()['id']}").json()["status"] == "running", timeout=60,
         what="the machine's own run to start")
    third = _send(control, desk_id, run["id"])
    assert third["preview"]["needs"] == {"dataset": False, "tokeniser": False}
    queued = third["done"]["remote_run"]["run_id"]
    assert desk.client.get(f"/api/runs/{queued}").json()["status"] == "queued"
    stopped = control.client.post(f"/api/fleet/runs/{desk_id}/{queued}/stop", headers=PAGE).json()
    assert stopped["error"] is None and stopped["run"]["status"] == "stopped"
    assert desk.client.get(f"/api/runs/{queued}").json()["status"] == "stopped"
    desk.client.post(f"/api/runs/{busy.json()['id']}/stop")
    # The runs sent away are never runs of the control lab's own.
    assert [item["id"] for item in control.client.get("/api/runs").json()] == [run["id"]]
    assert len(control.client.get("/api/fleet/runs").json()) == 3


def test_a_lab_process_is_stopped_when_its_start_is_interrupted(tmp_path, monkeypatch):
    """An interrupt (Ctrl-C) or any error while waiting for a lab to answer stops it: the
    process is in its own session, so nothing else would."""
    import subprocess

    import fleet_processes

    started = []

    class Child:
        returncode = None

        def __init__(self, *args, **kwargs):
            self.pid = 999_999_999
            self.stopped = False
            started.append(self)

        def poll(self):
            return 0 if self.stopped else None

        def terminate(self):
            self.stopped = True

        def kill(self):
            self.stopped = True

        def wait(self, timeout=None):
            return 0

    def interrupted(self, path):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "Popen", Child)
    monkeypatch.setattr(fleet_processes.httpx.Client, "get", interrupted)
    process = fleet_processes.LabProcess(tmp_path / "lab", port=18_999)
    with pytest.raises(KeyboardInterrupt):
        process.start()
    assert started and started[0].stopped and process.process is None


def test_the_owners_ports_are_refused():
    import fleet_processes

    for port in (8321, 8399):
        with pytest.raises(ValueError):
            fleet_processes.LabProcess(Path("/nonexistent"), port=port)
