"""A machine queues, reports and stops the runs a control lab sent (task 6 of
`docs/superpowers/plans/2026-12-20-fleet-of-machines.md`).

A sent run is an ordinary GPT run on the machine, checked exactly as one started in
the machine's own browser; the same request id always answers the same run (also at
once, and after a restart); a control lab sees and stops only the runs it sent, and
anything else answers the same `fleet_not_yours`. Requests are signed with
`fleet_signing.py`; `test_real_client_*` drive the operations with the control lab's
own `FleetClient` against the machine's app in process. Every lab has its own
temporary data folder; nothing opens a port.
"""

import getpass
import json
import socket
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_HOSTS, TINY_RUN_CONFIG
from fleet_signing import CONTROLLER, answer_is_signed, sign_request
from modellab import access
from modellab.app import create_app
from modellab.config import available_devices
from modellab.datasets.store import get_dataset, split_text_sha256
from modellab.fleet import addresses, client as fleet_client, peer_auth, peer_run_routes, received, schemas
from modellab.fleet.client import FleetClient
from modellab.fleet.errors import FleetError
from modellab.fleet.protocol import PEER_PREFIX
from modellab.tokenisers.store import tokeniser_sha256
from modellab.training.environment import FIELDS as ENVIRONMENT_FIELDS
from shared_deletion import delete_item
from test_runs_api import get_run, wait_for, wait_for_status

OTHER = "d1" * 16
SETTLED = ("finished", "stopped", "failed")
REPORT_FIELDS = {"run_id", "status", "step", "total_steps", "error", "losses", "hardware_summary", "environment",
                 "trained_on"}
SETTINGS = {key: value for key, value in TINY_RUN_CONFIG.items() if key not in ("dataset_id", "tokeniser_id")}
LONG_STEPS = 20_000
"""A sent run long enough to be stopped while it trains: the most steps a machine takes
from a control lab (`run_limits.MAX_STEPS`)."""
SHORT = {**SETTINGS, "steps": 4, "batch_size": 4, "eval_interval": 2, "checkpoint_interval": 2}
_ENV = ("MODELLAB_FLEET_PEER", "MODELLAB_NETWORK", "MODELLAB_BIND", "MODELLAB_CONTAINER", "MODELLAB_ROOTS",
        "MODELLAB_HOSTS", "MODELLAB_REQUIRE_ACCESS_TOKEN")


@dataclass
class Machine:
    app: object
    client: TestClient
    data_dir: Path
    key: str
    machine: str
    data: dict  # the identities of a ready dataset and tokeniser held here
    ids: tuple[str, str]  # their ids here

    def send(self, method: str, op: str, body: object = None, *, query: str = "", controller: str = CONTROLLER,
             raw: bytes | None = None):
        content = raw if raw is not None else (b"" if body is None else json.dumps(body).encode())
        request = sign_request(self.key, target=self.machine, method=method, op=op, query=query, body=content, controller=controller)
        response = request.send(self.client)
        assert answer_is_signed(response, key=self.key, machine=self.machine, request=request), response.text
        return response

    def post_run(self, request_id: str, settings: dict | None = None, *, controller: str = CONTROLLER,
                 data: dict | None = None, name: str = "Sent run", controller_name: str = "Laptop"):
        return self.send("POST", "runs", {
            "request_id": request_id, "name": name, "controller_name": controller_name,
            "settings": SHORT if settings is None else settings, "data": data or self.data,
        }, controller=controller)

    def run_dirs(self) -> set[str]:
        runs = self.data_dir / "runs"
        return {path.name for path in runs.iterdir() if len(path.name) == 12} if runs.is_dir() else set()


def _hold_data(client: TestClient, data_dir: Path) -> tuple[dict, tuple[str, str]]:
    dataset = client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    wait_for(lambda: client.get(f"/api/tokenisers/{tokeniser['id']}").json().get("status") == "ready")
    info = get_dataset(data_dir, dataset["id"])
    data = {"train": split_text_sha256(data_dir, info, "train"), "validation": split_text_sha256(data_dir, info, "val"),
            "tokeniser": tokeniser_sha256(data_dir, tokeniser["id"])}
    return data, (dataset["id"], tokeniser["id"])


@pytest.fixture
def fleet_env(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODELLAB_FLEET_PEER", "1")
    monkeypatch.setattr(access, "DELAY_SECONDS", 0)
    return monkeypatch


def _data(tmp_path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir(mode=0o700, exist_ok=True)
    return folder


@pytest.fixture
def machine(fleet_env, tmp_path):
    app = create_app(_data(tmp_path), allowed_hosts=TEST_HOSTS)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        data, ids = _hold_data(client, app.state.data_dir)
        yield Machine(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine, data, ids)
        _settle_everything(client)


def _settle_everything(client: TestClient) -> None:
    for run in client.get("/api/runs").json():
        if run["status"] in ("queued", "running", "paused"):
            client.post(f"/api/runs/{run['id']}/stop")
    for run in client.get("/api/runs").json():
        wait_for_status(client, run["id"], *SETTLED, "interrupted")


def _rid(n: int) -> str:
    return f"{n:032x}"


def _code(response) -> str:
    return response.json()["error"]["code"]


def _occupy(machine: Machine) -> str:
    """A long run of the machine's own, training, so later runs wait in the queue."""
    response = machine.client.post("/api/runs", json={"kind": "gpt", "config": {
        **TINY_RUN_CONFIG, "dataset_id": machine.ids[0], "tokeniser_id": machine.ids[1], "steps": 100_000,
        "eval_interval": 100_000, "checkpoint_interval": 100_000, "save_initial": False, "batch_size": 2,
        "n_layer": 1, "n_embd": 16, "n_head": 1, "block_size": 16}})
    assert response.status_code == 200, response.json()
    wait_for_status(machine.client, response.json()["id"], "running")
    return response.json()["id"]


# ---------------------------------------------------------------- admission


def test_sent_run_is_queued_with_the_machines_own_ids(machine):
    response = machine.post_run(_rid(1))
    assert response.status_code == 200, response.json()
    answer = response.json()
    assert answer.keys() == {"run_id", "status"}
    run = wait_for_status(machine.client, answer["run_id"], *SETTLED)
    assert run["status"] == "finished", run["error"]
    assert run["kind"] == "gpt"
    assert (run["config"]["dataset_id"], run["config"]["tokeniser_id"]) == machine.ids
    trained_on = run["config"]["trained_on"]
    assert trained_on["text_sha256"] == {"train": machine.data["train"], "validation": machine.data["validation"]}
    assert trained_on["tokeniser_sha256"] == machine.data["tokeniser"]
    assert tuple(run["environment"]) == ENVIRONMENT_FIELDS
    assert run["sent_by"] == {"name": "Laptop"}
    record = json.loads((machine.data_dir / "fleet" / "received" / CONTROLLER / "runs" /
                         f"{answer['run_id']}.json").read_text())
    assert record["controller"] == CONTROLLER and record["request_id"] == _rid(1)
    assert record["data_identities"] == machine.data


def test_resend_with_same_request_id_returns_the_same_run(machine):
    first = machine.post_run(_rid(2)).json()
    second = machine.post_run(_rid(2)).json()
    assert second["run_id"] == first["run_id"]
    # Two at once with a new id: one run.
    answers = []

    def send():
        answers.append(machine.post_run(_rid(3)).json())

    threads = [threading.Thread(target=send) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len({answer["run_id"] for answer in answers}) == 1
    assert len(machine.run_dirs()) == 2


def test_request_id_reused_with_other_settings_is_refused(machine):
    first = machine.post_run(_rid(4))
    assert first.status_code == 200
    again = machine.post_run(_rid(4), {**SHORT, "seed": 7})
    assert again.status_code == 409 and _code(again) == "fleet_request_reused"
    assert len(machine.run_dirs()) == 1


def test_crash_between_record_and_run_is_finished_on_retry(machine, monkeypatch):
    worker = machine.app.state.worker
    real = worker.create_runs

    def crash(runs):
        raise RuntimeError("the lab stopped here")

    monkeypatch.setattr(worker, "create_runs", crash)
    failed = machine.post_run(_rid(5))
    assert failed.status_code == 500 and _code(failed) == "internal_error"
    recorded = json.loads((machine.data_dir / "fleet" / "received" / "requests" /
                           f"{CONTROLLER}-{_rid(5)}.json").read_text())
    assert recorded["state"] == "admitting"
    assert machine.run_dirs() == set()
    monkeypatch.setattr(worker, "create_runs", real)
    retried = machine.post_run(_rid(5))
    assert retried.status_code == 200
    assert retried.json()["run_id"] == recorded["run_id"]

    # The run made, then the lab stopped before recording it: the retry answers that run.
    real_write = received._write

    def stop_at_the_record(data_dir, parts, name, record):
        if parts[-1] == "runs":
            raise OSError("the lab stopped here")
        real_write(data_dir, parts, name, record)

    monkeypatch.setattr(received, "_write", stop_at_the_record)
    failed = machine.post_run(_rid(6))
    assert failed.status_code == 500
    made = machine.run_dirs() - {recorded["run_id"]}
    assert len(made) == 1
    monkeypatch.setattr(received, "_write", real_write)
    retried = machine.post_run(_rid(6))
    assert retried.status_code == 200 and retried.json()["run_id"] in made
    assert len(machine.run_dirs()) == 2
    assert get_run(machine.client, retried.json()["run_id"])["sent_by"] == {"name": "Laptop"}


def test_every_operation_is_idempotent_across_a_restart(fleet_env, tmp_path):
    data_dir = _data(tmp_path)
    app = create_app(data_dir, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        data, ids = _hold_data(client, app.state.data_dir)
        key, identity = app.state.fleet.key, app.state.fleet.machine
        blocker = Machine(app, client, app.state.data_dir, key, identity, data, ids)
        occupying = _occupy(blocker)
        body = json.dumps({"request_id": _rid(7), "name": "Sent", "controller_name": "Laptop", "settings": SHORT,
                           "data": data}).encode()
        create = sign_request(key, target=identity, method="POST", op="runs", body=body)
        made = create.send(client)
        assert made.status_code == 200 and made.json()["status"] == "queued"
        run_id = made.json()["run_id"]
        stop = sign_request(key, target=identity, method="POST", op=f"runs/{run_id}/stop")
        assert stop.send(client).json() == {"run_id": run_id, "status": "stopped"}
        client.post(f"/api/runs/{occupying}/stop")
        wait_for_status(client, occupying, *SETTLED)
    # A new app on the same data folder: its nonce memory is empty, so both replays pass.
    app = create_app(data_dir, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        again = create.send(client)
        assert again.status_code == 200 and again.json() == {"run_id": run_id, "status": "stopped"}
        assert stop.send(client).json() == {"run_id": run_id, "status": "stopped"}
        assert len([run for run in client.get("/api/runs").json() if run["sent_by"]]) == 1


def test_refused_request_answers_the_same_refusal_on_retry(fleet_env, tmp_path):
    app = create_app(_data(tmp_path), allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        machine = Machine(app, client, app.state.data_dir, app.state.fleet.key, app.state.fleet.machine, {}, ("", ""))
        wanted = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}
        refused = machine.post_run(_rid(8), data=wanted)
        assert refused.status_code == 409 and _code(refused) == "fleet_data_missing"
        # The data arrives; the same request id still answers its refusal.
        data, _ = _hold_data(client, app.state.data_dir)
        refused_again = machine.post_run(_rid(8), data=wanted)
        assert refused_again.status_code == 409 and refused_again.json() == refused.json()
        assert machine.run_dirs() == set()
        made = machine.post_run(_rid(9), data=data)
        assert made.status_code == 200
        _settle_everything(client)


def test_refused_requests_are_remembered_only_up_to_a_limit(machine, monkeypatch):
    monkeypatch.setattr(received, "MAX_REFUSED", 2)
    wanted = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}
    for n in range(10, 14):
        assert machine.post_run(_rid(n), data=wanted).status_code == 409
    refused = machine.data_dir / "fleet" / "received" / "refused"
    assert len(list(refused.iterdir())) == 2


@pytest.mark.parametrize("field", [
    "token_location_id", "checkpoint_location_id", "token_read_mode", "dataset_id", "tokeniser_id", "trained_on",
    "training_lesson", "native_fine_tuning", "tiny_laboratory", "gpt2_product", "input_evidence", "kind", "unknown",
])
def test_refused_settings_fields(machine, field):
    response = machine.post_run(_rid(20), {**SHORT, field: "local"})
    assert response.status_code == 422 and _code(response) == "invalid_request"
    assert f"settings.{field}" in response.json()["error"]["message"]
    assert machine.run_dirs() == set()
    assert not (machine.data_dir / "fleet" / "received").exists()


@pytest.mark.parametrize("body", [
    {"request_id": _rid(21), "name": "x", "controller_name": "y", "settings": SHORT},
    {"request_id": "A" * 32, "name": "x", "controller_name": "y", "settings": SHORT, "data": {}},
    {"request_id": _rid(21), "name": 3, "controller_name": "y", "settings": SHORT, "data": {}},
    {"request_id": _rid(21), "name": "x", "controller_name": "y", "settings": [], "data": {}},
    {"request_id": _rid(21), "name": "x", "controller_name": "y", "settings": SHORT, "data": {}, "kind": "gpt"},
])
def test_malformed_bodies_are_refused(machine, body):
    response = machine.send("POST", "runs", body)
    assert response.status_code == 422 and _code(response) == "invalid_request"
    assert machine.run_dirs() == set()


def _unavailable_device() -> str:
    for device in ("cuda", "mps"):
        if device not in available_devices():
            return device
    pytest.skip("this computer has every device the lab knows, so none can be refused")


@pytest.mark.parametrize("change", [
    {"device": "unavailable"},
    {"n_layer": 13},
    {"n_embd": 30, "n_head": 4},
    {"block_size": 1025},
    {"dropout": 0.9},
    {"steps": 0},
    {"learning_rate": "fast"},
    {"sampling": "epochs", "batch_size": 512},
    {"sample_prompt": ""},
])
def test_settings_get_exactly_the_browsers_checks(machine, change, monkeypatch):
    """Within the limits a run from a control lab is held to (`run_limits`, lifted here past
    the GPT kind's own ranges so the kind's checks are reached), the browser's checks."""
    from modellab.fleet import run_limits

    monkeypatch.setattr(run_limits, "MAX_CONTEXT", 10**9)
    monkeypatch.setattr(run_limits, "MAX_BATCH_TOKENS", 10**9)
    if change.get("device") == "unavailable":
        change = {"device": _unavailable_device()}
    fleet = machine.post_run(_rid(30), {**SHORT, **change})
    browser = machine.client.post("/api/runs", json={"kind": "gpt", "config": {
        **SHORT, **change, "dataset_id": machine.ids[0], "tokeniser_id": machine.ids[1]}})
    assert browser.status_code >= 400
    assert (fleet.status_code, fleet.json()) == (browser.status_code, browser.json())
    assert machine.run_dirs() == set()


def test_measuring_weight_updates_on_cuda_is_refused_in_the_labs_own_words(machine, monkeypatch):
    """Measuring weight updates has not been checked on CUDA: a machine whose device is CUDA
    refuses the run before creating it, and the control lab gets the fixed words."""
    from modellab.training import worker

    monkeypatch.setattr(worker, "pick_device", lambda *_: "cuda")
    response = machine.post_run(_rid(32), {**SHORT, "device": "cuda", "measure_weight_updates": True})
    assert response.status_code == 422 and _code(response) == "weight_update_device"
    assert response.json()["error"] == {
        "code": "weight_update_device",
        "message": "Measuring weight updates has been checked on the CPU and on Apple's graphics processor (MPS) "
                   "only. It has not been checked on an NVIDIA graphics processor (CUDA).",
        "hint": "Choose cpu or mps, or switch off Measure weight updates."}
    assert machine.run_dirs() == set()


def test_device_not_on_this_machine_is_refused(machine):
    device = _unavailable_device()
    response = machine.post_run(_rid(31), {**SHORT, "device": device})
    assert response.status_code == 400 and _code(response) == "device_unavailable"
    assert response.json()["error"]["message"] == f"The device {device!r} is not available on this machine."


def test_queue_full_is_the_ordinary_refusal(machine):
    occupying = _occupy(machine)
    config = {**SHORT, "dataset_id": machine.ids[0], "tokeniser_id": machine.ids[1]}
    for _ in range(10):
        assert machine.client.post("/api/runs", json={"kind": "gpt", "config": config}).status_code == 200
    fleet = machine.post_run(_rid(32))
    browser = machine.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert fleet.status_code == 409 and _code(fleet) == "queue_full"
    assert fleet.json() == browser.json()
    machine.client.post(f"/api/runs/{occupying}/stop")


# ---------------------------------------------------------------- seeing only one's own runs


def _finished_sent_run(machine: Machine, request_id: str, settings: dict | None = None) -> str:
    response = machine.post_run(request_id, settings)
    assert response.status_code == 200, response.json()
    run = wait_for_status(machine.client, response.json()["run_id"], *SETTLED)
    assert run["status"] == "finished", run["error"]
    return run["id"]


def _every_read(machine: Machine, run_id: str, controller: str) -> list:
    return [
        machine.send("GET", f"runs/{run_id}", controller=controller),
        machine.send("GET", f"runs/{run_id}/metrics", query="after=0", controller=controller),
        machine.send("GET", f"runs/{run_id}/hardware", query="after=0", controller=controller),
        machine.send("POST", f"runs/{run_id}/stop", controller=controller),
    ]


def test_another_controllers_run_is_invisible(machine):
    run_id = _finished_sent_run(machine, _rid(40))
    nobody = "0" * 12
    for theirs, absent in zip(_every_read(machine, run_id, OTHER), _every_read(machine, nobody, OTHER), strict=True):
        assert theirs.status_code == 404 and _code(theirs) == "fleet_not_yours"
        # Byte for byte the answer for a run that does not exist: nothing tells them apart.
        assert theirs.content == absent.content
    status = machine.send("GET", "status", controller=OTHER).json()
    assert status["active"] is None or (status["active"]["sent_by_you"] is False and status["active"]["run_id"] is None)
    # The same request id from another control lab is another request.
    other = machine.post_run(_rid(40), controller=OTHER)
    assert other.status_code == 200 and other.json()["run_id"] != run_id


def test_machines_own_run_is_invisible_to_controllers(machine):
    own = _occupy(machine)
    nobody = "0" * 12
    for answer, absent in zip(_every_read(machine, own, CONTROLLER), _every_read(machine, nobody, CONTROLLER),
                              strict=True):
        assert answer.status_code == 404 and answer.content == absent.content
    assert get_run(machine.client, own)["status"] == "running"  # the stop did nothing
    active = machine.send("GET", "status").json()["active"]
    assert active["run_id"] is None and active["sent_by_you"] is False
    machine.client.post(f"/api/runs/{own}/stop")


def test_status_names_the_run_this_controller_sent(machine):
    settings = {**SETTINGS, "steps": LONG_STEPS, "eval_interval": 100_000, "checkpoint_interval": 100_000,
                "save_initial": False, "batch_size": 2, "n_layer": 1, "n_embd": 16, "n_head": 1, "block_size": 16}
    run_id = machine.post_run(_rid(41), settings).json()["run_id"]
    wait_for_status(machine.client, run_id, "running")
    mine = machine.send("GET", "status").json()["active"]
    assert (mine["run_id"], mine["sent_by_you"], mine["kind"]) == (run_id, True, "gpt")
    theirs = machine.send("GET", "status", controller=OTHER).json()["active"]
    assert (theirs["run_id"], theirs["sent_by_you"]) == (None, False)
    assert {key: value for key, value in theirs.items() if key not in ("run_id", "sent_by_you", "step")} == \
        {key: value for key, value in mine.items() if key not in ("run_id", "sent_by_you", "step")}
    machine.send("POST", f"runs/{run_id}/stop")


def test_deleted_run_answers_gone(machine):
    run_id = _finished_sent_run(machine, _rid(42))
    assert delete_item(machine.client, "run", run_id).status_code == 200
    for answer in _every_read(machine, run_id, CONTROLLER):
        assert answer.status_code == 410 and _code(answer) == "fleet_run_deleted"
    resend = machine.post_run(_rid(42))
    assert resend.status_code == 410 and _code(resend) == "fleet_run_deleted"
    assert machine.run_dirs() == set()
    for answer in _every_read(machine, run_id, OTHER):
        assert answer.status_code == 404 and _code(answer) == "fleet_not_yours"


# ---------------------------------------------------------------- the report and its pages


def test_report_holds_the_design_fields_and_nothing_of_the_machines(machine):
    run_id = _finished_sent_run(machine, _rid(50))
    response = machine.send("GET", f"runs/{run_id}")
    report = response.json()
    assert report.keys() == REPORT_FIELDS
    assert report["status"] == "finished" and report["step"] == report["total_steps"] == 4
    assert report["trained_on"] == {"text_sha256": {"train": machine.data["train"],
                                                    "validation": machine.data["validation"]},
                                    "tokeniser_sha256": machine.data["tokeniser"], "dataset_private": False}
    assert report["hardware_summary"].keys() == {"peak_rss_bytes", "peak_gpu_bytes", "mean_tokens_per_s",
                                                  "duration_s", "device"}
    assert tuple(report["environment"]) == ENVIRONMENT_FIELDS
    assert report["environment"]["lab_version"] == get_run(machine.client, run_id)["environment"]["lab_version"]
    assert schemas.run_report(schemas.load_json(response.content), run_id=run_id).run_id == run_id
    _assert_nothing_of_the_machine(machine, response.content)


def _assert_nothing_of_the_machine(machine: Machine, raw: bytes) -> None:
    text = raw.decode()
    for secret in (str(machine.data_dir), str(machine.data_dir.resolve()), socket.gethostname(), getpass.getuser(),
                   machine.ids[0], machine.ids[1], "Sample", str(Path.home())):
        assert secret not in text


def test_failed_runs_error_names_no_path(machine):
    run_id = _finished_sent_run(machine, _rid(51))
    store = machine.app.state.worker.store
    store.set_status(run_id, "failed", {"code": "training_failed",
                                        "message": f"Training failed: [Errno 2] {machine.data_dir}/runs/x",
                                        "hint": f"See {socket.gethostname()}"})
    report = machine.send("GET", f"runs/{run_id}").json()
    assert report["error"]["code"] == "training_failed"
    _assert_nothing_of_the_machine(machine, json.dumps(report).encode())
    store.set_status(run_id, "failed", {"code": "device_unavailable", "message": "The device 'cuda' is not here.",
                                        "hint": "Choose one of: cpu."})
    assert machine.send("GET", f"runs/{run_id}").json()["error"] == {
        "code": "device_unavailable", "message": "The device 'cuda' is not here.", "hint": "Choose one of: cpu."}


def test_metrics_pages_are_bounded(machine):
    run_id = _finished_sent_run(machine, _rid(52))
    store = machine.app.state.worker.store
    existing = len(store.read_metrics(run_id))
    for step in range(2_500 - existing):
        store.append_metric(run_id, {"type": "run.step", "run_id": run_id, "step": 10 + step, "loss": 1.0})
    first = machine.send("GET", f"runs/{run_id}/metrics", query="after=0").json()
    assert len(first["rows"]) == 2_000 and first["next"] == 2_000 and first["more"] is True
    second = machine.send("GET", f"runs/{run_id}/metrics", query="after=2000").json()
    assert len(second["rows"]) == 500 and second["next"] == 2_500 and second["more"] is False
    assert first["rows"] + second["rows"] == store.read_metrics(run_id)
    beyond = machine.send("GET", f"runs/{run_id}/metrics", query="after=9000").json()
    assert beyond == {"rows": [], "next": 9_000, "more": False}
    # A line still being written is not a row yet.
    with open(machine.data_dir / "runs" / run_id / "metrics.jsonl", "a") as file:
        file.write('{"type": "run.step", "st')
    assert machine.send("GET", f"runs/{run_id}/metrics", query="after=2500").json()["rows"] == []
    for bad in ("after=01", "after=-1", "before=1"):
        refused = machine.client.get(f"{PEER_PREFIX}runs/{run_id}/metrics?{bad}")
        assert refused.status_code in (401, 422)
    unknown = machine.send("GET", f"runs/{run_id}/metrics", query="before=1")
    assert unknown.status_code == 422 and _code(unknown) == "invalid_request"


def test_pages_are_bounded_in_bytes(machine, monkeypatch):
    run_id = _finished_sent_run(machine, _rid(53))
    store = machine.app.state.worker.store
    for step in range(40):
        store.append_metric(run_id, {"type": "run.eval", "run_id": run_id, "step": 100 + step, "sample": "é" * 900})
    longest = max(len(line) + 1 for line in (machine.data_dir / "runs" / run_id / "metrics.jsonl").read_bytes()
                  .splitlines())
    budget = 3 * longest
    monkeypatch.setattr(peer_run_routes, "METRICS_ROW_BYTES", budget)
    seen, after, pages = [], 0, 0
    while True:
        response = machine.send("GET", f"runs/{run_id}/metrics", query=f"after={after}")
        page = response.json()
        assert response.status_code == 200, page
        assert len(response.content) <= budget + peer_run_routes.PAGE_SLACK
        assert sum(len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()) + 1
                   for row in page["rows"]) <= budget
        seen += page["rows"]
        pages += 1
        after = page["next"]
        if not page["more"]:
            break
    assert seen == store.read_metrics(run_id)
    assert pages > 2
    monkeypatch.setattr(peer_run_routes, "METRICS_ROW_BYTES", 100)
    too_large = machine.send("GET", f"runs/{run_id}/metrics", query="after=10")
    assert too_large.status_code == 500 and _code(too_large) == "fleet_row_too_large"


def test_answer_caps_are_no_larger_than_the_clients():
    caps = {(operation.method, operation.path): operation.answer_cap for operation in peer_run_routes.routes.operations}
    assert caps == {
        ("POST", "runs"): fleet_client.ANSWER_CAPS["small"],
        ("GET", "runs/{run_id}"): fleet_client.ANSWER_CAPS["run"],
        ("GET", "runs/{run_id}/metrics"): fleet_client.ANSWER_CAPS["metrics"],
        ("GET", "runs/{run_id}/hardware"): fleet_client.ANSWER_CAPS["hardware"],
        ("POST", "runs/{run_id}/stop"): fleet_client.ANSWER_CAPS["small"],
    }
    requests = {(operation.method, operation.path): operation.request_cap
                for operation in peer_run_routes.routes.operations}
    assert requests[("POST", "runs")] == fleet_client.REQUEST_CAPS["runs"]
    assert peer_run_routes.PAGE_ROWS == schemas.PAGE_ROWS == 2_000


# ---------------------------------------------------------------- stop


def test_stop_of_queued_run_is_immediate(machine):
    occupying = _occupy(machine)
    run_id = machine.post_run(_rid(60)).json()["run_id"]
    assert get_run(machine.client, run_id)["status"] == "queued"
    assert machine.send("POST", f"runs/{run_id}/stop").json() == {"run_id": run_id, "status": "stopped"}
    assert get_run(machine.client, run_id)["status"] == "stopped"
    assert get_run(machine.client, occupying)["status"] == "running"
    machine.client.post(f"/api/runs/{occupying}/stop")


def test_stop_of_settled_run_changes_nothing(machine):
    run_id = _finished_sent_run(machine, _rid(61))
    status = (machine.data_dir / "runs" / run_id / "status.json").read_bytes()
    assert machine.send("POST", f"runs/{run_id}/stop").json() == {"run_id": run_id, "status": "finished"}
    assert (machine.data_dir / "runs" / run_id / "status.json").read_bytes() == status


def test_stop_of_a_training_run_stops_it(machine):
    settings = {**SETTINGS, "steps": LONG_STEPS, "eval_interval": 100_000, "checkpoint_interval": 100_000,
                "save_initial": False, "batch_size": 2, "n_layer": 1, "n_embd": 16, "n_head": 1, "block_size": 16}
    run_id = machine.post_run(_rid(62), settings).json()["run_id"]
    wait_for_status(machine.client, run_id, "running")
    assert machine.send("POST", f"runs/{run_id}/stop").json()["run_id"] == run_id
    assert wait_for_status(machine.client, run_id, *SETTLED)["status"] == "stopped"


# ---------------------------------------------------------------- names


def test_names_are_cleaned(machine):
    response = machine.post_run(_rid(70), name="Run‮\nname", controller_name="Lap‮top\n" + "x" * 200)
    run_id = response.json()["run_id"]
    record = json.loads((machine.data_dir / "fleet" / "received" / CONTROLLER / "runs" / f"{run_id}.json")
                        .read_text(encoding="utf-8"))
    assert record["name"] == "Runname"
    assert record["controller_name"] == ("Laptop" + "x" * 200)[:80]
    assert get_run(machine.client, run_id)["sent_by"] == {"name": record["controller_name"]}


def test_machines_runs_list_marks_sent_by(machine):
    own = _occupy(machine)
    sent = machine.post_run(_rid(71), controller_name="Office lab").json()["run_id"]
    listed = {run["id"]: run["sent_by"] for run in machine.client.get("/api/runs").json()}
    assert listed == {own: None, sent: {"name": "Office lab"}}
    assert get_run(machine.client, own)["sent_by"] is None
    assert machine.client.post(f"/api/runs/{sent}/stop").json()["sent_by"] == {"name": "Office lab"}
    machine.client.post(f"/api/runs/{own}/stop")


def test_runs_list_is_unchanged_without_any_sent_run(tmp_path, monkeypatch):
    monkeypatch.delenv("MODELLAB_FLEET_PEER", raising=False)
    app = create_app(_data(tmp_path), allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        _, ids = _hold_data(client, app.state.data_dir)
        run = client.post("/api/runs", json={"kind": "gpt", "config": {**SHORT, "dataset_id": ids[0],
                                                                          "tokeniser_id": ids[1]}}).json()
        assert run["sent_by"] is None
        wait_for_status(client, run["id"], *SETTLED)
        assert not (app.state.data_dir / "fleet").exists()
        assert client.get(f"{PEER_PREFIX}runs").status_code == 404


# ---------------------------------------------------------------- the control lab's own client


def _client(machine: Machine, controller: str = CONTROLLER) -> FleetClient:
    address = addresses.parse_address("http://127.0.0.1:18371")
    return FleetClient(address, machine.key, controller, machine=machine.machine, own_port=18372,
                       transport=machine.client._transport)


def _all_rows(read, run_id: str) -> list[dict]:
    rows, after = [], 0
    while True:
        try:
            page = read(run_id, after)
        except FleetError as error:
            raise AssertionError(error.detail) from None
        rows += page.rows
        after = page.next
        if not page.more:
            return rows


def test_real_client_reads_a_real_run(machine):
    settings = {**SHORT, "measure_phases": True, "record_layer_gradients": True, "measure_weight_updates": True,
                "snapshot_interval": 1}
    fleet = _client(machine)
    made = fleet.create_run(request_id=_rid(80), name="Real", controller_name="Laptop", settings=settings,
                            data=machine.data)
    assert fleet.create_run(request_id=_rid(80), name="Real", controller_name="Laptop", settings=settings,
                            data=machine.data).run_id == made.run_id
    finished = wait_for_status(machine.client, made.run_id, *SETTLED)
    assert finished["status"] == "finished", finished["error"]
    report = fleet.run(made.run_id)
    assert report.status == "finished" and report.step == 4 and report.error is None
    assert report.hardware_summary["device"] == "cpu"
    assert report.environment["when"] == "admitted"
    assert report.trained_on["tokeniser_sha256"] == machine.data["tokeniser"]
    store = machine.app.state.worker.store
    metrics = _all_rows(fleet.metrics, made.run_id)
    assert [row["type"] for row in metrics] == [row["type"] for row in store.read_metrics(made.run_id)]
    assert {"run.step", "run.eval", "run.checkpoint", "run.snapshot"} <= {row["type"] for row in metrics}
    # Rows as the lab writes them, layer gradient names with their spaces included.
    assert metrics[0]["layer_grad_norms"].keys() >= {"embeddings", "block 1", "final layer norm"}
    hardware = _all_rows(fleet.hardware, made.run_id)
    assert {row["type"] for row in hardware} == {"run.hardware", "run.phases"}
    assert all(isinstance(row["session"], str) for row in hardware)
    assert len(hardware) == len([line for line in (machine.data_dir / "runs" / made.run_id / "hardware.jsonl")
                                 .read_text().splitlines() if line.strip()])
    assert fleet.stop(made.run_id).status == "finished"


def test_real_client_relays_refusals(machine):
    run_id = _finished_sent_run(machine, _rid(81))
    other = _client(machine, OTHER)
    for call in (lambda: other.run(run_id), lambda: other.metrics(run_id, 0), lambda: other.hardware(run_id, 0),
                 lambda: other.stop(run_id)):
        with pytest.raises(FleetError) as caught:
            call()
        assert caught.value.code == "fleet_refused"
        assert caught.value.detail["machine_code"] == "fleet_not_yours"
    with pytest.raises(FleetError) as caught:
        _client(machine).create_run(request_id=_rid(82), name="x", controller_name="y",
                                    settings={**SHORT, "token_read_mode": "mapped"}, data=machine.data)
    assert caught.value.detail["machine_code"] == "invalid_request"


def test_real_client_queues_and_stops(machine):
    occupying = _occupy(machine)
    fleet = _client(machine)
    made = fleet.create_run(request_id=_rid(83), name="Queued", controller_name="Laptop", settings=SHORT,
                            data=machine.data)
    assert made.status == "queued"
    assert fleet.status().queued >= 1
    assert fleet.stop(made.run_id).status == "stopped"
    assert fleet.run(made.run_id).status == "stopped"
    machine.client.post(f"/api/runs/{occupying}/stop")


def test_peer_auth_still_guards_the_run_routes(machine):
    unsigned = machine.client.post(f"{PEER_PREFIX}runs", json={})
    assert unsigned.status_code == 401
    assert peer_auth.find_operation(peer_run_routes.routes.operations, "GET",
                                    f"{PEER_PREFIX}runs/0a1b2c3d4e5f/metrics").answer_cap == \
        fleet_client.ANSWER_CAPS["metrics"]


# ---------------------------------------------------------------- review of 21 December 2026


def test_resend_of_an_unreadable_run_names_no_path(machine):
    """A run's record the store cannot read raises `run_unreadable`, whose hint names the
    data folder: a resend of its request id must relay only the code."""
    run_id = _finished_sent_run(machine, _rid(90))
    (machine.data_dir / "runs" / run_id / "status.json").write_text("{not json")
    resend = machine.post_run(_rid(90))
    assert resend.status_code >= 400
    assert _code(resend) == "run_unreadable"
    _assert_nothing_of_the_machine(machine, resend.content)
    for answer in _every_read(machine, run_id, CONTROLLER):
        _assert_nothing_of_the_machine(machine, answer.content)


def test_every_gpt_setting_is_chosen_on_purpose():
    """The settings a control lab may send are a written list, not the GPT kind's fields:
    a field added to the kind later fails here until it is put in one list or the other,
    and until then the machine refuses it."""
    from modellab.kinds.gpt_kind import FIELDS

    names = {field["name"] for field in FIELDS}
    assert peer_run_routes.SETTINGS | set(peer_run_routes.REFUSED_SETTINGS) == names
    # Written out here too, so the list cannot quietly become "every field but these".
    assert peer_run_routes.SETTINGS == {
        "n_layer", "n_head", "n_embd", "block_size", "dropout", "batch_size", "steps", "learning_rate", "warmup_steps",
        "weight_decay", "grad_clip", "seed", "sampling", "eval_interval", "checkpoint_interval", "save_initial",
        "snapshot_interval", "sample_prompt", "device", "measure_phases", "measure_weight_updates",
        "record_layer_gradients", "use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp",
        "tie_weights",
    }
    assert not peer_run_routes.SETTINGS & set(peer_run_routes.REFUSED_SETTINGS)


def test_a_setting_the_list_does_not_name_is_refused(machine, monkeypatch):
    monkeypatch.setattr(peer_run_routes, "SETTINGS", peer_run_routes.SETTINGS - {"sample_prompt"})
    response = machine.post_run(_rid(91), SHORT)
    assert response.status_code == 422 and "settings.sample_prompt" in response.json()["error"]["message"]
    assert machine.run_dirs() == set()


def test_refusals_under_many_control_lab_ids_stay_bounded(machine, monkeypatch):
    """Anyone holding the key can claim any control lab id, so the limit on remembered
    refusals holds across them all, and a refusal makes no folder of its own."""
    monkeypatch.setattr(received, "MAX_REFUSED", 3)
    wanted = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}
    for n in range(8):
        controller = f"{n + 1:x}" * 32
        assert machine.post_run(_rid(100 + n), data=wanted, controller=controller).status_code == 409
    folder = machine.data_dir / "fleet" / "received"
    assert sorted(path.name for path in folder.iterdir()) == ["refused", "requests"]
    assert list((folder / "requests").iterdir()) == []
    assert len(list((folder / "refused").iterdir())) == 3


def test_real_client_receives_each_new_refusal_as_an_error(machine, monkeypatch):
    fleet = _client(machine)

    def refused(call) -> tuple[str, int]:
        with pytest.raises(FleetError) as caught:
            call()
        assert caught.value.code == "fleet_refused"
        return caught.value.detail["machine_code"], caught.value.detail["machine_status"]

    wanted = {"train": "1" * 64, "validation": "2" * 64, "tokeniser": "3" * 64}
    assert refused(lambda: fleet.create_run(request_id=_rid(110), name="x", controller_name="y", settings=SHORT,
                                            data=wanted)) == ("fleet_data_missing", 409)
    run_id = _finished_sent_run(machine, _rid(111))
    assert refused(lambda: fleet.create_run(request_id=_rid(111), name="x", controller_name="y",
                                            settings={**SHORT, "seed": 9}, data=machine.data)) == \
        ("fleet_request_reused", 409)
    cap = peer_run_routes.METRICS_ROW_BYTES
    monkeypatch.setattr(peer_run_routes, "METRICS_ROW_BYTES", 10)
    assert refused(lambda: fleet.metrics(run_id, 0)) == ("fleet_row_too_large", 500)
    monkeypatch.setattr(peer_run_routes, "METRICS_ROW_BYTES", cap)
    with open(machine.data_dir / "runs" / run_id / "hardware.jsonl", "a") as file:
        file.write("{not a row\n")
    rows = len((machine.data_dir / "runs" / run_id / "hardware.jsonl").read_text().splitlines())
    assert refused(lambda: fleet.hardware(run_id, rows - 1)) == ("metrics_unreadable", 500)
    assert delete_item(machine.client, "run", run_id).status_code == 200
    assert refused(lambda: fleet.run(run_id)) == ("fleet_run_deleted", 410)


def test_a_refusal_is_answered_again_even_once_the_run_would_fit(machine):
    """The queue was full; once it has room, a retry of the same request id still gets
    the refusal (a new try is a new request id), and other content is a reused id."""
    occupying = _occupy(machine)
    config = {**SHORT, "dataset_id": machine.ids[0], "tokeniser_id": machine.ids[1]}
    queued = [machine.client.post("/api/runs", json={"kind": "gpt", "config": config}).json()["id"] for _ in range(10)]
    refused = machine.post_run(_rid(120))
    assert refused.status_code == 409 and _code(refused) == "queue_full"
    for run_id in queued:
        machine.client.post(f"/api/runs/{run_id}/stop")
    again = machine.post_run(_rid(120))
    assert (again.status_code, again.json()) == (409, refused.json())
    other = machine.post_run(_rid(120), {**SHORT, "seed": 3})
    assert other.status_code == 409 and _code(other) == "fleet_request_reused"
    assert machine.post_run(_rid(121)).status_code == 200
    machine.client.post(f"/api/runs/{occupying}/stop")
