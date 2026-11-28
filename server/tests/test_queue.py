"""The run queue: runs train one at a time, and later ones wait their turn."""

import shutil
import threading
import time
from collections import defaultdict

import pytest
import torch
from conftest import TEST_HOSTS
from fastapi.testclient import TestClient
from test_kinds import DummyKind
from test_runs_api import TIMEOUT, get_run, record_events, wait_for, wait_for_status

from modellab.app import create_app
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.base import TrainContext
from modellab.training import routes as runs_routes
from modellab.training.runs import RunStore
from modellab.training.worker import QUEUE_LIMIT


class GateKind(DummyKind):
    """Reports step 1, saves a checkpoint, then waits until its run's gate opens (it
    finishes) or it is asked to stop. Records what each start was given."""

    id = "gate"
    name = "Gated dummy"

    def __init__(self) -> None:
        self.gates: defaultdict[str, threading.Event] = defaultdict(threading.Event)
        self.starts: list[tuple[str, int | None]] = []  # (run id, resume step), in order
        self.refused: set[str] = set()  # labels whose settings are now refused
        self.training = 0
        self.most_at_once = 0
        self._lock = threading.Lock()

    def validate(self, config: dict, train_tokens: int, val_tokens: int) -> None:
        if config.get("label") in self.refused:
            raise LabError("bad_config", f"The run {config['label']} is refused now.")

    def train(self, ctx: TrainContext) -> None:
        with self._lock:
            self.starts.append((ctx.run.id, ctx.resume_step))
            self.training += 1
            self.most_at_once = max(self.most_at_once, self.training)
        try:
            ctx.report({"type": "run.step", "run_id": ctx.run.id, "step": 1, "loss": 1.0})
            torch.save({"table": torch.zeros(26, 4)}, ctx.store.checkpoint_path(ctx.run.id, 1))
            while not self.gates[ctx.run.id].wait(0.01):
                if ctx.should_stop():
                    return
            if ctx.run.config.get("fail"):
                raise RuntimeError("the gate broke")
        finally:
            with self._lock:
                self.training -= 1

    def started(self) -> list[str]:
        return [run_id for run_id, _ in self.starts]


@pytest.fixture
def gate():
    kind = GateKind()
    registry.register(kind)
    yield kind
    # Let any run still waiting finish, so no thread outlives its test.
    for event in kind.gates.values():
        event.set()
    registry.unregister(kind.id)


def post(client: TestClient, label: str = "run"):
    return client.post("/api/runs", json={"kind": "gate", "config": {"steps": 3, "label": label}})


def queue(client: TestClient) -> list[tuple[str, int]]:
    """The queued runs as (id, position), in queue order."""
    runs = [run for run in client.get("/api/runs").json() if run["status"] == "queued"]
    return sorted(((run["id"], run["queue_position"]) for run in runs), key=lambda pair: pair[1])


def test_a_second_run_is_queued_and_starts_when_the_first_finishes(lab, gate):
    events = record_events(lab.app.state.bus)
    first = post(lab.client, "first").json()
    response = post(lab.client, "second")

    assert response.status_code == 200, response.json()
    second = response.json()
    assert (first["status"], first["queue_position"]) == ("running", None)
    assert (second["status"], second["queue_position"]) == ("queued", 1)
    assert get_run(lab.client, second["id"])["queue_position"] == 1
    assert queue(lab.client) == [(second["id"], 1)]

    gate.gates[first["id"]].set()
    assert wait_for_status(lab.client, first["id"], "finished", "failed")["status"] == "finished"
    running = wait_for_status(lab.client, second["id"], "running", "failed")
    assert (running["status"], running["queue_position"]) == ("running", None)
    gate.gates[second["id"]].set()
    wait_for_status(lab.client, second["id"], "finished")

    statuses = [(event["run_id"], event["status"]) for event in events if event["type"] == "run.status"]
    assert statuses == [
        (first["id"], "running"),
        (second["id"], "queued"),
        (first["id"], "finished"),
        (second["id"], "running"),
        (second["id"], "finished"),
    ]
    assert gate.most_at_once == 1


def test_stopping_the_active_run_starts_the_next_in_order(lab, gate):
    active = post(lab.client, "active").json()
    queued = [post(lab.client, f"q{n}").json() for n in range(3)]
    assert [run["queue_position"] for run in queued] == [1, 2, 3]

    lab.client.post(f"/api/runs/{active['id']}/stop")

    assert wait_for_status(lab.client, active["id"], "stopped", "finished")["status"] == "stopped"
    wait_for_status(lab.client, queued[0]["id"], "running")
    assert queue(lab.client) == [(queued[1]["id"], 1), (queued[2]["id"], 2)]
    assert gate.started() == [active["id"], queued[0]["id"]]


def test_a_failed_run_also_starts_the_next(lab, gate):
    failing = lab.client.post("/api/runs", json={"kind": "gate", "config": {"steps": 3, "fail": True}}).json()
    after = post(lab.client, "after").json()

    gate.gates[failing["id"]].set()

    failed = wait_for_status(lab.client, failing["id"], "failed", "finished")
    assert failed["status"] == "failed" and "the gate broke" in failed["error"]["message"]
    wait_for_status(lab.client, after["id"], "running")


def test_a_queued_run_can_be_removed_from_the_queue(lab, gate):
    events = record_events(lab.app.state.bus)
    active = post(lab.client, "active").json()
    leaving, staying = post(lab.client, "leaving").json(), post(lab.client, "staying").json()

    response = lab.client.post(f"/api/runs/{leaving['id']}/stop")

    assert response.status_code == 200, response.json()
    assert (response.json()["status"], response.json()["queue_position"]) == ("stopped", None)
    assert queue(lab.client) == [(staying["id"], 1)]
    assert get_run(lab.client, active["id"])["status"] == "running"
    assert {"type": "run.status", "run_id": leaving["id"], "status": "stopped", "error": None} in events

    gate.gates[active["id"]].set()
    wait_for_status(lab.client, staying["id"], "running")
    gate.gates[staying["id"]].set()
    wait_for_status(lab.client, staying["id"], "finished")
    # The run that left the queue never trained.
    assert leaving["id"] not in gate.started()
    assert get_run(lab.client, leaving["id"])["status"] == "stopped"


def test_pausing_the_active_run_does_not_start_the_next(lab, gate):
    active = post(lab.client, "active").json()
    queued = post(lab.client, "queued").json()
    wait_for(lambda: get_run(lab.client, active["id"])["step"] == 1)

    assert lab.client.post(f"/api/runs/{active['id']}/pause").json()["status"] == "paused"
    time.sleep(0.2)
    assert get_run(lab.client, queued["id"])["status"] == "queued"
    assert gate.started() == [active["id"]]
    lab.client.post(f"/api/runs/{active['id']}/stop")
    wait_for_status(lab.client, queued["id"], "running")


def test_a_queued_run_cannot_be_deleted_until_it_leaves_the_queue(lab, gate):
    post(lab.client, "active")
    queued = post(lab.client, "queued").json()

    response = lab.client.delete(f"/api/runs/{queued['id']}")

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "run_queued" and "queue" in error["message"] and "Stop" in error["hint"]
    lab.client.post(f"/api/runs/{queued['id']}/stop")
    assert lab.client.delete(f"/api/runs/{queued['id']}").status_code == 200


def test_the_queue_is_full_at_its_limit(lab, gate):
    post(lab.client, "active")
    for n in range(QUEUE_LIMIT):
        assert post(lab.client, f"q{n}").json()["queue_position"] == n + 1

    response = post(lab.client, "one too many")

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "queue_full" and str(QUEUE_LIMIT) in error["message"]
    assert len(lab.client.get("/api/runs").json()) == QUEUE_LIMIT + 1


def test_a_queued_run_that_is_no_longer_valid_fails_and_the_next_starts(lab, gate):
    active = post(lab.client, "active").json()
    doomed = post(lab.client, "doomed").json()
    after = post(lab.client, "after").json()
    gate.refused.add("doomed")

    gate.gates[active["id"]].set()

    failed = wait_for_status(lab.client, doomed["id"], "failed", "running")
    assert failed["status"] == "failed" and failed["error"]["code"] == "bad_config"
    assert wait_for_status(lab.client, after["id"], "running", "failed")["status"] == "running"
    assert doomed["id"] not in gate.started()


def test_a_queued_gpt_run_whose_dataset_was_deleted_fails(lab, gate):
    from test_runs_api import sample_config

    active = post(lab.client, "active").json()
    config = sample_config(lab)
    queued = lab.client.post("/api/runs", json={"kind": "gpt", "config": config}).json()
    assert queued["status"] == "queued"
    # The lab has no way to delete a dataset yet; a person can remove its folder.
    shutil.rmtree(lab.data_dir / "datasets" / config["dataset_id"])

    gate.gates[active["id"]].set()

    failed = wait_for_status(lab.client, queued["id"], "failed", "running", "finished")
    assert failed["status"] == "failed" and failed["error"]["code"] == "dataset_not_found"
    assert wait_for(lambda: lab.app.state.worker.active_run_id is None)


def test_continue_while_another_run_is_active_queues_it_and_resumes_later(lab, gate):
    earlier = post(lab.client, "earlier").json()
    lab.client.post(f"/api/runs/{earlier['id']}/stop")
    assert wait_for_status(lab.client, earlier["id"], "stopped")["checkpoints"] == [1]
    active = post(lab.client, "active").json()

    response = lab.client.post(f"/api/runs/{earlier['id']}/continue")

    assert response.status_code == 200, response.json()
    assert (response.json()["status"], response.json()["queue_position"]) == ("queued", 1)
    gate.gates[active["id"]].set()
    wait_for_status(lab.client, earlier["id"], "running")
    # It carried on from its checkpoint, not from the start.
    assert gate.starts[-1] == (earlier["id"], 1)


def test_two_simultaneous_posts_make_one_active_and_one_queued_run(lab, gate, monkeypatch):
    # The first request is held while its inputs load; the second arrives meanwhile.
    entered, release = threading.Event(), threading.Event()
    real_check = runs_routes.check_can_train
    calls = []

    def held_check(*args):
        calls.append(args)
        if len(calls) == 1:
            entered.set()
            assert release.wait(TIMEOUT)
        return real_check(*args)

    monkeypatch.setattr(runs_routes, "check_can_train", held_check)
    responses = {}
    first = threading.Thread(target=lambda: responses.update(first=post(lab.client, "first")))
    first.start()
    try:
        assert entered.wait(TIMEOUT)
        responses["second"] = post(lab.client, "second")
    finally:
        release.set()
        first.join(TIMEOUT)

    assert [response.status_code for response in responses.values()] == [200, 200]
    statuses = sorted(response.json()["status"] for response in responses.values())
    assert statuses == ["queued", "running"]
    listed = lab.client.get("/api/runs").json()
    assert sorted(run["status"] for run in listed) == ["queued", "running"]
    assert gate.most_at_once == 1


def test_there_is_never_more_than_one_active_run(lab, gate):
    runs = [post(lab.client, f"r{n}").json() for n in range(4)]
    for run in runs:
        wait_for_status(lab.client, run["id"], "running")
        active = [listed for listed in lab.client.get("/api/runs").json() if listed["status"] in ("running", "paused")]
        assert [listed["id"] for listed in active] == [run["id"]]
        gate.gates[run["id"]].set()
        wait_for_status(lab.client, run["id"], "finished")
    assert gate.most_at_once == 1
    assert gate.started() == [run["id"] for run in runs]


def test_the_queue_survives_a_restart(tmp_path, gate):
    data_dir = tmp_path / "data"
    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        active = post(client, "active").json()
        first, second = post(client, "first").json(), post(client, "second").json()
    # Shutting down stopped the active run and started nothing.
    store = RunStore(data_dir)
    assert store.get(active["id"]).status == "stopped"
    assert [store.get(run["id"]).status for run in (first, second)] == ["queued", "queued"]
    assert gate.started() == [active["id"]]

    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        wait_for_status(client, first["id"], "running")
        assert queue(client) == [(second["id"], 1)]
        gate.gates[first["id"]].set()
        wait_for_status(client, second["id"], "running")
        gate.gates[second["id"]].set()
        wait_for_status(client, second["id"], "finished")


def test_a_queued_run_of_an_unknown_kind_fails_at_start_up(tmp_path):
    data_dir = tmp_path / "data"
    run = RunStore(data_dir).create("nope", {})
    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        failed = wait_for_status(client, run.id, "failed")
        assert failed["error"]["code"] == "kind_not_found"
