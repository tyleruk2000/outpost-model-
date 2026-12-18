"""The run queue: runs train one at a time, and later ones wait their turn."""

from shared_deletion import delete_item
import shutil
import threading
import time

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
from modellab.training import worker as worker_module
from modellab.training.worker import QUEUE_LIMIT


class GateKind(DummyKind):
    """Reports step 1, saves a checkpoint, then waits until its run's gate opens (it
    finishes) or it is asked to stop. Records what each start was given."""

    id = "gate"
    name = "Gated dummy"

    def __init__(self) -> None:
        self._gates: dict[str, threading.Event] = {}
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
            while not self.gate(ctx.run.id).wait(0.01):
                if ctx.should_stop():
                    return
            if ctx.run.config.get("fail"):
                raise RuntimeError("the gate broke")
        finally:
            with self._lock:
                self.training -= 1

    def gate(self, run_id: str) -> threading.Event:
        """The event that lets `run_id` finish, made on first use by either thread."""
        with self._lock:
            return self._gates.setdefault(run_id, threading.Event())

    def open(self, run_id: str) -> None:
        self.gate(run_id).set()

    def open_all(self) -> None:
        with self._lock:
            gates = list(self._gates.values())
        for event in gates:
            event.set()

    def started(self) -> list[str]:
        with self._lock:
            return [run_id for run_id, _ in self.starts]


@pytest.fixture
def gate():
    kind = GateKind()
    registry.register(kind)
    yield kind
    # Let any run still waiting finish, so no thread outlives its test.
    kind.open_all()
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

    gate.open(first["id"])
    assert wait_for_status(lab.client, first["id"], "finished", "failed")["status"] == "finished"
    running = wait_for_status(lab.client, second["id"], "running", "failed")
    assert (running["status"], running["queue_position"]) == ("running", None)
    gate.open(second["id"])
    wait_for_status(lab.client, second["id"], "finished")

    # status.json is written just before the event goes out; wait for the event itself.
    last = {"type": "run.status", "run_id": second["id"], "status": "finished", "error": None}
    wait_for(lambda: last in events)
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
    # "running" is written just before the training thread starts; wait for the thread.
    wait_for(lambda: gate.started() == [active["id"], queued[0]["id"]])


def test_a_failed_run_also_starts_the_next(lab, gate):
    failing = lab.client.post("/api/runs", json={"kind": "gate", "config": {"steps": 3, "fail": True}}).json()
    after = post(lab.client, "after").json()

    gate.open(failing["id"])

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

    gate.open(active["id"])
    wait_for_status(lab.client, staying["id"], "running")
    gate.open(staying["id"])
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

    response = delete_item(lab.client, "run", queued['id'])

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "deletion_busy" and "queue" in error["message"]
    lab.client.post(f"/api/runs/{queued['id']}/stop")
    assert delete_item(lab.client, "run", queued['id']).status_code == 200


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

    gate.open(active["id"])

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

    gate.open(active["id"])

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
    gate.open(active["id"])
    wait_for_status(lab.client, earlier["id"], "running")
    # It carried on from its checkpoint, not from the start.
    wait_for(lambda: gate.starts[-1:] == [(earlier["id"], 1)])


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
        gate.open(run["id"])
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
        gate.open(first["id"])
        wait_for_status(client, second["id"], "running")
        gate.open(second["id"])
        wait_for_status(client, second["id"], "finished")


def test_a_queued_run_of_an_unknown_kind_fails_at_start_up(tmp_path):
    data_dir = tmp_path / "data"
    run = RunStore(data_dir).create("nope", {})
    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        failed = wait_for_status(client, run.id, "failed")
        assert failed["error"]["code"] == "kind_not_found"


def test_failed_input_preparation_after_shutdown_preserves_the_queue(tmp_path, gate, monkeypatch):
    data = tmp_path / "data"
    queued = RunStore(data).create("gate", {"steps": 3, "label": "slow"})
    entered, release, finished = (threading.Event() for _ in range(3))
    handover = worker_module.TrainingWorker._hand_over_safely

    def held(*args):
        entered.set()
        assert release.wait(10)
        raise LabError("dataset_not_found", "The input could not be loaded.")

    def observed(worker):
        try:
            handover(worker)
        finally:
            finished.set()

    with monkeypatch.context() as patch:
        patch.setattr(worker_module, "prepare_inputs", held)
        patch.setattr(worker_module.TrainingWorker, "_hand_over_safely", observed)
        try:
            with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)):
                assert entered.wait(10)
        finally:
            release.set()
        assert finished.wait(5)
    store = RunStore(data)
    assert store.queue() == [queued.id] and store.get(queued.id).error is None
    with TestClient(create_app(data, allowed_hosts=TEST_HOSTS)) as client:
        wait_for_status(client, queued.id, "running")
        gate.open(queued.id)
        assert wait_for_status(client, queued.id, "finished")["error"] is None


def test_direct_post_returns_a_persisted_failed_launch_and_releases_worker(lab, gate, monkeypatch):
    gate.refused.add("invalid")
    rejected = post(lab.client, "invalid")
    assert rejected.status_code == 400 and rejected.json()["error"]["code"] == "bad_config"
    assert lab.client.get("/api/runs").json() == []
    start_thread = threading.Thread.start

    def fail_run_thread(thread):
        if thread.name.startswith("run-"):
            raise RuntimeError("training thread unavailable")
        return start_thread(thread)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail_run_thread)
        response = post(lab.client, "cannot start")
    assert response.status_code == 200
    failed = response.json()
    assert failed["status"] == "failed" and failed["error"]["code"] == "training_failed"
    assert get_run(lab.client, failed["id"])["error"] == failed["error"]
    next_run = post(lab.client, "can start").json()
    wait_for_status(lab.client, next_run["id"], "running")
    gate.open(next_run["id"])
    wait_for_status(lab.client, next_run["id"], "finished")


class HeldInputs:
    """Holds the loading of inputs for runs labelled "slow", once armed, until released:
    a stand-in for encoding a large dataset."""

    def __init__(self, monkeypatch) -> None:
        self.armed = False
        self.entered = threading.Event()
        self.release = threading.Event()
        real = worker_module.prepare_inputs

        def prepare(data_dir, config, should_stop=None):
            if self.armed and config.get("label") == "slow":
                self.entered.set()
                assert self.release.wait(TIMEOUT)
            return real(data_dir, config, should_stop)

        monkeypatch.setattr(worker_module, "prepare_inputs", prepare)


def quickly(call, seconds: float = 2.0):
    """Make `call` and fail unless it answers within `seconds`."""
    began = time.monotonic()
    result = call()
    assert time.monotonic() - began < seconds, "the request waited for the inputs to load"
    return result


def test_requests_carry_on_while_the_next_runs_inputs_load(lab, gate, monkeypatch):
    held = HeldInputs(monkeypatch)
    active = post(lab.client, "active").json()
    slow, after = post(lab.client, "slow").json(), post(lab.client, "after").json()
    held.armed = True
    try:
        gate.open(active["id"])
        assert held.entered.wait(TIMEOUT)

        # The hand-over is loading the slow run's inputs; nothing waits for it.
        listed = quickly(lambda: lab.client.get("/api/runs").json())
        assert {run["id"]: run["status"] for run in listed}[slow["id"]] == "queued"
        late = quickly(lambda: post(lab.client, "late"))
        assert (late.status_code, late.json()["status"]) == (200, "queued")
        assert quickly(lambda: lab.client.post(f"/api/runs/{after['id']}/pause")).status_code == 409
        # Stopping the run being prepared takes it out of the queue at once.
        stopped = quickly(lambda: lab.client.post(f"/api/runs/{slow['id']}/stop"))
        assert stopped.json()["status"] == "stopped"
    finally:
        held.release.set()

    # The hand-over sees it has gone and starts the next one instead.
    wait_for_status(lab.client, after["id"], "running")
    assert get_run(lab.client, slow["id"])["status"] == "stopped"
    assert slow["id"] not in gate.started()
    gate.open(after["id"])
    wait_for_status(lab.client, late.json()["id"], "running")
    assert gate.most_at_once == 1


def test_stopping_the_active_run_is_prompt_while_a_hand_over_waits(lab, gate, monkeypatch):
    held = HeldInputs(monkeypatch)
    active = post(lab.client, "active").json()
    slow = post(lab.client, "slow").json()
    held.armed = True
    try:
        assert quickly(lambda: lab.client.post(f"/api/runs/{active['id']}/stop")).status_code == 200
        assert wait_for_status(lab.client, active["id"], "stopped")["status"] == "stopped"
        assert held.entered.wait(TIMEOUT)
        # Still loading: it is neither running nor started twice.
        assert quickly(lambda: get_run(lab.client, slow["id"]))["status"] == "queued"
        assert quickly(lambda: delete_item(lab.client, "run", slow["id"])).json()["error"]["code"] == "deletion_busy"
    finally:
        held.release.set()
    wait_for_status(lab.client, slow["id"], "running")
    assert gate.most_at_once == 1


def test_start_up_does_not_wait_for_a_queued_runs_inputs(tmp_path, gate, monkeypatch):
    held = HeldInputs(monkeypatch)
    held.armed = True
    data_dir = tmp_path / "data"
    slow = RunStore(data_dir).create("gate", {"steps": 3, "label": "slow"})
    try:
        began = time.monotonic()
        with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
            assert time.monotonic() - began < 5
            assert held.entered.wait(TIMEOUT)
            assert quickly(lambda: get_run(client, slow.id))["status"] == "queued"
            held.release.set()
            wait_for_status(client, slow.id, "running")
            gate.open(slow.id)
            wait_for_status(client, slow.id, "finished")
    finally:
        held.release.set()


def test_the_queue_is_first_in_first_out_by_when_a_run_joined_it(lab, gate):
    old = post(lab.client, "old").json()
    lab.client.post(f"/api/runs/{old['id']}/stop")
    wait_for_status(lab.client, old["id"], "stopped")
    active = post(lab.client, "active").json()
    newer = post(lab.client, "newer").json()

    # The old run was made first, but joins the queue after the newer one.
    continued = lab.client.post(f"/api/runs/{old['id']}/continue").json()

    assert continued["queue_position"] == 2
    assert queue(lab.client) == [(newer["id"], 1), (old["id"], 2)]
    gate.open(active["id"])
    wait_for_status(lab.client, newer["id"], "running")
    assert get_run(lab.client, old["id"])["status"] == "queued"


def test_stopping_a_continued_failed_run_in_the_queue_keeps_its_error(lab, gate):
    broken = lab.client.post("/api/runs", json={"kind": "gate", "config": {"steps": 3, "fail": True}}).json()
    gate.open(broken["id"])
    error = wait_for_status(lab.client, broken["id"], "failed")["error"]
    active = post(lab.client, "active").json()

    queued = lab.client.post(f"/api/runs/{broken['id']}/continue").json()
    assert (queued["status"], queued["error"]) == ("queued", error)
    stopped = lab.client.post(f"/api/runs/{broken['id']}/stop").json()

    assert (stopped["status"], stopped["error"]) == ("stopped", error)
    assert get_run(lab.client, active["id"])["status"] == "running"


def test_a_run_stopped_and_continued_while_its_inputs_load_does_not_jump_the_queue(lab, gate, monkeypatch):
    held = HeldInputs(monkeypatch)
    active = post(lab.client, "active").json()
    slow, after = post(lab.client, "slow").json(), post(lab.client, "after").json()
    held.armed = True
    try:
        gate.open(active["id"])
        assert held.entered.wait(TIMEOUT)
        # While its inputs load, the slow run leaves the queue and joins it again: it
        # is now behind the run that was waiting after it.
        lab.client.post(f"/api/runs/{slow['id']}/stop")
        rejoined = lab.client.post(f"/api/runs/{slow['id']}/continue").json()
        assert (rejoined["status"], rejoined["queue_position"]) == ("queued", 2)
    finally:
        held.release.set()

    wait_for_status(lab.client, after["id"], "running")
    assert get_run(lab.client, slow["id"])["status"] == "queued"
    assert slow["id"] not in gate.started()
    gate.open(after["id"])
    wait_for_status(lab.client, slow["id"], "running")
    assert gate.most_at_once == 1


def test_a_hand_over_does_not_launch_over_a_run_already_active(lab, gate, monkeypatch):
    held = HeldInputs(monkeypatch)
    worker = lab.app.state.worker
    active = post(lab.client, "active").json()
    slow = post(lab.client, "slow").json()
    held.armed = True
    try:
        gate.open(active["id"])
        assert held.entered.wait(TIMEOUT)
        wait_for(lambda: worker.active_run_id is None)
        # Something else has taken the worker's place while the inputs loaded.
        with worker._changed:
            worker._run_id = "someone-else"
    finally:
        held.release.set()

    wait_for(lambda: worker._starting is None)
    assert worker.active_run_id == "someone-else"
    assert get_run(lab.client, slow["id"])["status"] == "queued"
    assert slow["id"] not in gate.started()
    with worker._changed:
        worker._run_id = None
    held.armed = False
    worker.start_queued()
    wait_for_status(lab.client, slow["id"], "running")


def test_a_failed_hand_over_clears_only_its_own_claim(lab, gate, monkeypatch):
    worker = lab.app.state.worker
    store = RunStore(lab.data_dir)
    first = store.create("gate", {"steps": 3, "label": "first"})

    def claimed_elsewhere_then_broken():
        # Another thread claims the next run, then this hand-over fails.
        other = threading.Thread(target=worker._claim_next)
        other.start()
        other.join()
        raise OSError("the disk went away")

    monkeypatch.setattr(worker, "_hand_over", claimed_elsewhere_then_broken)
    worker._hand_over_safely()
    assert worker._starting == first.id

    with worker._changed:
        worker._starting = None
        worker._starting_thread = None

    def claimed_here_then_broken():
        worker._claim_next()
        raise OSError("the disk went away")

    monkeypatch.setattr(worker, "_hand_over", claimed_here_then_broken)
    worker._hand_over_safely()
    assert worker._starting is None
    store.set_status(first.id, "stopped")


def test_a_queued_run_whose_status_cannot_be_read_is_passed_over(lab, gate, monkeypatch):
    worker = lab.app.state.worker
    store = worker.store
    broken = store.create("gate", {"steps": 3, "label": "broken"})
    after = store.create("gate", {"steps": 3, "label": "after"})
    real = store.queued_since

    def unreadable(run_id):
        if run_id == broken.id:
            raise OSError("the status file went")
        return real(run_id)

    monkeypatch.setattr(store, "queued_since", unreadable)
    assert worker._claim_next() == (after.id, real(after.id))
    with worker._changed:
        worker._release_claim()
    for run in (broken, after):
        store.set_status(run.id, "stopped")


@pytest.mark.parametrize("change", ["text", "shard", "tokeniser"])
def test_changed_gpt_inputs_fail_before_queued_rewind_and_next_run_starts(lab, gate, change):
    from modellab.datasets import store as datasets
    from test_runs_api import sample_config, start

    active = post(lab.client).json()
    config = sample_config(lab, steps=2)
    run = start(lab, config)
    after = post(lab.client).json()
    store = RunStore(lab.data_dir)
    store.append_metric(run["id"], {"type": "run.step", "step": 8})
    snapshot = store.snapshot_path(run["id"], 8)
    snapshot.parent.mkdir(exist_ok=True)
    snapshot.write_bytes(b"keep")
    directory = lab.data_dir / "datasets" / config["dataset_id"]
    if change == "text":
        info = datasets.get_dataset(lab.data_dir, config["dataset_id"])
        from pathlib import Path
        source = datasets.split_source(lab.data_dir, info, "train")
        path = Path(source["files"][0] if "files" in source else source["path"])
        import pyarrow as pa
        import pyarrow.parquet as parquet
        table = parquet.read_table(path)
        texts = table["text"].to_pylist()
        texts[0] = ("Z" if texts[0][0] != "Z" else "Y") + texts[0][1:]
        parquet.write_table(table.set_column(0, "text", pa.array(texts)), path)
    elif change == "shard":
        path = next((directory / "encoded" / config["tokeniser_id"]).glob("train-*.bin"))
        with path.open("r+b") as changed:
            original = changed.read(2)
            changed.seek(0)
            changed.write(b"\1\0" if original != b"\1\0" else b"\2\0")
    else:
        path = lab.data_dir / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
        path.write_bytes(path.read_bytes() + b" ")

    gate.open(active["id"])
    failed = wait_for_status(lab.client, run["id"], "failed", "finished")
    assert failed["status"] == "failed" and failed["error"]["code"] == "input_evidence_mismatch"
    assert store.read_metrics(run["id"]) == [{"type": "run.step", "step": 8}]
    assert snapshot.read_bytes() == b"keep"
    wait_for_status(lab.client, after["id"], "running")


def test_queued_continuation_checks_full_step_before_rewind(lab, gate):
    from test_runs_api import sample_config, start, wait_for_status
    from modellab.training.loop import read_checkpoint

    config = sample_config(lab, steps=2, snapshot_interval=1)
    rid = start(lab, config)["id"]
    wait_for_status(lab.client, rid, "finished")
    store = RunStore(lab.data_dir)
    store.set_status(rid, "interrupted")
    later = store.snapshot_path(rid, 3)
    later.write_bytes(b"keep")
    store.append_metric(rid, {"type": "run.step", "step": 3})
    before = store.read_metrics(rid)
    active = post(lab.client).json()
    assert lab.client.post(f"/api/runs/{rid}/continue").json()["status"] == "queued"
    after = post(lab.client).json()
    path = store.checkpoint_path(rid, 2)
    saved = read_checkpoint(path)
    torch.save({**saved, "step": 1}, path)

    gate.open(active["id"])
    assert wait_for_status(lab.client, rid, "failed")["error"]["code"] == "input_evidence_mismatch"
    assert store.read_metrics(rid) == before and later.read_bytes() == b"keep"
    wait_for_status(lab.client, after["id"], "running")
