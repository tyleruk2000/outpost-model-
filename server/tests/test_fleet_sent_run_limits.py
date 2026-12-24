"""How large a run a machine takes from a control lab, and how many sent runs it keeps
(`fleet/run_limits.py`; lab-cuo, the fleet security review's findings on sent runs).

A run larger than the limits, or whose estimated arrays pass a quarter of the memory the
machine reports, is refused with `fleet_run_too_large` before it is queued; every sent
run the machine still holds takes a place, stopped or not, and only the machine's person
deleting it frees one. The labs and signed requests are those of
`test_fleet_peer_runs.py`.
"""

import threading

import pytest

from fleet_signing import CONTROLLER
from shared_deletion import delete_item
from test_fleet_peer_runs import OTHER, SETTLED, SHORT, _code, _rid, fleet_env, machine  # noqa: F401
from test_runs_api import wait_for_status
from modellab.fleet import received, run_limits


def _refused_before_queueing(machine, response, code: str):
    assert response.status_code in (409, 422), response.text
    assert _code(response) == code
    assert machine.run_dirs() == set()


@pytest.mark.parametrize("over, words", [
    ({"block_size": run_limits.MAX_CONTEXT * 2, "batch_size": 1}, "context length"),
    ({"block_size": 256, "batch_size": run_limits.MAX_BATCH_TOKENS // 256 + 1}, "tokens (batch size"),
    ({"steps": run_limits.MAX_STEPS + 1}, "steps"),
    ({"n_layer": 12, "n_embd": 1024, "n_head": 16, "block_size": 16}, "parameters"),
])
def test_a_run_past_a_size_limit_is_refused_before_it_queues(machine, over, words):
    response = machine.post_run(_rid(1), {**SHORT, **over})
    _refused_before_queueing(machine, response, "fleet_run_too_large")
    error = response.json()["error"]
    assert words in error["message"] and "control lab" in error["message"]  # relayed in the machine's own words
    assert error["hint"].startswith("Send ")
    # Recorded as refused: the same request answers the same, the data was never read.
    again = machine.post_run(_rid(1), {**SHORT, **over})
    assert again.json() == response.json()


def test_a_run_whose_estimate_passes_a_quarter_of_the_memory_is_refused(machine, monkeypatch):
    monkeypatch.setattr(run_limits, "reported_memory_bytes", lambda: 4 * 1024**2)  # 4 MiB: a quarter is 1 MiB
    response = machine.post_run(_rid(2), {**SHORT, "n_layer": 2, "n_embd": 64, "n_head": 2})
    _refused_before_queueing(machine, response, "fleet_run_too_large")
    message = response.json()["error"]["message"]
    assert "a quarter of its memory" in message and "leaves out activations" in message
    # The same run fits a machine with more memory.
    monkeypatch.setattr(run_limits, "reported_memory_bytes", lambda: 8 * 1024**3)
    assert machine.post_run(_rid(3), {**SHORT, "n_layer": 2, "n_embd": 64, "n_head": 2}).status_code == 200


def test_hello_and_status_report_the_memory_the_limit_uses(machine, monkeypatch):
    monkeypatch.setattr(run_limits, "reported_memory_bytes", lambda: 123_456_789)
    assert machine.send("POST", "hello", {"controller_name": "Laptop"}).json()["memory_bytes"] == 123_456_789
    assert machine.send("GET", "status").json()["memory_bytes"] == 123_456_789


def test_settings_of_the_wrong_type_are_left_to_the_kind(machine):
    response = machine.post_run(_rid(4), {**SHORT, "block_size": "long"})
    assert (response.status_code, _code(response)) == (400, "bad_config")


def test_the_machine_s_own_runs_are_not_held_to_the_limits(machine):
    from conftest import TINY_RUN_CONFIG

    response = machine.client.post("/api/runs", json={"kind": "gpt", "config": {
        **TINY_RUN_CONFIG, "dataset_id": machine.ids[0], "tokeniser_id": machine.ids[1], "batch_size": 2,
        "n_layer": 1, "n_embd": 16, "n_head": 1, "block_size": 16, "steps": run_limits.MAX_STEPS + 1,
        "eval_interval": 100_000, "checkpoint_interval": 100_000, "save_initial": False}})
    assert response.status_code == 200, response.json()
    machine.client.post(f"/api/runs/{response.json()['id']}/stop")


# ---------------------------------------------------------------- the count


def _stop_all(machine):
    for run_id in machine.run_dirs():
        machine.send("POST", f"runs/{run_id}/stop")
    for run_id in machine.run_dirs():
        wait_for_status(machine.client, run_id, *SETTLED, "interrupted")


def test_stopped_runs_still_take_their_place(machine, monkeypatch):
    monkeypatch.setattr(run_limits, "MAX_SENT_RUNS_PER_LAB", 2)
    first, second = (machine.post_run(_rid(n)).json()["run_id"] for n in (10, 11))
    _stop_all(machine)
    refused = machine.post_run(_rid(12))
    assert (refused.status_code, _code(refused)) == (409, "fleet_sent_runs_full")
    words = refused.json()["error"]
    assert "2 runs sent by your control lab" in words["message"] and "Stopping a run does not free" in words["hint"]
    assert machine.run_dirs() == {first, second}
    # The requests already admitted still answer their runs.
    assert machine.post_run(_rid(10)).json()["run_id"] == first
    # Another control lab has places of its own.
    assert machine.post_run(_rid(13), controller=OTHER).status_code == 200
    # Deleting one on the machine frees its place.
    assert delete_item(machine.client, "run", first).status_code == 200
    assert machine.post_run(_rid(14)).status_code == 200


def test_every_control_lab_together_stops_at_the_total(machine, monkeypatch):
    monkeypatch.setattr(run_limits, "MAX_SENT_RUNS", 3)
    labs = [f"{n:02x}" * 16 for n in range(1, 6)]
    answers = [machine.post_run(_rid(20 + n), controller=lab) for n, lab in enumerate(labs)]
    assert [response.status_code for response in answers] == [200, 200, 200, 409, 409]
    assert "all of them together" in answers[3].json()["error"]["message"]
    assert len(machine.run_dirs()) == 3


def test_runs_at_once_cannot_pass_the_count_together(machine, monkeypatch):
    monkeypatch.setattr(run_limits, "MAX_SENT_RUNS_PER_LAB", 3)
    statuses = []
    start = threading.Barrier(8)

    def send(n):
        start.wait()
        statuses.append(machine.post_run(_rid(30 + n)).status_code)

    threads = [threading.Thread(target=send, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(statuses) == [200] * 3 + [409] * 5
    assert len(machine.run_dirs()) == 3
    assert received.held_counts(machine.data_dir, machine.app.state.worker) == {CONTROLLER: 3}


def test_the_count_reads_only_runs_still_held(machine):
    run_id = machine.post_run(_rid(40)).json()["run_id"]
    wait_for_status(machine.client, run_id, *SETTLED)
    assert received.held_counts(machine.data_dir, machine.app.state.worker) == {CONTROLLER: 1}
    assert delete_item(machine.client, "run", run_id).status_code == 200
    assert received.held_counts(machine.data_dir, machine.app.state.worker) == {}


def test_the_limits_are_named_and_consistent():
    assert run_limits.MAX_SENT_RUNS_PER_LAB <= run_limits.MAX_SENT_RUNS
    assert run_limits.MAX_BATCH_TOKENS >= 32 * 256  # the Medium preset with the Train screen's batch fits
    assert run_limits.MAX_CONTEXT >= 256
