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
from conftest import TINY_RUN_CONFIG
from test_runs_api import wait_for_status
from modellab.errors import LabError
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


def test_a_sent_run_whose_record_cannot_be_read_still_takes_its_place(machine, monkeypatch):
    """A run the store holds but cannot read is not taken as deleted: it still counts."""
    run_id = machine.post_run(_rid(41)).json()["run_id"]
    wait_for_status(machine.client, run_id, *SETTLED)
    store = machine.app.state.worker.store

    def unreadable(found_id, **_):
        raise LabError("run_unreadable", "The run's record cannot be read.", None, status=500)

    monkeypatch.setattr(store, "get", unreadable)
    assert received.held_counts(machine.data_dir, machine.app.state.worker) == {CONTROLLER: 1}
    monkeypatch.undo()  # the fixture's own clean-up reads the run


def test_a_run_past_a_fixed_limit_or_the_count_is_refused_before_its_data_is_looked_for(machine, monkeypatch):
    """The settings' own limits and the count come before the machine hashes its datasets
    to find the run's data (`received.local_inputs`), the costly part of an admission."""
    looked = []
    real = received.local_inputs
    monkeypatch.setattr(received, "local_inputs", lambda *args: looked.append(args) or real(*args))
    response = machine.post_run(_rid(42), {**SHORT, "steps": run_limits.MAX_STEPS + 1})
    assert _code(response) == "fleet_run_too_large" and looked == []
    monkeypatch.setattr(run_limits, "MAX_SENT_RUNS", 0)
    response = machine.post_run(_rid(43))
    assert _code(response) == "fleet_sent_runs_full" and looked == []


# ---------------------------------------------------------------- each limit, at and one past it


_PLAIN = {key: value for key, value in TINY_RUN_CONFIG.items() if key not in ("dataset_id", "tokeniser_id")}
_PLENTY = 1 << 50
"""Memory enough that only the fixed limits refuse."""


def _passes(settings, vocab=None, memory=_PLENTY):
    run_limits.check_size({**_PLAIN, **settings}, vocab, memory)


def _refused(settings, vocab=None, memory=_PLENTY) -> str:
    with pytest.raises(LabError) as refused:
        run_limits.check_size({**_PLAIN, **settings}, vocab, memory)
    assert refused.value.code == "fleet_run_too_large" and refused.value.status == 422
    return refused.value.message


def test_each_fixed_limit_takes_its_value_and_refuses_one_more():
    _passes({"block_size": run_limits.MAX_CONTEXT, "batch_size": 1})
    assert "context length" in _refused({"block_size": run_limits.MAX_CONTEXT + 1, "batch_size": 1})
    # 512 x 32 = 16,384 tokens a step, exactly the limit; one more sequence is past it.
    _passes({"block_size": 512, "batch_size": run_limits.MAX_BATCH_TOKENS // 512})
    assert "tokens (batch size" in _refused({"block_size": 512, "batch_size": run_limits.MAX_BATCH_TOKENS // 512 + 1})
    assert run_limits.MAX_BATCH_TOKENS + 1 == 113 * 145  # one token a step past the limit
    assert "16,385 tokens" in _refused({"block_size": 113, "batch_size": 145})
    _passes({"steps": run_limits.MAX_STEPS})
    assert "steps" in _refused({"steps": run_limits.MAX_STEPS + 1})


def test_the_parameter_limit_takes_its_value_and_refuses_one_more(monkeypatch):
    from modellab.kinds import registry

    settings = {"n_layer": 4, "n_embd": 128, "n_head": 4}
    count = registry.get("gpt").parameter_count({**_PLAIN, **settings}, 100)
    monkeypatch.setattr(run_limits, "MAX_PARAMETERS", count)
    _passes(settings, 100)
    monkeypatch.setattr(run_limits, "MAX_PARAMETERS", count - 1)
    assert f"{count:,} parameters" in _refused(settings, 100)


def test_the_memory_limit_is_a_quarter_of_the_machine_and_counts_the_batch():
    from modellab.kinds import registry
    from modellab.kinds.memory import gpt_memory
    from modellab.training.loop import model_config

    settings = {**_PLAIN, "n_layer": 2, "n_embd": 64, "n_head": 2}
    parameters = registry.get("gpt").parameter_count(settings, 100)
    training = gpt_memory(model_config(settings, 100), parameters, settings["batch_size"], "cpu")["training"]
    assert training["batch_ids_bytes"] > 0
    estimate = training["core_tensor_bytes"] + training["batch_ids_bytes"]
    _passes(settings, 100, memory=4 * estimate)
    assert "a quarter of its memory" in _refused(settings, 100, memory=4 * estimate - 1)
    # The batch of token ids is part of the estimate: the arrays alone would fit here.
    _refused(settings, 100, memory=4 * training["core_tensor_bytes"])


@pytest.mark.parametrize("value", [10**30, 2**63, 2**64 + 1])
def test_huge_whole_numbers_are_refused_by_the_limits_without_overflow(value):
    for name in ("block_size", "steps"):
        _refused({name: value})
    _refused({"block_size": 8, "batch_size": value})


@pytest.mark.parametrize("change", [
    {"block_size": -5}, {"batch_size": -1}, {"steps": -1}, {"block_size": 600.0}, {"steps": 1e9},
    {"block_size": True}, {"steps": "many"}, {"n_layer": None},
])
def test_numbers_of_the_wrong_kind_never_pass_the_size_check(change):
    """A float, a bool, text, a negative number: never taken as within the limits. The
    first check (no vocabulary yet) leaves them be; the full check refuses them as the
    GPT kind does (`bad_config`), before any count is made from them."""
    settings = {**_PLAIN, **change}
    run_limits.check_size(settings, None, _PLENTY)
    with pytest.raises(LabError) as refused:
        run_limits.check_size(settings, 100, _PLENTY)
    assert refused.value.code == "bad_config"


def test_a_missing_setting_is_refused_as_the_kind_refuses_it():
    settings = {key: value for key, value in _PLAIN.items() if key != "n_embd"}
    run_limits.check_size(settings, None, _PLENTY)
    with pytest.raises(LabError) as refused:
        run_limits.check_size(settings, 100, _PLENTY)
    assert refused.value.code == "bad_config"


def test_the_per_lab_and_total_counts_refuse_exactly_at_their_limits():
    lab, other = "a" * 32, "b" * 32
    run_limits.check_room({lab: run_limits.MAX_SENT_RUNS_PER_LAB - 1}, lab)
    with pytest.raises(LabError) as refused:
        run_limits.check_room({lab: run_limits.MAX_SENT_RUNS_PER_LAB}, lab)
    assert refused.value.code == "fleet_sent_runs_full" and refused.value.status == 409
    run_limits.check_room({lab: run_limits.MAX_SENT_RUNS_PER_LAB}, other)  # another lab still has room
    run_limits.check_room({other: run_limits.MAX_SENT_RUNS - 1}, lab)
    with pytest.raises(LabError) as refused:
        run_limits.check_room({other: run_limits.MAX_SENT_RUNS}, lab)
    assert "all of them together" in refused.value.message
