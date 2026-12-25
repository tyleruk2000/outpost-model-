"""How large a run a machine takes from a control lab, and how many sent runs it keeps
(`fleet/run_limits.py`; lab-cuo, the fleet security review's findings on sent runs).

A run larger than the limits, or whose estimated peak memory while training passes half
the memory the machine reports, is refused with `fleet_run_too_large` before it is queued; every sent
run the machine still holds takes a place, stopped or not, and only the machine's person
deleting it frees one. The labs and signed requests are those of
`test_fleet_peer_runs.py`.
"""

import math
import threading

import pytest

from fleet_signing import CONTROLLER
from shared_deletion import delete_item
from test_fleet_peer_runs import OTHER, SETTLED, SHORT, _code, _rid, fleet_env, machine  # noqa: F401
from conftest import TINY_RUN_CONFIG
from prerequisites import needs_memory_measurement
from test_runs_api import wait_for_status
from modellab.errors import LabError
from modellab.fleet import received, run_limits


@pytest.fixture(autouse=True)
def _builtin_kinds():
    """`check_size` reads the GPT kind from the registry, which the lab's app fills;
    tests that call it without an app need it too, whatever ran before them."""
    from modellab.kinds import registry

    registry.register_builtin()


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


def test_a_run_whose_estimate_passes_half_the_memory_is_refused(machine, monkeypatch):
    monkeypatch.setattr(run_limits, "reported_memory_bytes", lambda: 4 * 1024**2)  # 4 MiB: half is 2 MiB
    response = machine.post_run(_rid(2), {**SHORT, "n_layer": 2, "n_embd": 64, "n_head": 2})
    _refused_before_queueing(machine, response, "fleet_run_too_large")
    message = response.json()["error"]["message"]
    assert "half its memory" in message and "peak memory while training" in message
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


def _peak(settings, vocab, *, mps=False):
    from modellab.kinds import registry
    from modellab.kinds.memory import gpt_training_peak
    from modellab.training.loop import model_config

    settings = {**_PLAIN, **settings}
    parameters = registry.get("gpt").parameter_count(settings, vocab)
    return gpt_training_peak(model_config(settings, vocab), parameters, settings["batch_size"], mps=mps)


def test_the_memory_limit_is_half_the_machine_and_takes_the_estimate_exactly():
    settings = {"n_layer": 2, "n_embd": 64, "n_head": 2}
    total = _peak(settings, 100)["total"]
    _passes(settings, 100, memory=2 * total)
    assert "half its memory" in _refused(settings, 100, memory=2 * total - 1)
    # An odd memory figure: half of it, rounded down, is what the run may take.
    _passes(settings, 100, memory=2 * total + 1)


# The run measured on 24 December 2026 within every other limit: estimated at 0.47 GB by
# the arrays alone, it peaked at 10.4 GB resident on a Mac's CPU (11.1 GB on its MPS).
MEASURED = {"n_layer": 12, "n_embd": 448, "n_head": 8, "block_size": 512, "batch_size": 32}


def test_the_measured_run_is_refused_by_a_16_gb_machine_and_taken_by_a_32_gib_one():
    words = _refused(MEASURED, 256, memory=16 * 10**9)
    # Not mostly the attention scores, as was thought: 16 (batch, context, width) arrays a
    # layer (5.9 GB) outweigh its one kept (batch, heads, context, context) array (3.8 GB).
    assert "the vectors each layer keeps for every token for the backward pass (5.9 GB" in words
    assert "half its memory: 8.0 GB of the 16.0 GB it reports" in words
    _passes(MEASURED, 256, memory=32 * 2**30)  # the owner's Mac: 34.4 GB
    assert 11.1e9 <= _peak(MEASURED, 256)["total"] <= 16 * 2**30


def _by_hand(settings, vocab):
    """The estimate written out again from its definition in `kinds/memory.py`, so a
    change to any one term's count or the safety factor fails a test."""
    from modellab.kinds import registry

    s = {**_PLAIN, **settings}
    P = registry.get("gpt").parameter_count(s, vocab)
    B, T, C, H, L, V = s["batch_size"], s["block_size"], s["n_embd"], s["n_head"], s["n_layer"], vocab
    d = 1 if s["dropout"] > 0 else 0
    counted = (16 * P + 2 * 8 * B * T + 4 * B * H * T * T * (L * (1 + 2 * d) + 2 + d)
               + 4 * B * T * C * (16 * L + 8 + d * (2 * L + 1)) + 4 * 4 * B * T * V)
    return math.ceil(counted * 5 / 4) + 48 * 4 * B * T * C + 256 * 2**20


@pytest.mark.parametrize("settings, vocab", [
    (MEASURED, 256),
    ({**MEASURED, "dropout": 0.2}, 256),
    ({"n_layer": 2, "n_embd": 128, "n_head": 4, "block_size": 256, "batch_size": 64}, 16_384),
    ({"n_layer": 1, "n_embd": 8, "n_head": 1, "block_size": 8, "batch_size": 1}, 256),
    ({"n_layer": 3, "n_embd": 96, "n_head": 3, "block_size": 40, "batch_size": 7, "dropout": 0.5,
      "tie_weights": False}, 300),
])
def test_the_estimate_counts_every_term(settings, vocab):
    peak = _peak(settings, vocab)
    assert peak["total"] == _by_hand(settings, vocab)
    assert peak["total"] == peak["counted_with_margin"] + peak["working_space"]
    assert peak["counted"] == sum(peak[term] for term in ("arrays", "batch_ids", "attention", "streams", "logits"))


@pytest.mark.parametrize("change, term", [
    ({"n_head": 4}, "attention"),  # more heads: more scores, same width
    ({"dropout": 0.1}, "attention"),
    ({"dropout": 0.1}, "streams"),
    ({"n_layer": 3}, "streams"),
    ({"n_embd": 96, "n_head": 2}, "streams"),
    ({"block_size": 48}, "batch_ids"),
    ({"tie_weights": False}, "arrays"),
])
def test_each_setting_moves_its_own_term(change, term):
    base = {"n_layer": 2, "n_embd": 64, "n_head": 2, "block_size": 32, "batch_size": 4}
    before, after = _peak(base, 200), _peak({**base, **change}, 200)
    assert after[term] > before[term] and after["total"] > before["total"]


def test_a_larger_vocabulary_moves_the_logits():
    base = {"n_layer": 2, "n_embd": 64, "n_head": 2, "block_size": 32, "batch_size": 4}
    assert _peak(base, 400)["logits"] == 2 * _peak(base, 200)["logits"]


@pytest.mark.parametrize("settings, vocab, words, hint", [
    ({"n_layer": 4, "n_embd": 256, "n_head": 16, "block_size": 512, "batch_size": 32}, 256,
     "the attention scores each layer keeps for the backward pass", "fewer attention heads"),
    ({"n_layer": 12, "n_embd": 1024, "n_head": 1, "block_size": 16, "batch_size": 512}, 256,
     "the vectors each layer keeps for every token for the backward pass", "a smaller width"),
    ({"n_layer": 2, "n_embd": 128, "n_head": 4, "block_size": 256, "batch_size": 64}, 16_384,
     "the scores for every vocabulary token at every position", "a smaller vocabulary"),
    ({"n_layer": 1, "n_embd": 1024, "n_head": 1, "block_size": 8, "batch_size": 1}, 4_000,
     "the weights, their gradients and the optimiser's two running averages", "fewer layers"),
])
def test_the_refusal_names_the_largest_part(settings, vocab, words, hint, monkeypatch):
    monkeypatch.setattr(run_limits, "MAX_PARAMETERS", 10**9)
    with pytest.raises(LabError) as refused:
        run_limits.check_size({**_PLAIN, **settings}, vocab, 2**20)
    assert words in refused.value.message and hint in refused.value.hint
    assert "by the lab's estimate of its peak memory while training" in refused.value.message


def test_the_estimate_is_at_or_above_every_measured_peak():
    """The figures measured on 25 December 2026 (`tests/training_peak_memory.py`, a Mac
    with PyTorch 2.15): the most of the process's resident growth and physical footprint
    on the CPU and the MPS driver's memory and the footprint on MPS, in bytes."""
    measured = [
        ({"n_layer": 2, "n_embd": 64, "n_head": 2, "block_size": 64, "batch_size": 32}, 256, 175_000_000),
        ({"n_layer": 6, "n_embd": 288, "n_head": 6, "block_size": 256, "batch_size": 32}, 256, 2_404_000_000),
        (MEASURED, 256, 11_141_000_000),
        ({**MEASURED, "dropout": 0.2}, 256, 16_688_000_000),
        ({"n_layer": 1, "n_embd": 1024, "n_head": 16, "block_size": 16, "batch_size": 512}, 256, 2_331_000_000),
        ({"n_layer": 2, "n_embd": 128, "n_head": 4, "block_size": 256, "batch_size": 64}, 16_384, 5_537_000_000),
        ({"n_layer": 1, "n_embd": 8, "n_head": 1, "block_size": 8, "batch_size": 1}, 256, 112_000_000),
    ]
    for settings, vocab, peak in measured:
        assert _peak(settings, vocab)["total"] >= peak, settings


# Measured again on 25 December 2026 by the review, in a fresh process each, through the
# lab's own training code for six steps: the physical footprint's growth on MPS, which
# was more than the estimate before it allowed for the MPS allocator's 1 GiB blocks
# (a run of one layer of width 128, batch 32, context 128, vocabulary 8,192 grew by
# 1.25 GB against an estimate of 1.16 GB).
MEASURED_ON_MPS = [
    ({"n_layer": 1, "n_embd": 128, "n_head": 4, "block_size": 128, "batch_size": 32}, 8192, 1_250_000_000),
    ({"n_layer": 1, "n_embd": 256, "n_head": 4, "block_size": 128, "batch_size": 32}, 8192, 1_300_000_000),
    ({"n_layer": 1, "n_embd": 256, "n_head": 4, "block_size": 128, "batch_size": 32}, 30_000, 3_380_000_000),
    ({"n_layer": 1, "n_embd": 256, "n_head": 4, "block_size": 128, "batch_size": 32}, 50_257, 4_960_000_000),
    ({"n_layer": 1, "n_embd": 128, "n_head": 4, "block_size": 128, "batch_size": 68}, 8192, 2_330_000_000),
    ({"n_layer": 2, "n_embd": 256, "n_head": 4, "block_size": 128, "batch_size": 32}, 50_257, 4_760_000_000),
    ({"n_layer": 6, "n_embd": 64, "n_head": 8, "block_size": 512, "batch_size": 32}, 256, 3_410_000_000),
]


@pytest.mark.parametrize("settings, vocab, peak", MEASURED_ON_MPS)
def test_the_estimate_on_mps_is_at_least_a_tenth_above_every_peak_measured_there(settings, vocab, peak):
    assert _peak(settings, vocab, mps=True)["total"] >= 1.1 * peak


def test_mps_adds_the_allocator_s_block_and_nothing_else():
    settings, vocab = MEASURED_ON_MPS[0][:2]
    on_cpu, on_mps = _peak(settings, vocab), _peak(settings, vocab, mps=True)
    assert on_mps["total"] - on_cpu["total"] == on_mps["mps_blocks"] == 2**30 and on_cpu["mps_blocks"] == 0


@pytest.mark.parametrize("device, parameters_over_a_million, devices, on_mps", [
    ("mps", False, ("mps", "cpu"), True),
    ("auto", True, ("mps", "cpu"), True),
    ("auto", False, ("mps", "cpu"), False),  # the worker trains a model under a million parameters on the CPU
    ("cpu", True, ("mps", "cpu"), False),
    ("auto", True, ("cuda", "cpu"), False),
    ("auto", True, ("cpu",), False),
])
def test_the_check_allows_for_mps_where_the_machine_would_train_the_run_there(
        device, parameters_over_a_million, devices, on_mps):
    """The device as the training worker picks it (`worker.resolve_device`), from the
    devices the machine reports: the preview has them from its `hello`."""
    settings = {"n_layer": 4 if parameters_over_a_million else 1, "n_embd": 256 if parameters_over_a_million else 64,
                "n_head": 4, "block_size": 64, "batch_size": 8, "device": device}
    total = _peak(settings, 256, mps=on_mps)["total"]
    run_limits.check_size({**_PLAIN, **settings}, 256, 2 * total, devices=devices)
    if on_mps:  # the same run on the CPU would be allowed by less memory
        assert total - _peak(settings, 256)["total"] == 2**30
    with pytest.raises(LabError):
        run_limits.check_size({**_PLAIN, **settings}, 256, 2 * total - 1, devices=devices)


def test_the_machine_checks_against_its_own_devices(monkeypatch):
    from modellab import config

    settings = {**_PLAIN, "n_layer": 4, "n_embd": 256, "n_head": 4, "block_size": 64, "batch_size": 8, "device": "auto"}
    total = _peak(settings, 256, mps=True)["total"]
    monkeypatch.setattr(config, "available_devices", lambda: ["mps", "cpu"])
    with pytest.raises(LabError):
        run_limits.check_size(settings, 256, 2 * total - 1)
    monkeypatch.setattr(config, "available_devices", lambda: ["cpu"])
    run_limits.check_size(settings, 256, 2 * total - 1)


def test_the_preview_checks_against_the_devices_the_machine_reported():
    """The control lab's preview (`send._size_refusal`) reaches the machine's number: the
    same settings, its tokeniser's vocabulary, and the memory and devices of its `hello`."""
    from types import SimpleNamespace

    from modellab.fleet import send

    settings = {**_PLAIN, "n_layer": 4, "n_embd": 256, "n_head": 4, "block_size": 64, "batch_size": 8, "device": "auto"}
    on_mps = _peak(settings, 256, mps=True)["total"]
    local = {"settings": settings, "tokeniser": {"vocab_size": 256}}
    mac = SimpleNamespace(memory_bytes=2 * on_mps - 1, devices=("mps", "cpu"))
    assert send._size_refusal(local, mac)["code"] == "fleet_run_too_large"
    assert send._size_refusal(local, SimpleNamespace(memory_bytes=2 * on_mps, devices=("mps", "cpu"))) is None
    assert send._size_refusal(local, SimpleNamespace(memory_bytes=2 * on_mps - 1, devices=("cpu",))) is None


def test_a_larger_run_never_gets_a_smaller_estimate():
    """Every setting, made larger alone, keeps or raises the estimate (seeded, so the
    same forty runs each time), on the CPU and on MPS."""
    import random

    pick = random.Random(25_12_2026)
    grow = {"n_layer": lambda s: s["n_layer"] + 1, "n_head": lambda s: s["n_head"] * 2,
            "n_embd": lambda s: s["n_embd"] * 2, "block_size": lambda s: s["block_size"] + 1,
            "batch_size": lambda s: s["batch_size"] + 1, "dropout": lambda s: min(0.9, s["dropout"] + 0.1)}
    for _ in range(40):
        heads = pick.choice([1, 2, 4, 8])
        settings = {"n_layer": pick.randint(1, 12), "n_head": heads, "n_embd": heads * pick.choice([4, 8, 16, 32]),
                    "block_size": pick.randint(1, 512), "batch_size": pick.randint(1, 64),
                    "dropout": pick.choice([0.0, 0.0, 0.1]), "tie_weights": pick.choice([True, False])}
        vocab = pick.randint(2, 9000)
        for mps in (False, True):
            before = _peak(settings, vocab, mps=mps)["total"]
            assert _peak(settings, vocab + 1, mps=mps)["total"] >= before
            if settings["tie_weights"]:
                assert _peak({**settings, "tie_weights": False}, vocab, mps=mps)["total"] >= before
            for name, larger in grow.items():
                assert _peak({**settings, name: larger(settings)}, vocab, mps=mps)["total"] >= before, (settings, name)
        assert type(_peak(settings, vocab, mps=True)["total"]) is int


@pytest.mark.parametrize("name", ["n_layer", "n_embd", "n_head", "batch_size"])
@pytest.mark.parametrize("value", [10**30, 2**63])
def test_huge_model_numbers_end_as_bad_config_before_any_estimate(name, value):
    with pytest.raises(LabError) as refused:
        run_limits.check_size({**_PLAIN, "block_size": 8, name: value}, 100, _PLENTY)
    assert refused.value.code in ("bad_config", "fleet_run_too_large")
    if name != "batch_size":  # a huge batch passes the tokens-a-step limit first
        assert refused.value.code == "bad_config"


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


@needs_memory_measurement
def test_a_fresh_measurement_stays_at_or_under_the_estimate():
    """Train the Medium preset's shape for a few steps through the lab's own training
    code, in a fresh process (`training_peak_memory.py`), and compare every peak it
    measures with the estimate: on the CPU, and on MPS where there is one."""
    import torch

    from training_peak_memory import measure

    settings = {"n_layer": 6, "n_embd": 288, "n_head": 6, "block_size": 256, "batch_size": 32}
    for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        estimate = _peak(settings, 256, mps=device == "mps")["total"]
        found = measure({**_PLAIN, **settings}, 256, device)
        # On macOS the footprint, not resident memory: resident memory goes on counting
        # memory freed for reuse, and grew past the estimate over 200 steps of small runs
        # while the footprint stayed level (the fleet guide).
        names = ("training_footprint", "mps_driver_peak") if "training_footprint" in found else ("training_rss",)
        peaks = [found[name] for name in names if name in found]
        assert max(peaks) <= estimate, (device, found, estimate)
