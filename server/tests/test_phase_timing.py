"""A deliberately slow batch, interval accounting and the ordinary untimed path."""
import time

import pytest
import torch

from modellab.datasets.shards import TokenSource
from modellab.training import loop

PAUSE = .016  # seconds each read of the slow reader sleeps


def test_waiting_for_a_slow_reader_is_counted_as_the_data_phase(ctx_factory, monkeypatch):
    """Every read sleeps `PAUSE`, so the data phase holds at least the reads times `PAUSE`: a bound the clock cannot
    beat, however busy the machine. (It asserted that data was the largest phase until 29 December 2026: on
    GitHub's runner, at 16 ms and then at 80 ms a read, a loaded machine's pauses elsewhere could outgrow it.)"""
    ctx, metrics = ctx_factory(steps=3, batch_size=2, block_size=8, measure_phases=True,
                               eval_interval=99, checkpoint_interval=99, snapshot_interval=2)
    phases = []
    ctx.report_phases = phases.append
    ctx.token_location_name = "Loft share"
    ctx.train_ids = TokenSource.from_ids(ctx.train_ids, ctx.tokeniser.vocab_size)
    original = ctx.train_ids.read
    reads = []

    def slow_read(start, stop):
        reads.append((start, stop))
        time.sleep(PAUSE)
        return original(start, stop)

    monkeypatch.setattr(ctx.train_ids, "read", slow_read)
    monkeypatch.setattr(loop, "evaluate", lambda *args: {"type": "run.eval", "step": 3})
    loop.train_gpt(ctx)
    interval, = phases
    secs = interval["seconds"]
    assert set(secs) == {"data", "transfer", "forward", "backward", "optimiser", "weight_measurement",
                         "evaluation", "checkpoint", "snapshot", "other"}
    assert reads and secs["data"] >= len(reads) * PAUSE
    # The run does not measure weight updates, so that phase is never entered.
    assert secs["weight_measurement"] == 0
    assert all(duration > 0 for phase, duration in secs.items() if phase != "weight_measurement")
    assert sum(secs.values()) == pytest.approx(interval["elapsed_s"])
    assert interval["start_step"] == 1 and interval["step"] == interval["steps"] == 3
    assert interval["logical_bytes"] == 3 * 2 * 8 * 2 * 2  # steps × B × T × input and target × uint16
    assert interval["logical_mb_per_s"] == pytest.approx(interval["logical_bytes"] / 1e6 / secs["data"])
    assert (interval["read_mode"], interval["location_name"]) == ("memory", "Loft share")
    assert interval["type"] == "run.phases" and interval["session"]
    assert all(row["type"] != "run.phases" for row in metrics)


def test_off_does_not_take_phase_marks_or_change_the_weights(ctx_factory, monkeypatch):
    from modellab.training import timing
    settings = dict(steps=2, batch_size=2, block_size=8)
    timed, timed_metrics = ctx_factory(measure_phases=True, **settings)
    timed.report_phases = lambda row: None
    loop.train_gpt(timed)
    monkeypatch.setattr(timing, "perf_counter", lambda: pytest.fail("extra timing clock"))
    monkeypatch.setattr(timing, "synchronise", lambda device: pytest.fail("unrequested device wait"))
    plain, plain_metrics = ctx_factory(**settings)
    plain.report_phases = lambda row: pytest.fail("unrequested phase row")
    loop.train_gpt(plain)
    for a, b in zip(timed_metrics, plain_metrics, strict=True):
        assert a.get("loss") == b.get("loss")
    def saved(ctx):
        return torch.load(ctx.store.checkpoint_path(ctx.run.id, 2), weights_only=True)
    a, b = saved(timed), saved(plain)
    assert torch.equal(a["batch_rng"], b["batch_rng"])
    assert all(torch.equal(a["model"][name], tensor) for name, tensor in b["model"].items())


def test_intervals_stop_at_checkpoints_and_include_stop_write(ctx_factory):
    ctx, _ = ctx_factory(steps=40, stop_after=17, batch_size=2, block_size=8,
                         measure_phases=True, checkpoint_interval=13, eval_interval=50)
    phases = []
    ctx.report_phases = phases.append
    loop.train_gpt(ctx)
    assert [(row["start_step"], row["step"], row["steps"]) for row in phases] == [(1, 10, 10), (11, 13, 3), (14, 17, 4)]
    assert phases[-1]["seconds"]["checkpoint"] > 0
    assert phases[-1]["seconds"]["evaluation"] == 0


def test_worker_persists_timing_separately_from_hardware_samples(lab):
    from conftest import train_to_completion
    from test_runs_api import sample_config
    config = sample_config(lab, steps=2)
    run_id = train_to_completion(lab, {**config, "measure_phases": True})
    response = lab.client.get(f"/api/runs/{run_id}/phases")
    assert response.status_code == 200
    row, = response.json()
    assert row["steps"] == 2 and row["type"] == "run.phases"
    assert row["location_name"]
    assert all(r["type"] == "run.hardware" for r in lab.client.get(f"/api/runs/{run_id}/hardware").json())
    assert '"run.phases"' in (lab.data_dir / "runs" / run_id / "hardware.jsonl").read_text()


def test_optional_settings_validate_with_legacy_defaults():
    from conftest import TINY_RUN_CONFIG
    from modellab.kinds.gpt_kind import GPTKind
    from modellab.errors import LabError

    kind = GPTKind()
    defaults = {field["name"]: field["default"] for field in kind.settings()["fields"]}
    assert defaults["measure_phases"] is False
    assert defaults["token_location_id"] == defaults["checkpoint_location_id"] == "local"
    for key, bad in (("measure_phases", "yes"), ("token_location_id", "/tmp"), ("checkpoint_location_id", "not-an-id")):
        with pytest.raises(LabError, match=key):
            kind.validate({**TINY_RUN_CONFIG, key: bad}, 9999, 9999)
    kind.validate(TINY_RUN_CONFIG, 9999, 9999)


def test_storage_pair_changes_only_the_token_location(lab, tmp_path, monkeypatch):
    from modellab.training import routes
    from test_runs_api import sample_config

    share = tmp_path / "share"
    share.mkdir()
    location = lab.client.post("/api/storage/locations", json={"name": "Loft share", "path": str(share)}).json()
    catalogue = lab.client.get("/api/experiments/catalogue").json()
    entry, = [entry for entry in catalogue if entry["id"] == "local_against_nas"]
    assert entry["needs"] == ["variant_location"] and entry["measured"] is None
    config = sample_config(lab, steps=2)
    request = {key: config[key] for key in ("dataset_id", "tokeniser_id")}
    request.update(catalogue_id=entry["id"], overrides={"steps": 2})
    refused = lab.client.post("/api/experiments", json=request)
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "variant_location_needed"

    # Verify both input sources are prepared separately before anything is queued.
    calls = []
    original = routes.check_can_train

    def observe(data_dir, kind, config, inputs=None):
        calls.append((config["token_location_id"], inputs))
        return original(data_dir, kind, config, inputs)
    monkeypatch.setattr(routes, "check_can_train", observe)
    response = lab.client.post("/api/experiments", json={**request, "variant_location_id": location["id"]})
    assert response.status_code == 200, response.text
    a, b = [run["config"] for run in response.json()["runs"]]
    assert a["measure_phases"] is b["measure_phases"] is True
    assert a["checkpoint_location_id"] == b["checkpoint_location_id"] == "local"
    assert calls == [("local", None), (location["id"], None)]
    assert {k: v for k, v in a.items() if k not in {"trained_on", "token_location_id", "token_location_name"}} == {
        k: v for k, v in b.items() if k not in {"trained_on", "token_location_id", "token_location_name"}}


@pytest.mark.parametrize("device", ["cuda:1", "mps"])
def test_accelerator_phase_marks_wait_for_the_chosen_device(ctx_factory, monkeypatch, device):
    from modellab.training import timing
    ctx, _ = ctx_factory(batch_size=2, block_size=8)
    ctx.device = device
    seen = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda which: seen.append(which))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: seen.append("mps"))
    times = iter([1., 2., 4., 5.])
    monkeypatch.setattr(timing, "perf_counter", lambda: next(times))
    timer = timing.PhaseTiming(ctx, 0)
    rows = []
    ctx.report_phases = rows.append
    with timer.active(), timer.measure("forward"):
        seen.append("model")
    timer.flush(1, force=True)
    assert seen == [device, "model", device]
    assert rows[0]["seconds"]["forward"] == 2
    assert rows[0]["seconds"]["other"] == 2
    assert rows[0]["logical_mb_per_s"] is None


def test_phase_timing_nested_phase_is_exclusive(ctx_factory, monkeypatch):
    """An inner phase's time is taken out of the phase it sits inside, so phases never overlap:
    the weight measurement inside the optimiser phase is not also counted as optimiser time."""
    from modellab.training import timing
    ctx, _ = ctx_factory(batch_size=2, block_size=8)
    ctx.device = "mps"
    readings, waits = [], []

    def clock():
        readings.append(len(readings) + 1.0)
        return readings[-1]

    monkeypatch.setattr(timing, "perf_counter", clock)
    monkeypatch.setattr(timing, "synchronise", waits.append)
    rows = []
    ctx.report_phases = rows.append
    timer = timing.PhaseTiming(ctx, 0)
    with timer.active():                                       # reading 1
        with timer.measure("optimiser"):                       # 2
            with timer.measure("weight_measurement"):          # 3 in, 4 out
                pass
    #                                                            5 optimiser out, 6 active out
    timer.flush(1, force=True)
    seconds = rows[0]["seconds"]
    assert seconds["weight_measurement"] == 1
    assert seconds["optimiser"] == 2
    assert seconds["optimiser"] + seconds["weight_measurement"] == 5 - 2  # the outer span
    assert seconds["other"] == rows[0]["elapsed_s"] - (5 - 2) == 2
    assert len(waits) == 4

    # A phase with nothing inside it takes two clock readings and two waits, as before.
    readings.clear()
    waits.clear()
    timer = timing.PhaseTiming(ctx, 1)
    with timer.measure("forward"):
        pass
    assert len(readings) == 2 and len(waits) == 2
    timer.flush(2, force=True)
    assert rows[1]["seconds"]["forward"] == 1
