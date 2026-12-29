"""Neurons: what one MLP neuron responds to.

`POST /api/runs/{id}/neurons/build` scans a fixed, seeded sample of the run's training
text in the background and keeps, for every neuron, the passages that make it fire
most and how often it fires; `GET /api/runs/{id}/neurons` reads one neuron back, with
the tokens whose scores it raises and lowers; `POST /api/runs/{id}/neurons/active`
lists the neurons most active at one token of a prompt.

The builds here are small (a Tiny run, under 200 windows), so the file stays fast.
"""

from shared_deletion import delete_item
import os
import threading
import time

import pytest
import torch
from conftest import TEST_HOSTS
from test_abilities import adapter as random_adapter
from test_kinds import trained_run as train_by_hand
from test_runs_api import record_events, wait_for

from modellab.app import create_app
from modellab.datasets.store import load_split
from modellab.errors import LabError
from modellab.inspect import neurons
from modellab.kinds.registry import load_adapter
from modellab.training.runs import RunStore

WINDOWS = 120  # the test builds' cap, in place of the real 2,000
WIDTH = 4 * 64  # neurons in each layer of the Tiny model (2 layers)


@pytest.fixture(autouse=True)
def few_windows(monkeypatch):
    monkeypatch.setattr(neurons, "MAX_WINDOWS", WINDOWS)


def ok(response) -> dict:
    assert response.status_code == 200, response.json()
    return response.json()


def error(response, status: int = 400) -> dict:
    assert response.status_code == status, response.json()
    return response.json()["error"]


def status(lab, run_id: str, step: int | None = None) -> dict:
    params = {} if step is None else {"step": step}
    return ok(lab.client.get(f"/api/runs/{run_id}/neurons/status", params=params))


def build(lab, run_id: str, step: int | None = None):
    return lab.client.post(f"/api/runs/{run_id}/neurons/build", json={"step": step})


def build_and_wait(lab, run_id: str, step: int | None = None) -> dict:
    ok(build(lab, run_id, step))
    return wait_for(lambda: (found := status(lab, run_id, step))["state"] != "building" and found)


def neuron(lab, run_id: str, layer: int, index: int, step: int | None = None):
    params = {"layer": layer, "neuron": index, **({} if step is None else {"step": step})}
    return lab.client.get(f"/api/runs/{run_id}/neurons", params=params)


@pytest.fixture(scope="module")
def built(trained_lab, trained_run) -> dict:
    """The shared trained run, with its index built once for the module (and the
    events the build published)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(neurons, "MAX_WINDOWS", WINDOWS)
        events = record_events(trained_lab.app.state.bus)
        found = build_and_wait(trained_lab, trained_run["id"])
    assert found["state"] == "ready", found
    return {"status": found, "events": list(events)}


# The scan on its own


def test_the_streaming_top_examples_and_firing_rate_match_a_brute_force_count():
    gpt = random_adapter()
    generator = torch.Generator().manual_seed(1)
    windows = torch.randint(0, gpt.tokeniser.vocab_size, (30, 16), generator=generator)  # (W, T)

    index = neurons.scan(gpt, windows, top=5, batch=4)

    acts = torch.stack([gpt.mlp_activations(row.tolist()) for row in windows])  # (W, L, T, M)
    peak, where = acts.max(dim=2)  # (W, L, M)
    expected = peak.sort(dim=0, descending=True).values[:5].permute(1, 2, 0)  # (L, M, 5)
    assert torch.allclose(index["values"], expected, atol=1e-5)
    # Each kept example is its window's peak for that neuron, at that position, with
    # the neuron's activation at every position of the window.
    for layer, unit in [(0, 0), (1, 17), (1, 200)]:
        for k in range(5):
            w, position = int(index["window"][layer, unit, k]), int(index["position"][layer, unit, k])
            assert position == int(where[w, layer, unit])
            row = index["rows"][layer, unit, k].float()
            assert torch.allclose(row, acts[w, layer, :, unit], atol=2e-3)
        # One example per window at most.
        assert len(set(index["window"][layer, unit].tolist())) == 5
    fires = (acts > 0).sum(dim=(0, 2))  # (L, M)
    assert torch.equal(index["fires"], fires)
    assert index["tokens"] == 30 * 16


def test_fewer_windows_than_examples_leaves_the_rest_empty():
    gpt = random_adapter()
    windows = torch.zeros(3, 8, dtype=torch.long)
    index = neurons.scan(gpt, windows, top=12, batch=2)
    assert (index["window"][..., 3:] == -1).all() and (index["window"][..., :3] >= 0).all()


def test_the_sample_is_disjoint_windows_drawn_with_a_fixed_seed():
    ids = torch.arange(1000)
    first = neurons.sample_windows(ids, block_size=64, cap=10, seed=0)
    assert first.shape == (10, 64)
    assert torch.equal(first, neurons.sample_windows(ids, block_size=64, cap=10, seed=0))
    starts = first[:, 0].tolist()
    assert starts == sorted(starts) and all(start % 64 == 0 for start in starts)
    # A text with fewer whole windows than the cap gives all of them.
    assert neurons.sample_windows(ids, block_size=64, cap=2000, seed=0).shape == (15, 64)
    # A text shorter than the context is one window of all of it.
    assert neurons.sample_windows(torch.arange(40), block_size=64, cap=10, seed=0).shape == (1, 40)


def test_a_scan_stops_between_batches_when_asked():
    gpt = random_adapter()
    windows = torch.zeros(12, 8, dtype=torch.long)
    seen: list[int] = []
    with pytest.raises(neurons.BuildStopped):
        neurons.scan(gpt, windows, batch=4, on_batch=seen.append, should_stop=lambda: len(seen) >= 1)
    assert seen == [4]


# Building


def test_a_build_reaches_ready_and_reports_progress(built, trained_run):
    found = built["status"]
    assert found["done"] == found["total"] == found["windows"] == WINDOWS
    progress = [e for e in built["events"] if e["type"] == "neurons.progress"]
    assert progress and all(e["run_id"] == trained_run["id"] and e["total"] == WINDOWS for e in progress)
    done = [e["done"] for e in progress]
    assert done == sorted(done) and done[-1] == WINDOWS
    assert [e["type"] for e in built["events"]][-1] == "neurons.ready"


def test_each_example_is_what_a_fresh_forward_pass_gives(built, trained_lab, trained_run):
    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    for layer, unit in [(0, 3), (1, 100)]:
        result = ok(neuron(trained_lab, trained_run["id"], layer, unit))
        assert 1 <= len(result["examples"]) <= neurons.TOP_EXAMPLES
        for example in result["examples"]:
            ids = [token["id"] for token in example["tokens"]]
            fresh = adapter.mlp_activations(ids)[layer, :, unit]  # (T,)
            assert len(example["activations"]) == len(ids)
            assert example["activations"] == pytest.approx(fresh.tolist(), abs=5e-3)
            assert example["activation"] == pytest.approx(float(fresh.max()), abs=1e-4)
            assert int(fresh.argmax()) == example["position"]
            # The half-precision row shows the exact peak at its position.
            assert example["activations"][example["position"]] == example["activation"] > 0
        assert result["precision"] == "half" and result["never_fired"] is False
        assert (result["window_tokens"], result["context"], result["window_note"]) == (64, 64, None)


def test_examples_are_sorted_and_distinct_and_from_the_training_text(built, trained_lab, trained_run):
    train = load_split(trained_lab.data_dir, trained_run["config"]["dataset_id"], "train")
    result = ok(neuron(trained_lab, trained_run["id"], 1, 5))
    peaks = [example["activation"] for example in result["examples"]]
    assert peaks == sorted(peaks, reverse=True)
    passages = ["".join(token["text"] for token in example["tokens"]) for example in result["examples"]]
    assert len(set(passages)) == len(passages)
    assert all(passage in train for passage in passages)
    assert 0 <= result["firing_rate"] <= 1


def test_raises_and_lowers_are_the_neurons_output_weights_through_the_unembedding(built, trained_lab, trained_run):
    model = load_adapter(trained_lab.data_dir, trained_run["id"], None).model
    layer, unit = 1, 42
    result = ok(neuron(trained_lab, trained_run["id"], layer, unit))
    column = model.blocks[layer].mlp.proj.weight[:, unit].detach()  # (C,)
    direct = model.head.weight.detach() @ ((column - column.mean()) * model.ln_f.weight.detach())  # (V,)
    raises, lowers = result["raises"], result["lowers"]
    assert len(raises) == len(lowers) == neurons.EFFECT_TOKENS
    assert raises[0]["id"] == int(direct.argmax()) and lowers[0]["id"] == int(direct.argmin())
    assert raises[0]["logit"] == pytest.approx(float(direct.max()), abs=1e-4)
    assert [r["logit"] for r in raises] == sorted((r["logit"] for r in raises), reverse=True)
    assert [r["logit"] for r in lowers] == sorted(r["logit"] for r in lowers)
    assert "divisor at one" in result["effect_note"]


def test_building_twice_is_idempotent(built, trained_lab, trained_run):
    path = next((trained_lab.data_dir / "runs" / trained_run["id"] / "neurons").glob("step_*.pt"))
    written = path.stat().st_mtime_ns
    again = ok(build(trained_lab, trained_run["id"]))
    assert again["state"] == "ready" and again["windows"] == WINDOWS
    assert path.stat().st_mtime_ns == written


def test_the_index_counts_towards_the_runs_disk_use(built, trained_lab, trained_run):
    folder = trained_lab.data_dir / "runs" / trained_run["id"]
    on_disk = sum(os.path.getsize(os.path.join(root, name)) for root, _, names in os.walk(folder) for name in names)
    assert ok(trained_lab.client.get(f"/api/runs/{trained_run['id']}"))["disk_bytes"] == on_disk
    header = torch.load(next((folder / "neurons").glob("step_*.pt")), weights_only=True)["header"]
    assert set(header) >= {"step", "windows", "tokens", "seed", "built_at", "version"}


def test_bad_layers_and_neurons_are_refused(built, trained_lab, trained_run):
    for layer, unit in [(2, 0), (-1, 0), (0, WIDTH), (0, -1)]:
        assert error(neuron(trained_lab, trained_run["id"], layer, unit))["code"] == "bad_neuron"


# Before, during and after a build


def test_asking_before_building_is_not_built(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory)
    assert status(lab, run.id) == {
        "state": "none", "phase": None, "done": 0, "total": 0, "windows": 0, "error": None,
        "window_tokens": None, "context": None, "window_note": None,
    }
    refused = error(neuron(lab, run.id, 0, 0), 404)
    assert refused["code"] == "neurons_not_built" and "build" in refused["hint"].lower()


def test_one_build_at_a_time(lab, ctx_factory, monkeypatch):
    first, second = train_by_hand(lab, ctx_factory), train_by_hand(lab, ctx_factory)
    release = threading.Event()
    real_scan = neurons.scan

    def held_scan(*args, **kwargs):
        release.wait(10)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(neurons, "scan", held_scan)
    try:
        assert ok(build(lab, first.id))["state"] == "building"
        refused = error(build(lab, second.id), 409)
        assert refused["code"] == "neurons_building"
        assert first.id in refused["message"] and "step 4" in refused["message"]
        # The same request again answers with the build in progress.
        assert ok(build(lab, first.id))["state"] == "building"
        assert status(lab, second.id)["state"] == "none"
    finally:
        release.set()
    assert wait_for(lambda: status(lab, first.id)["state"] == "ready")
    assert build_and_wait(lab, second.id)["state"] == "ready"


def _hold_the_announcement(lab, monkeypatch, step: int, seconds: float) -> threading.Event:
    """Keep the worker of `step` alive after its index is saved, at its announcement,
    for `seconds`; returns the event set once the index is saved."""
    bus = lab.app.state.bus
    announce, saved = bus.publish, threading.Event()

    def held(event):
        if event.get("type") == "neurons.ready" and event.get("step") == step:
            saved.set()
            time.sleep(seconds)
        return announce(event)

    monkeypatch.setattr(bus, "publish", held)
    return saved


def test_a_build_asked_for_while_the_last_one_only_has_its_announcement_left_waits_for_it(lab, ctx_factory, monkeypatch):
    # A saved index shows as ready before its worker has gone (it still announces it).
    # Asking for another step in that moment waits for the worker; it is not refused
    # as "being built" by an index the lab already shows as ready.
    run = train_by_hand(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    saved = _hold_the_announcement(lab, monkeypatch, step=2, seconds=0.5)
    ok(build(lab, run.id, 2))
    assert saved.wait(60), "the index of step 2 was not saved"
    assert status(lab, run.id, 2)["state"] == "ready"
    assert ok(build(lab, run.id, 4))["state"] in {"building", "ready"}
    assert wait_for(lambda: status(lab, run.id, 4)["state"] == "ready")


def test_a_worker_that_does_not_finish_in_time_still_refuses_the_next_build(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    monkeypatch.setattr(neurons, "FINISHING_SECONDS", 0.05)
    saved = _hold_the_announcement(lab, monkeypatch, step=2, seconds=1.0)
    ok(build(lab, run.id, 2))
    assert saved.wait(60), "the index of step 2 was not saved"
    refused = error(build(lab, run.id, 4), 409)
    assert refused["code"] == "neurons_building" and "step 2" in refused["message"]
    assert wait_for(lambda: neurons._current is None)


def test_stopping_the_lab_stops_a_build_promptly(tmp_path, ctx_factory, monkeypatch):
    from conftest import Lab
    from fastapi.testclient import TestClient

    app = create_app(tmp_path / "data", allowed_hosts=TEST_HOSTS)
    monkeypatch.setattr(neurons, "PAUSE_SECONDS", 0.2)  # slow enough to be caught mid-build
    with TestClient(app) as client:
        lab = Lab(app=app, client=client, data_dir=tmp_path / "data")
        run = train_by_hand(lab, ctx_factory)
        ok(build(lab, run.id))
        wait_for(lambda: status(lab, run.id)["done"] > 0)
        started = time.monotonic()
    assert time.monotonic() - started < 2
    assert not neurons.building()
    assert not list((tmp_path / "data" / "runs" / run.id).glob("neurons/*.pt"))


def test_leftover_temporary_files_are_cleared_at_start(tmp_path):
    store = RunStore(tmp_path)
    run = store.create("gpt", {"steps": 1})
    folder = tmp_path / "runs" / run.id / "neurons"
    folder.mkdir()
    left = folder / ".step_4.pt.tmp"
    left.write_bytes(b"half")
    assert store.clear_temporary_files() == [left]


def test_an_index_from_another_version_is_not_built(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory)
    assert build_and_wait(lab, run.id)["state"] == "ready"
    monkeypatch.setattr(neurons, "INDEX_VERSION", neurons.INDEX_VERSION + 1)
    assert status(lab, run.id)["state"] == "none"
    assert error(neuron(lab, run.id, 0, 0), 404)["code"] == "neurons_not_built"


# Files that go


def test_deleting_the_run_removes_the_index(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory)
    assert build_and_wait(lab, run.id)["state"] == "ready"
    assert ok(delete_item(lab.client, "run", run.id))
    assert not (lab.data_dir / "runs" / run.id).exists()


def test_deleting_snapshots_or_rewinding_removes_the_indexes_of_steps_that_are_gone(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    store = RunStore(lab.data_dir)
    folder = lab.data_dir / "runs" / run.id / "neurons"
    for step in (2, 4):
        assert build_and_wait(lab, run.id, step)["state"] == "ready"
    assert sorted(path.name for path in folder.glob("*.pt")) == ["step_2.pt", "step_4.pt"]
    ok(delete_item(lab.client, "run-snapshots", run.id))
    assert [path.name for path in folder.glob("*.pt")] == ["step_4.pt"]
    # A rewind drops snapshots after the step it goes back to, and their indexes.
    store.snapshot_path(run.id, 6).parent.mkdir()
    store.snapshot_path(run.id, 6).write_bytes(b"x")
    (folder / "step_6.pt").write_bytes(b"x")
    store.rewind(run.id, 4)
    assert [path.name for path in folder.glob("*.pt")] == ["step_4.pt"]


# What cannot be built


def test_a_model_without_mlps_has_no_neurons(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, use_mlp=False)
    assert "mlp_width" not in load_adapter(lab.data_dir, run.id, 4).describe()
    refused = error(build(lab, run.id))
    assert refused["code"] == "ability_unavailable" and "MLP" in refused["message"]


def test_a_run_whose_dataset_is_gone_cannot_build(lab, ctx_factory):
    import shutil

    run = train_by_hand(lab, ctx_factory)
    load_adapter(lab.data_dir, run.id, None)  # kept in memory: the check is not the loader's
    shutil.rmtree(lab.data_dir / "datasets" / run.config["dataset_id"])
    refused = error(build(lab, run.id), 409)
    assert refused["code"] == "training_text_missing" and run.config["dataset_id"] in refused["message"]


def test_an_unknown_step_is_not_found(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory)
    assert error(build(lab, run.id, 3), 404)["code"] == "checkpoint_not_found"
    assert error(lab.client.get(f"/api/runs/{run.id}/neurons/status", params={"step": 3}), 404)


# The neurons active at one token


def active(lab, run_id: str, **body):
    return lab.client.post(f"/api/runs/{run_id}/neurons/active", json={"text": "To be, or not", "layer": 1, **body})


def test_the_most_active_neurons_at_a_token(built, trained_lab, trained_run):
    result = ok(active(trained_lab, trained_run["id"], position=4))
    adapter = load_adapter(trained_lab.data_dir, trained_run["id"], None)
    acts = adapter.mlp_activations(adapter.tokeniser.encode("To be, or not"))[1, 4]  # (M,)
    listed = result["neurons"]
    assert len(listed) == neurons.ACTIVE_SHOWN and result["built"] is True
    assert [n["neuron"] for n in listed] == acts.topk(neurons.ACTIVE_SHOWN).indices.tolist()
    assert listed[0]["activation"] == pytest.approx(float(acts.max()), abs=1e-4)
    rates = [n["firing_rate"] for n in listed]
    assert all(rate is not None and 0 <= rate <= 1 for rate in rates)
    assert result["position"] == 4 and len(result["tokens"]) == 13


def test_active_neurons_without_an_index_have_no_firing_rate(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory)
    ids = load_adapter(lab.data_dir, run.id, None).tokeniser.encode("To be")
    result = ok(active(lab, run.id, text=None, ids=ids, layer=0))
    assert result["built"] is False and all(n["firing_rate"] is None for n in result["neurons"])
    assert result["position"] == len(ids) - 1
    assert error(active(lab, run.id, layer=2))["code"] == "bad_neuron"
    assert error(active(lab, run.id, position=99))["code"] == "bad_position"


def test_a_scan_of_a_model_without_mlps_is_refused():
    with pytest.raises(LabError) as caught:
        neurons.scan(random_adapter(use_mlp=False), torch.zeros(2, 4, dtype=torch.long))
    assert caught.value.code == "ability_unavailable"


def test_bigger_models_read_fewer_and_shorter_windows(monkeypatch):
    monkeypatch.setattr(neurons, "MAX_WINDOWS", 2_000)
    medium = {"block_size": 256, "parameters": 8_430_000}  # Medium, 8,192 tokens
    assert neurons.window_cap(medium) == 2_000 and neurons.window_length(medium) == 256
    wide = {"block_size": 1024, "parameters": 40_000_000}
    assert neurons.window_length(wide) == neurons.PASSAGE_TOKENS
    assert neurons.window_cap(wide) == neurons.WORK_BUDGET // (256 * 40_000_000) < 2_000
    assert neurons.window_cap({"block_size": 1024, "parameters": 300_000_000}) == neurons.MIN_WINDOWS


def test_passages_shorter_than_the_context_are_said_to_be():
    fields = neurons._window_fields({"block_size": 256, "context": 512})
    assert (fields["window_tokens"], fields["context"]) == (256, 512)
    assert "512" in fields["window_note"] and "not read" in fields["window_note"]


def test_a_neuron_that_never_fired_has_no_examples(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory)
    assert build_and_wait(lab, run.id)["state"] == "ready"
    path = RunStore(lab.data_dir).neurons_path(run.id, 4)
    index = torch.load(path, weights_only=True)
    index["fires"][0, 7] = 0
    torch.save(index, path)
    result = ok(neuron(lab, run.id, 0, 7))
    assert result["never_fired"] is True and result["examples"] == [] and result["firing_rate"] == 0
    assert ok(neuron(lab, run.id, 0, 8))["never_fired"] is False
    listed = ok(lab.client.get(f"/api/runs/{run.id}/neurons/layer?layer=0"))
    assert listed["neurons"][7] == {"neuron": 7, "fires": 0, "firing_rate": 0.0}


def test_a_model_with_non_finite_weights_is_refused(lab, ctx_factory):
    from modellab.kinds import registry

    run = train_by_hand(lab, ctx_factory)
    path = RunStore(lab.data_dir).checkpoint_path(run.id, 4)
    saved = torch.load(path, weights_only=False)
    saved["model"]["blocks.0.mlp.fc.weight"][0, 0] = float("nan")
    torch.save(saved, path)
    registry.forget_adapters(run.id)
    refused = error(build(lab, run.id), 409)
    assert refused["code"] == "model_not_finite"


def test_a_build_can_be_stopped_while_its_text_is_prepared(lab, ctx_factory, monkeypatch):
    from modellab.datasets import encoded

    run = train_by_hand(lab, ctx_factory)  # trained by hand: its split is not encoded yet
    cancelled = threading.Event()

    def endless(job, tokeniser, pieces):  # the text arrives in pieces; its length is set already
        while not job.cancel.is_set():
            time.sleep(0.01)
        cancelled.set()
        raise encoded.EncodeStopped

    monkeypatch.setattr(encoded, "_encode_here", endless)
    assert ok(build(lab, run.id))["phase"] == "preparing"
    wait_for(lambda: status(lab, run.id)["total"] > 0)
    started = time.monotonic()
    neurons.stop_building(lab.data_dir)
    assert time.monotonic() - started < 1 and not neurons.building()
    assert cancelled.wait(2) and status(lab, run.id)["state"] == "none"


def held_build(lab, monkeypatch, run_id: str, step: int | None = None) -> threading.Event:
    """Start a build whose scan waits for the event returned before it reads anything."""
    release = threading.Event()
    real_scan = neurons.scan

    def held_scan(*args, **kwargs):
        release.wait(10)
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(neurons, "scan", held_scan)
    assert ok(build(lab, run_id, step))["state"] == "building"
    wait_for(lambda: status(lab, run_id, step)["phase"] == "scanning")
    return release


def failure_of(events: list[dict]) -> dict:
    wait_for(lambda: not neurons.building())
    failed = [e for e in events if e["type"] == "neurons.failed"]
    assert len(failed) == 1
    return failed[0]["error"]


def test_deleting_the_run_during_a_build_ends_it_as_gone(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory)
    events = record_events(lab.app.state.bus)
    release = held_build(lab, monkeypatch, run.id)
    ok(delete_item(lab.client, "run", run.id))
    release.set()
    assert failure_of(events)["code"] == "checkpoint_not_found"
    assert not (lab.data_dir / "runs" / run.id).exists()


def test_a_run_deleted_as_the_index_is_written_is_gone_not_a_failure(lab, ctx_factory, monkeypatch):
    # About the save noticing the deletion: a model read from its step file would refuse
    # at its next module call instead (the next test), so it is read into memory here.
    monkeypatch.setenv("MODELLAB_MAPPED_WEIGHTS", "0")
    run = train_by_hand(lab, ctx_factory)
    events = record_events(lab.app.state.bus)
    monkeypatch.setattr(neurons, "_step_exists", lambda store, job: True)  # noticed only by the save
    release = held_build(lab, monkeypatch, run.id)
    ok(delete_item(lab.client, "run", run.id))
    release.set()
    assert failure_of(events)["code"] == "checkpoint_not_found"


def test_a_mapped_model_whose_run_is_deleted_mid_scan_ends_the_build_as_gone(lab, ctx_factory, monkeypatch):
    """A model read from its step file refuses at its next module call once the file is
    deleted (its change time changed); the build says the step is gone, not that it
    failed. The scan's own between-batch look is turned off so the model's check is
    what sees it (in memory, as on Linux, the save sees it instead)."""
    run = train_by_hand(lab, ctx_factory)
    events = record_events(lab.app.state.bus)
    real_scan = neurons.scan

    def scan_without_looking(adapter, windows, *, on_batch, should_stop):
        return real_scan(adapter, windows, on_batch=on_batch, should_stop=lambda: False)

    monkeypatch.setattr(neurons, "scan", scan_without_looking)
    release = held_build(lab, monkeypatch, run.id)
    ok(delete_item(lab.client, "run", run.id))
    release.set()
    assert failure_of(events)["code"] == "checkpoint_not_found"


def test_deleting_the_snapshot_during_its_build_ends_it_as_gone(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    events = record_events(lab.app.state.bus)
    release = held_build(lab, monkeypatch, run.id, 2)
    ok(delete_item(lab.client, "run-snapshots", run.id))
    release.set()
    assert failure_of(events)["code"] == "checkpoint_not_found"
    assert not list((lab.data_dir / "runs" / run.id).glob("neurons/*.pt"))


def test_a_step_saved_again_during_its_build_is_not_indexed_from_the_old_weights(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory, steps=4, checkpoint_interval=4, snapshot_interval=2)
    events = record_events(lab.app.state.bus)
    release = held_build(lab, monkeypatch, run.id, 2)
    # As a rewind and a carried-on run would: the snapshot deleted, then saved again.
    path = RunStore(lab.data_dir).snapshot_path(run.id, 2)
    saved = path.read_bytes()
    path.unlink()
    replacement = path.with_name(".again.tmp")
    replacement.write_bytes(saved)
    replacement.replace(path)
    release.set()
    assert failure_of(events)["code"] == "checkpoint_not_found"
    assert not list((lab.data_dir / "runs" / run.id).glob("neurons/*.pt"))
    assert status(lab, run.id, 2)["error"] is None


def test_indexed_layer_matches_positive_activations_at_every_position(built, trained_lab, trained_run):
    rid = trained_run["id"]
    adapter = load_adapter(trained_lab.data_dir, rid, None)
    step = trained_run["checkpoints"][-1]
    saved = torch.load(RunStore(trained_lab.data_dir).neurons_path(rid, step), weights_only=True)
    windows = saved["window_ids"].long()
    expected = sum((adapter.mlp_activations_batch(chunk) > 0).sum((0, 2)) for chunk in windows.split(8))
    path = f"/api/runs/{rid}/neurons/layer"
    for layer in [0, 1]:
        listing = ok(trained_lab.client.get(path, params={"layer": layer, "step": step}))
        assert listing["run_id"] == rid and listing["layer"] == layer and listing["step"] == step
        assert listing["tokens"] == windows.numel()
        assert adapter.describe()["mlp_width"] == expected.shape[1]
        assert [row["neuron"] for row in listing["neurons"]] == list(range(expected.shape[1]))
        assert [row["fires"] for row in listing["neurons"]] == expected[layer].tolist()
        assert [row["firing_rate"] for row in listing["neurons"]] == pytest.approx([n / windows.numel() for n in expected[layer].tolist()])
    assert error(trained_lab.client.get(path, params={"layer": 2}))["code"] == "bad_neuron"


def test_stop_only_the_requested_run_step_and_preserve_completed_indices(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory, steps=4, snapshot_interval=2, checkpoint_interval=4)
    other = train_by_hand(lab, ctx_factory)
    def stop(rid, step):
        return ok(lab.client.post(f"/api/runs/{rid}/neurons/stop", json={"step": step}))
    assert build_and_wait(lab, run.id, 4)["state"] == "ready"
    events = record_events(lab.app.state.bus)
    release = held_build(lab, monkeypatch, run.id, 2)
    try:
        assert stop(run.id, None)["state"] == "ready"
        assert stop(other.id, None)["state"] == "none"
        assert status(lab, run.id, 2)["state"] == "building"
        assert stop(run.id, 2)["state"] == "stopping"
        assert status(lab, run.id, 2)["state"] == "stopping"
    finally:
        release.set()
    wait_for(lambda: status(lab, run.id, 2)["state"] == "none")
    wait_for(lambda: any(e["type"] == "neurons.stopped" and e["step"] == 2 for e in events))
    assert not any(task["kind"] == "neuron_index" for task in ok(lab.client.get("/api/tasks"))["tasks"])
    assert not any(e["type"] == "neurons.failed" for e in events)
    assert status(lab, run.id, 4)["state"] == "ready"
    assert stop(run.id, 2)["state"] == "none"
    assert error(lab.client.get(f"/api/runs/{run.id}/neurons/layer?layer=0&step=2"), 404)["code"] == "neurons_not_built"
    assert build_and_wait(lab, run.id, 2)["state"] == "ready"
    assert stop(run.id, 2)["state"] == "ready"


def test_stop_during_preparation_and_final_write(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory)
    entered, release = threading.Event(), threading.Event()
    real_source, real_save = neurons.token_source, torch.save
    def held_source(*args, **kwargs):
        entered.set()
        release.wait(5)
        return real_source(*args, **kwargs)
    def held_save(*args, **kwargs):
        result = real_save(*args, **kwargs)
        entered.set()
        release.wait(5)
        return result
    for owner, name, replacement in [(neurons, "token_source", held_source), (torch, "save", held_save)]:
        entered.clear()
        release.clear()
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, replacement)
            try:
                ok(build(lab, run.id))
                assert entered.wait(5)
                stopped = ok(lab.client.post(f"/api/runs/{run.id}/neurons/stop", json={"step": 4}))
                assert stopped["state"] == "stopping"
            finally:
                release.set()
            wait_for(lambda: not neurons.building())
        assert status(lab, run.id)["state"] == "none"
        assert not list(RunStore(lab.data_dir).neurons_path(run.id, 4).parent.glob("*"))


def test_stop_during_a_real_batch_excludes_another_store(lab, tmp_path, ctx_factory, monkeypatch):
    import shutil

    run = train_by_hand(lab, ctx_factory)
    # Same run and step names really exist in both stores.
    other = tmp_path / "separate-lab"
    shutil.copytree(lab.data_dir, other)
    first_batch, release = threading.Event(), threading.Event()
    forward = neurons._activations
    calls = []
    def pause_after_forward(*args):
        measured = forward(*args)
        calls.append(measured.shape[0])
        first_batch.set()
        release.wait(5)
        return measured
    monkeypatch.setattr(neurons, "_activations", pause_after_forward)
    try:
        ok(build(lab, run.id))
        assert first_batch.wait(5)
        assert neurons.stop(other, run.id, 4)["state"] == "none"
        assert status(lab, run.id, 4)["state"] == "building"
        assert ok(lab.client.post(f"/api/runs/{run.id}/neurons/stop", json={"step": 4}))["state"] == "stopping"
    finally:
        release.set()
    wait_for(lambda: not neurons.building())
    assert calls == [neurons.BATCH]
    assert status(lab, run.id, 4)["state"] == "none"


def test_can_stop_while_gathering_index_windows():
    checks = 0
    def stop():
        nonlocal checks
        checks += 1
        return checks == 3
    with pytest.raises(neurons.BuildStopped):
        neurons.sample_windows(torch.arange(256), block_size=8, cap=20, seed=0, should_stop=stop)
    assert checks == 3


def test_thread_start_failure_leaves_neuron_build_retryable(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory)
    original = threading.Thread.start

    def start_thread(thread):
        if thread.name.startswith("neurons-"):
            raise RuntimeError("worker unavailable")
        return original(thread)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", start_thread)
        try:
            reply = build(lab, run.id)
            assert error(reply, 503)["code"] == "neurons_start_failed"
            assert status(lab, run.id)["state"] == "none"
            neurons.stop_building(lab.data_dir)
        finally:
            # A failing regression must not strand a thread in subsequent tests.
            if neurons._current and not neurons._current.thread.ident:
                neurons._current = None
    assert build_and_wait(lab, run.id)["state"] == "ready"


def test_large_finite_activations_survive_index_storage_and_old_index_rebuild(lab, ctx_factory, monkeypatch):
    run = train_by_hand(lab, ctx_factory)
    checkpoint = RunStore(lab.data_dir).checkpoint_path(run.id, 4)
    weights = torch.load(checkpoint, weights_only=False)
    weights["model"]["blocks.0.mlp.fc.weight"][0].zero_()
    weights["model"]["blocks.0.mlp.fc.bias"][0] = 70000
    torch.save(weights, checkpoint)
    monkeypatch.setattr(neurons, "MAX_WINDOWS", 2)
    assert build_and_wait(lab, run.id)["state"] == "ready"
    path = RunStore(lab.data_dir).neurons_path(run.id, 4)
    saved = torch.load(path, weights_only=True)
    saved["rows"] = saved["rows"].half()
    saved["header"]["version"] = 2
    torch.save(saved, path)
    assert status(lab, run.id)["state"] == "none"
    assert build_and_wait(lab, run.id)["state"] == "ready"
    result = ok(neuron(lab, run.id, 0, 0))
    assert result["precision"] != "half"
    for example in result["examples"]:
        assert example["activations"] == [70000] * len(example["tokens"])
    assert result["firing_rate"] == 1


@pytest.mark.parametrize("normalise", [True, False])
def test_neuron_projection_keeps_only_tokens_of_each_sign(normalise):
    adapter = random_adapter(use_layer_norm=normalise)
    with torch.no_grad():
        adapter.model.head.weight.zero_()
        column = adapter.model.blocks[0].mlp.proj.weight[:, 0]
        if normalise:
            column = (column - column.mean()) * adapter.model.ln_f.weight
        adapter.model.head.weight[0].copy_(column)
        adapter.model.head.weight[1].copy_(-column)
    positive, negative = neurons._effects(adapter.neuron_readout(0), adapter.tokeniser, 0)
    assert [item["id"] for item in positive] == [0]
    assert [item["id"] for item in negative] == [1]
    assert positive[0]["logit"] == pytest.approx(float(column.detach().square().sum()), abs=1e-4)


def test_projection_note_matches_the_selected_layer_and_switches(lab, ctx_factory, monkeypatch):
    monkeypatch.setattr(neurons, "MAX_WINDOWS", 2)
    run = train_by_hand(lab, ctx_factory, use_residual=False, use_layer_norm=False)
    assert build_and_wait(lab, run.id)["state"] == "ready"
    early = ok(neuron(lab, run.id, 0, 0))["effect_note"]
    assert "raw output column" in early and "no direct additive path" in early
    last = ok(neuron(lab, run.id, 1, 0))["effect_note"]
    assert "raw output column" in last and "earlier block" not in last


def test_failure_is_scoped_to_the_checkpoint_and_closing_app(lab, ctx_factory, monkeypatch):
    from modellab.events import EventBus

    run = train_by_hand(lab, ctx_factory)

    def failed(*args, **kwargs):
        raise LabError("read_failed", "The sample could not be read.")

    monkeypatch.setattr(neurons, "scan", failed)
    assert build_and_wait(lab, run.id)["error"]["code"] == "read_failed"
    other_bus = EventBus()
    neurons.stop_building(lab.data_dir, bus=other_bus)
    assert neurons.status(lab.data_dir, run.id, 4, bus=other_bus)["error"] is None
    assert status(lab, run.id)["error"]["code"] == "read_failed"
    neurons.stop_building(lab.data_dir, bus=lab.app.state.bus)
    assert status(lab, run.id)["error"] is None
    assert build_and_wait(lab, run.id)["error"]["code"] == "read_failed"
    saved = RunStore(lab.data_dir).checkpoint_path(run.id, 4)
    replacement = saved.with_suffix(".new")
    replacement.write_bytes(saved.read_bytes())
    replacement.replace(saved)
    assert status(lab, run.id)["error"] is None


def test_reset_refuses_a_worker_waiting_to_record_its_failure(lab, ctx_factory, monkeypatch):
    from test_reset_data import preview, reset
    from modellab import reset_data, storage

    run = train_by_hand(lab, ctx_factory)
    events = record_events(lab.app.state.bus)
    in_scan, fail_scan, checking_weights = threading.Event(), threading.Event(), threading.Event()

    def failed_scan(*args, **kwargs):
        in_scan.set()
        assert fail_scan.wait(5)
        raise LabError("read_failed", "The sample could not be read.")

    monkeypatch.setattr(neurons, "scan", failed_scan)
    ok(build(lab, run.id))
    original_idle, transfer = reset_data._assert_idle, storage.transfer_lock

    def check_idle(state):
        # Reset holds the storage lock from here until it has checked the task board.
        fail_scan.set()
        assert checking_weights.wait(5)
        original_idle(state)

    class BoundedTransferLock:
        def __enter__(self):
            if threading.current_thread() is worker:
                checking_weights.set()
                # Let the identity read unwind if reset and the worker deadlock.
                if not transfer.acquire(timeout=3):
                    raise TimeoutError("Reset blocked the failing neuron worker")
            else:
                transfer.acquire()

        def __exit__(self, *exc):
            transfer.release()

    try:
        assert in_scan.wait(5)
        worker = neurons._current.thread
        plan = preview(lab)
        with monkeypatch.context() as patch:
            patch.setattr(reset_data, "_assert_idle", check_idle)
            patch.setattr(storage, "transfer_lock", BoundedTransferLock())
            assert error(reset(lab, plan), 409)["code"] == "reset_busy"
            reported = failure_of(events)
            assert reported["code"] == "read_failed"
    finally:
        fail_scan.set()
    assert status(lab, run.id)["error"] == reported


def test_status_check_preserves_a_newer_failure_during_its_identity_read(lab, ctx_factory, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    run = train_by_hand(lab, ctx_factory)
    failures = iter(["first_failure", "retry_failure"])

    def failed_scan(*args, **kwargs):
        raise LabError(next(failures), "The sample could not be read.")

    monkeypatch.setattr(neurons, "scan", failed_scan)
    assert build_and_wait(lab, run.id)["error"]["code"] == "first_failure"
    saved = RunStore(lab.data_dir).checkpoint_path(run.id, 4)

    def replace_weights():
        replacement = saved.with_suffix(".new")
        replacement.write_bytes(saved.read_bytes())
        replacement.replace(saved)

    replace_weights()  # the status read will see that the first failure is stale

    checking_weights, release = threading.Event(), threading.Event()
    original_identity = neurons._file_identity

    def check_weights(*args):
        identity = original_identity(*args)
        if not checking_weights.is_set():  # pause only the first (status) read
            checking_weights.set()
            assert release.wait(5), "A status read blocked the retry"
        return identity

    monkeypatch.setattr(neurons, "_file_identity", check_weights)
    with ThreadPoolExecutor(max_workers=1) as pool:
        old_status = pool.submit(neurons.status, lab.data_dir, run.id, 4)
        try:
            assert checking_weights.wait(5)
            replace_weights()  # the retry belongs to later weights than that status read
            assert build_and_wait(lab, run.id)["error"]["code"] == "retry_failure"
        finally:
            release.set()
        assert old_status.result(timeout=5)["error"] is None
    assert status(lab, run.id)["error"]["code"] == "retry_failure"
