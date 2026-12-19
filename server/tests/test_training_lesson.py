"""Admission, actual saved weights and continuation of the guided training lesson."""

import json
import threading

import pytest
import torch
from test_data_locations import location
from test_generate_api import chat, ok_stream
from test_queue import gate, post as start_gated_run
from test_runs_api import start, wait_for_status
from test_storage_runs import archive, inspect, transfer

from conftest import TINY_RUN_CONFIG
from modellab.kinds import registry
from modellab.lab import open_lab
from modellab.model.gpt import GPT
from modellab.training import loop
from modellab.training.worker import NewRun, QUEUE_LIMIT, check_can_train

LESSON = "/api/training-lesson/runs"


def fitted_inputs(lab, title="Window text"):
    """Fit a real tokeniser on authored local text with enough tokens in both splits."""
    text = "".join(f"Window {i}: two red foxes and a blue heron.\n" for i in range(45))
    dataset = lab.client.post("/api/datasets", json={
        "name": title, "sources": [{"type": "text", "title": title, "text": text}],
    }).json()
    assert dataset["status"] == "ready", dataset
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    assert tokeniser["status"] == "ready", tokeniser
    return {"dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]}


def launch(lab, inputs):
    response = lab.client.post(LESSON, json=inputs)
    assert response.status_code == 200, response.json()
    return response.json()


def settle(lab, run, status="finished"):
    run = wait_for_status(lab.client, run["id"], "finished", "stopped", "failed")
    assert run["status"] == status, run
    return run


def metrics(lab, run_id):
    return lab.client.get(f"/api/runs/{run_id}/metrics").json()


def saved_weights(lab, run_id, step):
    store = lab.app.state.worker.store
    with store.open_step(store.get(run_id), step, full_checkpoint=True) as selected, selected.for_kind() as path:
        return loop.read_checkpoint(path)


def assert_tensors_equal(left, right):
    assert left.keys() == right.keys()
    for name in left:
        assert torch.equal(left[name], right[name]), name


def test_lesson_requires_its_tokeniser_and_only_accepts_two_ids(lab):
    inputs = fitted_inputs(lab)
    other = fitted_inputs(lab, "Another saved dataset")
    wrong_pair = lab.client.post(LESSON, json={**inputs, "tokeniser_id": other["tokeniser_id"]})
    assert wrong_pair.status_code == 409 and wrong_pair.json()["error"]["code"] == "tokeniser_dataset_mismatch"
    for invalid in ({**inputs, "steps": 3}, {**inputs, "tokeniser_id": 42}, {"dataset_id": inputs["dataset_id"]}):
        assert lab.client.post(LESSON, json=invalid).status_code == 422
    assert lab.client.get("/api/runs").json() == []


@pytest.mark.parametrize(("collection", "id_key", "code"), [
    ("datasets", "dataset_id", "dataset_not_ready"),
    ("tokenisers", "tokeniser_id", "tokeniser_not_ready"),
])
def test_lesson_refuses_unready_inputs(lab, collection, id_key, code):
    inputs = fitted_inputs(lab)
    manifest = lab.data_dir / collection / inputs[id_key] / "info.json"
    info = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**info, "status": "failed"}))
    response = lab.client.post(LESSON, json=inputs)
    assert response.status_code == 409 and response.json()["error"]["code"] == code, response.json()
    assert lab.client.get("/api/runs").json() == []


def test_lesson_uses_the_regular_queue_and_does_not_overfill_it(lab, gate):
    inputs = fitted_inputs(lab)
    active = start_gated_run(lab.client).json()
    lesson = launch(lab, inputs)
    assert (lesson["status"], lesson["queue_position"]) == ("queued", 1)
    waiting = [start_gated_run(lab.client).json()["id"] for _ in range(QUEUE_LIMIT - 1)]
    response = lab.client.post(LESSON, json=inputs)
    assert response.status_code == 409 and response.json()["error"]["code"] == "queue_full", response.json()
    assert len(lab.client.get("/api/runs").json()) == QUEUE_LIMIT + 1
    for run_id in [lesson["id"], *waiting]:
        assert lab.client.post(f"/api/runs/{run_id}/stop").json()["status"] == "stopped"
    gate.open(active["id"])


def test_only_lesson_admission_can_mark_a_run(lab):
    inputs = fitted_inputs(lab)
    config = {**TINY_RUN_CONFIG, **inputs, "steps": 2, "batch_size": 4, "eval_interval": 2,
              "checkpoint_interval": 2, "ordinary_extension": "accepted"}
    forged = lab.client.post("/api/runs", json={"kind": "gpt", "config": {**config, "training_lesson": 1}})
    assert forged.status_code == 422 and forged.json()["error"]["code"] == "bad_config", forged.json()
    catalogue = lab.client.get("/api/experiments/catalogue").json()
    forged_pair = lab.client.post("/api/experiments", json={
        **inputs, "catalogue_id": next(item["id"] for item in catalogue if not item["needs"]),
        "overrides": {"training_lesson": 1},
    })
    assert forged_pair.status_code in {400, 422} and forged_pair.json()["error"]["code"] == "bad_config"
    assert lab.client.get("/api/runs").json() == []
    assert lab.client.get("/api/experiments").json() == []
    ordinary = settle(lab, start(lab, {**config, "trained_on": {"training_lesson": 1}}))
    assert ordinary["config"]["ordinary_extension"] == "accepted"
    assert "training_lesson" not in ordinary["config"]["trained_on"]
    assert ordinary["checkpoints"] == [2]
    assert [row["step"] for row in metrics(lab, ordinary["id"])["evals"]] == [2]
    assert "lesson_evaluation" not in saved_weights(lab, ordinary["id"], 2)
    trainer = open_lab(lab.data_dir).trainer(ordinary["id"], step=0)
    assert trainer.optimiser.state == {}
    trainer.train_ids.close()


@pytest.mark.parametrize("action", ["continue", "fresh"])
def test_historical_ordinary_run_with_same_custom_setting_stays_ordinary(lab, monkeypatch, action):
    config = {**TINY_RUN_CONFIG, **fitted_inputs(lab), "steps": 2, "batch_size": 4,
              "eval_interval": 2, "checkpoint_interval": 2}
    store = lab.app.state.worker.store
    append = store.append_metric
    first_update, release = threading.Event(), threading.Event()

    def hold_first_update(run_id, row):
        append(run_id, row)
        if row["type"] == "run.step" and row["step"] == 1:
            first_update.set()
            assert release.wait(10)

    monkeypatch.setattr(store, "append_metric", hold_first_update)
    run = start(lab, config)
    run_id = run["id"]
    try:
        assert first_update.wait(10)
        assert lab.client.post(f"/api/runs/{run_id}/stop").status_code == 200
    finally:
        release.set()
    assert settle(lab, run, "stopped")["checkpoints"] == [1]
    checkpoint = saved_weights(lab, run_id, 1)
    assert "cpu_rng" not in checkpoint and "lesson_evaluation" not in checkpoint

    # Earlier ordinary admission persisted arbitrary settings in both copies
    # of the config. Recreate such a stopped run with actual ordinary weights.
    manifest = store.root / run_id / "config.json"
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    recorded["config"]["training_lesson"] = 1
    manifest.write_text(json.dumps(recorded), encoding="utf-8")
    checkpoint["config"]["training_lesson"] = 1
    torch.save(checkpoint, store.checkpoint_path(run_id, 1))

    if action == "fresh":
        trainer = open_lab(lab.data_dir).trainer(run_id, step=0)
        assert trainer.step == 0 and trainer.optimiser.state == {}
        trainer.train_ids.close()
    else:
        continued = lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1})
        assert continued.status_code == 200, continued.json()
        assert settle(lab, run)["checkpoints"] == [1, 2]
        assert [row["step"] for row in metrics(lab, run_id)["evals"]] == [2]
    kind = registry.get("gpt")
    assert kind.disk_estimate(recorded["config"], checkpoint["config"]["vocab_size"])["checkpoints"] == 1


def test_saved_lesson_measures_initial_weights_and_two_later_updates(lab, monkeypatch):
    inputs = fitted_inputs(lab)
    store = lab.app.state.worker.store
    append = store.append_metric

    def check_publication(run_id, row):
        if row["type"] == "run.eval":
            checkpoint = saved_weights(lab, run_id, row["step"])
            assert checkpoint["lesson_evaluation"]["sample"] == row["sample"]
        return append(run_id, row)

    monkeypatch.setattr(store, "append_metric", check_publication)
    run = settle(lab, launch(lab, inputs))
    run_id, config = run["id"], run["config"]
    assert {key: config[key] for key in ("training_lesson", "n_layer", "n_head", "n_embd", "block_size",
                                        "batch_size", "steps", "warmup_steps", "device", "eval_interval",
                                        "checkpoint_interval", "snapshot_interval", "seed", "sample_prompt")} == {
        "training_lesson": 1, "n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 64, "batch_size": 4,
        "steps": 24, "warmup_steps": 4, "device": "cpu", "eval_interval": 12, "checkpoint_interval": 12,
        "snapshot_interval": 0, "seed": 0, "sample_prompt": "\n",
    }
    assert run["checkpoints"] == [0, 12, 24] and run["snapshots"] == []
    assert config["trained_on"]["training_lesson"] == 1
    measured = metrics(lab, run_id)
    assert [row["step"] for row in measured["steps"]] == list(range(1, 25))
    assert [row["step"] for row in measured["evals"]] == [0, 12, 24]
    initial = saved_weights(lab, run_id, 0)
    vocab_size = initial["config"]["vocab_size"]
    with loop.GLOBAL_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        fresh = GPT(loop.model_config(config, vocab_size))
        assert torch.equal(initial["cpu_rng"], torch.get_rng_state())
    assert_tensors_equal(initial["model"], fresh.state_dict())
    assert initial["optimiser"]["state"] == {}
    assert torch.equal(initial["batch_rng"], torch.Generator().manual_seed(config["seed"]).get_state())
    estimate = registry.get("gpt").disk_estimate(config, vocab_size)
    assert estimate["checkpoints"] == 3 and estimate["snapshots"] == 0
    assert estimate["checkpoint_bytes"] > registry.get("gpt").disk_estimate(
        {key: value for key, value in config.items() if key != "training_lesson"}, vocab_size,
    )["checkpoint_bytes"]

    for row in measured["evals"]:
        saved = saved_weights(lab, run_id, row["step"])
        observation = saved["lesson_evaluation"]
        assert saved["input_evidence"] == config["input_evidence"]
        assert saved["config"]["trained_on"]["training_lesson"] == 1
        assert observation["version"] == 1
        for field in ("step", "train_loss", "val_loss", "sample", "sample_settings"):
            assert observation[field] == row[field]
        assert observation["sample_settings"] == {"prompt": "\n", "device": "cpu", "max_new_tokens": 200,
                                                   "temperature": 0.8, "seed": 0, "top_k": None, "use_cache": True}
        assert observation["recipe"] == {
            "evaluator_version": 1, "window_selection": "uniform_random_windows_with_replacement",
            "split_ids_sha256": {name: record["ids_sha256"] for name, record in config["input_evidence"]["splits"].items()},
            "seed": 1, "batches": 20, "batch_size": 4, "block_size": 64, "units": "nats_per_token",
        }
    assert any(not torch.equal(initial["model"][name], value) for name, value in saved["model"].items())


@pytest.mark.parametrize("missing_eval", [False, True])
def test_continue_uses_step_zero_without_measuring_it_again(lab, monkeypatch, missing_eval):
    inputs = fitted_inputs(lab)
    store = lab.app.state.worker.store
    append, evaluate, training_step = store.append_metric, loop.evaluate, loop.training_step
    paused_at_zero, release = threading.Event(), threading.Event()
    observations, first_updates = [], []

    def measure(ctx, model, step):
        if step != 0:
            return evaluate(ctx, model, step)
        initial_state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        measured = evaluate(ctx, model, step)
        assert model.training and all(module.training for module in model.modules())
        assert all(parameter.grad is None for parameter in model.parameters())
        assert torch.equal(rng, torch.get_rng_state())
        assert_tensors_equal(initial_state, model.state_dict())
        observations.append(measured)
        return measured

    def record_first_update(model, optimiser, batch, targets, *args):
        first = not optimiser.state
        result = training_step(model, optimiser, batch, targets, *args)
        if first:
            weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
            first_updates.append((batch.clone(), targets.clone(), weights))
        return result

    monkeypatch.setattr(loop, "evaluate", measure)
    monkeypatch.setattr(loop, "training_step", record_first_update)
    control = settle(lab, launch(lab, inputs))

    def interrupt_initial_publication(run_id, row):
        if row["type"] == "run.eval" and row["step"] == 0:
            if missing_eval:
                with (store.root / run_id / "metrics.jsonl").open("a") as stream:
                    stream.write('{"type":"run.eval","step":')
                raise OSError("Evaluation row publication interrupted")
            append(run_id, row)
            paused_at_zero.set()
            assert release.wait(10)
            return
        return append(run_id, row)

    with monkeypatch.context() as interruption:
        interruption.setattr(store, "append_metric", interrupt_initial_publication)
        run = launch(lab, inputs)
        try:
            if not missing_eval:
                assert paused_at_zero.wait(10)
                assert lab.client.post(f"/api/runs/{run['id']}/stop").status_code == 200
        finally:
            release.set()
        stopped = settle(lab, run, "failed" if missing_eval else "stopped")

    assert stopped["checkpoints"] == [0] and stopped["step"] == 0
    checkpoint = store.checkpoint_path(run["id"], 0)
    initial_version = loop.step_file_version(checkpoint.stat())
    assert [row["step"] for row in metrics(lab, run["id"])["evals"]] == ([] if missing_eval else [0])
    continued = lab.client.post(f"/api/runs/{run['id']}/continue", json={"step": 0})
    assert continued.status_code == 200, continued.json()
    completed = settle(lab, run)
    assert completed["checkpoints"] == [0, 12, 24]
    assert loop.step_file_version(checkpoint.stat()) == initial_version
    resumed_evals = metrics(lab, run["id"])["evals"]
    assert [row["step"] for row in resumed_evals] == [0, 12, 24]
    assert resumed_evals[0] == observations[-1] and len(observations) == 2
    assert len(first_updates) == 2
    for index in (0, 1):
        assert torch.equal(first_updates[0][index], first_updates[1][index])
    assert_tensors_equal(first_updates[0][2], first_updates[1][2])
    assert_tensors_equal(saved_weights(lab, control["id"], 24)["model"], saved_weights(lab, run["id"], 24)["model"])


def test_failed_initial_write_leaves_no_saved_frame_or_evaluation(lab, monkeypatch):
    inputs = fitted_inputs(lab)

    def fail_while_writing(checkpoint, target):
        assert checkpoint["step"] == 0
        target.write_bytes(b"unfinished weights")
        raise OSError("Checkpoint write interrupted")

    monkeypatch.setattr(loop, "_save_tensors", fail_while_writing)
    run = settle(lab, launch(lab, inputs), "failed")
    path = lab.app.state.worker.store.checkpoint_path(run["id"], 0)
    assert run["checkpoints"] == [] and not list(path.parent.iterdir())
    assert metrics(lab, run["id"]) == {"steps": [], "evals": [], "saved": {"checkpoints": [], "snapshots": []}}


def test_pausing_and_stopping_before_the_initial_measurement_leaves_no_frame(lab, monkeypatch):
    inputs = fitted_inputs(lab)
    worker = lab.app.state.worker
    entered, release = threading.Event(), threading.Event()
    wait_if_paused = worker._wait_if_paused

    def before_pause():
        entered.set()
        assert release.wait(10)
        wait_if_paused()

    with monkeypatch.context() as hold:
        hold.setattr(worker, "_wait_if_paused", before_pause)
        run = launch(lab, inputs)
        point = f"/api/runs/{run['id']}"
        try:
            assert entered.wait(10)
            paused = lab.client.post(f"{point}/pause").json()
            assert paused["status"] == "paused" and paused["checkpoints"] == []
            assert lab.client.post(f"{point}/stop").status_code == 200
        finally:
            release.set()
        assert settle(lab, run, "stopped")["checkpoints"] == []
    assert metrics(lab, run["id"]) == {"steps": [], "evals": [], "saved": {"checkpoints": [], "snapshots": []}}
    assert lab.client.post(f"{point}/continue").status_code == 200
    assert settle(lab, run)["checkpoints"] == [0, 12, 24]


def test_a_stop_between_intervals_saves_its_own_measurement(lab, monkeypatch):
    inputs = fitted_inputs(lab)
    store = lab.app.state.worker.store
    append = store.append_metric
    at_three, release = threading.Event(), threading.Event()

    def hold_third_step(run_id, row):
        append(run_id, row)
        if row["type"] == "run.step" and row["step"] == 3:
            at_three.set()
            assert release.wait(10)

    monkeypatch.setattr(store, "append_metric", hold_third_step)
    run = launch(lab, inputs)
    try:
        assert at_three.wait(10)
        assert lab.client.post(f"/api/runs/{run['id']}/stop").status_code == 200
    finally:
        release.set()
    assert settle(lab, run, "stopped")["checkpoints"] == [0, 3]
    recorded = saved_weights(lab, run["id"], 3)["lesson_evaluation"]
    rows = metrics(lab, run["id"])["evals"]
    assert [row["step"] for row in rows] == [0, 3]
    assert recorded["step"] == 3 and recorded["val_loss"] == rows[1]["val_loss"]


def test_step_zero_is_available_to_one_step_explore_and_archive(lab, archive):
    run = settle(lab, launch(lab, fitted_inputs(lab)))
    point = f"/api/runs/{run['id']}"
    fresh = lab.client.post(f"{point}/one-step", json={})
    saved = lab.client.post(f"{point}/one-step", json={"step": 0})
    assert fresh.status_code == saved.status_code == 200, (fresh.json(), saved.json())
    assert fresh.json()["from_step"] is None and saved.json()["from_step"] == 0
    expected = inspect(lab, run["id"], 0)
    latest = inspect(lab, run["id"], None)
    assert expected.status_code == latest.status_code == 200
    assert expected.json()["odds"] != latest.json()["odds"]
    reply = ok_stream(chat(lab, run, [{"role": "you", "text": "Two red foxes"}], step=0,
                           max_new_tokens=1, inspect_reply=True))
    assert reply[0]["generation"]["step"] == 0
    store = lab.app.state.worker.store
    first = store.checkpoint_path(run["id"], 0)
    original = first.read_bytes()
    transfer(lab, run["id"], "archive")
    assert not first.exists()
    assert (archive / "runs" / run["id"] / "checkpoints" / "step_0.pt").read_bytes() == original
    registry.forget_adapters(run["id"])
    assert inspect(lab, run["id"], 0).json()["odds"] == expected.json()["odds"]
    transfer(lab, run["id"], "restore")
    assert first.read_bytes() == original


def test_lab_and_snippets_distinguish_saved_zero_from_fresh_weights(lab, capsys):
    run = settle(lab, launch(lab, fitted_inputs(lab)))
    run_id = run["id"]
    payload = saved_weights(lab, run_id, 0)
    paper_lab = open_lab(lab.data_dir)
    initial = paper_lab.trainer(run_id, step=None)
    ordinary_weight = initial.model.tok_emb.weight[1, 0].item()
    initial.train_ids.close()

    # Use a different saved value so a reconstruction from the seed cannot pass.
    payload["model"]["tok_emb.weight"][1, 0] += 0.25
    path = lab.app.state.worker.store.checkpoint_path(run_id, 0)
    torch.save(payload, path)
    recorded_weight = payload["model"]["tok_emb.weight"][1, 0].item()
    restored = paper_lab.trainer(run_id, step=0)
    assert restored.model.tok_emb.weight[1, 0].item() == recorded_weight
    assert restored.optimiser.state == {}
    restored.train_ids.close()
    assert paper_lab.load(run_id, step=0).step == 0

    for step, expected in ((0, recorded_weight), (None, ordinary_weight)):
        body = {"run_id": run_id, "step": step, "weight": {"parameter": "tok_emb.weight", "index": [1, 0]}}
        result = lab.client.post("/api/snippets/one_step", json=body)
        assert result.status_code == 200, result.json()
        namespace = {}
        exec(result.json()["code"], namespace)
        namespace["trainer"].train_ids.close()
        output = capsys.readouterr().out
        assert f"weight: ({round(expected, 6)}, " in output


def test_step_zero_uses_the_selected_named_storage_path(lab, tmp_path, monkeypatch):
    inputs = fitted_inputs(lab)
    drive = tmp_path / "weights"
    location_id = location(lab, drive)
    worker = lab.app.state.worker
    create = worker.create_runs

    def place_runs(runs):
        # The public lesson only takes two IDs. Exercise the worker with the
        # same admitted settings and a selected storage location at its boundary.
        [run] = runs
        config = {**run.config, "checkpoint_location_id": location_id, "token_location_id": location_id}
        run.inputs.close()
        prepared = check_can_train(lab.data_dir, "gpt", config)
        return create([NewRun("gpt", config, prepared)])

    monkeypatch.setattr(worker, "create_runs", place_runs)
    run = settle(lab, launch(lab, inputs))
    assert run["config"]["checkpoint_location_id"] == location_id
    assert not worker.store.checkpoint_path(run["id"], 0).exists()
    [initial] = drive.rglob("step_0.pt")
    assert loop.read_checkpoint(initial)["lesson_evaluation"]["step"] == 0
    assert saved_weights(lab, run["id"], 0)["optimiser"]["state"] == {}
    assert inspect(lab, run["id"], 0).status_code == 200
