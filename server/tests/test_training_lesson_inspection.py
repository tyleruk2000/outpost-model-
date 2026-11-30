"""The guided comparison reads two exact, real saved lesson checkpoints."""

import json
import os
import shutil
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from conftest import running_lab
from modellab.chat.inspector import revision
from modellab.datasets import store as datasets
from modellab.kinds import gpt_kind
from modellab.kinds.registry import load_adapter
from modellab.model.gpt import GPT
from modellab.tokenisers.store import tokeniser_from_bytes
from modellab.training.loop import model_config
from modellab.training.runs import RunStore
from test_storage_runs import transfer
from test_training_lesson import launch, settle


@pytest.fixture(scope="module")
def saved_lesson(tmp_path_factory):
    directory = tmp_path_factory.mktemp("training-comparison")
    with running_lab(directory) as lab:
        title = "Private window text"
        text = "".join(f"Window {i}: two red foxes and a blue heron.\n" for i in range(45))
        dataset = lab.client.post("/api/datasets", json={
            "name": title, "private": True, "sources": [{"type": "text", "title": title, "text": text}],
        }).json()
        assert dataset["status"] == "ready", dataset
        tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
        assert tokeniser["status"] == "ready", tokeniser
        run = settle(lab, launch(lab, {"dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"]}))
    return directory, run


@pytest.fixture
def comparison(saved_lesson, tmp_path):
    directory, run = saved_lesson
    copy = tmp_path / "comparison"
    shutil.copytree(directory, copy)
    with running_lab(copy) as lab:
        yield lab, run["id"]


def compare(comparison, **fields):
    lab, run_id = comparison
    return lab.client.post(f"/api/runs/{run_id}/training-lesson", json={
        "earlier_step": 0, "later_step": 24, "text": "The red fox", "confirm_private": True, **fields,
    })


def checkpoint(comparison, step):
    lab, run_id = comparison
    return RunStore(lab.data_dir).checkpoint_path(run_id, step)


def load_checkpoint(comparison, step):
    return torch.load(checkpoint(comparison, step), map_location="cpu", weights_only=True)


def error(response, status, code):
    assert response.status_code == status, response.json()
    detail = response.json()["error"]
    assert detail["code"] == code, detail
    assert detail["hint"], detail


def windows_and_loss(model, ids, recipe):
    # Implement the recorded window rule independently of the trainer.
    generator = torch.Generator().manual_seed(recipe["seed"])
    width = recipe["block_size"]
    windows, losses = [], []
    for _ in range(recipe["batches"]):
        starts = torch.randint(len(ids) - width, (recipe["batch_size"],), generator=generator).tolist()
        windows.append(starts)
        x = torch.tensor([ids[i:i + width] for i in starts])
        y = torch.tensor([ids[i + 1:i + width + 1] for i in starts])
        _, loss = model(x, y)
        losses.append(loss.item())
    return windows, sum(losses) / len(losses)


def test_comparison_matches_independent_recomputation_of_saved_steps(comparison):
    lab, run_id = comparison
    earlier = load_checkpoint(comparison, 0)
    later = load_checkpoint(comparison, 24)
    tokeniser = tokeniser_from_bytes(earlier["tokeniser_bytes"])
    prompt = "🙂" + "Window: " * 10 + "🙂 heron"
    ids = tokeniser.encode(prompt)
    retained = ids[-64:]
    response = compare(comparison, text=prompt)
    assert response.status_code == 200, response.json()
    assert response.headers["Cache-Control"] == "no-store"
    result = response.json()
    evidence = earlier["input_evidence"]
    assert result["run_id"] == run_id
    assert result["inputs"] == {
        **{key: evidence[key] for key in ("dataset_id", "tokeniser_id", "tokeniser_sha256")},
        "split_ids_sha256": {split: record["ids_sha256"] for split, record in evidence["splits"].items()},
    }
    assert result["prompt"] == {
        "tokens": [{"id": i, "text": tokeniser.token_text(i)} for i in retained],
        "position": len(retained) - 1,
        "retained_length": len(retained),
        "original_length": len(ids),
        "dropped_prefix": len(ids) - len(retained),
        "unknown": [index for index, i in enumerate(retained) if i == tokeniser.unknown_id],
        "unknown_original": [index for index, i in enumerate(ids) if i == tokeniser.unknown_id],
    }

    recipe = earlier["lesson_evaluation"]["recipe"]
    assert result["loss_windows"] == {"matched": True, "reason": None, "recipe": recipe}
    dataset = datasets.get_dataset(lab.data_dir, evidence["dataset_id"])
    split_ids = {
        split: tokeniser.encode(datasets.read_source(datasets.split_source(lab.data_dir, dataset, split)))
        for split in ("train", "val")
    }

    odds, ranks, measured_weights, window_starts = {}, {}, {}, {}
    for side, saved in (("earlier", earlier), ("later", later)):
        step = saved["step"]
        actual = result[side]
        assert actual["step"] == step
        assert actual["revision"] == revision(load_adapter(lab.data_dir, run_id, step, "cpu"))
        observation = saved["lesson_evaluation"]
        assert actual["evaluation"] == {key: observation[key] for key in
                                       ("train_loss", "val_loss", "sample", "sample_settings")}
        model = GPT(model_config(saved["config"], saved["config"]["vocab_size"])).eval()
        model.load_state_dict(saved["model"])
        with torch.no_grad():
            logits, _ = model(torch.tensor([retained]))
            scores = logits[0, -1]
            odds[side] = scores.softmax(-1)
            leading = sorted(range(len(scores)), key=lambda i: (-odds[side][i], -scores[i], i))[:5]
            ranks[side] = {i: rank for rank, i in enumerate(leading, 1)}
            measured_weights[side] = model.tok_emb.weight[retained[-1], 0].item()
            for split, split_tokens in split_ids.items():
                starts, loss = windows_and_loss(model, split_tokens, recipe)
                assert actual["evaluation"][f"{split}_loss"] == pytest.approx(loss, abs=1e-7)
                window_starts[side, split] = starts

    assert window_starts["earlier", "train"] == window_starts["later", "train"]
    assert window_starts["earlier", "val"] == window_starts["later", "val"]
    assert result["earlier"]["revision"] != result["later"]["revision"]
    assert set(ranks["earlier"]) ^ set(ranks["later"])
    assert {row["id"] for row in result["candidates"]} == set(ranks["earlier"]) | set(ranks["later"])
    for row in result["candidates"]:
        i = row["id"]
        assert row["text"] == tokeniser.token_text(i)
        for side in ("earlier", "later"):
            assert row[f"{side}_rank"] == ranks[side].get(i)
            assert row[f"{side}_prob"] == pytest.approx(odds[side][i].item(), abs=1e-9)
            assert row[f"{side}_prob"] > 0
    assert result["weight"] == {
        "name": "tok_emb.weight", "row": retained[-1], "column": 0, **measured_weights,
        "delta": measured_weights["later"] - measured_weights["earlier"],
    }


def test_private_consent_is_checked_before_any_checkpoint_load(comparison, monkeypatch):
    def reject_load(*args, **kwargs):
        pytest.fail("Weights loaded without private consent")

    monkeypatch.setattr(torch, "load", reject_load)
    lab, run_id = comparison
    response = lab.client.post(f"/api/runs/{run_id}/training-lesson", json={
        "earlier_step": 0, "later_step": 24, "text": "The red fox",
    })
    error(response, 403, "private_training_data")
    assert "Private window text" in response.json()["error"]["message"]


@pytest.mark.parametrize("fields", [
    {"earlier_step": False}, {"earlier_step": "0"}, {"earlier_step": -1}, {"earlier_step": 24},
    {"later_step": 12.0}, {"later_step": 0}, {"confirm_private": "true"}, {"text": 1},
    {"text": "🙂" * 257}, {"text": ""}, {"extra": "unexpected"},
])
def test_invalid_requests_do_not_load_weights(comparison, monkeypatch, fields):
    def reject_load(*args, **kwargs):
        pytest.fail("Weights loaded for an invalid request")

    monkeypatch.setattr(torch, "load", reject_load)
    result = compare(comparison, **fields)
    assert result.status_code == 422, result.json()


def test_maximum_utf8_prompt_is_accepted(comparison):
    response = compare(comparison, text="🙂" * 256, later_step=12)
    assert response.status_code == 200, response.json()
    assert response.json()["prompt"]["original_length"] == 256
    assert response.json()["later"]["step"] == 12


@pytest.mark.parametrize("state", ["queued", "running", "paused"])
def test_unsettled_lesson_is_rejected_before_checkpoint_load(comparison, monkeypatch, state):
    lab, run_id = comparison
    RunStore(lab.data_dir).set_status(run_id, state)

    def reject_load(*args, **kwargs):
        pytest.fail("Weights loaded for an unsettled run")

    monkeypatch.setattr(torch, "load", reject_load)
    error(compare(comparison), 409, "lesson_run_unsettled")


def test_historical_ordinary_marker_is_not_a_lesson(comparison):
    path = checkpoint(comparison, 0).parent.parent / "config.json"
    manifest = json.loads(path.read_text())
    del manifest["config"]["trained_on"]["training_lesson"]
    path.write_text(json.dumps(manifest))
    error(compare(comparison), 409, "lesson_run_required")


def test_uses_frozen_inputs_even_when_catalogues_are_missing(comparison):
    lab, run_id = comparison
    manifest = RunStore(lab.data_dir).get(run_id, measure=False)
    for collection, field in (("datasets", "dataset_id"), ("tokenisers", "tokeniser_id")):
        (lab.data_dir / collection / manifest.config[field]).rename(lab.data_dir / f"offline-{collection}")
    result = compare(comparison)
    assert result.status_code == 200, result.json()
    assert result.json()["loss_windows"]["matched"]


@pytest.mark.parametrize("field", ["tokeniser", "inputs"])
def test_refuses_checkpoint_with_different_frozen_inputs(comparison, field):
    saved = load_checkpoint(comparison, 24)
    if field == "tokeniser":
        saved["tokeniser_bytes"] += b" "
    else:
        saved["input_evidence"]["splits"]["val"]["ids_sha256"] = "a" * 64
    torch.save(saved, checkpoint(comparison, 24))
    error(compare(comparison), 409, "input_evidence_mismatch")


@pytest.mark.parametrize("problem", [
    "missing", "different_step", "invalid_losses", "recipe_seed", "recipe_type", "recorded_seed", "sample",
])
def test_observations_are_reported_only_with_available_evidence(comparison, problem):
    saved = load_checkpoint(comparison, 24)
    observation = saved["lesson_evaluation"]
    if problem == "missing":
        del saved["lesson_evaluation"]
    elif problem == "different_step":
        observation["step"] = 12
    elif problem == "invalid_losses":
        observation.update(train_loss=True, val_loss=float("nan"))
    elif problem == "recipe_seed":
        observation["recipe"]["seed"] += 1
    elif problem == "recipe_type":
        observation["recipe"]["evaluator_version"] = True
    elif problem == "recorded_seed":
        saved["config"]["seed"] += 1
    else:
        observation["sample_settings"]["use_cache"] = 1
    torch.save(saved, checkpoint(comparison, 24))
    response = compare(comparison)
    assert response.status_code == 200, response.json()
    result = response.json()
    assert result["candidates"] and result["weight"]["name"] == "tok_emb.weight"
    later = result["later"]["evaluation"]
    if problem in {"missing", "different_step"}:
        assert all(value is None for value in later.values())
    if problem == "invalid_losses":
        assert later["train_loss"] is None and later["val_loss"] is None
        assert later["sample"] == observation["sample"]
    if problem == "sample":
        assert later["sample"] is None and later["sample_settings"] is None
        assert result["loss_windows"]["matched"]
    else:
        assert result["loss_windows"]["matched"] is False
        assert result["loss_windows"]["recipe"] is None and result["loss_windows"]["reason"]


def test_missing_and_unreadable_checkpoints_have_recovery_actions(comparison):
    path = checkpoint(comparison, 24)
    path.write_bytes(b"not a saved model")
    error(compare(comparison), 409, "checkpoint_unreadable")
    path.unlink()
    error(compare(comparison), 404, "checkpoint_not_found")


def test_offline_archive_has_a_recovery_action(comparison, tmp_path):
    lab, run_id = comparison
    archive = tmp_path / "archive"
    archive.mkdir()
    assert lab.client.put("/api/settings", json={"archive_dir": str(archive)}).status_code == 200
    transfer(lab, run_id, "archive")
    connected = compare(comparison)
    assert connected.status_code == 200, connected.json()
    archive.rename(tmp_path / "offline")
    error(compare(comparison), 409, "archive_not_connected")


@pytest.mark.parametrize(("target", "action", "during_load"), [
    (24, "replace", 1), (24, "remove", 1), (0, "replace", 1), (0, "touch", 1), (24, "replace", 2),
    (0, "replace", 2), (0, "remove", 2),
])
def test_detects_removal_or_change_at_each_checkpoint_read_boundary(comparison, monkeypatch, target, action, during_load):
    path = checkpoint(comparison, target)
    replacement = path.with_name("replacement.pt")
    shutil.copyfile(path, replacement)
    read = torch.load
    reads = 0

    def change_after_read(*args, **kwargs):
        nonlocal reads
        result = read(*args, **kwargs)
        reads += 1
        if reads == during_load:
            if action == "replace":
                replacement.replace(path)
            elif action == "remove":
                path.unlink()
            else:
                advanced = path.stat().st_mtime_ns + 1_000_000_000
                os.utime(path, ns=(advanced, advanced))
        return result

    monkeypatch.setattr(torch, "load", change_after_read)
    error(compare(comparison), 409, "checkpoint_changed")
    if target == 24:
        assert reads == during_load


def test_captures_both_versions_and_checks_open_descriptor_before_torch(comparison, monkeypatch):
    earlier = checkpoint(comparison, 0)
    replacement = earlier.with_name("replacement.pt")
    shutil.copyfile(earlier, replacement)
    open_step = RunStore.open_step
    selected = []

    def track_selection(self, run, step, **kwargs):
        selected.append(step)
        return open_step(self, run, step, **kwargs)

    read_checkpoint = gpt_kind.read_checkpoint

    def replace_before_open(path, **options):
        # Both steps have been selected, then the earlier step was selected
        # again for reading. Change the file before its descriptor is opened.
        assert selected == [0, 24, 0]
        replacement.replace(earlier)
        return read_checkpoint(path, **options)

    def reject_load(*args, **kwargs):
        pytest.fail("Torch opened tensors from a replacement file")

    monkeypatch.setattr(RunStore, "open_step", track_selection)
    monkeypatch.setattr(gpt_kind, "read_checkpoint", replace_before_open)
    monkeypatch.setattr(torch, "load", reject_load)
    error(compare(comparison), 409, "checkpoint_changed")


def test_checks_both_file_sizes_before_loading_weights(comparison, monkeypatch):
    with checkpoint(comparison, 24).open("r+b") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)

    def reject_load(*args, **kwargs):
        pytest.fail("Weights loaded before rejecting an oversized comparison")

    monkeypatch.setattr(torch, "load", reject_load)
    error(compare(comparison), 413, "checkpoint_too_large")


def test_rejects_weights_only_file_in_a_full_checkpoint_slot(comparison):
    saved = load_checkpoint(comparison, 24)
    del saved["optimiser"]
    del saved["batch_rng"]
    torch.save(saved, checkpoint(comparison, 24))
    error(compare(comparison), 409, "checkpoint_unreadable")


def test_keeps_one_model_at_a_time_and_limits_parallel_comparisons(comparison, monkeypatch):
    rebuild = gpt_kind._rebuild
    models = []
    first_loaded, proceed = threading.Event(), threading.Event()

    def measure_lifetime(*args, **kwargs):
        assert all(previous() is None for previous in models)
        adapter = rebuild(*args, **kwargs)
        models.append(weakref.ref(adapter.model))
        if len(models) == 1:
            first_loaded.set()
            assert proceed.wait(5)
        return adapter

    monkeypatch.setattr(gpt_kind, "_rebuild", measure_lifetime)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(compare, comparison)
        try:
            assert first_loaded.wait(5)
            error(compare(comparison), 409, "lesson_comparison_busy")
        finally:
            proceed.set()
        response = first.result(timeout=5)
    assert response.status_code == 200, response.json()
    assert len(models) == 2 and all(previous() is None for previous in models)
