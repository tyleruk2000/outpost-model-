"""Scratch encoders through the shared worker and the exact saved-step API."""

import time

import pytest
from test_queue import gate


def receive(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def authored(lab):
    return receive(lab.client.post("/api/embeddings/bundles/authored"))["bundle_id"]


def start(lab, bundle_id, **config):
    return receive(lab.client.post("/api/runs", json={
        "kind": "embedding", "config": {"pair_bundle_id": bundle_id, **config},
    }))


def settled(lab, run_id, wanted="finished"):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        run = receive(lab.client.get(f"/api/runs/{run_id}"))
        if run["status"] not in {"queued", "running", "paused"}:
            assert run["status"] == wanted, run
            return run
        time.sleep(0.025)
    pytest.fail(f"The run {run_id} did not settle")


def scratch(lab, run_id, action, **body):
    return lab.client.post(f"/api/runs/{run_id}/embedding/{action}", json=body)


def test_registers_encoder_and_estimates_from_actual_train_tokeniser(lab):
    kinds = {kind["id"]: kind for kind in receive(lab.client.get("/api/kinds"))}
    assert "embedding" in kinds
    kind = kinds["embedding"]
    assert kind["capabilities"] == ["embed"]
    assert kind["abilities"] == []
    assert {"pair_bundle_id", "steps", "batch_queries", "temperature", "dropout"} <= {
        f["name"] for f in kind["settings"]["fields"]
    }
    config = {"pair_bundle_id": authored(lab)}
    estimate = receive(lab.client.post("/api/kinds/embedding/estimate", json={"config": config}))
    assert estimate["device"] == "cpu"
    assert estimate["vocab_size"] == 51
    assert estimate["parameters"] == 16448
    assert estimate["data"] is None
    assert estimate["disk"]["checkpoints"] == 3
    assert estimate["disk"]["bytes_per_checkpoint"] > 0


def test_writes_exact_steps_and_separate_embedding_observations_without_gpt_inputs(lab):
    run = start(lab, authored(lab))
    run = settled(lab, run["id"])
    assert run["checkpoints"] == [0, 12, 24]
    assert run["last_val_loss"] is None
    assert "trained_on" not in run["config"]
    evidence = run["config"]["embedding_input_evidence"]
    assert evidence["eligible_training_queries"] == 3
    assert evidence["vocab_size"] == 51
    rows = receive(lab.client.get(f"/api/runs/{run['id']}/metrics"))
    assert rows["evals"] == []
    assert [row["step"] for row in rows["embedding_evals"]] == [0, 12, 24]
    rows = lab.app.state.worker.store.read_metrics(run["id"])
    assert not any(row["type"] == "run.eval" for row in rows)
    assert [row["step"] for row in rows if row["type"] == "run.embedding_eval"] == [0, 12, 24]
    for step in [0, 12, 24]:
        checkpoint = next(i for i, row in enumerate(rows) if row["type"] == "run.checkpoint" and row["step"] == step)
        evidence = next(i for i, row in enumerate(rows) if row["type"] == "run.embedding_eval" and row["step"] == step)
        assert checkpoint < evidence
    response = lab.client.get(f"/api/runs/{run['id']}/losses")
    assert receive(response, 400)["error"]["code"] == "ability_unavailable"


@pytest.mark.parametrize("extra", [
    {"dataset_id": "000000000000"}, {"tokeniser_id": "000000000000"},
    {"device": "mps"}, {"n_head": 4}, {"steps": True}, {"steps": 121},
    {"dropout": 0.3}, {"batch_queries": 5}, {"embedding_input_evidence": {}},
])
def test_invalid_encoder_settings_make_no_run(lab, extra):
    response = lab.client.post("/api/runs", json={
        "kind": "embedding", "config": {"pair_bundle_id": authored(lab), **extra},
    })
    assert receive(response, 422)["error"]["code"] == "bad_config"
    assert receive(lab.client.get("/api/runs")) == []


def test_exact_inspection_replay_and_rank_comparison(lab):
    run_id = start(lab, authored(lab), steps=2, checkpoint_interval=1)["id"]
    settled(lab, run_id)
    response = scratch(lab, run_id, "inspect", step=0, input={"kind": "text", "text": "pump💧"},
                       against={"kind": "text", "text": "prime"}, head=1, position=0, coordinate=3, pad_to=8)
    assert response.headers["cache-control"] == "no-store"
    inspected = receive(response)
    assert inspected["step"] == 0
    assert inspected["input"]["unknown_count"] == 1
    assert inspected["input"]["mask"] == [True] * 5 + [False] * 3
    assert inspected["input"]["trace"]["head_indices"] == [1]
    assert inspected["padding"]["within_tolerance"] is True
    assert inspected["observation"]["splits"]["train"]["examined_queries"] == 3
    assert "final" not in inspected["observation"]["splits"]
    assert inspected["similarity"]["cosine"] is not None
    replay = receive(scratch(lab, run_id, "next-update", step=0, alternate_temperature=0.7))
    assert replay["revision"] == inspected["revision"]
    assert replay["standard"]["trace"]["cosine"] == replay["alternate"]["trace"]["cosine"]
    assert replay["standard"]["loss"] != replay["alternate"]["loss"]
    assert receive(scratch(lab, run_id, "next-update", step=2), 409)["error"]["code"] == "embedding_no_next_update"
    compared = receive(scratch(lab, run_id, "evaluate", earlier_step=0, later_step=2,
                               query_id="replay-observations", top_k=1))
    assert compared["earlier"]["revision"] == inspected["revision"]
    assert compared["inventory_count"] > 1
    assert len(compared["later"]["rows"]) == 1
    assert compared["earlier"]["observation"]["step"] == 0
    assert compared["later"]["observation"]["step"] == 2
    assert receive(scratch(lab, run_id, "inspect", step=3, input={"kind": "text", "text": "pump"}),
                   404)["error"]["code"] == "checkpoint_not_found"


def test_application_lab_uses_its_existing_worker(lab):
    bundle_id = authored(lab)
    run_id = lab.app.state.lab.train_embedding(bundle_id, {"steps": 1})
    run = settled(lab, run_id)
    assert run["checkpoints"] == [0, 1]
    adapter = lab.app.state.lab.load_embedding(run_id, 0)
    assert adapter.embed("water").vectors.shape == (1, 32)
    assert adapter.embedding_table().shape == (51, 32)
    assert adapter.describe()["has_causal_mask"] is False
    forward = adapter.forward([1, 2], {"tok_emb", "pos_emb", "attn", "resid", "logits"})
    assert set(forward) == {"tok_emb", "pos_emb", "attn", "resid"}
    assert forward["attn"][0][0, 0, 1] > 0


def test_python_gpt_methods_refuse_encoder_before_opening_model_files(lab):
    from modellab.errors import LabError
    from modellab.lab import open_lab

    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    py_lab = open_lab(lab.data_dir)
    for action in (py_lab.load, py_lab.text, py_lab.trainer):
        with pytest.raises(LabError) as error:
            action(run_id)
        assert error.value.code == "not_a_gpt"


def test_bundle_is_required_for_replay_and_corpus_results_but_manual_embed_can_reopen(lab):
    from modellab.lab import open_lab

    bundle_id = authored(lab)
    run_id = start(lab, bundle_id, steps=1)["id"]
    settled(lab, run_id)
    path = lab.data_dir / "embedding_corpora" / "bundles" / f"{bundle_id}.jsonl"
    path.unlink()
    assert open_lab(lab.data_dir).load_embedding(run_id, 0).embed("prime").valid.tolist() == [True]
    manual = receive(scratch(lab, run_id, "inspect", step=0, input={"kind": "text", "text": "prime"}))
    assert manual["step"] == 0 and manual["observation"] is None
    for response in (
        scratch(lab, run_id, "inspect", step=0, input={"kind": "query", "id": "replay-observations"}),
        scratch(lab, run_id, "next-update", step=0),
        scratch(lab, run_id, "evaluate", earlier_step=0, later_step=1, query_id="replay-observations"),
    ):
        assert receive(response, 404)["error"]["code"] == "embedding_bundle_missing"


def _stop_after(lab, step):
    """Request the real worker's Stop exactly when it reports the first matching update."""
    worker = lab.app.state.worker
    requested = []

    def stop_at_boundary(row):
        if row["type"] == "run.step" and row["step"] == step and not requested:
            requested.append(row["run_id"])
            worker.stop(row["run_id"])

    lab.app.state.bus.listen(stop_at_boundary)


def _checkpoint(lab, run_id, step):
    return lab.app.state.worker.store.checkpoint_path(run_id, step)


def test_continue_keeps_exact_older_steps_and_replays_the_actual_next_batch(lab):
    _stop_after(lab, 1)
    run_id = start(lab, authored(lab), steps=3, dropout=0.15)["id"]
    assert settled(lab, run_id, "stopped")["checkpoints"] == [0, 1]
    previous = {n: _checkpoint(lab, run_id, n).read_bytes() for n in (0, 1)}
    replay = receive(scratch(lab, run_id, "next-update", step=1))
    receive(lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1}))
    assert settled(lab, run_id)["checkpoints"] == [0, 1, 3]
    metrics = receive(lab.client.get(f"/api/runs/{run_id}/metrics"))
    assert [s["step"] for s in metrics["steps"]] == [1, 2, 3]
    actual = metrics["steps"][1]
    for key in ("step", "loss", "input_tokens", "grad_norm"):
        assert actual[key] == replay["standard"][key]
    assert all(_checkpoint(lab, run_id, n).read_bytes() == data for n, data in previous.items())


@pytest.mark.parametrize("damage", ["cursor", "pad", "tokeniser", "bundle"])
def test_refused_resume_does_not_rewind_a_damaged_checkpoint(lab, damage):
    import torch

    _stop_after(lab, 1)
    run_id = start(lab, authored(lab), steps=3)["id"]
    settled(lab, run_id, "stopped")
    path = _checkpoint(lab, run_id, 1)
    payload = torch.load(path, weights_only=True)
    if damage == "cursor":
        payload["sampler"]["cursor"] += 1
    elif damage == "pad":
        payload["train_manifest"]["pad_id"] = 0
    elif damage == "tokeniser":
        payload["tokeniser"]["pad_id"] = 0
    else:
        payload["bundle_jsonl"] = b"corrupt\n"
    torch.save(payload, path)
    metrics = path.parent.parent / "metrics.jsonl"
    previous = metrics.read_bytes()
    error = receive(lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1}), 409)["error"]
    assert error["code"] == "embedding_unreadable"
    assert metrics.read_bytes() == previous
    assert settled(lab, run_id, "stopped")["checkpoints"] == [0, 1]


def test_continue_rechecks_file_just_before_rewind(lab, monkeypatch):
    _stop_after(lab, 1)
    run_id = start(lab, authored(lab), steps=3)["id"]
    settled(lab, run_id, "stopped")
    path = _checkpoint(lab, run_id, 1)
    worker = lab.app.state.worker
    original = worker._prepare_continuation

    def replace_after_validation(*args, **kwargs):
        prepared = original(*args, **kwargs)
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        return prepared

    monkeypatch.setattr(worker, "_prepare_continuation", replace_after_validation)
    previous = (path.parent.parent / "metrics.jsonl").read_bytes()
    refused = receive(lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1}), 409)
    assert refused["error"]["code"] == "checkpoint_changed"
    assert (path.parent.parent / "metrics.jsonl").read_bytes() == previous
    assert settled(lab, run_id, "stopped")["checkpoints"] == [0, 1]


def test_step_observation_is_read_from_its_file_and_can_be_unavailable(lab):
    import torch

    run_id = start(lab, authored(lab), steps=2, checkpoint_interval=1)["id"]
    settled(lab, run_id)
    path = _checkpoint(lab, run_id, 1)
    payload = torch.load(path, weights_only=True)
    payload.pop("embedding_evaluation")
    torch.save(payload, path)
    result = receive(scratch(lab, run_id, "evaluate", earlier_step=1, later_step=2, query_id="replay-observations"))
    assert result["earlier"]["observation"] is None
    assert result["later"]["observation"]["step"] == 2


def _private_authored(lab):
    import json

    from test_embedding_corpus import export, jsonl, post_jsonl, rows

    base = authored(lab)
    snapshot = rows(export(lab.client, base).content)
    header = {"type": "labels", "version": 1, "base_bundle_id": base, "corpus_id": snapshot[0]["corpus_id"]}
    labels = [record for record in snapshot[1:] if record["type"] in {"judgement", "query"}]
    receipt = receive(post_jsonl(lab.client, jsonl([header, *labels])))
    assert receipt["private"] is True, json.dumps(receipt)
    return receipt["bundle_id"]


def test_private_step_needs_acknowledgement_before_any_tensor_or_corpus_read(lab):
    run_id = start(lab, _private_authored(lab), steps=1)["id"]
    settled(lab, run_id)
    options = {"step": 0, "input": {"kind": "query", "id": "replay-observations"}}
    unconfirmed = scratch(lab, run_id, "inspect", **options)
    assert unconfirmed.headers["cache-control"] == "no-store"
    assert receive(unconfirmed, 409)["error"]["code"] == "embedding_private_confirmation"
    assert receive(scratch(lab, run_id, "inspect", **options, confirm_private=True))["input"]["text"]
    path = _checkpoint(lab, run_id, 0)
    path.write_bytes(b"broken weights")
    assert receive(scratch(lab, run_id, "inspect", **options), 409)["error"]["code"] == "embedding_private_confirmation"
    assert receive(lab.client.post("/api/inspect", json={
        "run_id": run_id, "step": 0, "text": "pump", "parts": ["attention_layer"],
    }), 409)["error"]["code"] == "embedding_private_confirmation"


def test_bounded_api_refuses_illegal_shapes_and_busy_slot(lab):
    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    for change in ({"step": True}, {"head": 2}, {"position": 64}, {"coordinate": 32},
                   {"input": {"kind": "text", "text": "💧" * 257}}, {"unknown": 1}):
        response = scratch(lab, run_id, "inspect", **{"step": 0, "input": {"kind": "text", "text": "pump"}, **change})
        assert response.headers["cache-control"] == "no-store"
        assert receive(response, 422)["error"]["code"] == "invalid_request"
    with lab.app.state.embedding_inspect_lock:
        response = scratch(lab, run_id, "next-update", step=0)
        assert response.headers["cache-control"] == "no-store"
        assert receive(response, 409)["error"]["code"] == "embedding_inspection_busy"


def test_archived_encoder_inspects_and_restores_before_continue(lab, tmp_path):
    from test_storage_runs import transfer

    archive = tmp_path / "scratch-archive"
    archive.mkdir()
    receive(lab.client.put("/api/settings", json={"archive_dir": str(archive)}))
    _stop_after(lab, 1)
    run_id = start(lab, authored(lab), steps=3, dropout=0.15)["id"]
    assert settled(lab, run_id, "stopped")["checkpoints"] == [0, 1]
    compute = {"step": 1, "input": {"kind": "text", "text": "pump"}}
    before = receive(scratch(lab, run_id, "inspect", **compute))
    transfer(lab, run_id, "archive")
    archived = receive(scratch(lab, run_id, "inspect", **compute))
    assert before["input"]["trace"] == archived["input"]["trace"]
    assert before["revision"] != archived["revision"]
    assert receive(lab.client.post(f"/api/runs/{run_id}/continue"), 409)["error"]["code"] == "restore_required"
    detached = archive.with_name("scratch-detached")
    archive.rename(detached)
    try:
        assert receive(scratch(lab, run_id, "inspect", **compute), 409)["error"]["code"] == "archive_not_connected"
    finally:
        detached.rename(archive)
    transfer(lab, run_id, "restore")
    receive(lab.client.post(f"/api/runs/{run_id}/continue", json={"step": 1}))
    assert settled(lab, run_id)["checkpoints"] == [0, 1, 3]


def test_mixed_queue_runs_each_real_trainer_once_and_only_one_at_a_time(lab, monkeypatch):
    import threading

    from modellab.kinds.embedding_kind import EmbeddingKind
    from modellab.kinds.gpt_kind import GPTKind
    from test_runs_api import sample_config

    worker = lab.app.state.worker
    entered, released = threading.Event(), threading.Event()
    running, order = set(), []
    holding = threading.Lock()
    peak = 0

    def observe(train, *, hold_first=False):
        def wrap(kind, ctx):
            nonlocal peak
            with holding:
                running.add(ctx.run.id)
                order.append(ctx.run.id)
                peak = max(peak, len(running))
            try:
                if hold_first and not entered.is_set():
                    entered.set()
                    assert released.wait(8)
                train(kind, ctx)
            finally:
                with holding:
                    running.remove(ctx.run.id)
        return wrap

    monkeypatch.setattr(GPTKind, "train", observe(GPTKind.train, hold_first=True))
    monkeypatch.setattr(EmbeddingKind, "train", observe(EmbeddingKind.train))
    config = sample_config(lab, steps=2, warmup_steps=1, checkpoint_interval=1)
    first = receive(lab.client.post("/api/runs", json={"kind": "gpt", "config": config}))
    try:
        assert entered.wait(8)
        receive(lab.client.post(f"/api/runs/{first['id']}/pause"))
        bundle = authored(lab)
        second = start(lab, bundle, steps=1)
        third = receive(lab.client.post("/api/runs", json={"kind": "gpt", "config": config}))
        assert (second["status"], second["queue_position"]) == ("queued", 1)
        assert (third["status"], third["queue_position"]) == ("queued", 2)
        assert worker.active_run_id == first["id"]
        receive(lab.client.post(f"/api/runs/{first['id']}/resume"))
    finally:
        released.set()
    assert settled(lab, first["id"])["checkpoints"] == [1, 2]
    assert settled(lab, second["id"])["checkpoints"] == [0, 1]
    assert settled(lab, third["id"])["checkpoints"] == [1, 2]
    assert order == [first["id"], second["id"], third["id"]]
    assert peak == 1 and worker.active_run_id is None


def test_queue_reverifies_admitted_bundle_before_training(lab, gate):
    from test_queue import post

    bundle_id = authored(lab)
    active = receive(post(lab.client))["id"]
    queued = start(lab, bundle_id, steps=1)
    assert queued["status"] == "queued"
    path = lab.data_dir / "embedding_corpora" / "bundles" / f"{bundle_id}.jsonl"
    path.unlink()
    gate.open(active)
    failed = settled(lab, queued["id"], "failed")
    assert failed["checkpoints"] == []
    assert failed["error"]["code"] == "embedding_bundle_missing"


def test_named_location_labels_and_offline_refusal(lab, tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    location_id = receive(lab.client.post("/api/storage/locations", json={
        "name": "Encoder weights", "path": str(weights),
    }), 201)["id"]
    bundle = authored(lab)
    run_id = start(lab, bundle, steps=1, checkpoint_location_id=location_id)["id"]
    run = settled(lab, run_id)
    assert run["config"]["checkpoint_location_name"] == "Encoder weights"
    assert run["checkpoints"] == [0, 1]
    assert list(weights.glob("**/step_1.pt"))
    request = {"step": 0, "input": {"kind": "text", "text": "prime"}}
    assert receive(scratch(lab, run_id, "inspect", **request))["step"] == 0
    detached = tmp_path / "detached-weights"
    weights.rename(detached)
    try:
        error = receive(lab.client.post("/api/runs", json={"kind": "embedding",
                        "config": {"pair_bundle_id": bundle, "checkpoint_location_id": location_id}}), 409)["error"]
        assert error["code"] == "location_offline"
        assert [record["id"] for record in receive(lab.client.get("/api/runs"))] == [run_id]
    finally:
        detached.rename(weights)


def test_evaluate_captures_both_versions_before_reading_the_first_arm(lab, monkeypatch):
    from modellab.embeddings import scratch_inspect

    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    current = _checkpoint(lab, run_id, 1)
    arm = scratch_inspect._evaluate_arm

    def switch_later_before_first_read(store, run, step, *args):
        if step == 0:
            replacement = current.with_suffix(".replacement")
            replacement.write_bytes(current.read_bytes())
            replacement.replace(current)
        return arm(store, run, step, *args)

    monkeypatch.setattr(scratch_inspect, "_evaluate_arm", switch_later_before_first_read)
    refused = receive(scratch(lab, run_id, "evaluate", earlier_step=0, later_step=1, query_id="replay-observations"), 409)
    assert refused["error"]["code"] == "checkpoint_changed"


def test_encoder_never_answers_gpt_odds_surprise_one_step_or_timeline(lab):
    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    for path, request, expected in (
        ("/api/generate", {"run_id": run_id, "step": 0, "prompt": "water"}, "not_a_generator"),
        ("/api/inspect", {"run_id": run_id, "step": 0, "text": "water", "parts": ["odds"]}, "not_a_generator"),
        ("/api/inspect/surprise", {"run_id": run_id, "step": 0, "text": "water"}, "ability_unavailable"),
        (f"/api/runs/{run_id}/timeline/attention", {"text": "water"}, "ability_unavailable"),
        (f"/api/runs/{run_id}/one-step", {"step": 0}, "ability_unavailable"),
    ):
        answer = lab.client.post(path, json=request)
        assert answer.status_code == 400, answer.text
        assert answer.json()["error"]["code"] == expected


def test_full_checkpoint_is_bounded_before_deserialisation(lab):
    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    with _checkpoint(lab, run_id, 0).open("r+b") as file:
        file.truncate(32 * 1024**2 + 1)
    answer = scratch(lab, run_id, "inspect", step=0, input={"kind": "text", "text": "water"})
    assert receive(answer, 413)["error"]["code"] == "checkpoint_too_large"


def test_empty_training_selection_refused_before_creating_a_run(lab, tmp_path):
    source = tmp_path / "unlabelled-source"
    source.mkdir()
    (source / "notes.md").write_text("# Notes\n\nThe station stays offline during the survey.", encoding="utf-8")
    selection = {"kind": "local", "root": str(source), "max_chunk_bytes": 768}
    preview = receive(lab.client.post("/api/embeddings/bundles/preview", json=selection))
    bundle = receive(lab.client.post("/api/embeddings/bundles/prepare", json={
        **selection, "expected_corpus_id": preview["corpus_id"],
    }))
    reply = lab.client.post("/api/runs", json={"kind": "embedding", "config": {"pair_bundle_id": bundle["bundle_id"]}})
    assert receive(reply, 400)["error"]["code"] == "embedding_training_ineligible"
    assert receive(lab.client.get("/api/runs")) == []


def test_unlabelled_and_declared_no_answer_are_not_counted_as_answers(lab):
    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    result = receive(scratch(lab, run_id, "inspect", step=0, input={"kind": "text", "text": "water"}))
    validation = result["observation"]["splits"]["validation"]
    assert validation["examined_queries"] == 3
    assert validation["known_answer_queries"] == validation["success_at_3"]["denominator"] == 2
    queries = receive(lab.client.get(f"/api/embeddings/bundles/{result['bundle_id']}/queries?split=validation"))["items"]
    no_answer = next(question for question in queries if question["answer_status"] == "declared_no_answer")
    compared = receive(scratch(lab, run_id, "evaluate", earlier_step=0, later_step=1, query_id=no_answer["id"]))
    assert compared["known_answer_count"] == 0
    assert compared["earlier"]["first_known_answer_rank"] is None
    assert compared["later"]["rows"] and compared["later"]["rows"][0]["cosine"] is not None


def test_shutdown_of_abandoned_queued_input_scan_never_starts_its_run(lab, gate, monkeypatch):
    import threading

    from modellab.training import embedding_input
    from test_queue import post

    worker = lab.app.state.worker
    active = receive(post(lab.client))["id"]
    bundle = authored(lab)
    abandoned = start(lab, bundle, steps=1)["id"]
    following = start(lab, bundle, steps=1)["id"]
    entered, released = threading.Event(), threading.Event()
    original = embedding_input.prepare_embedding_data

    def held(bundle, *, should_stop=None):
        if should_stop is not None and not entered.is_set():
            entered.set()
            assert released.wait(8)
        return original(bundle, should_stop=should_stop)

    monkeypatch.setattr(embedding_input, "prepare_embedding_data", held)
    gate.open(active)
    try:
        assert entered.wait(8)
        assert worker.active_run_id is None
        receive(lab.client.post(f"/api/runs/{abandoned}/stop"))
    finally:
        released.set()
    stopped = settled(lab, abandoned, "stopped")
    assert stopped["checkpoints"] == []
    assert settled(lab, following)["checkpoints"] == [0, 1]


@pytest.mark.parametrize("separate_opening", [False, True])
def test_offline_root_has_one_worker_before_recovery(lab, monkeypatch, tmp_path, separate_opening):
    import shutil
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from modellab.errors import LabError
    from modellab.kinds.embedding_kind import EmbeddingKind
    from modellab.lab import open_lab

    bundle = authored(lab)
    offline_dir = tmp_path / "offline"
    shutil.copytree(lab.data_dir / "embedding_corpora", offline_dir / "embedding_corpora")
    first_lab = open_lab(offline_dir)
    if separate_opening:
        alias = tmp_path / "offline-alias"
        alias.symlink_to(offline_dir, target_is_directory=True)
        next_lab = open_lab(alias)
    else:
        next_lab = first_lab
    entered, release = threading.Event(), threading.Event()
    real_train = EmbeddingKind.train
    entered_runs = []

    def held_train(kind, ctx):
        entered_runs.append(ctx.run.id)
        entered.set()
        assert release.wait(8)
        real_train(kind, ctx)

    monkeypatch.setattr(EmbeddingKind, "train", held_train)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(first_lab.train_embedding, bundle, {"steps": 1})
        try:
            assert entered.wait(8)
            with pytest.raises(LabError) as error:
                pool.submit(next_lab.train_embedding, bundle, {"steps": 1}).result(timeout=2)
            assert error.value.code == "embedding_offline_root_busy"
            assert len(entered_runs) == 1
            assert [(run.id, run.status) for run in first_lab.runs()] == [(entered_runs[0], "running")]
        finally:
            release.set()
        assert first.result(timeout=8) == entered_runs[0]
    assert [run.status for run in first_lab.runs()] == ["finished"]
    assert next_lab.train_embedding(bundle, {"steps": 1}) != entered_runs[0]


@pytest.mark.parametrize("remove", [(0, 1), (1,)])
def test_continue_does_not_restart_with_a_missing_committed_checkpoint(lab, remove):
    _stop_after(lab, 1)
    run_id = start(lab, authored(lab), steps=3)["id"]
    assert settled(lab, run_id, "stopped")["checkpoints"] == [0, 1]
    history = _checkpoint(lab, run_id, 0).parent.parent / "metrics.jsonl"
    previous = history.read_bytes()
    for step in remove:
        path = _checkpoint(lab, run_id, step)
        path.rename(path.with_suffix(".unavailable"))
    refused = receive(lab.client.post(f"/api/runs/{run_id}/continue", json={}), 409)
    assert refused["error"]["code"] == "embedding_checkpoint_missing"
    assert settled(lab, run_id, "stopped")["step"] == 1
    assert history.read_bytes() == previous


def test_queued_continue_rechecks_durable_latest_checkpoint_before_rewinding(lab, gate):
    from test_queue import post

    _stop_after(lab, 1)
    run_id = start(lab, authored(lab), steps=3)["id"]
    assert settled(lab, run_id, "stopped")["checkpoints"] == [0, 1]
    path = _checkpoint(lab, run_id, 1)
    history = path.parent.parent / "metrics.jsonl"
    previous = history.read_bytes()
    active = receive(post(lab.client))["id"]
    queued = receive(lab.client.post(f"/api/runs/{run_id}/continue", json={}))
    assert queued["status"] == "queued"
    path.rename(path.with_suffix(".unavailable"))
    gate.open(active)
    failure = settled(lab, run_id, "failed")
    assert failure["error"]["code"] == "embedding_checkpoint_missing"
    assert failure["checkpoints"] == [0]
    assert history.read_bytes() == previous


def test_a_genuinely_unsaved_encoder_can_continue_from_its_initial_state(lab, gate):
    from test_queue import post

    active = receive(post(lab.client))["id"]
    run_id = start(lab, authored(lab), steps=1)["id"]
    assert receive(lab.client.post(f"/api/runs/{run_id}/stop"))["status"] == "stopped"
    assert settled(lab, run_id, "stopped")["checkpoints"] == []
    gate.open(active)
    settled(lab, active)
    receive(lab.client.post(f"/api/runs/{run_id}/continue", json={}))
    assert settled(lab, run_id)["checkpoints"] == [0, 1]


def test_observation_cannot_move_to_identical_weights_under_different_labels(lab):
    import torch

    from test_embedding_corpus import export, jsonl, post_jsonl, rows

    base = authored(lab)
    snapshot = rows(export(lab.client, base).content)
    removed = next(r["id"] for r in snapshot if r["type"] == "query" and r["split"] == "validation"
                   and r["answer_status"] == "known_answer")
    header = {"type": "labels", "version": 1, "base_bundle_id": base, "corpus_id": snapshot[0]["corpus_id"]}
    labels = [r for r in snapshot if ((r["type"] == "judgement" and r["query_id"] != removed)
                                     or (r["type"] == "query" and r["id"] != removed))]
    pair_id = receive(post_jsonl(lab.client, jsonl([header, *labels])))["bundle_id"]
    original = start(lab, base, steps=1)["id"]
    revised = start(lab, pair_id, steps=1)["id"]
    settled(lab, original)
    settled(lab, revised)
    original_record = torch.load(_checkpoint(lab, original, 0), weights_only=True)
    path = _checkpoint(lab, revised, 0)
    relabelled_record = torch.load(path, weights_only=True)
    assert all(torch.equal(weight, relabelled_record["model"][key])
               for key, weight in original_record["model"].items())
    before = original_record["embedding_evaluation"]["splits"]["validation"]
    after = relabelled_record["embedding_evaluation"]["splits"]["validation"]
    assert before["inventory_sha256"] == after["inventory_sha256"]
    assert (before["examined_queries"], after["examined_queries"]) == (3, 2)
    for key in ("embedding_evaluation", "embedding_evaluation_sha256"):
        relabelled_record[key] = original_record[key]
    torch.save(relabelled_record, path)
    result = receive(scratch(lab, revised, "inspect", step=0, confirm_private=True, input={"kind": "text", "text": "water"}))
    assert result["observation"] is None
    assert result["input"]["vector_status"] == "valid"


@pytest.mark.parametrize("field", ["input", "against"])
def test_inspect_final_question_requires_settlement_on_either_side(lab, field):
    from modellab.embeddings.store import load_pair_bundle
    from test_runs_api import wait_for_status

    bundle_id = authored(lab)
    bundle = load_pair_bundle(lab.data_dir, bundle_id)
    final = next(q for q in bundle.queries if q.split == "final")
    worker = lab.app.state.worker

    def pause(row):
        if row["type"] == "run.step" and row["step"] == 1:
            worker.pause(row["run_id"])

    lab.app.state.bus.listen(pause)
    run_id = start(lab, bundle_id, steps=3, checkpoint_interval=1)["id"]
    wait_for_status(lab.client, run_id, "paused")
    manual = {"kind": "text", "text": final.text}
    body = {"step": 1, "input": manual, "against": manual, field: {"kind": "query", "id": final.id}}
    try:
        refused = receive(scratch(lab, run_id, "inspect", **body), 409)
        assert refused["error"]["code"] == "embedding_final_requires_settled"
        assert receive(scratch(lab, run_id, "inspect", step=1, input=manual))["step"] == 1
    finally:
        worker.stop(run_id)
    settled(lab, run_id, "stopped")
    assert receive(scratch(lab, run_id, "inspect", **body))[field]["split"] == "final"


def test_inspect_final_question_rechecks_status_before_returning(lab, monkeypatch):
    from modellab.embeddings import scratch_inspect
    from modellab.embeddings.store import load_pair_bundle

    bundle_id = authored(lab)
    final = next(q for q in load_pair_bundle(lab.data_dir, bundle_id).queries if q.split == "final")
    run_id = start(lab, bundle_id, steps=1)["id"]
    settled(lab, run_id)
    original = scratch_inspect.encode_rows

    def continuing(*args, **kwargs):
        result = original(*args, **kwargs)
        lab.app.state.worker.store.set_status(run_id, "running")
        return result

    monkeypatch.setattr(scratch_inspect, "encode_rows", continuing)
    rejected = receive(scratch(lab, run_id, "inspect", step=0, input={"kind": "query", "id": final.id}), 409)
    assert rejected["error"]["code"] == "checkpoint_changed"


def test_replacement_after_publish_does_not_get_refresh_for_old_observation(lab, monkeypatch):
    worker = lab.app.state.worker
    original = worker.store.save_step

    def replace_after_save(run_id, kind, step, writer):
        original(run_id, kind, step, writer)
        if step != 0:
            path = _checkpoint(lab, run_id, step)
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(b"not an encoder checkpoint")
            replacement.replace(path)

    monkeypatch.setattr(worker.store, "save_step", replace_after_save)
    run_id = start(lab, authored(lab), steps=1)["id"]
    run = settled(lab, run_id, "failed")
    assert run["error"]["code"] == "checkpoint_changed"
    assert _checkpoint(lab, run_id, 1).read_bytes() == b"not an encoder checkpoint"
    rows = worker.store.read_metrics(run_id)
    assert [r["step"] for r in rows if r["type"] == "run.embedding_eval"] == [0]


def test_consistent_checksum_does_not_make_an_invalid_observation_available(lab):
    import torch

    from modellab.training.embedding_saved import make_checkpoint, read_embedding_step

    run_id = start(lab, authored(lab), steps=1)["id"]
    settled(lab, run_id)
    store = lab.app.state.worker.store
    run = store.get(run_id, measure=False)
    verified = read_embedding_step(store, run, 0)
    validation = verified.observation["splits"]["validation"]
    validation["queries"][0]["query_version"] += 1
    validation["success_at_3"]["denominator"] += 1
    signed_but_invalid = make_checkpoint(run, verified.inputs, verified.state, verified.observation)
    torch.save(signed_but_invalid, _checkpoint(lab, run_id, 0))
    observed = receive(scratch(lab, run_id, "inspect", step=0, input={"kind": "text", "text": "water"}))
    assert observed["observation"] is None


def test_latest_commit_receipt_precedes_refresh_and_checkpoint_announcements(lab, monkeypatch):
    from modellab.errors import LabError

    worker = lab.app.state.worker
    append = worker.store.append_metric

    def fail_during_announcement(run_id, row):
        if row["type"] == "run.checkpoint" and row["step"] == 1:
            raise LabError("test_interrupted_report", "Simulated interruption after the commit.")
        append(run_id, row)

    monkeypatch.setattr(worker.store, "append_metric", fail_during_announcement)
    run_id = start(lab, authored(lab), steps=3, checkpoint_interval=1)["id"]
    failed = settled(lab, run_id, "failed")
    assert failed["checkpoints"] == [0, 1]
    path = _checkpoint(lab, run_id, 1)
    path.rename(path.with_suffix(".unavailable"))
    history = path.parent.parent / "metrics.jsonl"
    previous = history.read_bytes()
    refused = receive(lab.client.post(f"/api/runs/{run_id}/continue"), 409)
    assert refused["error"]["code"] == "embedding_checkpoint_missing"
    assert history.read_bytes() == previous


def test_identical_replacement_between_checkpoint_and_refresh_is_not_published(lab):
    worker = lab.app.state.worker

    def replace_after_announcement(row):
        if row["type"] != "run.checkpoint" or row["step"] != 1:
            return
        path = _checkpoint(lab, row["run_id"], 1)
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)

    lab.app.state.bus.listen(replace_after_announcement)
    run_id = start(lab, authored(lab), steps=1)["id"]
    run = settled(lab, run_id, "failed")
    assert run["error"]["code"] == "checkpoint_changed"
    assert [r["step"] for r in worker.store.read_metrics(run_id) if r["type"] == "run.embedding_eval"] == [0]
