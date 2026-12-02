"""A real reply keeps the sampling decision and reopens one retained pre-draw window."""
from test_generate_api import chat, ok_stream


def test_bpe_chat_sends_the_same_cumulative_decode_seen_after_stop(trained_lab, bpe_run):
    script = [{"role": "you", "text": "Write an accented letter"}]
    stream = ok_stream(chat(trained_lab, bpe_run, script, inspect_reply=True, max_new_tokens=3,
                            forced={0: 0xC3, 1: 0xA9, 2: 0x0A}))
    lead, tail, newline = stream[1:-1]
    assert lead["token"]["text"] == tail["token"]["text"] == "�"
    assert [step["reply_prefix"] for step in (lead, tail, newline)] == ["�", "é", "é"]
    assert stream[-1]["text"] == newline["reply_prefix"]
    assert stream[-1]["ids"] == [0xC3, 0xA9]


def test_native_chat_observes_cold_and_warm_weights_only_when_requested(trained_lab, trained_run):
    from modellab.kinds.registry import forget_adapters
    from test_generate_api import token_id

    lab, run = trained_lab, trained_run
    script = [{"role": "you", "text": "  Exact text.  "}]
    settings = dict(max_new_tokens=2, forced={0: token_id(lab, run, "a"), 1: token_id(lab, run, "b")})
    forget_adapters(run["id"])
    cold = ok_stream(chat(lab, run, script, measure_inference=True, **settings))
    warm = ok_stream(chat(lab, run, script, measure_inference=True, **settings))
    plain = ok_stream(chat(lab, run, script, **settings))
    assert [item["token"] for item in cold[1:-1]] == [item["token"] for item in plain[1:-1]]
    assert all("measurement" not in event for event in plain)
    for stream, load in ((cold, "loaded"), (warm, "cached")):
        initial = stream[0]["measurement"]
        progress = stream[1]["measurement"]
        result = stream[-1]["measurement"]
        assert not initial["complete"] and not progress["complete"] and result["complete"]
        assert result["device"] == "cpu" and result["scope"] == "lab_server_process"
        assert result["model_load"] == load
        assert result["model_load_ms"] >= 0 and result["token_preparation_ms"] >= 0
        assert result["first_token_wall_ms"] >= 0 and result["later_tokens_wall_ms"] >= 0
        assert result["reply_work_wall_ms"] >= result["first_token_wall_ms"] + result["later_tokens_wall_ms"]
        assert result["process_cpu_ms"] >= 0
        assert 0 < result["baseline_rss_bytes"] <= result["peak_sampled_rss_bytes"]
        assert result["prompt_tokens"] == len(stream[0]["ids"])
        assert result["generated_tokens"] == 2
        assert result["minimum_sample_interval_ms"] == 100 and 1 <= len(result["samples"]) <= 600
        assert all(b["elapsed_ms"] - a["elapsed_ms"] >= 100 for a, b in zip(result["samples"], result["samples"][1:]))
        assert progress["generated_tokens"] == 1


def test_rss_evidence_caps_rows_and_keeps_observed_late_peaks():
    from modellab.chat.measurements import RssSamples

    samples = RssSamples()
    for index in range(700):
        samples.observe(index * 100, index + 1)
        samples.observe(index * 100 + 50, 99_999)

    evidence = samples.evidence(include_rows=True)
    assert evidence["baseline_rss_bytes"] == 1
    assert evidence["peak_sampled_rss_bytes"] == 700
    assert evidence["rss_samples_taken"] == 700
    assert len(evidence["samples"]) == 600
    assert evidence["overflow"] == {
        "count": 100, "from_ms": 60_000, "through_ms": 69_900, "min_rss_bytes": 601, "max_rss_bytes": 700,
    }


def test_explicit_continuation_checks_the_recorded_revision(trained_lab, trained_run):
    lab, run = trained_lab, trained_run
    stream = ok_stream(chat(lab, run, [{"role": "you", "text": "hi"}], inspect_reply=True, max_new_tokens=1))
    prompt, token, _ = stream
    generation = prompt["generation"]
    ids = (prompt["ids"] + [token["token"]["id"]])[-prompt["window"]:]
    body = {"run_id": generation["run_id"], "step": generation["step"], "ids": ids, "max_new_tokens": 1}
    wrong = lab.client.post("/api/generate", json={**body, "expected_revision": "0" * 64})
    assert wrong.status_code == 409 and wrong.json()["error"]["code"] == "chat_checkpoint_changed"
    correct = lab.client.post("/api/generate", json={**body, "expected_revision": generation["revision"]})
    assert ok_stream(correct)[-1]["done"]
    assert correct.headers["cache-control"] == "no-store"


def test_recorded_reads_leave_an_interrupted_checkpoint_placement_pending(lab, tmp_path):
    import json

    from test_locations import add
    from test_model_targets import make_run

    disk = tmp_path / "placed"
    location = add(lab, disk)
    run, *_ = make_run(lab, config={"checkpoint_location_id": location})
    stream = ok_stream(chat(lab, {"id": run}, [{"role": "you", "text": "hi"}], step=3, inspect_reply=True, max_new_tokens=1))
    prompt = stream[0]
    path = next(disk.rglob("step_3.pt"))
    journal = lab.data_dir / "runs" / run / "placed-weights.json"
    record = json.loads(journal.read_bytes())
    record["pending"] = {"op": "delete", "kind": "checkpoints", "name": path.name,
                         "version": record["files"]["checkpoints"][path.name]}
    pending = json.dumps(record).encode()
    journal.write_bytes(pending)
    before = path.read_bytes()
    core = {"run_id": run, "step": 3, "ids": prompt["ids"][-prompt["window"]:]}
    inspection = lab.client.post("/api/chat/inspect-token", json={**core, "revision": prompt["generation"]["revision"]})
    continuation = lab.client.post("/api/generate", json={**core, "expected_revision": prompt["generation"]["revision"]})
    for denied in (inspection, continuation):
        assert denied.status_code == 409 and denied.json()["error"]["code"] == "placed_weights_pending"
    assert journal.read_bytes() == pending
    assert path.read_bytes() == before


def test_real_chat_token_reconstructs_its_own_truncated_window_and_draw(trained_lab, trained_run):
    lab, run = trained_lab, trained_run
    script = [{"role": "you", "text": "A line of prose. " * 9}]
    options = dict(inspect_reply=True, max_new_tokens=3, temperature=0.8, top_k=5)
    stream = ok_stream(chat(lab, run, script, **options))
    prompt, first, done = stream[0], stream[1], stream[-1]
    record = prompt["generation"]
    assert record["run_id"] == run["id"] and record["step"] in run["checkpoints"]
    assert record["native_gpt"] is True and record["format"] == "checkpoint"
    assert record["seed"] == 1 and record["temperature"] == 0.8 and record["top_k"] == 5
    assert prompt["dropped"] > 0
    draw = first["sampling_evidence"]
    assert draw["lower"] <= draw["point"] < draw["upper"]
    assert draw["sampled_id"] == first["token"]["id"]
    assert 0 < draw["prob"] <= 1 and 0 < draw["base_prob"] <= 1
    assert 0 <= draw["base_omitted_mass"] <= 1 and draw["omitted_mass"] == 0
    assert done["stop_reason"] == ("newline" if "\n" in stream[-2]["token"]["text"] else "token_limit")
    ids = prompt["ids"][-prompt["window"]:]
    body = dict(run_id=run["id"], step=record["step"], revision=record["revision"], ids=ids)
    path = "/api/chat/inspect-token"
    result = lab.client.post(path, json=body)
    assert result.status_code == 200, result.text
    stages = result.json()
    assert stages["position"] == len(ids) - 1 and stages["tokens"][-1]["id"] == ids[-1]
    assert {"tok_emb", "qkv", "mix", "mlp_down", "ln_f", "unembed"}.issubset({s["id"] for s in stages["steps"]})
    assert lab.client.post(path, json={**body, "revision": "0" * 64}).status_code == 409
    assert lab.client.post(path, json={**body, "ids": ids + [ids[-1]]}).status_code == 422


def test_sampling_evidence_keeps_the_same_rng_and_real_odds_after_a_forced_step(trained_lab, trained_run):
    import pytest
    from test_generate_api import token_id

    lab, run = trained_lab, trained_run
    script = [{"role": "you", "text": "hi"}]
    settings = dict(temperature=1.1, top_k=3, max_new_tokens=2, forced={0: token_id(lab, run, "a")})
    ordinary = ok_stream(chat(lab, run, script, **settings))
    inspected = ok_stream(chat(lab, run, script, inspect_reply=True, **settings))
    assert [s["token"] for s in ordinary[1:-1]] == [s["token"] for s in inspected[1:-1]]
    assert "sampling_evidence" not in ordinary[1] and inspected[1]["sampling_evidence"]["forced"]
    prompt, previous, selected, _ = inspected
    ids = prompt["ids"] + [previous["token"]["id"]]
    assert selected["cache_used"]
    data = dict(run_id=run["id"], step=prompt["generation"]["step"], ids=ids)
    full = lab.client.post("/api/inspect", json={**data, "parts": ["odds"],
                           "temperature": settings["temperature"], "top_k": settings["top_k"]}).json()
    chosen = next(c for c in full["odds"]["adjusted"] if c["id"] == selected["token"]["id"])
    assert selected["sampling_evidence"]["prob"] == pytest.approx(chosen["prob"], abs=0.0001)
    assert selected["sampling_evidence"]["logit"] == pytest.approx(chosen["logit"], abs=0.0001)
    checked = lab.client.post("/api/chat/check-point", json={**data, "revision": prompt["generation"]["revision"]})
    assert checked.status_code == 200 and checked.json()["text"].endswith("a")


def test_legacy_step_name_private_consent_and_replaced_weights(trained_lab, trained_run, tmp_path):
    import json
    import shutil

    import torch
    from conftest import running_lab

    root = tmp_path / "copy"
    shutil.copytree(trained_lab.data_dir, root)
    run = trained_run
    step = run["checkpoints"][-1]
    folder = root / "runs" / run["id"]
    path = folder / "checkpoints" / f"step_{step}.pt"
    weights = torch.load(path, weights_only=True, map_location="cpu")
    weights.pop("step", None)
    torch.save(weights, path)
    config = json.loads((folder / "config.json").read_text())
    config["config"].pop("input_evidence", None)
    config["config"]["trained_on"] = {"dataset_private": True, "dataset_name": "Private test data"}
    (folder / "config.json").write_text(json.dumps(config))
    with running_lab(root) as lab:
        events = ok_stream(chat(lab, run, [{"role": "you", "text": "hi"}], inspect_reply=True, confirm_private=True, max_new_tokens=1))
        record = events[0]["generation"]
        assert record["step"] == step
        body = dict(run_id=run["id"], step=step, ids=[0], revision=record["revision"])
        for endpoint in ("/api/chat/inspect-token", "/api/chat/check-point"):
            assert lab.client.post(endpoint, json=body).status_code == 403
        restored = path.with_suffix(".restored")
        shutil.copyfile(path, restored)
        restored.replace(path)
        refusal = lab.client.post("/api/chat/inspect-token", json={**body, "confirm_private": True})
        assert refusal.status_code == 409 and refusal.json()["error"]["code"] == "chat_checkpoint_changed"
