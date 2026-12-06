"""Score identical held-back positions from real count and GPT artefacts."""
import hashlib
import json
import math
import struct
import threading
from collections import Counter

import pytest
import torch

from conftest import TINY_RUN_CONFIG, train_to_completion
from test_locations import add
from test_ngram_service import BASE, finished, fit, inputs, start
from test_storage_runs import archive, transfer
from shared_deletion import delete_item

TRAIN = "abacabbc" * 30
VAL = "cabbaacbac" * 16


def tiny_config(settings, **placement):
    return {**TINY_RUN_CONFIG, "dataset_id": settings["dataset_id"], "tokeniser_id": settings["tokeniser_id"],
            "steps": 2, "warmup_steps": 1, "block_size": 8, "batch_size": 2, "eval_interval": 2, **placement}


def pair(lab, **placement):
    settings = inputs(lab, train=TRAIN, val=VAL)
    _, model = fit(lab, {**settings, "token_location_id": placement.get("token_location_id", "local")})
    ref = {"run_id": train_to_completion(lab, tiny_config(settings, **placement)), "step": 2}
    return settings, model, ref


def start_eval(lab, model, ref):
    response = lab.client.post(f"{BASE}/models/{model}/evaluate", json={"reference": ref})
    assert response.status_code == 200, response.text
    return response.json()["job_id"]


def result(lab, model, ref):
    job = finished(lab, start_eval(lab, model, ref))
    assert job["state"] == "completed", job.get("error", job)
    return job["result"]


@pytest.mark.parametrize("split", ["train", "val"])
def test_changed_cache_before_either_fit_cannot_produce_a_verified_pair(lab, split):
    from modellab.datasets import encoded
    from modellab.tokenisers.store import load_tokeniser

    settings = inputs(lab, train=TRAIN, val=VAL)
    did, tid = settings["dataset_id"], settings["tokeniser_id"]
    tok = load_tokeniser(lab.data_dir, tid)
    expected = tok.encode(TRAIN if split == "train" else VAL)
    encoded.token_source(lab.data_dir, did, tid, split).close()
    folder = encoded.shard_folder(lab.data_dir, did, tid)
    name = encoded.SPLIT_NAMES[split]
    shard = folder / f"{name}-00000.bin"
    original = shard.read_bytes()
    row = json.loads((folder / "manifest.json").read_bytes())["splits"][name]["shards"][0]
    assert hashlib.sha256(original).hexdigest() == row["sha256"]
    assert struct.unpack_from("<H", original, 2)[0] == expected[1]
    changed = original[:2] + struct.pack("<H", (expected[1] + 1) % tok.vocab_size) + original[4:]
    shard.write_bytes(changed)

    baseline = finished(lab, start(lab, settings))
    gpt = lab.client.post("/api/runs", json={"kind": "gpt", "config": tiny_config(settings)})
    assert (baseline["state"], gpt.status_code) == ("failed", 409), (baseline, gpt.json())
    for error in (baseline["error"], gpt.json()["error"]):
        assert error["code"] == "input_evidence_mismatch" and name in error["message"]
        assert "checksum" in error["message"] and error["hint"]
    assert shard.read_bytes() == changed
    assert lab.client.get(BASE + "/models").json()["models"] == []
    assert lab.client.get("/api/runs").json() == []

    # Both real fits and the paired score can proceed using the original encoder output.
    shard.write_bytes(original)
    _, model = fit(lab, settings)
    ref = {"run_id": train_to_completion(lab, tiny_config(settings)), "step": 2}
    scored = result(lab, model, ref)
    targets = tok.encode(VAL)[1:129]
    assert set(scored["scores"]) == {"ngram_short", "gpt_short", "gpt_native"}
    assert [item["target_id"] for item in scored["examples"]] == targets[:8]
    assert scored["target_id_sha256"] == hashlib.sha256(struct.pack("<128I", *targets)).hexdigest()


@pytest.mark.parametrize("split", ["train", "validation"])
def test_paired_reopen_checks_encoder_checksum_even_when_both_models_agree(lab, split):
    from modellab.datasets import encoded

    settings, model, ref = pair(lab)
    folder = encoded.shard_folder(lab.data_dir, settings["dataset_id"], settings["tokeniser_id"])
    path = folder / "manifest.json"
    manifest = json.loads(path.read_bytes())
    # Model evidence still matches the actual bytes. Only the encoder disagrees.
    manifest["splits"][split]["shards"][0]["sha256"] = "e" * 64
    path.write_text(json.dumps(manifest))
    before = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
    job = finished(lab, start_eval(lab, model, ref))
    assert job["state"] == "failed" and "result" not in job, job
    assert job["error"]["code"] == "input_evidence_mismatch" and split in job["error"]["message"]
    assert "checksum" in job["error"]["message"] and job["error"]["hint"]
    assert {p: p.read_bytes() for p in folder.iterdir() if p.is_file()} == before


def test_equal_and_sliding_history_losses_match_direct_unbatched_forwards(lab, monkeypatch):
    from modellab.kinds.gpt_kind import GPTAdapter
    from modellab.model.gpt import GPT
    from modellab.training.loop import model_config
    from modellab.tokenisers.store import load_tokeniser

    settings, model, ref = pair(lab)
    standalone = result(lab, model, None)
    seen_windows = []
    actual = GPTAdapter.forward_logits_batch
    def record(self, windows, **options):
        seen_windows.extend(windows)
        return actual(self, windows, **options)
    monkeypatch.setattr(GPTAdapter, "forward_logits_batch", record)
    measured = result(lab, model, ref)
    tok = load_tokeniser(lab.data_dir, settings["tokeniser_id"])
    train, val = tok.encode(TRAIN), tok.encode(VAL)
    saved = torch.load(lab.data_dir / "runs" / ref["run_id"] / "checkpoints" / "step_2.pt", weights_only=True)
    gpt = GPT(model_config(saved["config"], tok.vocab_size)).eval()
    gpt.load_state_dict(saved["model"])
    assert measured["input_evidence"] == saved["input_evidence"]
    assert (measured["model_id"], measured["reference"]) == (model, ref)
    assert standalone["reference"] is None and set(standalone["scores"]) == {"ngram_short"}
    assert measured["scores"]["ngram_short"] == standalone["scores"]["ngram_short"]
    for scores in (measured, standalone):
        assert (scores["first_index"], scores["last_index"], scores["target_count"]) == (1, 128, 128)
        assert scores["target_id_sha256"] == hashlib.sha256(struct.pack("<128I", *val[1:129])).hexdigest()
        assert len(scores["examples"]) == 8

    losses = {key: [] for key in ("ngram_short", "gpt_short", "gpt_native")}
    windows = {"gpt_short": [], "gpt_native": []}
    with torch.inference_mode():
        for i in range(1, 129):
            h = val[max(0, i-2):i]
            follows = Counter(train[j] for j in range(len(h), len(train)) if train[j-len(h):j] == h)
            losses["ngram_short"].append(-math.log((follows[val[i]] + 1) / (sum(follows.values()) + tok.vocab_size)))
            native = val[max(0, i-8):i]
            for key, history in (("gpt_short", h), ("gpt_native", native)):
                logits, _ = gpt(torch.tensor([history]))
                losses[key].append(-float(logits[0, -1].double().log_softmax(-1)[val[i]]))
                windows[key].append(history)
            if i <= 8:
                item = measured["examples"][i-1]
                assert (item["index"], item["target_id"]) == (i, val[i])
                assert item["history_lengths"] == {"ngram_short": len(h), "gpt_short": len(h), "gpt_native": len(native)}
                for key, series in losses.items():
                    assert item["losses"][key] == pytest.approx(series[-1], abs=2e-6)
    assert seen_windows == windows["gpt_short"] + windows["gpt_native"]
    for key, series in losses.items():
        assert measured["scores"][key]["mean_nats_per_target"] == pytest.approx(math.fsum(series)/128, abs=2e-6)
        assert measured["scores"][key]["history_rule"]


@pytest.mark.parametrize("damage", ["missing_shard", "edited_ids", "missing_text", "changed_text", "wrong_tokeniser"])
def test_input_refusals_leave_original_files_alone(lab, damage):
    settings = inputs(lab)
    _, model = fit(lab, settings)
    dataset = lab.data_dir / "datasets" / settings["dataset_id"]
    shard = next(dataset.rglob("validation-*.bin"))
    if damage == "missing_shard":
        shard.unlink()
    elif damage == "edited_ids":
        shard.write_bytes(bytes([1, 0]) + shard.read_bytes()[2:])
    elif damage == "missing_text":
        (dataset / "train.txt").unlink()
    elif damage == "changed_text":
        (dataset / "val.txt").write_text("aaaa")
    else:
        path = lab.data_dir / "tokenisers" / settings["tokeniser_id"] / "tokeniser.json"
        path.write_bytes(path.read_bytes() + b" ")
    job = finished(lab, start_eval(lab, model, None))
    assert job["state"] == "failed" and job["error"]["hint"] and "result" not in job, job
    if damage == "missing_shard":
        assert not shard.exists()


def test_short_validation_and_cancellation_close_open_readers(lab, monkeypatch):
    _, model, ref = pair(lab)
    from modellab.ngram import evaluation
    from modellab.datasets import encoded
    readers = []
    open_source = encoded.open_saved_split
    def observe(*args, **kwargs):
        reader = open_source(*args, **kwargs)
        readers.append(reader)
        return reader
    monkeypatch.setattr(encoded, "open_saved_split", observe)
    entered, release = threading.Event(), threading.Event()
    original = evaluation.score_targets
    def hold(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(evaluation, "score_targets", hold)
    paths = [lab.data_dir / "ngram" / f"{model}.json",
             lab.data_dir / "runs" / ref["run_id"] / "checkpoints" / "step_2.pt"]
    before = [p.read_bytes() for p in paths]
    job = start_eval(lab, model, ref)
    try:
        assert entered.wait(5) and len(readers) == 2 and all(map(len, readers))
        assert delete_item(lab.client, "ngram-model", model).status_code == 409
        assert lab.client.post(f"{BASE}/jobs/{job}/cancel").status_code == 200
    finally:
        release.set()
    stopped = finished(lab, job)
    assert stopped["state"] == "cancelled" and "result" not in stopped
    assert all(len(r) == 0 for r in readers) and [p.read_bytes() for p in paths] == before
    from modellab.ngram.store import read_model
    values = original(read_model(lab.data_dir, model).model, [1, 2, 1])
    assert values["target_count"] == 2 and len(values["examples"]) == 2


@pytest.mark.parametrize("placement", ["placed", "archive"])
def test_comparison_opens_saved_placement_and_refuses_a_replacement(lab, tmp_path, archive, placement):
    disk = tmp_path / "placed"
    lid = add(lab, disk)
    options = {"checkpoint_location_id": lid} if placement == "placed" else {}
    _, model, ref = pair(lab, token_location_id=lid, **options)
    if placement == "archive":
        transfer(lab, ref["run_id"], "archive")
    root = disk if placement == "placed" else archive
    path = next(root.rglob("step_2.pt"))
    baseline = lab.data_dir / "ngram" / f"{model}.json"
    before = baseline.read_bytes(), path.read_bytes()
    assert result(lab, model, ref)["target_count"] == 128
    assert before == (baseline.read_bytes(), path.read_bytes())
    root.rename(tmp_path / "disconnected")
    root.mkdir()
    job = finished(lab, start_eval(lab, model, ref))
    assert job["state"] == "failed" and "result" not in job
    assert list(root.iterdir()) == []


@pytest.mark.parametrize(("damage", "code"), [
    ("missing_evidence", "input_evidence_mismatch"), ("fingerprint", "input_evidence_mismatch"),
    ("directory_id", "run_unreadable"), ("wrong_step", "checkpoint_not_found"),
    ("wrong_kind", "checkpoint_not_found"), ("payload_run", "input_evidence_mismatch"),
    ("non_causal", "ability_unavailable"), ("context", "ngram_context"),
    ("bytes", "checkpoint_too_large"), ("work", "ngram_evaluation_budget"), ("bad_shape", "ngram_evaluation_budget")
])
def test_reference_refusals(lab, damage, code, monkeypatch):
    _, model, ref = pair(lab)
    from modellab.ngram import evaluation
    from modellab.kinds import gpt_kind
    directory = lab.data_dir / "runs" / ref["run_id"]
    path = directory / "checkpoints" / "step_2.pt"
    if damage in ("missing_evidence", "fingerprint", "wrong_kind", "directory_id"):
        meta = directory / "config.json"
        row = json.loads(meta.read_bytes())
        if damage == "missing_evidence":
            del row["config"]["input_evidence"]
        elif damage == "fingerprint":
            row["config"]["input_evidence"]["dataset_fingerprint"] = "e" * 64
        elif damage == "directory_id":
            row["id"] = "f" * 12
        else:
            row["kind"] = "other"
        meta.write_text(json.dumps(row))
    elif damage == "wrong_step":
        ref["step"] += 1
    elif damage == "bytes":
        monkeypatch.setattr(evaluation, "MAX_CHECKPOINT_BYTES", path.stat().st_size - 1)
    elif damage == "work":
        monkeypatch.setattr(evaluation, "MAX_COMPARISON_MACS", 1)
    else:
        payload = torch.load(path, weights_only=True)
        if damage == "non_causal":
            payload["config"]["use_causal_mask"] = False
        elif damage == "payload_run":
            payload["run_id"] = "f"*12
        elif damage == "bad_shape":
            payload["config"]["n_layer"] = "1000"
        else:
            payload["config"]["block_size"] = 1
        torch.save(payload, path)
    def unexpected_rebuild(*args):
        raise AssertionError("The rejected step reached model construction")
    monkeypatch.setattr(gpt_kind, "_rebuild", unexpected_rebuild)
    job = finished(lab, start_eval(lab, model, ref))
    assert job["state"] == "failed" and job["error"]["code"] == code and "result" not in job, job


def test_score_uses_the_exact_ids_hashed_even_when_the_shard_changes(lab, monkeypatch):
    from modellab.datasets import input_evidence

    _, model = fit(lab, inputs(lab))
    previous = result(lab, model, None)
    path = next((lab.data_dir / "datasets").rglob("validation-*.bin"))
    actual = input_evidence.capture_evidence

    def after_hash(*args, **kwargs):
        evidence = actual(*args, **kwargs)
        path.write_bytes(bytes([1, 0]) * 4)
        return evidence

    monkeypatch.setattr(input_evidence, "capture_evidence", after_hash)
    assert result(lab, model, None) == previous
    refusal = finished(lab, start_eval(lab, model, None))
    assert refusal["error"]["code"] == "input_evidence_mismatch"


def test_source_change_during_preparation_fails_the_final_check(lab, monkeypatch):
    from modellab.datasets import encoded

    settings = inputs(lab)
    _, model = fit(lab, settings)
    path = lab.data_dir / "datasets" / settings["dataset_id"] / "train.txt"
    original = encoded.open_saved_split

    def open_and_edit(*args, **kwargs):
        reader = original(*args, **kwargs)
        path.write_text("bbbbb")
        return reader

    monkeypatch.setattr(encoded, "open_saved_split", open_and_edit)
    refusal = finished(lab, start_eval(lab, model, None))
    assert refusal["error"]["code"] == "input_evidence_mismatch" and "result" not in refusal


def test_bpe_scoring_uses_validation_ids_including_split_byte_pieces(lab):
    from modellab.tokenisers.store import load_tokeniser
    settings = inputs(lab, train="abcabc " * 8, val="ž😀", kind="bpe")
    _, model = fit(lab, settings)
    val = load_tokeniser(lab.data_dir, settings["tokeniser_id"]).encode("ž😀")
    scored = result(lab, model, None)
    assert scored["target_count"] == len(val) - 1
    assert [e["target_id"] for e in scored["examples"]] == val[1:]


@pytest.mark.parametrize(("vocab", "heads", "length", "capacity"), [(128, 1, 4, 2), (4, 4, 8, 4)])
def test_evaluation_batch_limits_logits_and_attention_without_changing_explore(vocab, heads, length, capacity, monkeypatch):
    from modellab.kinds import gpt_kind
    from modellab.model.gpt import GPT, GPTConfig
    monkeypatch.setattr(gpt_kind, "MAX_EVALUATION_ELEMENTS", 1024)
    shape = GPTConfig(vocab_size=vocab, n_head=heads, n_layer=1, n_embd=8, block_size=8)
    adapter = gpt_kind.GPTAdapter(GPT(shape).eval(), None)
    windows = [[2] * length for _ in range(capacity + 1)]
    assert len(adapter.forward_logits_batch(windows)) == capacity + 1
    assert len(adapter.forward_logits_batch(windows[:-1], bounded_cpu=True)) == capacity
    with pytest.raises(ValueError, match="size limit"):
        adapter.forward_logits_batch(windows, bounded_cpu=True)


def test_stop_between_cpu_batches_returns_no_partial_result(lab, monkeypatch):
    from modellab.kinds.gpt_kind import GPTAdapter
    from modellab.ngram.core import FitCancelled
    from modellab.ngram.evaluation import evaluate_saved

    _, model, ref = pair(lab)
    calls = []
    actual = GPTAdapter.forward_logits_batch

    def record(self, windows, **options):
        calls.append(len(windows))
        return actual(self, windows, **options)

    monkeypatch.setattr(GPTAdapter, "forward_logits_batch", record)
    with pytest.raises(FitCancelled):
        evaluate_saved(lab.data_dir, model, ref, should_stop=lambda: bool(calls))
    assert calls == [8]


def test_cancel_while_decoding_a_step_skips_gpt_construction(lab, monkeypatch):
    from modellab.kinds import gpt_kind
    from modellab.ngram.core import FitCancelled
    from modellab.ngram.evaluation import evaluate_saved

    _, model, ref = pair(lab)
    decoded = threading.Event()
    actual = gpt_kind.read_checkpoint

    def read(*args, **options):
        payload = actual(*args, **options)
        decoded.set()
        return payload

    def unexpected_rebuild(*args):
        raise AssertionError("Cancellation reached model construction")

    monkeypatch.setattr(gpt_kind, "read_checkpoint", read)
    monkeypatch.setattr(gpt_kind, "_rebuild", unexpected_rebuild)
    with pytest.raises(FitCancelled):
        evaluate_saved(lab.data_dir, model, ref, should_stop=decoded.is_set)


@pytest.mark.parametrize("action", ["delete", "publish", "staging", "after_lookup"])
def test_evaluation_leaves_pending_placed_work_for_ordinary_recovery(lab, tmp_path, monkeypatch, action):
    from modellab.training.runs import RunStore

    disk = tmp_path / "weights"
    lid = add(lab, disk)
    _, model, ref = pair(lab, checkpoint_location_id=lid)
    journal = lab.data_dir / "runs" / ref["run_id"] / "placed-weights.json"
    baseline = lab.data_dir / "ngram" / f"{model}.json"
    path = next(disk.rglob("step_2.pt"))
    temp = path.with_name(".save-" + "e"*32 + ".tmp")
    published = path.with_name("step_3.pt")
    record = json.loads(journal.read_bytes())
    if action in ("delete", "after_lookup"):
        record["pending"] = {"op": "delete", "kind": "checkpoints", "name": path.name,
                             "version": record["files"]["checkpoints"][path.name]}
    else:
        temp.write_bytes(path.read_bytes())
        st = temp.stat()
        if action == "staging":
            record["staging"] = {"temporary": temp.name, "kind": "checkpoints", "identity": [st.st_dev, st.st_ino]}
        else:
            record["pending"] = {"op": "publish", "kind": "checkpoints", "name": published.name,
                                 "temporary": temp.name, "version": [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]}

    pending = json.dumps(record).encode()
    files = {p: p.read_bytes() for p in (baseline, path, temp) if p.exists()}
    if action == "after_lookup":
        actual = RunStore.open_step
        def with_pending(self, *args, **kwargs):
            journal.write_bytes(pending)
            return actual(self, *args, **kwargs)
        monkeypatch.setattr(RunStore, "open_step", with_pending)
    else:
        journal.write_bytes(pending)

    if action != "after_lookup":
        # The mounted lesson's shared run catalogue must not settle a journal.
        listing = lab.client.get("/api/runs", params={"read_only": "true"})
        assert listing.status_code == 200
        assert journal.read_bytes() == pending
        assert all(p.exists() and p.read_bytes() == data for p, data in files.items())
        assert not published.exists()
        entry = next(row for row in listing.json() if row["id"] == ref["run_id"])
        assert entry["checkpoint_operation_pending"]
        assert entry["disk_bytes"] is None

    refusal = finished(lab, start_eval(lab, model, ref))
    assert journal.read_bytes() == pending
    assert all(p.exists() and p.read_bytes() == data for p, data in files.items())
    assert not published.exists()
    assert refusal["state"] == "failed" and refusal["error"]["code"] == "placed_weights_pending", refusal

    # The same journal remains actionable through the ordinary run information route.
    view = lab.client.get(f"/api/runs/{ref['run_id']}")
    assert view.status_code == 200, view.text
    recovered = json.loads(journal.read_bytes())
    assert recovered["pending"] is None and not recovered.get("staging") and not temp.exists()
    assert path.exists() == (action not in ("delete", "after_lookup"))
    assert published.exists() == (action == "publish")


def test_equivalent_numeric_dropout_spelling_preserves_comparison(lab):
    _, model, ref = pair(lab)
    before = result(lab, model, ref)
    path = lab.data_dir / "runs" / ref["run_id"] / "config.json"
    catalogue = json.loads(path.read_bytes())
    assert type(catalogue["config"]["dropout"]) is float and catalogue["config"]["dropout"] == 0.0
    catalogue["config"]["dropout"] = 0
    path.write_text(json.dumps(catalogue))
    assert result(lab, model, ref) == before


@pytest.mark.parametrize(("key", "value"), [
    ("use_causal_mask", False), ("n_head", 1), ("use_residual", False),
    ("n_head", 2.0), ("use_residual", 1), ("dropout", False), ("dropout", 0.25),
])
def test_catalogue_architecture_disagreement_refuses_before_rebuild(lab, monkeypatch, key, value):
    from modellab.kinds import gpt_kind

    _, model, ref = pair(lab)
    path = lab.data_dir / "runs" / ref["run_id"] / "config.json"
    catalogue = json.loads(path.read_bytes())
    catalogue["config"][key] = value
    path.write_text(json.dumps(catalogue))

    def unexpected_rebuild(*args):
        raise AssertionError("A contradictory catalogue reached GPT construction")
    monkeypatch.setattr(gpt_kind, "_rebuild", unexpected_rebuild)
    refusal = finished(lab, start_eval(lab, model, ref))
    assert refusal["error"]["code"] == "input_evidence_mismatch", refusal
    assert "architecture" in refusal["error"]["message"]


def test_unexpected_external_numbered_shard_refuses_and_preserves_every_file(lab, tmp_path):
    disk = tmp_path / "tokens"
    lid = add(lab, disk)
    _, model = fit(lab, {**inputs(lab), "token_location_id": lid})
    extra = next(disk.rglob("validation-00000.bin")).with_name("validation-00001.bin")
    extra.write_bytes(b"extra")
    before = {p: p.read_bytes() for p in disk.rglob("*") if p.is_file()}
    refusal = finished(lab, start_eval(lab, model, None))
    assert refusal["state"] == "failed" and refusal["error"]["code"] == "token_files_unavailable", refusal
    assert before == {p: p.read_bytes() for p in disk.rglob("*") if p.is_file()}


@pytest.mark.parametrize("record_name,limit", [("manifest.json", 4*1024**2), ("placement.json", 256)])
def test_token_metadata_limit_names_the_record_and_actual_ceiling(lab, tmp_path, record_name, limit):
    settings = inputs(lab)
    if record_name == "placement.json":
        settings["token_location_id"] = add(lab, tmp_path / "tokens")
    _, model = fit(lab, settings)
    path = next((lab.data_dir / "datasets").rglob(record_name))
    large = path.read_bytes().ljust(limit + 1, b" ")
    path.write_bytes(large)
    refusal = finished(lab, start_eval(lab, model, None))
    error = refusal["error"]
    assert error["code"] == "ngram_evaluation_budget" and record_name in error["message"]
    assert f"{limit:,}" in error["message"] and "reconnect" not in error["hint"].lower()
    assert path.read_bytes() == large
