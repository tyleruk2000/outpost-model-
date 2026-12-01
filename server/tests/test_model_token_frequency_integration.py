"""Real saved inputs are reverified before counting, reuse and publication."""
import hashlib
import json
import os
import time
from base64 import b64decode
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from test_model_targets import make_run, native_source, saved, source
from test_reset_data import reset

from modellab.datasets import encoded, store as datasets
from modellab.inspect import checkpoint_decode, model_targets, model_token_frequency_jobs
from modellab.kinds import registry
from modellab.tokenisers.store import tokeniser_from_bytes

API = "/api/model-token-frequencies"


def post(lab, action, body, status=200):
    response = lab.client.post(f"{API}/{action}", json=body)
    assert response.status_code == status, response.text
    assert response.headers["Cache-Control"] == "no-store"
    return response.json()


def start(lab, pinned, split="train"):
    body = {"source": pinned, "split": split, "scope": "exact"}
    initial = post(lab, "start", body, 202)
    assert initial.keys() == {"token", "state", "phase"} and initial["phase"] == "verifying"
    return {**body, "token": initial["token"]}


def wait(lab, ticket, state="ready"):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = post(lab, "status", ticket)
        assert not ({"counts", "vocabulary", "input", "source"} & result.keys())
        if result["state"] != "running":
            assert result["state"] == state, result
            return result
        time.sleep(.01)
    pytest.fail("The frequency job did not settle.")


def test_checkpoint_and_snapshot_claims_equal_the_frozen_native_id_vector(lab, monkeypatch):
    run_id, dataset, tokeniser = make_run(lab, kind="bpe", texts=("ab " * 500, "ab " * 300 + "🌙é" * 10))
    _, initial = saved(lab, run_id, 0)
    frozen = tokeniser_from_bytes(initial["tokeniser_bytes"])
    expected = {split: Counter(native_source(lab, run_id, dataset, tokeniser, split).tolist()) for split in ("train", "val")}
    pinned_sources = [source(lab, run_id, step) for step in (0, 2)]
    catalogue_entry = lab.data_dir / "tokenisers" / tokeniser / "tokeniser.json"
    catalogue_entry.write_text('{"type":"char","chars":["q"]}', encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("the frequency path opened weights or encoded the current dataset")

    monkeypatch.setattr(torch, "load", unexpected)
    monkeypatch.setattr(encoded, "token_source", unexpected)
    for pinned, split, format_ in zip(pinned_sources, ("train", "val"), ("checkpoint", "snapshot"), strict=True):
        ticket = start(lab, pinned, split)
        wait(lab, ticket)
        result = post(lab, "result", ticket)
        assert result["source"] == {"run_id": run_id, "step": pinned["step"],
                                    "revision": pinned["expected_revision"], "format": format_}
        assert result["split"] == split and result["scope"] == "exact"
        assert result["observed_ids"] == sum(expected[split].values())
        assert result["counts"] == [expected[split][id_] for id_ in range(frozen.vocab_size)]
        assert list(map(b64decode, result["vocabulary"]["pieces"])) == [
            frozen._token_bytes(id_) for id_ in range(frozen.vocab_size)
        ]
        assert result["vocabulary"]["sha256"] == hashlib.sha256(initial["tokeniser_bytes"]).hexdigest()
        assert result["input"]["dataset_id"] == dataset
        assert result["counts"].count(0) > 200
        unavailable = post(lab, "result", ticket, 404)
        assert unavailable["error"]["code"] == "token_frequency_job_unavailable"


def test_matching_cache_reverifies_actual_saved_ids_and_claim_checks_after_ready(lab):
    run_id, dataset, tokeniser = make_run(lab)
    pinned = source(lab, run_id)
    initial = start(lab, pinned)
    wait(lab, initial)
    assert post(lab, "result", initial)["observed_ids"] > 0

    cached = start(lab, pinned)
    wait(lab, cached)
    folder = encoded.shard_folder(lab.data_dir, dataset, tokeniser)
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text())
    entry = record["splits"]["train"]["shards"][0]
    shard = folder / entry["file"]
    original = shard.read_bytes()
    raw = (b"\x00\x00" if original[:2] != b"\x00\x00" else b"\x01\x00") + original[2:]
    shard.write_bytes(raw)
    entry["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest.write_text(json.dumps(record), encoding="utf-8")

    failed = post(lab, "result", cached, 409)
    assert failed.keys() == {"error"} and failed["error"]["code"] == "input_evidence_mismatch"
    next_job = start(lab, pinned)
    failure = wait(lab, next_job, "failed")
    assert failure["error"]["code"] == "input_evidence_mismatch"
    assert shard.read_bytes() == raw


@pytest.mark.parametrize(("disruption", "status", "code", "hint"), [
    ("oversize", 413, "dataset_metadata_too_large", "Choose a save with a smaller dataset catalogue."),
    ("damaged", 409, "dataset_unreadable", "Restore the saved dataset catalogue or choose another save."),
    ("changed", 409, "dataset_metadata_changed", "Wait for dataset catalogue changes to finish, then count again."),
])
def test_bounded_catalogue_errors_survive_warm_count_and_ready_claim(lab, monkeypatch, disruption, status, code, hint):
    run_id, dataset, _ = make_run(lab, private=True)
    pinned = source(lab, run_id)
    path = lab.data_dir / "datasets" / dataset / "info.json"
    healthy = path.read_bytes()
    private_looking = b"/private/authored-notes.txt"

    @contextmanager
    def disrupt():
        try:
            if disruption == "oversize":
                path.write_bytes(healthy + b" " * (4 * 1024**2) + private_looking)
                yield
            elif disruption == "damaged":
                path.write_bytes(b'{"label": "' + private_looking)
                yield
            else:
                original = path.stat()
                reads = 0

                def change_on_second_stat(fd):
                    nonlocal reads
                    info = os.fstat(fd)
                    if (info.st_dev, info.st_ino) == (original.st_dev, original.st_ino):
                        reads += 1
                        if reads == 2:
                            # Mutate the open record, then let the real bounded reader reject its changed version.
                            path.write_bytes(healthy + b" " + private_looking)
                            return os.fstat(fd)
                    return info

                with monkeypatch.context() as patch:
                    patch.setattr(datasets, "os", SimpleNamespace(fstat=change_on_second_stat))
                    yield
                assert reads == 2
        finally:
            path.write_bytes(healthy)

    def assert_safe(problem):
        assert problem["code"] == code and problem["hint"] == hint
        assert "catalogue" in problem["message"]
        assert private_looking.decode() not in json.dumps(problem)
        assert str(path) not in json.dumps(problem)

    def prime_cache():
        initial = start(lab, pinned)
        wait(lab, initial)
        assert post(lab, "result", initial)["counts"]

    prime_cache()
    with disrupt():
        failed = wait(lab, start(lab, pinned), "failed")
        assert_safe(failed["error"])

    prime_cache()
    with monkeypatch.context() as patch:
        def counting_again(*args, **kwargs):
            pytest.fail("a verified warm count should use the existing numeric vector")
        patch.setattr(model_token_frequency_jobs, "count_verified_ids", counting_again)
        cached = start(lab, pinned)
        wait(lab, cached)
        with disrupt():
            failed = post(lab, "result", cached, status)
            assert failed.keys() == {"error"}
            assert_safe(failed["error"])


def test_checkpoint_work_limit_keeps_its_public_reason_in_status_and_claim(lab, monkeypatch):
    run_id, _, _ = make_run(lab)
    pinned = source(lab, run_id)
    ready = start(lab, pinned)
    wait(lab, ready)
    # Tighten the actual archive admission after a valid checkpoint is ready.
    monkeypatch.setattr(checkpoint_decode, "MAX_RECORDS", 1)
    refused = post(lab, "result", ready, 413)
    failed = wait(lab, start(lab, pinned), "failed")
    for problem in (refused["error"], failed["error"]):
        assert problem["code"] == "checkpoint_too_large"
        assert problem["hint"] == "Choose a smaller saved step."
        assert str(lab.data_dir) not in json.dumps(problem)


def test_privacy_drift_after_start_is_refused_before_opening_prepared_text(lab, monkeypatch):
    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id)
    ticket = start(lab, pinned)
    wait(lab, ticket)
    info = datasets.read_dataset(lab.data_dir, dataset)
    info_file = lab.data_dir / "datasets" / dataset / "info.json"
    datasets._write_json(info_file, asdict(replace(info, private=True)))

    calls = []
    def unexpected(*args, **kwargs):
        calls.append(args)
        raise AssertionError("opened private prepared data after a policy change")

    monkeypatch.setattr(model_targets, "read_prepared", unexpected)
    refused = post(lab, "result", ticket, 409)
    assert refused.keys() == {"error"} and refused["error"]["code"] == "input_evidence_mismatch"
    without_consent = start(lab, {**pinned, "confirm_private": False})
    assert wait(lab, without_consent, "failed")["error"]["code"] == "input_evidence_mismatch"
    assert calls == []


def test_recorded_private_count_and_run_invalidation_remain_source_bound(lab):
    run_id, _, _ = make_run(lab, private=True)
    pinned = source(lab, run_id)
    refused = start(lab, {**pinned, "confirm_private": False})
    assert wait(lab, refused, "failed")["error"]["code"] == "private_training_data"
    ready = start(lab, pinned)
    wait(lab, ready)
    registry.forget_adapters(run_id)
    assert post(lab, "result", ready, 404)["error"]["code"] == "token_frequency_job_unavailable"
    ready = start(lab, pinned)
    wait(lab, ready)
    assert post(lab, "result", ready)["counts"]


def test_legacy_metadata_with_no_current_comparable_fingerprint_is_unavailable(lab, monkeypatch):
    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id)
    info = datasets.read_dataset(lab.data_dir, dataset)
    legacy = replace(info, format_version=1, fingerprint=None, data_files=[])
    datasets._write_json(lab.data_dir / "datasets" / dataset / "info.json", asdict(legacy))
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(args)
        raise AssertionError("opened a split whose dataset fingerprint could not be compared")
    monkeypatch.setattr(model_targets, "read_prepared", unexpected)
    failure = wait(lab, start(lab, pinned), "failed")
    assert failure["error"]["code"] == "saved_input_fingerprint_unavailable"
    assert "fingerprint" in failure["error"]["message"]
    assert calls == []


def test_file_changes_during_claim_packing_invalidate_the_claim(lab, monkeypatch):
    run_id, dataset, tokeniser = make_run(lab)
    pinned = source(lab, run_id)
    ready = start(lab, pinned)
    wait(lab, ready)
    folder = encoded.shard_folder(lab.data_dir, dataset, tokeniser)
    shard = next(folder.glob("train-*.bin"))
    pack = model_token_frequency_jobs.frequency_result

    def pack_and_replace(*args, **kwargs):
        answer = pack(*args, **kwargs)
        raw = shard.read_bytes()
        backup = shard.with_suffix(".recorded")
        shard.rename(backup)
        shard.write_bytes(raw)
        return answer

    monkeypatch.setattr(model_token_frequency_jobs, "frequency_result", pack_and_replace)
    refused = post(lab, "result", ready, 409)
    assert refused.keys() == {"error"} and refused["error"]["code"] == "token_files_unavailable"


def test_late_privacy_change_never_prompts_to_confirm_a_different_input(lab, monkeypatch):
    run_id, dataset, _ = make_run(lab)
    pinned = source(lab, run_id, consent=False)
    ready = start(lab, pinned)
    wait(lab, ready)
    claim = model_targets._capture_dataset_claim
    info_file = lab.data_dir / "datasets" / dataset / "info.json"

    def wrap(data_dir, info, consent, **kwargs):
        check = claim(data_dir, info, consent, **kwargs)

        def change_before_receipt_check():
            datasets._write_json(info_file, asdict(replace(info, private=True)))
            check()

        return change_before_receipt_check

    monkeypatch.setattr(model_targets, "_capture_dataset_claim", wrap)
    refused = post(lab, "result", ready, 409)
    assert refused.keys() == {"error"} and refused["error"]["code"] == "input_evidence_mismatch"


def test_reset_is_busy_until_cancelled_reader_settles_and_revokes_ready_receipts(lab, monkeypatch):
    run_id, _, _ = make_run(lab)
    pinned = source(lab, run_id)
    entered, release = Event(), Event()
    prepare = model_targets.read_prepared

    def pause(*args, check_stop, **kwargs):
        entered.set()
        assert release.wait(8)
        check_stop()
        return prepare(*args, check_stop=check_stop, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(model_targets, "read_prepared", pause)
        paused = start(lab, pinned)
        try:
            assert entered.wait(8)
            stopped = post(lab, "cancel", paused)
            assert stopped["state"] == "cancelled"
            busy = reset(lab)
            assert busy.status_code == 409 and busy.json()["error"]["code"] == "reset_busy"
        finally:
            release.set()
        deadline = time.monotonic() + 8
        while lab.app.state.token_frequency_jobs.occupied and time.monotonic() < deadline:
            time.sleep(.002)
        assert not lab.app.state.token_frequency_jobs.occupied

    ready = start(lab, pinned)
    wait(lab, ready)
    result = reset(lab)
    assert result.status_code == 200, result.text
    assert post(lab, "result", ready, 404)["error"]["code"] == "token_frequency_job_unavailable"
