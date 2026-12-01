"""Exact microscope requests from actual private Chat capture and native saved weights."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch

from modellab.inspect import model_prompt_forward
from modellab.model import sampling
from modellab.tokenisers.store import tokeniser_from_bytes
from test_model_prompt_forward import native_file, oracle
from test_model_targets import make_run


OBSERVE = "/api/model-prompt/observe"
MESSAGE = "🜁"  # With the authored BPE vocabulary and ten slots, the window begins mid-character.


def chat(lab, run, step, temperature, seed, limit=4):
    response = lab.client.post("/api/chat", json={
        "run_id": run, "step": step, "inspect_reply": True, "confirm_private": True,
        "messages": [{"role": "you", "text": MESSAGE}], "temperature": temperature,
        "top_k": None, "seed": seed, "max_new_tokens": limit, "use_cache": True,
    })
    assert response.status_code == 200, response.text
    first, *events, done = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert done["done"] is True
    return first, events, done


def retained_body(lab, prompt, events, at):
    source = prompt["generation"]
    run, step, revision = source["run_id"], source["step"], source["revision"]
    manifest = lab.client.post(f"/api/runs/{run}/model-state", json={
        "step": step, "expected_revision": revision, "confirm_private": True,
    })
    assert manifest.status_code == 200, manifest.text
    sequence = prompt["ids"] + [choice["token"]["id"] for choice in events[:at]]
    first = max(0, len(sequence) - prompt["window"])
    return {
        "primary": {"run_id": run, "step": step, "expected_revision": revision, "confirm_private": True},
        "input": {"kind": "ids", "ids": sequence[first:], "tokeniser_sha256": manifest.json()["tokeniser"]["sha256"],
                  "supplied_window": {"first": first, "total": len(sequence)}},
        "position": None, "window_policy": "require_fit", "view": {"kind": "prediction"},
    }


def seed_for_first_choice(probs, token):
    """Find a seed whose first native float32 uniform falls in this known interval."""
    ends = probs.cumsum(dim=0)
    lower, upper = ends[token - 1], ends[token]
    for seed in range(4096):
        point = torch.rand((), generator=torch.Generator().manual_seed(seed)) * ends[-1]
        if lower <= point < upper:
            return seed, float(point), float(lower), float(upper)
    pytest.fail("The authored distribution had no newline point among the first 4,096 seeds.")


def test_streamed_greedy_and_sampled_bpe_choices_recalculate_exact_inputs(lab, monkeypatch):
    run, *_ = make_run(lab, private=True, kind="bpe", texts=("ab é estuary " * 160, "cab reeds " * 140),
                        config={"block_size": 10, "batch_size": 2, "n_embd": 32})
    actual_windows = []
    native_next = sampling._next_logits

    def record_next(model, sequence, cache):
        actual_windows.append(sequence[-model.config.block_size:].copy())
        return native_next(model, sequence, cache)

    monkeypatch.setattr(sampling, "_next_logits", record_next)
    prompt, events, done = chat(lab, run, 0, temperature=0, seed=71)
    assert len(events) > 1, done
    assert prompt["dropped"] > 0
    assert len(actual_windows) == len(events)
    initial_windows = actual_windows.copy()

    choices = [retained_body(lab, prompt, events, at) for at in (0, 1)]
    for at, body in enumerate(choices):
        assert body["input"]["ids"] == initial_windows[at]
        assert events[at]["cache_used"] is False
    assert choices[1]["input"]["supplied_window"]["first"] == choices[0]["input"]["supplied_window"]["first"] + 1
    assert choices[1]["input"]["ids"][-1] == events[0]["token"]["id"]

    # Read the exact frozen BPE bytes independently of both routes.
    saved0 = native_file(lab.data_dir, run, 0)
    saved3 = native_file(lab.data_dir, run, 3)
    versions = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (saved0, saved3)}
    tokeniser = tokeniser_from_bytes(torch.load(saved0, weights_only=True, map_location="cpu")["tokeniser_bytes"])
    for at, body in enumerate(choices):
        window = body["input"]["ids"]
        if at == 0:
            assert tokeniser.encode(tokeniser.decode(window)) != window
        native = oracle(lab.data_dir, run, 0, window, len(window) - 1)
        reply = lab.client.post(OBSERVE, json=body)
        assert reply.status_code == 200, reply.text
        assert reply.headers["cache-control"] == "no-store"
        observed = reply.json()
        assert observed["input"]["ids"] == window
        assert any(piece["kind"] == "partial_utf8" for piece in observed["input"]["pieces"])
        assert observed["primary"]["source"]["revision"] == prompt["generation"]["revision"]
        assert observed["primary"]["evidence"]["logits"] == native["logits"].tolist()
        assert observed["primary"]["evidence"]["probabilities"] == native["probs"].tolist()
        draw = events[at]["sampling_evidence"]
        assert draw["sampled_id"] == events[at]["token"]["id"] == int(native["logits"].argmax())
        assert (draw["lower"], draw["upper"], draw["prob"]) == (0, 1, 1)
        if at == 1:
            attention = lab.client.post(OBSERVE, json={
                **body, "view": {"kind": "attention", "layer": 0, "head": 1},
            })
            assert attention.status_code == 200, attention.text
            assert attention.json()["primary"]["evidence"]["weights"] == native["attention"].tolist()
            activations = lab.client.post(OBSERVE, json={
                **body, "view": {"kind": "activations", "layer": 0, "feature_start": 2, "feature_count": 3},
            })
            assert activations.status_code == 200, activations.text
            arm = activations.json()["primary"]
            assert arm["embedding"]["token"] == native["lookup"].tolist()
            assert arm["evidence"]["blocks"][0]["values"] == native["block"].tolist()
            assert arm["evidence"]["sites"]["after_gelu"]["values"] == native["after_gelu"][2:5].tolist()

    # Select an actually seeded newline on the later saved weights, without forcing it.
    latest_prompt, probe_steps, _ = chat(lab, run, 3, temperature=1, seed=0, limit=1)
    latest0 = retained_body(lab, latest_prompt, probe_steps, 0)
    tail = latest0["input"]["ids"]
    native = oracle(lab.data_dir, run, 3, tail, len(tail) - 1)
    newline, = tokeniser.encode("\n")
    seed, point, lower, upper = seed_for_first_choice((native["logits"] / 0.8).softmax(dim=0), newline)
    actual_windows.clear()
    latest_prompt, sampled, done = chat(lab, run, 3, temperature=0.8, seed=seed)
    assert done["stop_reason"] == "newline" and done["ids"] == []
    only, = sampled
    draw = only["sampling_evidence"]
    assert only["token"]["id"] == draw["sampled_id"] == newline
    assert (draw["point"], draw["lower"], draw["upper"]) == (point, lower, upper)
    assert draw["forced"] is False and 0 < draw["prob"] < 1
    origin = retained_body(lab, latest_prompt, sampled, 0)
    assert origin["input"]["ids"] == tail == actual_windows[0]
    origin["comparison"] = choices[0]["primary"]
    observed = lab.client.post(OBSERVE, json=origin)
    assert observed.status_code == 200, observed.text
    assert observed.json()["primary"]["evidence"]["logits"] == native["logits"].tolist()
    assert observed.json()["comparison"]["source"]["step"] == 0
    assert observed.json()["primary"]["evidence"]["logits"] != observed.json()["comparison"]["evidence"]["logits"]
    assert versions == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in versions}

    incompatible, *_ = make_run(lab, config={"block_size": 10, "batch_size": 2, "n_embd": 32})
    b = lab.client.post(f"/api/runs/{incompatible}/model-state", json={"step": 0, "confirm_private": True})
    assert b.status_code == 200, b.text
    origin["comparison"] = {
        "run_id": incompatible, "step": 0, "expected_revision": b.json()["revision"], "confirm_private": True,
    }
    refused = lab.client.post(OBSERVE, json=origin)
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "prompt_sources_incompatible"
    assert set(refused.json()) == {"error"}


def test_changed_original_save_during_exact_chat_reconstruction_withholds_the_readout(lab, monkeypatch):
    run, *_ = make_run(lab, private=True, kind="bpe", texts=("ab é " * 150, "reeds " * 160),
                        config={"block_size": 10, "batch_size": 2, "n_embd": 32})
    prompt, events, _ = chat(lab, run, 0, temperature=0, seed=0, limit=1)
    body = retained_body(lab, prompt, events, 0)
    entered, release = Event(), Event()
    encode = model_prompt_forward._encode

    def hold(*args):
        encoded = encode(*args)
        entered.set()
        assert release.wait(5)
        return encoded

    original = native_file(lab.data_dir, run, 0)
    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(model_prompt_forward, "_encode", hold)
        reading = pool.submit(lab.client.post, OBSERVE, json=body)
        try:
            assert entered.wait(5)
            replacement = original.with_suffix(".new")
            replacement.write_bytes(original.read_bytes())
            replacement.replace(original)
        finally:
            release.set()
        response = reading.result(5)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "checkpoint_changed"
    assert set(response.json()) == {"error"}
    assert response.headers["cache-control"] == "no-store"

    original.unlink()
    absent = lab.client.post(OBSERVE, json=body)
    assert absent.status_code == 409, absent.text
    assert absent.json()["error"]["code"] == "checkpoint_changed"
    assert "probabilities" not in absent.text
