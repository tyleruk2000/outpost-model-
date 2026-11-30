"""A real reply keeps the sampling decision and reopens one retained pre-draw window."""
from test_generate_api import chat, ok_stream


def test_real_chat_token_reconstructs_its_own_truncated_window_and_draw(trained_lab, trained_run):
    lab, run = trained_lab, trained_run
    script = [{"role": "you", "text": "A line of prose. " * 9}]
    options = dict(inspect_reply=True, max_new_tokens=3, temperature=0.8, top_k=5)
    stream = ok_stream(chat(lab, run, script, **options))
    prompt, first, done = stream[0], stream[1], stream[-1]
    record = prompt["generation"]
    assert record["run_id"] == run["id"] and record["step"] in run["checkpoints"]
    assert record["seed"] == 1 and record["temperature"] == 0.8 and record["top_k"] == 5
    assert prompt["dropped"] > 0
    draw = first["sampling_evidence"]
    assert draw["lower"] <= draw["point"] < draw["upper"]
    assert draw["sampled_id"] == first["token"]["id"]
    assert 0 < draw["prob"] <= 1 and 0 < draw["base_prob"] <= 1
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
