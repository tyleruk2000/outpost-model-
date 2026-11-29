"""A dataset's privacy mark follows its runs to the OpenAI-compatible chat API."""

import json

import pytest

from conftest import TINY_RUN_CONFIG, copy_trained_run
from modellab.training.runs import RunStore
from test_runs_api import start, wait_for_status


DATASET_NAME = "Personal notes 📓"


def test_private_mark_is_persisted_and_returned_by_dataset_routes(lab):
    created = lab.client.post("/api/datasets", json={"name": DATASET_NAME, "private": True})
    assert created.status_code == 200, created.text
    dataset_id = created.json()["id"]
    assert created.json().get("private") is True
    assert lab.client.get(f"/api/datasets/{dataset_id}").json()["private"] is True
    assert lab.client.get("/api/datasets").json()[0]["private"] is True


def test_a_legacy_dataset_without_a_privacy_mark_remains_public(lab):
    created = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    manifest = lab.data_dir / "datasets" / created["id"] / "info.json"
    stored = json.loads(manifest.read_text())
    stored.pop("private", None)
    manifest.write_text(json.dumps(stored))
    assert lab.client.get(f"/api/datasets/{created['id']}").json().get("private") is False


def test_privacy_mark_must_be_a_boolean(lab):
    result = lab.client.post("/api/datasets", json={"name": DATASET_NAME, "private": "yes"})
    assert result.status_code == 422, result.text


@pytest.fixture
def private_run(lab):
    dataset = lab.client.post(
        "/api/datasets", json={"name": DATASET_NAME, "private": True}
    ).json()
    tokeniser = lab.client.post(
        "/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}
    ).json()
    run = start(lab, {
        **TINY_RUN_CONFIG,
        "dataset_id": dataset["id"],
        "tokeniser_id": tokeniser["id"],
        "steps": 2,
        "warmup_steps": 1,
        "eval_interval": 2,
        "checkpoint_interval": 2,
        "trained_on": {"dataset_private": False, "dataset_name": "Untrusted provenance"},
    })
    finished = wait_for_status(lab.client, run["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    return finished


def test_private_run_records_the_dataset_instead_of_trusting_client_provenance(private_run):
    config = private_run["config"]
    assert config["trained_on"].get("dataset_private") is True
    assert config["trained_on"]["dataset_name"] == DATASET_NAME
    assert config["trained_on"]["dataset_id"] == config["dataset_id"]


def test_private_mark_is_retained_when_training_again(lab, private_run):
    clone = start(lab, private_run["config"])
    assert clone["id"] != private_run["id"]
    assert clone["config"]["trained_on"].get("dataset_private") is True
    assert clone["config"]["trained_on"]["dataset_name"] == DATASET_NAME


def test_private_mark_is_retained_when_continuing_a_run(lab, private_run):
    run_id = private_run["id"]
    RunStore(lab.data_dir).set_status(run_id, "interrupted")
    resumed = lab.client.post(f"/api/runs/{run_id}/continue")
    assert resumed.status_code == 200, resumed.text
    assert resumed.json()["config"]["trained_on"].get("dataset_private") is True
    assert resumed.json()["config"]["trained_on"]["dataset_name"] == DATASET_NAME


def test_direct_model_lookup_and_listing_warn_using_recorded_dataset(lab, private_run):
    lab.client.put("/api/settings", json={"openai_api": True})
    config = private_run["config"]
    # A saved model can still be used when its source dataset is no longer usable.
    (lab.data_dir / "datasets" / config["dataset_id"] / "info.json").unlink()
    model_id = f"lab-{private_run['id']}"
    listing = lab.client.get("/v1/models").json()
    model = next(model for model in listing["data"] if model["id"] == model_id)
    warning = model.get("privacy_warning")
    assert warning and warning["code"] == "private_training_data"
    assert warning["dataset_id"] == config["dataset_id"]
    assert warning["dataset_name"] == DATASET_NAME
    assert DATASET_NAME in warning["message"] and "word for word" in warning["message"]
    assert lab.client.get(f"/v1/models/{model_id}").json() == model


@pytest.mark.parametrize("has_provenance", [False, True])
def test_old_models_can_be_listed_and_served_without_a_privacy_mark(lab, trained_files, has_provenance):
    run = copy_trained_run(trained_files, lab)
    config_path = lab.data_dir / "runs" / run["id"] / "config.json"
    stored = json.loads(config_path.read_text())
    if has_provenance:
        stored["config"]["trained_on"].pop("dataset_private", None)
    else:
        stored["config"].pop("trained_on")
    config_path.write_text(json.dumps(stored))
    lab.client.put("/api/settings", json={"openai_api": True})
    model_id = f"lab-{run['id']}"
    model = next(model for model in lab.client.get("/v1/models").json()["data"] if model["id"] == model_id)
    assert "privacy_warning" not in model
    reply = lab.client.post("/v1/chat/completions", json={
        "model": model_id,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 1,
    })
    assert reply.status_code == 200, reply.text
    native = {
        "run_id": run["id"],
        "max_new_tokens": 1,
    }
    for route, body in (
        ("/api/chat", {"messages": [{"role": "you", "text": "Hello"}]}),
        ("/api/generate", {"text": "Hello"}),
    ):
        reply = lab.client.post(route, json={**native, **body})
        assert reply.status_code == 200, reply.text


@pytest.mark.parametrize("stream", [False, True])
def test_private_completion_warns_before_serving_and_accepts_explicit_acknowledgement(lab, private_run, stream):
    lab.client.put("/api/settings", json={"openai_api": True})
    request = {
        "model": f"lab-{private_run['id']}",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 1,
        "stream": stream,
    }
    refused = lab.client.post("/v1/chat/completions", json=request)
    assert refused.status_code == 403, refused.text
    error = refused.json()["error"]
    assert error["code"] == "private_training_data" and error["param"] == "confirm_private"
    assert DATASET_NAME in error["message"] and "word for word" in error["message"]

    ambiguous = lab.client.post("/v1/chat/completions", json={**request, "confirm_private": "true"})
    assert ambiguous.status_code == 400, ambiguous.text

    confirmed = lab.client.post("/v1/chat/completions", json={**request, "confirm_private": True})
    assert confirmed.status_code == 200, confirmed.text
    if stream:
        assert confirmed.text.endswith("data: [DONE]\n\n")
    else:
        assert confirmed.json()["choices"][0]["message"]["role"] == "assistant"


@pytest.mark.parametrize(("route", "prompt"), [
    ("/api/chat", {"messages": [{"role": "you", "text": "Hello"}]}),
    ("/api/generate", {"text": "Hello"}),
])
def test_native_generation_checks_privacy_before_loading_the_model(lab, private_run, route, prompt):
    run_id = private_run["id"]
    request = {"run_id": run_id, "max_new_tokens": 1, **prompt}
    checkpoint = RunStore(lab.data_dir).checkpoint_path(run_id, private_run["checkpoints"][-1])
    saved = checkpoint.read_bytes()
    checkpoint.write_bytes(b"A checkpoint that cannot be loaded.")
    try:
        refused = lab.client.post(route, json=request)
    finally:
        checkpoint.write_bytes(saved)
    assert refused.status_code == 403, refused.text
    assert refused.headers["content-type"].startswith("application/json")
    error = refused.json()["error"]
    assert error["code"] == "private_training_data"
    assert DATASET_NAME in error["message"] and "word for word" in error["message"]
    assert "confirm_private" in error["hint"]

    ambiguous = lab.client.post(route, json={**request, "confirm_private": "true"})
    assert ambiguous.status_code == 422, ambiguous.text

    confirmed = lab.client.post(route, json={**request, "confirm_private": True})
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.headers["content-type"].startswith("text/event-stream")
    assert json.loads(confirmed.text.splitlines()[-2].removeprefix("data: "))["done"] is True
