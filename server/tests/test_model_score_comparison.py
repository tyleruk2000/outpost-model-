"""Native oracles for a comparison on an actually held-back shared target set."""

import math

import pytest
import torch
from fastapi.testclient import TestClient

from modellab.inspect import checkpoint
from modellab.inspect.model_targets import open_verified_input
from modellab.model.gpt import GPT
from modellab.training.loop import model_config
from test_model_prompt_forward import native_file, pin, saved_runs  # noqa: F401
from test_model_prompt_routes import app_for, assert_error

SCORE = "/api/model-prompt/score-matched"


def paired(folder, run, *, history=4, targets=8):
    return {
        "primary": {**pin(folder, run, 0), "format": "checkpoint"},
        "comparison": {**pin(folder, run, 2), "format": "snapshot"},
        "history": history, "targets": targets,
    }


def read_prefix(folder, source, count):
    request = checkpoint.StateRequest(step=source["step"], format=source["format"],
                                      expected_revision=source["expected_revision"], confirm_private=True)

    def read(inputs):
        with open_verified_input(folder, inputs, "val", confirm_private=True, check_stop=lambda: None, exact_dataset=True) as (reader, recheck):
            ids = reader[:count].tolist()
            recheck()
            return ids, inputs.val.ids_sha256

    return checkpoint.observe_inputs(folder, checkpoint.Source(source["run_id"], request), read)


def direct_losses(folder, run, step, prefix, history):
    saved = torch.load(native_file(folder, run, step), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = GPT(model_config(saved["config"], saved["config"]["vocab_size"])).eval()
        model.load_state_dict(saved["model"])
    with torch.inference_mode():
        return [
            -model(torch.tensor([prefix[max(0, i - history):i]]))[0][0, -1].double().log_softmax(dim=-1)[token].item()
            for i, token in enumerate(prefix) if i
        ]


def test_compares_the_same_actual_validation_targets_and_common_histories(saved_runs):
    folder, run, *_ = saved_runs
    body = paired(folder, run)
    ids, validation_digest = read_prefix(folder, body["primary"], 9)
    before = [native_file(folder, run, step).read_bytes() for step in (0, 2)]
    rng = torch.get_rng_state().clone()
    with TestClient(app_for(folder)) as client:
        response = client.post(SCORE, json=body)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    score = response.json()
    assert score["metric"] == "nats_per_target"
    assert score["population"]["split"] == "validation"
    assert score["population"]["ids_sha256"] == validation_digest
    assert score["population"]["targets"] == 8
    assert score["population"]["max_history"] == 4
    assert [row["target"]["id"] for row in score["examples"]] == ids[1:]
    assert [row["history"] for row in score["examples"]] == [min(i, 4) for i in range(1, 9)]
    for name, step in (("primary", 0), ("comparison", 2)):
        losses = direct_losses(folder, run, step, ids, 4)
        assert score[name]["source"]["revision"] == body[name]["expected_revision"]
        assert score[name]["source"]["format"] == body[name]["format"]
        assert score[name]["mean_nats_per_target"] == pytest.approx(math.fsum(losses) / len(losses), abs=1e-6)
        assert [row[f"{name}_loss"] for row in score["examples"]] == pytest.approx(losses, abs=1e-6)
    assert torch.equal(rng, torch.get_rng_state())
    assert [native_file(folder, run, step).read_bytes() for step in (0, 2)] == before


@pytest.mark.parametrize("failure", ["privacy", "wrong-format", "different-split", "context"])
def test_preflights_every_arm_before_native_forward(saved_runs, monkeypatch, failure):
    folder, run, switched, bpe = saved_runs
    body = paired(folder, run)
    if failure == "privacy":
        body["comparison"]["confirm_private"] = False
        expected = ("private_training_data", 403)
    elif failure == "wrong-format":
        body["comparison"]["format"] = "checkpoint"
        expected = ("checkpoint_changed", 409)
    elif failure == "different-split":
        body["comparison"] = {**pin(folder, bpe, 0), "format": "checkpoint"}
        expected = ("matched_score_incompatible", 409)
    else:
        body["history"] = 128
        expected = ("matched_score_incompatible", 409)

    def forbidden(*_, **__):
        pytest.fail("A failed pair reached the native forward pass.")

    monkeypatch.setattr(GPT, "forward", forbidden)
    with TestClient(app_for(folder)) as client:
        assert_error(client.post(SCORE, json=body), *expected)
