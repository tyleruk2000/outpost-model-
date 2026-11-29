"""Attribution and switching parts off: which part of the model produced an answer.

`/api/inspect/attribution` splits a candidate's score into each component's direct
contribution (the final norm's scale held fixed); `/api/inspect` and `/api/generate`
take an `ablation` that switches heads, MLPs or whole blocks off.
"""

import json
import math

import pytest
import torch
from test_abilities import adapter as random_adapter
from test_abilities import ids as prompt_ids
from test_kinds import DummyKind
from test_kinds import trained_run as train_by_hand

from modellab.errors import LabError
from modellab.inspect.service import MODE_NOTES, switch_off
from modellab.kinds import registry
from modellab.training.runs import RunStore

PROMPT = "The quick brown fox"
N_LAYER, N_HEAD = 2, 2  # the tiny model the trained run uses


@pytest.fixture
def trained(trained_lab):
    """The shared app with a trained run (see conftest)."""
    return trained_lab


def ok(response) -> dict:
    assert response.status_code == 200, response.json()
    return response.json()


def error(response, status: int = 400) -> dict:
    assert response.status_code == status, response.json()
    return response.json()["error"]


def attribute(lab, run, **body):
    return lab.client.post("/api/inspect/attribution", json={"run_id": run["id"], "text": PROMPT, **body})


def inspect(lab, run, **body):
    return lab.client.post("/api/inspect", json={"run_id": run["id"], "text": PROMPT, **body})


def odds(lab, run, ablation=None, **body) -> dict:
    return ok(inspect(lab, run, parts=["odds"], ablation=ablation, **body))["odds"]


def prob_of(candidates: list[dict], token_id: int) -> float | None:
    """The probability `candidates` give `token_id`, or None if it is not listed."""
    return next((c["prob"] for c in candidates if c["id"] == token_id), None)


def every_block(mode: str = "zero") -> dict:
    return {"components": [{"kind": "block", "layer": layer} for layer in range(N_LAYER)], "mode": mode}


def generate(lab, run, **body) -> list[dict]:
    body = {"run_id": run["id"], "text": PROMPT, "max_new_tokens": 12, "seed": 1, **body}
    response = lab.client.post("/api/generate", json=body)
    assert response.status_code == 200, response.json()
    return [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]


# Attribution


def test_contributions_and_bias_sum_to_the_candidates_logit(trained, trained_run):
    result = ok(attribute(trained, trained_run))
    total = sum(c["logit"] for c in result["contributions"]) + result["bias"]
    assert total == pytest.approx(result["logit"], abs=1e-3)
    assert result["sum"] == pytest.approx(result["logit"], abs=1e-3)
    # The logit is the model's real score: the top raw candidate's, at the last token.
    top = odds(trained, trained_run)["raw"][0]
    assert result["candidate"] == {"id": top["id"], "text": top["text"]}
    assert result["logit"] == pytest.approx(top["logit"], abs=1e-4)
    assert result["prob"] == pytest.approx(top["prob"], abs=1e-4)
    assert result["position"] == len(PROMPT) - 1
    assert "direct" in result["approximation"] and "switching it off" in result["approximation"]


def test_every_component_is_listed_once(trained, trained_run):
    contributions = ok(attribute(trained, trained_run))["contributions"]
    components = [c["component"] for c in contributions]
    expected = [{"kind": "embed", "layer": None, "head": None}]
    for layer in range(N_LAYER):
        expected += [{"kind": "head", "layer": layer, "head": head} for head in range(N_HEAD)]
        expected += [{"kind": "attn_bias", "layer": layer, "head": None}, {"kind": "mlp", "layer": layer, "head": None}]
    assert components == expected
    assert all(set(c) == {"component", "logit", "logit_minus_mean"} for c in contributions)
    assert all(math.isfinite(c["logit_minus_mean"]) for c in contributions)


def test_a_chosen_candidate_and_position_and_the_runner_up(trained, trained_run):
    raw = odds(trained, trained_run, position=3)["raw"]
    result = ok(attribute(trained, trained_run, position=3, candidate=raw[4]["id"], compare=True))
    assert result["candidate"]["id"] == raw[4]["id"]
    assert result["logit"] == pytest.approx(raw[4]["logit"], abs=1e-4)
    # The runner-up is the likeliest token other than the candidate.
    runner_up = result["runner_up"]
    assert runner_up["candidate"]["id"] == raw[0]["id"]
    total = sum(c["logit"] for c in runner_up["contributions"]) + runner_up["bias"]
    assert total == pytest.approx(raw[0]["logit"], abs=1e-3)
    assert ok(attribute(trained, trained_run))["runner_up"] is None
    # The top candidate's runner-up is the second likeliest.
    assert ok(attribute(trained, trained_run, position=3, compare=True))["runner_up"]["candidate"]["id"] == raw[1]["id"]


def test_logit_minus_mean_takes_away_what_raises_every_token_alike(trained, trained_run):
    result = ok(attribute(trained, trained_run, compare=True))
    ours, theirs = result["contributions"], result["runner_up"]["contributions"]
    # The mean taken away is the part's average push over the whole vocabulary, the
    # same whichever token is asked about, so between two tokens it cancels.
    for a, b in zip(ours, theirs, strict=True):
        assert a["logit_minus_mean"] - b["logit_minus_mean"] == pytest.approx(a["logit"] - b["logit"], abs=1e-3)
    assert any(abs(c["logit"] - c["logit_minus_mean"]) > 1e-3 for c in ours)


def test_bad_candidates_and_prompts_are_refused(trained, trained_run):
    vocab_size = ok(inspect(trained, trained_run))["arch"]["vocab_size"]
    for candidate in (vocab_size, -1):
        assert error(attribute(trained, trained_run, candidate=candidate))["code"] == "bad_token"
    assert error(attribute(trained, trained_run, position=99))["code"] == "bad_position"
    assert error(attribute(trained, trained_run, text=""))["code"] == "empty_prompt"


def test_attribution_reads_ids(trained, trained_run):
    tokens = ok(inspect(trained, trained_run))["tokens"]
    by_ids = ok(trained.client.post(
        "/api/inspect/attribution", json={"run_id": trained_run["id"], "ids": [t["id"] for t in tokens]}
    ))
    assert by_ids == ok(attribute(trained, trained_run))


def test_a_model_without_layer_norm_still_attributes(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, use_layer_norm=False)
    result = ok(lab.client.post("/api/inspect/attribution", json={"run_id": run.id, "text": "To be"}))
    total = sum(c["logit"] for c in result["contributions"]) + result["bias"]
    assert total == pytest.approx(result["logit"], abs=1e-3)
    assert result["bias"] == 0


def test_a_model_without_residual_connections_is_refused_attribution_and_ablation(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, use_residual=False)
    body = {"run_id": run.id, "text": "To be"}
    refused = error(lab.client.post("/api/inspect/attribution", json=body))
    assert refused["code"] == "ability_unavailable" and "residual connections" in refused["message"]
    ablation = {"components": [{"kind": "head", "layer": 0, "head": 0}], "mode": "zero"}
    response = lab.client.post("/api/inspect", json={**body, "parts": ["odds"], "ablation": ablation})
    assert error(response)["code"] == "ability_unavailable"
    response = lab.client.post("/api/generate", json={**body, "ablation": ablation})
    assert error(response)["code"] == "ability_unavailable"
    # Without an ablation, it still answers as before.
    assert ok(lab.client.post("/api/inspect", json={**body, "parts": ["odds"]}))["odds"]


def test_a_kind_without_components_is_refused(lab):
    registry.register(DummyKind())
    try:
        store = RunStore(lab.data_dir)
        run = store.create("dummy", {"steps": 3})
        torch.save({"table": torch.zeros(26, 4)}, store.checkpoint_path(run.id, 3))
        response = lab.client.post("/api/inspect/attribution", json={"run_id": run.id, "text": "cab"})
        assert error(response)["code"] == "ability_unavailable"
        ablation = {"components": [], "mode": "zero"}
        response = lab.client.post("/api/inspect", json={"run_id": run.id, "text": "cab", "ablation": ablation})
        assert error(response)["code"] == "ability_unavailable"
    finally:
        registry.unregister("dummy")


# Switching parts off


def test_switching_off_the_top_head_lowers_the_candidates_probability(trained, trained_run):
    result = ok(attribute(trained, trained_run))
    heads = [c for c in result["contributions"] if c["component"]["kind"] == "head"]
    top = max(heads, key=lambda c: c["logit"])["component"]
    ablation = {"components": [{"kind": "head", "layer": top["layer"], "head": top["head"]}], "mode": "zero"}
    after = odds(trained, trained_run, ablation)
    before = prob_of(after["baseline"], result["candidate"]["id"])
    assert before == pytest.approx(result["prob"], abs=1e-4)
    now = prob_of(after["raw"], result["candidate"]["id"])
    assert now is None or now < before


def test_switching_off_nothing_changes_nothing(trained, trained_run):
    plain = ok(inspect(trained, trained_run, parts=["odds", "layers", "attention_row"]))
    nothing = ok(inspect(
        trained, trained_run, parts=["odds", "layers", "attention_row"], ablation={"components": [], "mode": "zero"}
    ))
    assert nothing["odds"]["raw"] == plain["odds"]["raw"] == nothing["odds"]["baseline"]
    assert nothing["layers"] == plain["layers"] and nothing["attention_row"] == plain["attention_row"]
    assert nothing["ablation"] == {"mode": "zero", "components": [], "count": 0, "note": MODE_NOTES["zero"]}
    assert "ablation" not in plain and "baseline" not in plain["odds"]


def test_every_part_reflects_the_edited_model(trained, trained_run):
    parts = ["odds", "layers", "attention_row", "attention_layer", "embeddings"]
    plain = ok(inspect(trained, trained_run, parts=parts, layer=1))
    edited = ok(inspect(trained, trained_run, parts=parts, layer=1, ablation={
        "components": [{"kind": "block", "layer": 0}], "mode": "zero",
    }))
    # The first block's output is what the second block's attention reads.
    assert edited["attention_row"][0] == plain["attention_row"][0]
    assert edited["attention_row"][1] != plain["attention_row"][1]
    assert edited["attention_layer"] != plain["attention_layer"]
    assert edited["layers"]["resid_norm"][1] != plain["layers"]["resid_norm"][1]
    assert edited["layers"]["lens"][0] == plain["layers"]["lens"][0]
    assert edited["odds"]["raw"] != plain["odds"]["raw"]
    assert edited["odds"]["baseline"] == plain["odds"]["raw"]
    # The embeddings come before any block, so switching one off leaves them alone.
    assert edited["embeddings"] == plain["embeddings"]


def test_the_response_says_what_is_switched_off(trained, trained_run):
    ablation = {
        "components": [
            {"kind": "block", "layer": 1},
            {"kind": "head", "layer": 1, "head": 0},  # already in the block: counted once
            {"kind": "mlp", "layer": 0},
        ],
        "mode": "mean",
    }
    understood = ok(inspect(trained, trained_run, ablation=ablation))["ablation"]
    assert understood == {
        "mode": "mean",
        "components": [
            {"kind": "head", "layer": 1, "head": 0},
            {"kind": "head", "layer": 1, "head": 1},
            {"kind": "attn_bias", "layer": 1, "head": None},
            {"kind": "mlp", "layer": 1, "head": None},
            {"kind": "mlp", "layer": 0, "head": None},
        ],
        "count": 5,
        "note": MODE_NOTES["mean"],
    }


def test_switching_everything_off_still_gives_finite_odds(trained, trained_run):
    for mode in ("zero", "mean"):
        result = odds(trained, trained_run, every_block(mode))
        assert all(math.isfinite(c["logit"]) and math.isfinite(c["prob"]) for c in result["raw"])
        assert sum(c["prob"] for c in result["raw"]) <= 1 + 1e-3


def test_mean_and_zero_differ(trained, trained_run):
    ablation = {"components": [{"kind": "mlp", "layer": 1}, {"kind": "head", "layer": 0, "head": 1}]}
    zero = odds(trained, trained_run, {**ablation, "mode": "zero"})["raw"]
    mean = odds(trained, trained_run, {**ablation, "mode": "mean"})["raw"]
    assert zero != mean


def test_switching_off_a_whole_block_equals_removing_it():
    gpt = random_adapter()
    ids = prompt_ids()
    for layer in range(N_LAYER):
        ablation, _ = switch_off(gpt, {"components": [{"kind": "block", "layer": layer}], "mode": "zero"})
        switched_off = gpt.forward(ids, set(), ablation)["logits"]  # (T, V)
        kept = gpt.model.blocks
        try:
            gpt.model.blocks = torch.nn.ModuleList(block for index, block in enumerate(kept) if index != layer)
            removed = gpt.forward(ids, set())["logits"]  # (T, V)
        finally:
            gpt.model.blocks = kept
        assert torch.allclose(switched_off, removed, atol=1e-5)


def test_a_block_in_a_model_without_mlps_is_its_heads_and_bias():
    gpt = random_adapter(use_mlp=False)
    _, understood = switch_off(gpt, {"components": [{"kind": "block", "layer": 0}], "mode": "zero"})
    assert [c["kind"] for c in understood["components"]] == ["head", "head", "attn_bias"]
    with pytest.raises(LabError) as caught:
        switch_off(gpt, {"components": [{"kind": "mlp", "layer": 0}], "mode": "zero"})
    assert caught.value.code == "bad_ablation" and "MLP" in caught.value.message


@pytest.mark.parametrize(
    ("component", "words"),
    [
        ({"kind": "head", "layer": 2, "head": 0}, "no layer 2"),
        ({"kind": "block", "layer": -1}, "no layer -1"),
        ({"kind": "head", "layer": 0, "head": 2}, "no head 2"),
        ({"kind": "head", "layer": 0}, "which head"),
        ({"kind": "mlp", "layer": 0, "head": 1}, "has no heads"),
        ({"kind": "block", "layer": 0, "head": 1}, "whole block"),
    ],
)
def test_a_component_the_model_lacks_is_refused(trained, trained_run, component, words):
    refused = error(inspect(trained, trained_run, ablation={"components": [component], "mode": "zero"}))
    assert refused["code"] == "bad_ablation" and words in refused["message"]


def test_a_malformed_ablation_is_refused_before_it_runs(trained, trained_run):
    too_many = [{"kind": "head", "layer": 0, "head": 0}] * 201
    for ablation in (
        {"components": too_many, "mode": "zero"},
        {"components": [], "mode": "half"},
        {"components": [{"kind": "neuron", "layer": 0}], "mode": "zero"},
    ):
        assert error(inspect(trained, trained_run, ablation=ablation), 422)["code"] == "invalid_request"
    assert ok(inspect(trained, trained_run, ablation={"components": too_many[:200], "mode": "zero"}))


# Generation


def test_generation_with_a_part_switched_off_runs_and_differs(trained, trained_run):
    plain = generate(trained, trained_run)
    edited = generate(trained, trained_run, ablation=every_block())
    assert plain[-1]["ablated"] is False and edited[-1]["ablated"] is True
    assert edited[-1]["text"] != plain[-1]["text"]
    # It runs without the cache, and each step says so.
    assert all(step["cache_used"] is False for step in edited[:-1])


def test_generation_refuses_a_bad_ablation_before_the_stream(trained, trained_run):
    response = trained.client.post("/api/generate", json={
        "run_id": trained_run["id"], "text": PROMPT,
        "ablation": {"components": [{"kind": "head", "layer": 5, "head": 0}], "mode": "zero"},
    })
    assert error(response)["code"] == "bad_ablation"



def test_generation_with_an_ablation_takes_forced_tokens_and_ids(trained, trained_run):
    ids = trained.client.post(f"/api/runs/{trained_run['id']}/encode", json={"text": PROMPT}).json()["tokens"]
    ids = [token["id"] for token in ids]
    forced = {2: ids[0], 5: ids[1]}
    by_ids = generate(trained, trained_run, text=None, ids=ids, ablation=every_block(), forced=forced)
    by_text = generate(trained, trained_run, ablation=every_block(), forced=forced)
    assert by_ids[-1]["ablated"] is True
    for steps in (by_ids, by_text):
        assert steps[2]["token"]["id"] == ids[0] and steps[5]["token"]["id"] == ids[1]
        assert all(step["cache_used"] is False for step in steps[:-1])
    # The same tokens either way: the ids are the text's own encoding.
    assert [s["token"]["id"] for s in by_ids[:-1]] == [s["token"]["id"] for s in by_text[:-1]]


def test_generation_with_nothing_switched_off_is_not_ablated(trained, trained_run):
    steps = generate(trained, trained_run, ablation={"components": [], "mode": "zero"})
    assert steps[-1]["ablated"] is False
    # Nothing to switch off: the cache is used as usual.
    assert steps[-1]["text"] == generate(trained, trained_run)[-1]["text"]
    assert any(step["cache_used"] for step in steps[:-1])


def test_a_negative_head_is_refused(trained, trained_run):
    ablation = {"components": [{"kind": "head", "layer": 0, "head": -1}], "mode": "zero"}
    refused = error(inspect(trained, trained_run, ablation=ablation))
    assert refused["code"] == "bad_ablation" and "no head -1" in refused["message"]
    response = trained.client.post("/api/generate", json={"run_id": trained_run["id"], "text": PROMPT, "ablation": ablation})
    assert error(response)["code"] == "bad_ablation"


def test_the_echo_says_a_mean_mode_block_keeps_its_average_output(trained, trained_run):
    mean = ok(inspect(trained, trained_run, ablation=every_block("mean")))["ablation"]
    assert "average" in mean["note"] and "attention bias" in mean["note"]
    zero = ok(inspect(trained, trained_run, ablation=every_block("zero")))["ablation"]
    assert "zero" in zero["note"]


def test_a_model_says_whether_it_has_mlps():
    assert random_adapter().describe()["has_mlp"] is True
    assert random_adapter(use_mlp=False).describe()["has_mlp"] is False
