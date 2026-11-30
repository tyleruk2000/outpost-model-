"""Abilities, and each component's own addition to the residual stream.

A kind lists the optional views it can offer; a loaded model lists the ones its own
build allows. The GPT's adapter splits the final residual stream into the embeddings,
every head, every attention bias and every MLP, and gives what is needed to push one
of them through the final norm (with its scale held fixed) and the unembedding.
"""

import threading

import pytest
import torch
from test_kinds import DummyAdapter, DummyKind
from test_kinds import trained_run as train_by_hand

from modellab.datasets.store import SAMPLE_PATH
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.kinds.base import ABILITIES, require_ability
from modellab.kinds.gpt_kind import GPTAdapter, GPTKind
from modellab.model.edits import Edits
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser

GPT_ABILITIES = ["surprise", "components", "neurons", "timeline", "walkthrough", "one_step"]
TOKENISER = CharTokeniser.train(SAMPLE_PATH.read_text(encoding="utf-8")[:3000])
PROMPT = "To be, or not to be"


@pytest.fixture
def dummy():
    """The test `DummyKind`, registered for one test."""
    kind = DummyKind()
    registry.register(kind)
    yield kind
    registry.unregister(kind.id)


def adapter(**changes) -> GPTAdapter:
    """A tiny GPT with every weight and bias random (a fresh model's biases are all
    zero and its norms the identity, which would hide mistakes), in evaluation mode."""
    torch.manual_seed(0)
    config = GPTConfig(vocab_size=TOKENISER.vocab_size, **{**PRESETS["tiny"], **changes})
    model = GPT(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.2)
    return GPTAdapter(model.eval(), TOKENISER)


def ids() -> list[int]:
    return TOKENISER.encode(PROMPT)


def summed(parts: dict) -> torch.Tensor:
    """Every component's addition, added up: (T, C)."""
    return parts["embed"] + parts["heads"].sum((0, 1)) + parts["attn_bias"].sum(0) + parts["mlps"].sum(0)


# Abilities


def test_the_gpt_kind_lists_its_abilities():
    assert GPTKind().abilities == GPT_ABILITIES


def test_api_kinds_lists_each_kinds_abilities(lab):
    kinds = {kind["id"]: kind for kind in lab.client.get("/api/kinds").json()}
    assert kinds["gpt"]["abilities"] == GPT_ABILITIES


def test_a_full_model_reports_every_ability():
    assert adapter().describe()["abilities"] == GPT_ABILITIES


def test_a_model_reports_only_the_abilities_its_build_allows():
    assert "neurons" not in adapter(use_mlp=False).describe()["abilities"]
    assert "components" in adapter(use_mlp=False).describe()["abilities"]
    assert "components" not in adapter(use_residual=False).describe()["abilities"]
    assert "neurons" in adapter(use_residual=False).describe()["abilities"]
    assert "surprise" not in adapter(use_causal_mask=False).describe()["abilities"]
    assert adapter().describe()["unavailable"] == {}


@pytest.mark.parametrize(
    ("changes", "ability", "words"),
    [
        ({"use_residual": False}, "components", "residual connections"),
        ({"use_mlp": False}, "neurons", "MLP layers"),
        ({"use_causal_mask": False}, "surprise", "causal mask"),
    ],
)
def test_a_model_says_why_it_lacks_an_ability_and_require_ability_refuses_with_it(changes, ability, words):
    gpt = adapter(**changes)
    reason = gpt.describe()["unavailable"][ability]
    assert words in reason and reason.endswith(".") and reason[0].isupper()
    assert set(gpt.describe()["unavailable"]) == {ability}
    with pytest.raises(LabError) as caught:
        require_ability(gpt, ability)
    assert caught.value.code == "ability_unavailable"
    assert caught.value.message == reason
    assert "offers this view" in caught.value.hint
    assert "switched on" not in caught.value.hint


def test_require_ability_returns_an_adapter_that_has_it():
    gpt = adapter()
    assert require_ability(gpt, "components") is gpt
    assert require_ability(gpt, "neurons") is gpt


def test_require_ability_refuses_a_kind_that_lacks_it_naming_the_kind(dummy):
    dummy = DummyAdapter(torch.zeros(26, 4))
    with pytest.raises(LabError) as caught:
        require_ability(dummy, "components")
    assert caught.value.code == "ability_unavailable"
    assert caught.value.message == (
        "Models of kind “Counting dummy” cannot show how much each part of the model added to an answer, "
        "or what happens when parts are switched off."
    )
    assert "Text generator (GPT)" in caught.value.hint


class ListsButLacks(GPTAdapter):
    """An adapter that lists `components` but has no `components` method."""

    components = None


def test_require_ability_refuses_an_adapter_without_the_methods_it_lists():
    gpt = adapter()
    lacking = ListsButLacks(gpt.model, gpt.tokeniser)
    with pytest.raises(LabError) as caught:
        require_ability(lacking, "components")
    assert caught.value.code == "ability_unavailable"


def test_every_ability_phrase_reads_after_cannot_show():
    for what in ABILITIES.values():
        assert what[0].islower() and not what.endswith(".") and ", and " not in what


def test_inspect_reports_why_an_ability_is_missing(lab, ctx_factory):
    run = train_by_hand(lab, ctx_factory, use_residual=False)
    response = lab.client.post("/api/inspect", json={"run_id": run.id, "text": "To be", "parts": ["odds"]})
    assert response.status_code == 200, response.json()
    arch = response.json()["arch"]
    assert "components" not in arch["abilities"]
    assert "residual connections" in arch["unavailable"]["components"]


# Components


def test_components_have_the_documented_shapes():
    gpt = adapter()
    parts = gpt.components(ids())
    L, H, C, T = 2, 2, 64, len(ids())
    assert parts["embed"].shape == (T, C)
    assert parts["heads"].shape == (L, H, T, C)
    assert parts["attn_bias"].shape == (L, T, C)
    assert parts["mlps"].shape == (L, T, C)
    assert parts["final_bias_logits"].shape == (TOKENISER.vocab_size,)
    assert torch.equal(parts["unembedding"], gpt.model.head.weight.detach())
    scale = parts["final_scale"]
    assert scale["mean_removed"] is True
    assert scale["std"].shape == (T, 1)
    assert scale["weight"].shape == scale["bias"].shape == (C,)
    assert all(not value.requires_grad and value.device.type == "cpu"
               for value in (parts["embed"], parts["heads"], parts["mlps"], scale["std"]))
    # The bias is the same vector at every position.
    assert torch.equal(parts["attn_bias"][0, 0], parts["attn_bias"][0, -1])


@pytest.mark.parametrize("changes", [{}, {"use_layer_norm": False}, {"use_position": False}, {"tie_weights": False}])
def test_components_sum_to_the_final_residual_stream(changes):
    gpt = adapter(**changes)
    final = gpt.forward(ids(), {"resid"})["resid"][-1]  # (T, C)
    assert torch.allclose(summed(gpt.components(ids())), final, atol=1e-4)


def test_unembedding_the_summed_components_gives_the_logits():
    gpt = adapter()
    logits = gpt.forward(ids(), set())["logits"]
    assert torch.allclose(gpt.unembed(summed(gpt.components(ids()))), logits, atol=1e-4)


@pytest.mark.parametrize("changes", [{}, {"use_layer_norm": False}])
def test_contributions_through_the_fixed_final_scale_sum_to_the_logits(changes):
    """Each component pushed through the final norm with its scale held fixed, then the
    output projection; with the norm's bias through the projection, they add up to the
    logits exactly (this is what the docstring of `components` promises)."""
    gpt = adapter(**changes)
    parts = gpt.components(ids())
    scale = parts["final_scale"]
    W = parts["unembedding"]  # (V, C)

    def through_norm(x: torch.Tensor) -> torch.Tensor:  # (..., T, C) -> (..., T, C)
        if scale["mean_removed"]:
            x = x - x.mean(dim=-1, keepdim=True)
        return x / scale["std"] * scale["weight"]

    each = [parts["embed"], *parts["heads"].flatten(0, 1), *parts["attn_bias"], *parts["mlps"]]
    total = sum(through_norm(part) @ W.T for part in each) + parts["final_bias_logits"]  # (T, V)
    logits = gpt.forward(ids(), set())["logits"]
    assert torch.allclose(total, logits, atol=1e-4)


def test_a_model_without_layer_norm_has_an_identity_final_scale():
    parts = adapter(use_layer_norm=False).components(ids())
    scale = parts["final_scale"]
    assert scale["mean_removed"] is False
    assert torch.equal(scale["std"], torch.ones(len(ids()), 1))
    assert torch.equal(scale["weight"], torch.ones(64)) and torch.equal(scale["bias"], torch.zeros(64))
    assert torch.equal(parts["final_bias_logits"], torch.zeros(TOKENISER.vocab_size))


def test_a_model_without_mlps_reports_zero_mlp_contributions():
    gpt = adapter(use_mlp=False)
    parts = gpt.components(ids())
    assert torch.equal(parts["mlps"], torch.zeros(2, len(ids()), 64))
    final = gpt.forward(ids(), {"resid"})["resid"][-1]
    assert torch.allclose(summed(parts), final, atol=1e-4)


def test_a_model_without_residual_connections_cannot_be_split():
    with pytest.raises(LabError) as caught:
        adapter(use_residual=False).components(ids())
    assert caught.value.code == "ability_unavailable"
    assert "residual" in caught.value.message


def test_a_heads_contribution_is_what_switching_it_off_takes_away():
    """In the last layer of an attention-only model nothing reads a head's output but
    the final norm, so zeroing it removes exactly its contribution from the final stream."""
    gpt = adapter(use_mlp=False)
    parts = gpt.components(ids())
    last = gpt.model.config.n_layer - 1
    ablation = {"components": [{"kind": "head", "layer": last, "head": 1}], "mode": "zero"}
    final = gpt.forward(ids(), {"resid"})["resid"][-1]
    without = gpt.forward(ids(), {"resid"}, ablation=ablation)["resid"][-1]
    assert torch.allclose(final - without, parts["heads"][last, 1], atol=1e-4)


def test_components_and_activations_refuse_a_model_in_training_mode():
    gpt = adapter()
    gpt.model.train()
    with pytest.raises(ValueError, match="evaluation mode"):
        gpt.components(ids())
    with pytest.raises(ValueError, match="evaluation mode"):
        gpt.mlp_activations(ids())


def test_components_and_a_plain_forward_at_the_same_time_give_what_each_gives_alone():
    """The adapter is shared between requests: the hooks `components` sets must record
    only its own pass, and must not touch a `forward` running on another thread."""
    gpt = adapter()
    long_ids = (TOKENISER.encode(PROMPT * 3))[:60]
    alone_parts = gpt.components(ids())
    alone_logits = gpt.forward(long_ids, set())["logits"]
    barrier = threading.Barrier(2)
    results: dict = {"parts": [], "logits": []}

    def split():
        barrier.wait()
        for _ in range(20):
            results["parts"].append(gpt.components(ids()))

    def plain():
        barrier.wait()
        for _ in range(20):
            results["logits"].append(gpt.forward(long_ids, set())["logits"])

    threads = [threading.Thread(target=split), threading.Thread(target=plain)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results["parts"]) == len(results["logits"]) == 20
    for parts in results["parts"]:
        for key in ("embed", "heads", "attn_bias", "mlps"):
            assert torch.allclose(parts[key], alone_parts[key], atol=1e-6)
    assert all(torch.allclose(logits, alone_logits, atol=1e-6) for logits in results["logits"])
    # No hook is left behind on the model.
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in gpt.model.modules())


def test_components_refuse_a_prompt_longer_than_the_context():
    with pytest.raises(LabError) as caught:
        adapter().components([0] * 65)
    assert caught.value.code == "bad_prompt"


# MLP activations


def test_mlp_activations_are_what_each_mlp_projects_back():
    gpt = adapter()
    acts = gpt.mlp_activations(ids())  # (L, T, 4C)
    assert acts.shape == (2, len(ids()), 4 * 64)
    parts = gpt.components(ids())
    for layer, block in enumerate(gpt.model.blocks):
        with torch.no_grad():
            assert torch.allclose(block.mlp.proj(acts[layer]), parts["mlps"][layer], atol=1e-5)
    # After GELU: never below GELU's minimum, about -0.17.
    assert acts.min() > -0.2


def test_mlp_activations_are_refused_for_a_model_without_mlps():
    with pytest.raises(LabError) as caught:
        adapter(use_mlp=False).mlp_activations(ids())
    assert caught.value.code == "ability_unavailable"


# Forward and generate with an ablation


def test_forward_with_an_ablation_is_the_model_with_those_edits():
    gpt = adapter()
    ablation = {"components": [{"kind": "head", "layer": 0, "head": 0}, {"kind": "mlp", "layer": 1}], "mode": "mean"}
    idx = torch.tensor([ids()])
    with torch.no_grad():
        expected, _ = gpt.model(idx, edits=Edits(ablation, gpt.model.config))
    got = gpt.forward(ids(), set(), ablation=ablation)["logits"]
    assert torch.allclose(got, expected[0])
    assert not torch.allclose(got, gpt.forward(ids(), set())["logits"])


def test_switching_off_a_whole_block_with_its_bias_skips_it():
    gpt = adapter()
    block = [{"kind": "head", "layer": 0, "head": h} for h in range(2)]
    block += [{"kind": "mlp", "layer": 0}, {"kind": "attn_bias", "layer": 0}]
    streams = gpt.forward(ids(), {"resid"}, ablation={"components": block, "mode": "zero"})["resid"]
    assert torch.allclose(streams[1], streams[0], atol=1e-6)


@pytest.mark.parametrize(
    "ablation",
    [
        {"components": [{"kind": "head", "layer": 5, "head": 0}], "mode": "zero"},
        {"components": [], "mode": "average"},
        {"components": [{"kind": "attn_bias", "layer": 0, "head": 1}], "mode": "zero"},
        "everything",
    ],
)
def test_a_bad_ablation_is_refused_as_a_lab_error(ablation):
    with pytest.raises(LabError) as caught:
        adapter().forward(ids(), set(), ablation=ablation)
    assert caught.value.code == "bad_ablation"
    with pytest.raises(LabError) as caught:
        next(adapter().generate(ids(), ablation=ablation, max_new_tokens=1))
    assert caught.value.code == "bad_ablation"


def test_generate_with_no_ablation_is_unchanged():
    gpt = adapter()
    plain = [step["token"]["id"] for step in generate(gpt.model, TOKENISER, ids(), max_new_tokens=5, temperature=0)]
    nothing_off = {"components": [], "mode": "zero"}
    steps = list(gpt.generate(ids(), ablation=nothing_off, max_new_tokens=5, temperature=0))
    assert [step["token"]["id"] for step in steps] == plain
    # Mean replacement needs every position, so an ablation runs without the cache.
    assert not any(step["cache_used"] for step in steps)


def test_generate_with_an_ablation_writes_from_the_damaged_model():
    gpt = adapter()
    ablation = {"components": [{"kind": "head", "layer": 1, "head": h} for h in range(2)], "mode": "zero"}
    first = next(gpt.generate(ids(), ablation=ablation, max_new_tokens=1, temperature=0))
    damaged = gpt.forward(ids(), set(), ablation=ablation)["logits"][-1]
    assert first["token"]["id"] == int(torch.argmax(damaged))
    assert first["candidates"][0]["logit"] == pytest.approx(float(damaged.max()), abs=1e-4)
    # The model itself is left as it was.
    assert torch.allclose(gpt.forward(ids(), set())["logits"], adapter().forward(ids(), set())["logits"])

