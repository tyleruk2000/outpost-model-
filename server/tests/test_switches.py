"""The break-it switches: each one builds the GPT without one part of it."""

import pytest
import torch

from conftest import TINY_RUN_CONFIG
from modellab.inspect.service import inspect
from modellab.kinds.gpt_kind import GPTKind
from modellab.kinds.registry import load_adapter
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import clip_gradients, make_optimiser, training_step
from test_kinds import trained_run

VOCAB = 50
SWITCHES = ["use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp", "tie_weights"]

# The tiny preset with a vocabulary of 50: what each part of it costs in parameters.
C, LAYERS = PRESETS["tiny"]["n_embd"], PRESETS["tiny"]["n_layer"]
TINY_PARAMETERS = 107_392
POSITION_TABLE = PRESETS["tiny"]["block_size"] * C
MLPS = LAYERS * ((C * 4 * C + 4 * C) + (4 * C * C + C))
LAYER_NORMS = (2 * LAYERS + 1) * 2 * C  # a scale and a shift of C numbers each
OUTPUT_PROJECTION = VOCAB * C


def model(seed: int = 0, **changes) -> GPT:
    """A tiny GPT with fixed weights, in evaluation mode, with `changes` to its config."""
    torch.manual_seed(seed)
    built = GPT(GPTConfig(vocab_size=VOCAB, **{**PRESETS["tiny"], **changes}))
    return built.eval()


def random_idx(batch: int = 2, length: int = 10, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, length), generator=generator)


def test_defaults_change_nothing():
    # The logits the model gave before the switches existed (same seed, same prompt),
    # so the defaults build exactly the model they always did, weight for weight.
    # Recorded with the code of commit a66b771 (the base of this change); a PyTorch
    # upgrade that changes its random numbers or arithmetic may need them
    # re-recorded from that commit.
    logits, _ = model()(random_idx())
    before = torch.tensor([0.0474, -0.02793, 0.20302, -0.05729, -0.12011, 0.02221])
    assert torch.allclose(logits[0, -1, :6], before, atol=1e-4)
    assert abs(logits.sum().item() - 11.4403) < 1e-2
    # And naming every switch at its default changes nothing either.
    explicit, _ = model(**{name: True for name in SWITCHES})(random_idx())
    assert torch.equal(logits, explicit)
    assert model().parameter_count() == TINY_PARAMETERS


def test_switches_are_the_boolean_fields_of_the_config():
    config = GPTConfig(vocab_size=VOCAB, **PRESETS["tiny"])
    assert [name for name, value in vars(config).items() if isinstance(value, bool)] == SWITCHES
    assert all(getattr(config, name) is True for name in SWITCHES)


def test_no_causal_mask_lets_early_positions_see_later_ones():
    for use_causal_mask, should_change in ((True, False), (False, True)):
        net = model(use_causal_mask=use_causal_mask)
        idx = random_idx()
        changed = idx.clone()
        changed[:, 7] = (changed[:, 7] + 1) % VOCAB
        with torch.no_grad():
            before, _ = net(idx)
            after, _ = net(changed)
        moved = not torch.allclose(before[:, :7], after[:, :7], atol=1e-6)
        assert moved is should_change


def test_no_position_makes_output_order_blind():
    # One block: the last token attends to the token embeddings themselves, so with
    # no position table it sees them as a bag, in no order.
    idx = random_idx(batch=1)
    permuted = idx.clone()
    permuted[0, :-1] = idx[0, :-1].flip(0)
    for use_position, blind in ((True, False), (False, True)):
        net = model(n_layer=1, use_position=use_position)
        with torch.no_grad():
            before, _ = net(idx)
            after, _ = net(permuted)
        assert torch.allclose(before[0, -1], after[0, -1], atol=1e-5) is blind
    assert model(use_position=False).pos_emb is None


@pytest.mark.parametrize(
    ("switch", "parameters"),
    [
        ("use_position", TINY_PARAMETERS - POSITION_TABLE),
        ("use_causal_mask", TINY_PARAMETERS),
        ("use_residual", TINY_PARAMETERS),
        ("use_layer_norm", TINY_PARAMETERS - LAYER_NORMS),
        ("use_mlp", TINY_PARAMETERS - MLPS),
        ("tie_weights", TINY_PARAMETERS + OUTPUT_PROJECTION),
    ],
)
def test_no_residual_no_layer_norm_no_mlp_untied_each_build_and_train_one_step(switch, parameters):
    net = model(**{switch: False}).train()
    assert net.parameter_count() == parameters
    # The kind counts the same parameters from a run's settings, without building weights.
    assert GPTKind().parameter_count({**TINY_RUN_CONFIG, switch: False}, VOCAB) == parameters

    optimiser = make_optimiser(net, 3e-3, 0.1)
    loss, grad_norm = training_step(net, optimiser, random_idx(), random_idx(seed=2), 3e-3, 1.0)
    assert torch.isfinite(torch.tensor([loss, grad_norm])).all()


def test_untied_output_projection_is_its_own_matrix():
    net = model(tie_weights=False)
    assert net.head.weight is not net.tok_emb.weight
    tied = model()
    assert tied.head.weight is tied.tok_emb.weight


def test_a_cache_is_refused_without_the_causal_mask():
    with pytest.raises(ValueError, match="mask"):
        model(use_causal_mask=False)(random_idx(), cache=[])


def test_generation_without_the_causal_mask_runs_without_the_cache():
    net = model(use_causal_mask=False)
    tokeniser = CharTokeniser.train("".join(chr(ord("A") + i) for i in range(VOCAB - 1)))
    steps = list(generate(net, tokeniser, [1, 2, 3], max_new_tokens=4, use_cache=True))
    assert [step["cache_used"] for step in steps] == [False] * 4
    assert [step["reused_positions"] for step in steps] == [0] * 4


def test_gradient_clipping_at_zero_is_off():
    net = model().train()
    _, loss = net(random_idx(), random_idx(seed=2))
    loss.backward()
    before = [parameter.grad.clone() for parameter in net.parameters()]
    norm = clip_gradients(net, 0.0)
    assert norm > 0
    assert all(torch.equal(grad, parameter.grad) for grad, parameter in zip(before, net.parameters(), strict=True))


# The run settings


def test_settings_list_switches_with_look_for_text(lab):
    fields = lab.client.get("/api/kinds").json()[0]["settings"]["fields"]
    switches = [field for field in fields if field.get("group") == "Break it"]
    assert [field["name"] for field in switches] == SWITCHES
    for field in switches:
        # The value is the config's: True keeps the part. The switch a person sees is on
        # when the part is removed, which `removes` says.
        assert field["default"] is True and field["removes"] is True
        assert field["group"] == "Break it"
        assert field["label"].startswith("No ")
        assert field["help"] and field["look_for"] and field["why"]
    grad_clip = next(field for field in fields if field["name"] == "grad_clip")
    assert grad_clip["min"] == 0


def test_validate_accepts_switches_and_their_absence():
    kind = GPTKind()
    kind.validate({**TINY_RUN_CONFIG, **{name: False for name in SWITCHES}}, 10_000, 10_000)
    kind.validate(TINY_RUN_CONFIG, 10_000, 10_000)  # a run made before the switches existed
    kind.validate({**TINY_RUN_CONFIG, "grad_clip": 0, "warmup_steps": 0}, 10_000, 10_000)


@pytest.mark.parametrize("value", [1, "no", None])
def test_validate_refuses_a_switch_that_is_not_true_or_false(value):
    from modellab.errors import LabError

    with pytest.raises(LabError) as caught:
        GPTKind().validate({**TINY_RUN_CONFIG, "use_mlp": value}, 10_000, 10_000)
    assert caught.value.code == "bad_config" and "use_mlp" in caught.value.message


# Runs and checkpoints


def test_old_checkpoint_without_switch_keys_loads(lab, ctx_factory):
    # TINY_RUN_CONFIG has none of the switch keys, as a run made before them.
    run = trained_run(lab, ctx_factory)
    assert not set(SWITCHES) & set(run.config)
    adapter = load_adapter(lab.data_dir, run.id, None)
    assert adapter.model.config.use_position and adapter.model.config.tie_weights
    assert adapter.describe()["parameters"] == GPTKind().parameter_count(run.config, adapter.tokeniser.vocab_size)


def test_a_run_with_every_part_removed_trains_saves_and_loads(lab, ctx_factory):
    run = trained_run(lab, ctx_factory, **{name: False for name in SWITCHES})
    adapter = load_adapter(lab.data_dir, run.id, None)
    config = adapter.model.config
    assert not any(getattr(config, name) for name in SWITCHES)
    # Its sample was written without the cache, and the embeddings part has no positions.
    result = inspect(lab.data_dir, run.id, None, "To be", None, ["embeddings"])
    assert result["embeddings"]["position"] is None and result["embeddings"]["sum"] is None
    assert len(result["embeddings"]["token"]) == 5
