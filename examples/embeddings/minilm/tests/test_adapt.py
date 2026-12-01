"""Generated numerical controls and an opt-in check against the pinned base."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _tiny_state(config=None):
    from transformers import BertConfig, BertModel

    from adapt import AdaptConfig, _initial_state
    from inputs import PreparedPassage, PreparedQuery, PreparedTrainingInput
    from reader import MiniLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(931)
        model = BertModel(BertConfig(
            vocab_size=112, hidden_size=16, num_hidden_layers=6, num_attention_heads=2,
            intermediate_size=23, max_position_embeddings=32, attn_implementation="eager",
        )).eval()
    passages = tuple(PreparedPassage(name, (101, *tokens, 102)) for name, tokens in (
        ("p0", (9,)), ("p1", (8, 0, 7)), ("p2", (22, 21)), ("p3", (18, 3, 3)), ("p4", (15,)),
    ))
    queries = (
        PreparedQuery("q0", 1, (101, 12, 102), ("p0", "p1"), ("p2",)),
        PreparedQuery("q1", 1, (101, 4, 0, 12, 102), ("p1",), ("p3", "p4")),
        PreparedQuery("q2", 1, (101, 31, 102), ("p4",), ("p2",)),
    )
    prepared = PreparedTrainingInput(b"", "", "", "", queries, passages, (), (), ())
    return _initial_state(MiniLM(model, None, None), None, prepared, {},
                          config or AdaptConfig(steps=3), run_id="012345abcdef")


def _assert_numerically_equal(left, right, result_left, result_right):
    assert replace(result_left, duration_seconds=0, dropout_rng_before=None, dropout_rng_after=None) == replace(
        result_right, duration_seconds=0, dropout_rng_before=None, dropout_rng_after=None,
    )
    for field in ("dropout_rng_before", "dropout_rng_after"):
        assert torch.equal(getattr(result_left, field), getattr(result_right, field))
    assert torch.equal(left.dropout_rng, right.dropout_rng)
    assert left.sampler.permutation == right.sampler.permutation
    assert left.sampler.cursor == right.sampler.cursor
    assert left.sampler.epoch == right.sampler.epoch
    assert torch.equal(left.sampler.rng, right.sampler.rng)
    for (name, a), (other_name, b) in zip(left.encoder.model.named_parameters(),
                                       right.encoder.model.named_parameters(), strict=True):
        assert name == other_name
        assert torch.equal(a, b)
        if a.grad is not None:
            assert a.grad.dtype is b.grad.dtype is torch.float32
            assert torch.equal(a.grad, b.grad)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert left.optimiser.state[a][key].dtype is torch.float32
                assert torch.equal(left.optimiser.state[a][key], right.optimiser.state[b][key])
        else:
            assert b.grad is None


def test_nonzero_dropout_cpu_rng_is_reproducible_across_update_and_recompute(monkeypatch):
    import adapt

    config = adapt.AdaptConfig(steps=3, seed=7, dropout=0.13)
    checkpointed, plain = _tiny_state(config), _tiny_state(config)
    assert {module.p for module in checkpointed.encoder.model.modules() if isinstance(module, torch.nn.Dropout)} == {0.13}
    assert torch.equal(checkpointed.dropout_rng, torch.Generator().manual_seed(7 ^ 0x6A09E667).get_state())
    calls = []

    def record(_module, _args, kwargs):
        assert _module.training
        assert not torch.is_autocast_enabled("cpu")
        calls.append(tuple(tuple(row) for row in kwargs["input_ids"].tolist()))

    checkpointed.encoder.model.register_forward_pre_hook(record, with_kwargs=True)
    caller_rng = torch.get_rng_state().clone()
    first = adapt.run_adaptation_update(checkpointed, trace=True)
    assert torch.equal(torch.get_rng_state(), caller_rng)
    assert not checkpointed.encoder.model.training
    assert not torch.equal(first.dropout_rng_before, first.dropout_rng_after)
    assert len(calls) == 6
    assert [len(chunk) for chunk in calls] == [2, 4, 1, 1, 4, 2]
    assert calls[3:] == calls[:3][::-1]

    actual_checkpoint = adapt.checkpoint
    monkeypatch.setattr(adapt, "checkpoint", lambda function, *inputs, **kwargs: function(*inputs))
    other = adapt.run_adaptation_update(plain, trace=True)
    _assert_numerically_equal(checkpointed, plain, first, other)
    monkeypatch.setattr(adapt, "checkpoint", actual_checkpoint)

    assert first.query_ids == ("q0", "q1")
    assert first.passage_ids == ("p0", "p1", "p2", "p3", "p4")
    # This assertion also checks that trace rows follow the actual execution order.
    traced = json.loads(first.trace_json)
    assert traced["positive_mask"] == [[True, True, False, False, False], [False, True, False, False, False]]
    assert traced["allowed_mask"] == [[True, True, True, False, False], [False, True, False, True, True]]
    assert traced["passage_chunks"][0]["input_ids"][:2] == [[101, 9, 102, 0, 0], [101, 8, 0, 7, 102]]
    assert traced["passage_chunks"][0]["attention_mask"][:2] == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert traced["passage_chunks"][0]["content_mask"][:2] == [[0, 1, 0, 0, 0], [0, 1, 1, 1, 0]]
    assert all(value == 0 for row in traced["passage_chunks"][0]["token_type_ids"] for value in row)
    assert first.input_tokens == 8 + 3 + 5 + 4 + 5 + 3
    before_tail = checkpointed.sampler.rng.clone()
    tail = adapt.run_adaptation_update(checkpointed)
    assert tail.query_ids == ("q2",)
    assert checkpointed.sampler.epoch == 0
    assert checkpointed.sampler.cursor == 3
    assert torch.equal(checkpointed.sampler.rng, before_tail)
    rollover = adapt.run_adaptation_update(checkpointed)
    assert rollover.query_ids == ("q1", "q0")
    assert checkpointed.sampler.epoch == 1
    assert checkpointed.sampler.cursor == 2
    assert not torch.equal(checkpointed.sampler.rng, before_tail)
    with pytest.raises(adapt.AdaptationError, match="configured update limit"):
        adapt.run_adaptation_update(checkpointed)


def test_ambient_bf16_produces_bitwise_fp32_update():
    from adapt import run_adaptation_update

    plain, automatic = _tiny_state(), _tiny_state()
    result_plain = run_adaptation_update(plain, trace=True)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result_automatic = run_adaptation_update(automatic, trace=True)
            assert torch.is_autocast_enabled("cpu")
    finally:
        torch.set_default_dtype(previous)
    _assert_numerically_equal(plain, automatic, result_plain, result_automatic)


def test_failed_forward_restores_caller_mode_and_rng_then_retries_identically(monkeypatch):
    import adapt

    state, comparison = _tiny_state(), _tiny_state()
    model = state.encoder.model
    model.train()
    model.embeddings.eval()
    modes = tuple(module.training for module in model.modules())
    caller_rng = torch.get_rng_state().clone()
    initial_sampler, initial_dropout = state.sampler, state.dropout_rng.clone()
    real_forward = adapt.forward_pool

    def fail_forward(*args, **kwargs):
        real_forward(*args, **kwargs)
        raise RuntimeError("deliberate forward failure after dropout")

    with monkeypatch.context() as patch:
        patch.setattr(adapt, "forward_pool", fail_forward)
        with pytest.raises(RuntimeError, match="deliberate forward failure"):
            adapt.run_adaptation_update(state, trace=True)
    assert tuple(module.training for module in model.modules()) == modes
    assert torch.equal(torch.get_rng_state(), caller_rng)
    assert torch.equal(state.dropout_rng, initial_dropout)
    assert state.sampler is initial_sampler and state.completed == 0 and not state.poisoned
    assert not state.optimiser.state
    _assert_numerically_equal(state, comparison, adapt.run_adaptation_update(state, trace=True),
                              adapt.run_adaptation_update(comparison, trace=True))


def test_in_place_optimiser_failure_poisoning_preserves_only_committed_progress(monkeypatch):
    from adapt import AdaptationError, run_adaptation_update

    state = _tiny_state()
    completed = run_adaptation_update(state)
    last_metrics = state.last_metrics.copy()
    seen = state.seen_passage_ids.copy()
    sampler, dropout = state.sampler, state.dropout_rng.clone()
    caller_rng = torch.get_rng_state().clone()
    real_step = state.optimiser.step

    def fail_step():
        real_step()
        raise RuntimeError("deliberate failure after an in-place AdamW step")

    monkeypatch.setattr(state.optimiser, "step", fail_step)
    with pytest.raises(AdaptationError, match="last complete checkpoint") as error:
        run_adaptation_update(state)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert state.poisoned and state.completed == completed.step == 1
    assert state.last_metrics == last_metrics and state.seen_passage_ids == seen
    assert state.sampler is sampler and torch.equal(state.dropout_rng, dropout)
    assert not state.encoder.model.training
    assert torch.equal(torch.get_rng_state(), caller_rng)
    with pytest.raises(AdaptationError, match="last complete checkpoint"):
        run_adaptation_update(state)


def test_receipt_failure_after_adamw_preserves_previous_progress_and_poisons_state(monkeypatch):
    from adapt import AdaptationError, AdaptConfig, COORDINATE_PARAMETER, UpdateResult, run_adaptation_update

    state = _tiny_state(AdaptConfig(steps=3, seed=2))
    completed = run_adaptation_update(state)
    metrics, seen = state.last_metrics.copy(), state.seen_passage_ids.copy()
    sampler, sampler_rng = state.sampler, state.sampler.rng.clone()
    dropout_rng = state.dropout_rng.clone()
    model = state.encoder.model
    model.train()
    model.embeddings.eval()
    modes = tuple(module.training for module in model.modules())
    caller_rng = torch.get_rng_state().clone()
    parameter = dict(model.named_parameters())[COORDINATE_PARAMETER]
    receipt_error = MemoryError("deliberate metrics allocation failure")

    def fail_metrics(result):
        assert result.step == state.optimiser.state[parameter]["step"].item() == 2
        raise receipt_error

    monkeypatch.setattr(UpdateResult, "metrics", fail_metrics)
    with pytest.raises((AdaptationError, MemoryError)) as error:
        run_adaptation_update(state)

    assert state.completed == completed.step == 1
    assert state.last_metrics == metrics and state.seen_passage_ids == seen
    assert state.sampler is sampler and torch.equal(state.sampler.rng, sampler_rng)
    assert torch.equal(state.dropout_rng, dropout_rng)
    assert torch.equal(torch.get_rng_state(), caller_rng)
    assert tuple(module.training for module in model.modules()) == modes
    assert state.poisoned
    assert isinstance(error.value, AdaptationError) and error.value.__cause__ is receipt_error
    with pytest.raises(AdaptationError, match="last complete checkpoint"):
        run_adaptation_update(state)


@pytest.mark.parametrize("settings", [
    {"steps": True}, {"steps": 121}, {"checkpoint_interval": 1.0}, {"checkpoint_interval": 0},
    {"batch_queries": 5}, {"temperature": float("nan")}, {"temperature": 0.04},
    {"learning_rate": float("inf")}, {"learning_rate": "0.00002"}, {"learning_rate": 0.0000009},
    {"dropout": False}, {"dropout": 0.21}, {"seed": -1}, {"seed": 2**62 + 1},
])
def test_adaptation_configuration_rejects_invalid_values(settings):
    from adapt import AdaptationError, AdaptConfig

    with pytest.raises(AdaptationError):
        AdaptConfig(**settings)


def test_adaptation_configuration_defaults_and_unknown_keys():
    from adapt import AdaptConfig

    config = AdaptConfig()
    assert config.schedule == {"version": 1, "type": "constant", "steps": 12, "checkpoint_interval": 6,
                               "learning_rate": 0.00002}
    assert (config.batch_queries, config.temperature, config.dropout, config.seed) == (2, 0.2, 0.1, 7)
    with pytest.raises(TypeError):
        AdaptConfig(scheduler="warm-up")


def test_invalid_run_id_is_rejected_before_opening_model():
    from adapt import AdaptationError, AdaptConfig, create_adaptation

    with pytest.raises(AdaptationError, match="12 lowercase hexadecimal"):
        create_adaptation(Path("unused"), None, AdaptConfig(), run_id="ABCDEF012345")


def test_empty_prepared_queries_fail_before_constructing_an_optimiser(monkeypatch):
    import adapt

    tiny = _tiny_state()
    empty = replace(tiny.prepared, queries=())

    def forbid_optimiser(*args, **kwargs):
        pytest.fail("An empty prepared training input reached AdamW")

    monkeypatch.setattr(adapt.torch.optim, "AdamW", forbid_optimiser)
    with pytest.raises(adapt.AdaptationError, match="no usable training questions"):
        adapt._initial_state(tiny.encoder, None, empty, {}, tiny.config, run_id=tiny.run_id)


def test_real_full_encoder_update_leaves_pooler_unchanged():
    if not (base := os.getenv("MODELLAB_MINILM_TEST_ASSETS")) or not (inputs := os.getenv("MODELLAB_MINILM_TEST_INPUT")):
        pytest.skip("Set MODELLAB_MINILM_TEST_ASSETS and MODELLAB_MINILM_TEST_INPUT to verified local fixtures.")

    from adapt import AdaptConfig, create_adaptation, run_adaptation_update
    from assets import BASE
    from inputs import read_minilm_input

    config = AdaptConfig(steps=1, dropout=0.14)
    state = create_adaptation(Path(base), read_minilm_input(Path(inputs)), config, run_id="012345abcdef")
    assert set(state.assets) == {file.path for file in BASE.files if file.path != "model.safetensors"}
    model = state.encoder.model
    before = {name: weight.detach().clone() for name, weight in model.named_parameters()}
    result = run_adaptation_update(state, trace=True)
    assert result.step == 1 and result.loss > 0
    assert result.gradient_parameter_tensors == 101
    assert result.gradient_parameter_elements == 22_565_376
    assert len(state.train_recipe["dropout_modules"]) == 19
    assert len(state.optimiser.state) == 101
    changed_other = 0
    for name, weight in model.named_parameters():
        if name.startswith("pooler."):
            assert weight.grad is None
            assert torch.equal(weight, before[name])
        else:
            changed_other += torch.count_nonzero(weight.detach() != before[name]).item()
            assert weight.grad is not None and weight.grad.dtype is torch.float32
    assert changed_other > 1_000_000
    coordinate = result.coordinate
    assert coordinate.parameter == "encoder.layer.5.output.dense.bias" and coordinate.index == 0
    assert coordinate.before == before[coordinate.parameter][0].item()
    assert coordinate.after == dict(model.named_parameters())[coordinate.parameter][0].item()
    assert coordinate.gradient_after_clip == dict(model.named_parameters())[coordinate.parameter].grad[0].item()
    assert coordinate.before != coordinate.after and coordinate.gradient != 0.0
