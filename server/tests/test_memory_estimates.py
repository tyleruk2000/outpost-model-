"""Accounted memory payload against real tensors from the models and their updates."""

import pytest
import torch
from test_embedding_training import authored, receive
from test_runs_api import sample_config

from modellab.model.gpt import GPT
from modellab.model.sampling import _next_logits
from modellab.tokenisers.store import load_tokeniser
from modellab.training.embedding import create_embedding_state, run_embedding_update
from modellab.training.embedding_input import encoder_settings, resolve_embedding_inputs
from modellab.training.loop import get_batch, make_optimiser, model_config


def payload(tensors):
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def compare_training(memory, model, optimiser):
    weights = payload(model.parameters())
    gradients = payload(parameter.grad for parameter in model.parameters())
    moments = payload(state[key] for state in optimiser.state.values() for key in ("exp_avg", "exp_avg_sq"))
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    assert memory["weights"] == {"dtype": "float32", "bytes": weights}
    assert memory["inference"]["weight_bytes"] == weights
    assert memory["training"]["gradient_bytes"] == gradients
    assert memory["training"]["adamw_moment_bytes"] == moments
    assert memory["training"]["core_tensor_bytes"] == weights + gradients + moments


@pytest.mark.parametrize("tied, causal", [(True, True), (False, True), (True, False)])
def test_gpt_resources_match_batches_weights_and_cache(lab, tied, causal):
    config = sample_config(lab, device="cpu", n_embd=16, n_head=4, n_layer=2, block_size=11,
                           batch_size=3, tie_weights=tied, use_causal_mask=causal)
    tokeniser = load_tokeniser(lab.data_dir, config["tokeniser_id"])
    response = receive(lab.client.post("/api/kinds/gpt/estimate", json={"config": config}))
    memory = response["memory"]
    model = GPT(model_config(config, tokeniser.vocab_size))
    assert (model.head.weight is model.tok_emb.weight) is tied
    assert response["parameters"] == sum(p.numel() for p in model.parameters())
    optimiser = make_optimiser(model, config["learning_rate"], config["weight_decay"])
    ids = torch.arange(40) % tokeniser.vocab_size
    inputs, targets = get_batch(ids, config["batch_size"], config["block_size"], torch.Generator().manual_seed(7))
    _, loss = model(inputs, targets)
    loss.backward()
    optimiser.step()
    compare_training(memory, model, optimiser)
    assert memory["training"]["device"] == memory["inference"]["device"] == "cpu"
    assert memory["training"]["batch_ids_bytes"] == payload((inputs, targets))
    assert memory["training"]["notes"] == ["activations_and_workspace_excluded"]
    if causal:
        cache = []
        _next_logits(model.eval(), ids[:config["block_size"]].tolist(), cache)
        for key, value in cache:
            assert tuple(key.shape) == tuple(value.shape) == (1, 4, config["block_size"], 4)
        cache_bytes = payload(tensor for pair in cache for tensor in pair)
        assert memory["inference"]["kv_cache"] == {
            "bytes_per_context_token": cache_bytes // config["block_size"],
            "max_context_tokens": config["block_size"],
            "max_payload_bytes_per_sequence": cache_bytes,
        }
    else:
        assert "kv_cache" not in memory["inference"]


def test_encoder_resources_use_fitted_weights_and_exclude_rollback(lab):
    bundle_id = authored(lab)
    config = {"pair_bundle_id": bundle_id}
    result = receive(lab.client.post("/api/kinds/embedding/estimate", json={"config": config}))
    memory = result["memory"]
    data = resolve_embedding_inputs(lab.data_dir, bundle_id).data
    settings = encoder_settings(config).update_config()
    state = create_embedding_state(data, settings)
    run_embedding_update(state, data)
    compare_training(memory, state.model, state.optimiser)
    assert memory["training"]["batch_ids_bytes"] is None
    assert "rollback_working_copies_excluded" in memory["training"]["notes"]
    assert "kv_cache" not in memory["inference"]
