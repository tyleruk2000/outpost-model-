"""Gradients by layer: an opt-in record of each layer's gradient norm at every step."""

import math

import torch

from modellab.model.gpt import GPT, GPTConfig
from modellab.training.loop import layer_gradient_norms, make_optimiser, training_step
from test_runs_api import sample_config, start, wait_for_status


def _trained_once(**shape) -> GPT:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=20, n_layer=2, n_head=2, n_embd=16, block_size=8, **shape))
    optimiser = make_optimiser(model, 1e-3, 0.1)
    inputs = torch.randint(0, 20, (4, 8))
    training_step(model, optimiser, inputs, torch.roll(inputs, -1, 1), 1e-3, 1.0)
    return model


def test_each_layer_norm_is_the_root_sum_of_squares_of_its_gradients():
    model = _trained_once()
    norms = layer_gradient_norms(model)
    assert list(norms) == ["embeddings", "block 1", "block 2", "final layer norm"]
    expected = {"embeddings": 0.0, "block 1": 0.0, "block 2": 0.0, "final layer norm": 0.0}
    for name, parameter in model.named_parameters():
        key = ("embeddings" if name.startswith(("tok_emb", "pos_emb")) else "final layer norm" if name.startswith("ln_f")
               else f"block {int(name.split('.')[1]) + 1}")
        expected[key] += float(parameter.grad.pow(2).sum())
    for key, value in norms.items():
        assert math.isclose(value, math.sqrt(expected[key]), rel_tol=1e-5)
    # Together they are the whole model's norm (after clipping, at most the limit of 1).
    assert math.sqrt(sum(value ** 2 for value in norms.values())) <= 1.0 + 1e-5


def test_an_untied_output_layer_is_its_own_part():
    assert list(layer_gradient_norms(_trained_once(tie_weights=False)))[-1] == "output"


def test_a_run_records_them_on_every_step_only_when_asked(lab):
    on = start(lab, sample_config(lab, steps=6, eval_interval=6, record_layer_gradients=True))
    assert wait_for_status(lab.client, on["id"], "finished", "failed")["status"] == "finished"
    steps = lab.client.get(f"/api/runs/{on['id']}/metrics").json()["steps"]
    assert len(steps) == 6
    assert all(set(row["layer_grad_norms"]) == {"embeddings", "block 1", "block 2", "final layer norm"} for row in steps)
    off = start(lab, sample_config(lab, steps=3, eval_interval=3))
    assert wait_for_status(lab.client, off["id"], "finished", "failed")["status"] == "finished"
    assert all("layer_grad_norms" not in row for row in lab.client.get(f"/api/runs/{off['id']}/metrics").json()["steps"])
