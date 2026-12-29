"""Work through one neuron's complete calculation at a token of a saved GPT."""
from pathlib import Path

import torch
from torch.nn import functional as F

from modellab.errors import LabError
from modellab.inspect import neurons
from modellab.inspect.service import resolve_prompt
from modellab.kinds.base import require_ability
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.kinds.registry import read_step
from modellab.model.gpt import Capture
from modellab.training.runs import RunStore


# A cold load may create shared parameters, which other callers use for gradients.
@torch.no_grad()
def calculate(data_dir: Path, run_id: str, step: int | None, text: str | None, ids: list[int] | None,
              position: int | None, layer: int, neuron: int) -> dict:
    """Return every input and weight in the selected MLP row and its actual output."""
    store = RunStore(data_dir)
    run, step = neurons._resolve(store, run_id, step)
    adapter = read_step(store, run, step, "cpu", cached=True)
    if run.kind != "gpt" or not isinstance(adapter, GPTAdapter):
        raise LabError("ability_unavailable", "This calculation follows the lab’s hand-written GPT.",
                       "Choose a Text generator (GPT) run with a feed-forward network.")
    require_ability(adapter, "neurons")
    neurons._check_layer(adapter, layer)
    ids, truncated, position = resolve_prompt(adapter, text, ids, position)
    model = adapter.model
    block = model.blocks[layer]
    fc = block.mlp.fc
    if not 0 <= neuron < fc.out_features:
        raise LabError("bad_neuron", f"This layer’s neurons are numbered 0 to {fc.out_features - 1}.",
                       "Choose a neuron in this layer.")
    if any(not torch.isfinite(weight).all() for weight in model.parameters()):
        raise neurons._not_finite()

    # Keep the capture on this request. The CPU adapter is shared with other readers.
    capture = Capture()
    model(torch.tensor([ids]), capture=capture)
    stream = capture.resid[layer]  # (1, T, C): what entered this block
    attention = block.dropout(block.attn(block.ln_1(stream))[0])
    after_attention = stream + attention if block.residual else attention
    features = block.ln_2(after_attention)  # identity when normalisation was switched off

    inputs = features[0, position]  # (C,)
    weights = fc.weight[neuron]  # (C,)
    products = inputs * weights
    weighted_sum = products.sum()
    bias = fc.bias[neuron]
    # Use the same matrix operation and GELU as the whole model. Summing one row of
    # products separately can round the last digits differently from the matrix kernel.
    linear = fc(features)  # (1, T, 4C)
    pre_activation = linear[0, position, neuron]
    activation = F.gelu(linear)[0, position, neuron]
    if not all(torch.isfinite(value).all() for value in (inputs, products, weighted_sum, pre_activation, activation)):
        raise neurons._not_finite()

    calculation = {
        "run_id": run_id, "step": step, "position": position, "layer": layer, "neuron": neuron,
        "tokens": [{"id": i, "text": adapter.tokeniser.token_text(i)} for i in ids],
        "truncated": truncated, "inputs": inputs.tolist(), "weights": weights.tolist(),
        "products": products.tolist(), "weighted_sum": weighted_sum.item(), "bias": bias.item(),
        "pre_activation": pre_activation.item(), "activation": activation.item(), "activation_function": "gelu",
        "dimensions": {"input_width": fc.in_features, "neurons": fc.out_features, "layers": len(model.blocks),
                       "context": model.config.block_size},
        "uses_residual": block.residual, "uses_layer_norm": model.config.use_layer_norm,
    }
    # The weights above were read from `adapter.model` directly, not through a module call.
    adapter.check_backing()
    return calculation
