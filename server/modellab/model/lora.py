"""Low-rank adapters (LoRA) for the lab's GPT, and the two ways of merging weights.

A full fine-tune changes every weight of a model and saves a new full-size copy. An
adapter leaves the original ("base") weights alone and learns a small correction for
some of its layers instead. LoRA, from "LoRA: Low-Rank Adaptation of Large Language
Models" (Hu et al., 2021, https://arxiv.org/abs/2106.09685, section 4.1), writes that
correction for one weight matrix W0 of shape (out, in) as the product of two thin
matrices:

    W = W0 + (alpha / r) * B @ A        B: (out, r), A: (r, in), r much smaller than in and out

Only A and B are trained. With rank r = 4 on a 64-wide layer, A and B hold
4 * (64 + 64) = 512 numbers where W0 holds 64 * 64 = 4,096. The paper starts A as small
random numbers and B as zeros, so B @ A is zero and the adapted model starts exactly
equal to the base. It scales the update by alpha / r and sets alpha to the first r it
tries, so the scale is 1; the lab does the same. Its experiments adapted only the
attention weights; here every block's attention gets an adapter on its query, key and
value matrix (`qkv`, the three side by side) and on its output projection (`proj`).

Merging ("folding") puts the correction into the base weights for good: W0 + scale * B @ A
is an ordinary matrix of the same shape, so the merged model runs like the base, with
no extra step at inference (section 4.1, "No Additional Inference Latency").

Shapes in the comments use the letters of `gpt.py`; for one adapted layer, `I` is its
input width, `O` its output width and `R` the adapter's rank.
"""

import math

import torch
from torch import Tensor, nn

from modellab.model.gpt import GPT

# The layers of each block that get an adapter, by their names inside the block.
ADAPTED_LAYERS = ("attn.qkv", "attn.proj")


# [excerpt: lora_layer]
class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank correction (B @ A).

    Its output is the base layer's output plus scale * x @ A^T @ B^T, which is the
    same as using the weight W0 + scale * B @ A, without ever building that matrix
    during training.
    """

    def __init__(self, base: nn.Linear, rank: int, generator: torch.Generator):
        """Wrap `base`, freezing it, with a rank-`rank` correction that starts at zero."""
        super().__init__()
        out_features, in_features = base.weight.shape  # O, I
        if not 1 <= rank <= min(out_features, in_features):
            raise ValueError(f"The rank must be between 1 and {min(out_features, in_features)}.")
        self.base = base
        # Frozen: the optimiser is never given these, and autograd keeps no gradient
        # for them, so the base weights cannot change.
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        self.rank = rank
        # alpha = rank, as in the paper, so the scale is 1. It is kept as a number so
        # the arithmetic below reads the same as the paper's.
        self.alpha = float(rank)
        self.scale = self.alpha / rank
        # A: small random numbers, so each of the R directions it reads is different.
        # The paper says "random Gaussian"; it does not fix the spread. Dividing by
        # sqrt(I) keeps each of A's outputs about as large as one input number.
        self.A = nn.Parameter(torch.randn(rank, in_features, generator=generator) / math.sqrt(in_features))  # (R, I)
        # B: zeros, so B @ A is zero and the adapted model starts equal to the base.
        self.B = nn.Parameter(torch.zeros(out_features, rank))  # (O, R)

    @property
    def weight(self) -> Tensor:
        """The frozen base weight W0 (O, I), for code that reads the layer's weight."""
        return self.base.weight

    @property
    def bias(self) -> Tensor | None:
        """The frozen base bias (O,), for code that reads the layer's bias (edits.py)."""
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        """The base layer's output for `x` (..., I) plus the low-rank correction, (..., O)."""
        frozen = self.base(x)  # (..., O): W0 x + bias, unchanged by training
        down = x @ self.A.T  # (..., R): the input squeezed into R numbers
        up = down @ self.B.T  # (..., O): spread back out to the layer's output width
        return frozen + self.scale * up  # (..., O)

    def delta(self) -> Tensor:
        """The full-size change this adapter makes to the weight: scale * B @ A, (O, I)."""
        return self.scale * self.B @ self.A  # (O, R) @ (R, I) -> (O, I)


# [/excerpt]


def add_adapters(model: GPT, rank: int, seed: int) -> dict[str, LoRALinear]:
    """Freeze every weight of `model` and give each block's attention layers an adapter.

    Returns the adapters by their layer's name in the model's state, such as
    "blocks.0.attn.qkv". The model is changed in place.
    """
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    adapters = {}
    for index, block in enumerate(model.blocks):
        for path in ADAPTED_LAYERS:
            owner_name, layer_name = path.split(".")
            owner = getattr(block, owner_name)
            adapter = LoRALinear(getattr(owner, layer_name), rank, generator)
            setattr(owner, layer_name, adapter)
            adapters[f"blocks.{index}.{path}"] = adapter
    return adapters


def adapter_tensors(adapters: dict[str, LoRALinear]) -> dict[str, Tensor]:
    """Only the learned numbers: each layer's A and B, named as a standard adapter file names them."""
    tensors = {}
    for name, adapter in adapters.items():
        tensors[f"{name}.lora_A.weight"] = adapter.A.detach().clone()  # (R, I)
        tensors[f"{name}.lora_B.weight"] = adapter.B.detach().clone()  # (O, R)
    return tensors


# [excerpt: lora_merge]
def merge_adapters(base: dict[str, Tensor], adapters: dict[str, LoRALinear]) -> dict[str, Tensor]:
    """Fold each adapter into a copy of the base weights: W = W0 + scale * B @ A.

    `base` is a GPT's state (name to tensor). Returns a new state of the same names and
    shapes, so it loads into an ordinary GPT and runs without the adapters.
    """
    merged = {name: tensor.detach().clone() for name, tensor in base.items()}
    for name, adapter in adapters.items():
        key = f"{name}.weight"
        # The same matrix the adapter adds at every forward pass, added once, here.
        merged[key] = merged[key] + adapter.delta().detach()  # (O, I)
    return merged


# [/excerpt]


# [excerpt: weight_average]
def average_weights(first: dict[str, Tensor], second: dict[str, Tensor]) -> dict[str, Tensor]:
    """Merge two models of the same shape by averaging every number: (W1 + W2) / 2.

    This only makes sense for two descendants of one base: they start from the same
    numbers, so a weight in one has the same job as the weight in the same place in
    the other. Two models trained from different random starts may not.
    """
    if first.keys() != second.keys():
        raise ValueError("The two models do not have the same weights.")
    averaged = {}
    for name, tensor in first.items():
        if tensor.shape != second[name].shape:
            raise ValueError(f"{name} has different shapes in the two models.")
        averaged[name] = (tensor.detach() + second[name].detach()) / 2  # same shape as the weight
    return averaged


# [/excerpt]


def trainable_count(adapters: dict[str, LoRALinear]) -> int:
    """How many numbers the adapters learn: R * (I + O) for each adapted layer."""
    return sum(adapter.A.numel() + adapter.B.numel() for adapter in adapters.values())
