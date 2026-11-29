"""Edits: switching parts of a trained model off inside one forward pass.

To find out what an attention head or an MLP layer does, take it away and see what
changes. An `Edits` names the components to take away, and `GPT.forward` (given
`edits=`) replaces each one's output as it goes:

- an attention head's output is its slice of the mixed values, (B, T, D) for each
  head, before the heads are joined and passed through the output projection;
- an MLP's output is what it adds to the residual stream, (B, T, C);
- a layer's attention bias is the output projection's bias, (C,), which the
  projection adds to every token whatever the heads say.

Each is replaced in one of two ways:

- "zero": by zeros, as if the component were not there at all. Simple, but a model
  never saw zeros there while training, so part of what changes is the surprise.
- "mean": by its average over the prompt's positions, the same vector at every
  position. That keeps the component's usual "background" output and removes only
  what it says about each token in particular.

Zeroing every head of a layer does not quite remove its attention: the output
projection adds its bias whatever comes in, the same small vector for every token.
Switching off the layer's "attn_bias" as well removes it, so a whole block is taken
away exactly by naming all its heads, its MLP and its attention bias.

Shapes in the comments use the letters from `gpt.py`.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
from torch import Tensor

# Only for the type hints: `gpt.py` imports this file, so importing it back for real
# would be circular.
if TYPE_CHECKING:
    from modellab.model.gpt import GPTConfig

MODES = ("zero", "mean")


class Component(TypedDict):
    """One part of the model to switch off: a head of one layer, one layer's MLP, or
    one layer's attention bias."""

    kind: Literal["head", "mlp", "attn_bias"]
    layer: int  # 0 for the first block
    head: int | None  # which head, for kind "head"; None (or left out) otherwise


class Ablation(TypedDict):
    """What to switch off, and what to put in its place."""

    components: list[Component]
    mode: Literal["zero", "mean"]


def _replace(output: Tensor, mode: str) -> Tensor:
    """What takes the place of one component's `output` (B, T, N): zeros, or its mean
    over the T positions repeated at every position."""
    if mode == "zero":
        return torch.zeros_like(output)  # (B, T, N)
    return output.mean(dim=1, keepdim=True).expand_as(output)  # (B, T, N)


@dataclass(frozen=True)
class LayerEdits:
    """The edits for one block: which of its heads, and whether its MLP and its
    attention bias, are switched off.

    Frozen, with the heads in a tuple, because one of these (`NO_EDITS`) is shared
    by every layer of every model: nothing may change it.
    """

    heads: tuple[int, ...]  # the heads to replace, in order
    mlp: bool  # whether to replace the MLP's output
    mode: str  # "zero" or "mean" (see `MODES`)
    attn_bias: bool = False  # whether to take the attention's projection bias out

    def edit_heads(self, out: Tensor) -> Tensor:
        """The per-head outputs `out` (B, H, T, D) with the named heads replaced."""
        if not self.heads:
            return out
        # A copy, so the tensor attention computed is left as it was.
        out = out.clone()  # (B, H, T, D)
        for head in self.heads:
            out[:, head] = _replace(out[:, head], self.mode)  # (B, T, D)
        return out

    def edit_mlp(self, out: Tensor) -> Tensor:
        """The MLP's output `out` (B, T, C), replaced if this layer's MLP is switched off."""
        return _replace(out, self.mode) if self.mlp else out

    def edit_attn_bias(self, out: Tensor, bias: Tensor | None) -> Tensor:
        """The attention's projected output `out` (B, T, C), without the projection's
        `bias` (C,) if this layer's attention bias is switched off and the mode is "zero".

        The bias is the same at every position, so its mean over the prompt is the bias
        itself: "mean" replacement leaves it where it is.
        """
        if not self.attn_bias or self.mode != "zero" or bias is None:
            return out
        return out - bias  # (B, T, C): the (C,) bias taken from every token


# The edits of a layer where nothing is switched off: every output passes through
# unchanged. It is what the model's layers use when no edits are asked for, so the
# edit points in `gpt.py` are plain lines rather than checks for "no edits".
NO_EDITS = LayerEdits(heads=(), mlp=False, mode="zero")


def _whole_number(component: dict, key: str) -> int | None:
    """`component[key]`, checked to be a whole number (or None); raises ValueError."""
    value = component[key]
    # `True` is an int to Python, but never a sensible layer or head.
    if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
        raise ValueError(f"A component's {key} must be a whole number, not {value!r}.")
    return value


class Edits:
    """Which heads and MLPs to switch off in a forward pass, checked against a model's shape."""

    def __init__(self, ablation: Ablation, config: "GPTConfig"):
        """Check `ablation` against `config` and sort its components by layer.

        Raises ValueError for an unknown mode or kind, a layer or head the model does
        not have, a head missing from (or given for) a component, or an MLP in a model
        built without them. A component's kind is "head", "mlp" or "attn_bias".
        """
        if not isinstance(ablation, dict) or not {"components", "mode"} <= ablation.keys():
            raise ValueError("An ablation needs its components and its mode.")
        mode = ablation["mode"]
        if not isinstance(ablation["components"], list):
            raise ValueError("An ablation's components must be a list.")
        if mode not in MODES:
            raise ValueError(f"The mode must be one of {', '.join(MODES)}, not {mode!r}.")
        heads: dict[int, list[int]] = {}
        mlps: set[int] = set()
        biases: set[int] = set()
        for component in ablation["components"]:
            if not isinstance(component, dict) or not {"kind", "layer"} <= component.keys():
                raise ValueError(f"A component needs its kind and its layer, not {component!r}.")
            kind = component["kind"]
            layer = _whole_number(component, "layer")
            head = _whole_number(component, "head") if "head" in component else None
            if layer is None or not 0 <= layer < config.n_layer:
                raise ValueError(f"There is no layer {layer}; the layers are 0 to {config.n_layer - 1}.")
            if kind == "head":
                if head is None or not 0 <= head < config.n_head:
                    raise ValueError(f"There is no head {head}; each layer's heads are 0 to {config.n_head - 1}.")
                heads.setdefault(layer, []).append(head)
            elif kind == "mlp":
                if head is not None:
                    raise ValueError(f"An MLP has no heads, but head {head} was given.")
                if not config.use_mlp:
                    raise ValueError("This model was built without MLP layers.")
                mlps.add(layer)
            elif kind == "attn_bias":
                if head is not None:
                    raise ValueError(f"An attention bias belongs to the whole layer, but head {head} was given.")
                biases.add(layer)
            else:
                raise ValueError(f"A component is a head, an MLP or an attention bias, not {kind!r}.")
        self.mode = mode
        self._layers = {
            layer: LayerEdits(tuple(sorted(set(heads.get(layer, [])))), layer in mlps, mode, layer in biases)
            for layer in sorted(set(heads) | mlps | biases)
        }

    def layer(self, index: int) -> LayerEdits:
        """The edits for block `index`: `NO_EDITS` if nothing in it is switched off."""
        return self._layers.get(index, NO_EDITS)
