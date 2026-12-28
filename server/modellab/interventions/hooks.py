"""Read every patchable activation of a GPT run, and replace chosen ones in another run.

Both use PyTorch forward hooks on the module boundaries `model/gpt.py` already has, so
`gpt.py` and `edits.py` stay exactly as they are to read. The five hook places:

- `model.dropout`, forward hook: the residual stream after the embeddings (token plus
  position vectors; the dropout is an identity in eval mode). Residual layer 0.
- `model.blocks[l]`, forward hook, first output: the residual stream after block l.
  Residual layer l + 1.
- `model.blocks[l].attn`, forward hook, first output: what attention adds, after the
  output projection and its bias, before the block's dropout and the add.
- `model.blocks[l].mlp`, forward hook: what the MLP adds (absent without MLPs).
- `model.blocks[l].attn.proj`, forward pre-hook, first input: the heads' outputs side by
  side, (B, T, H * D); head h is columns h * D to (h + 1) * D. The same quantity
  `edits.py` replaces when it switches a head off.

Hooks go only on a model built for one request (the exact saved-state reader's
disposable eval model), never on one another screen holds. Every hook is registered in
an `ExitStack`, so it is removed on every path: a normal return, a stop raised by
`check_stop` inside the pass, and any exception inside a hook.
"""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from modellab.model.gpt import GPT

SiteKind = Literal["resid", "attn", "mlp", "head"]
KINDS: tuple[SiteKind, ...] = ("resid", "attn", "mlp", "head")
StopCheck = Callable[[], None]


@dataclass(frozen=True)
class Activations:
    """One run's activations at every site, each (T, C) for its one prompt."""

    resid: tuple[Tensor, ...]  # n_layer + 1: after the embeddings, then after each block
    attn: tuple[Tensor, ...]  # n_layer: what each block's attention adds
    mlp: tuple[Tensor, ...]  # n_layer, or empty for a model built without MLPs
    heads: tuple[Tensor, ...]  # n_layer: each block's heads side by side, before the projection
    logits: Tensor  # (V,): the scores at the last position


@dataclass(frozen=True)
class Patch:
    """Replace one site's vectors at `positions` with another run's.

    `layer` is 0 to n_layer for "resid" (0 is after the embeddings) and 0 to n_layer - 1
    otherwise; `head` names the head for "head" and is None for the other kinds.
    """

    kind: SiteKind
    layer: int
    positions: tuple[int, ...]
    head: int | None = None


def _require_disposable(model: GPT) -> None:
    """Refuse a model in training mode or one that already carries hooks: either means it
    is not the bare eval model built for this request."""
    if model.training:
        raise ValueError("Patching runs only on a model in eval mode.")
    if any(module._forward_hooks or module._forward_pre_hooks for module in model.modules()):
        raise ValueError("This model already has hooks; patching needs a model built for this request alone.")


def _check(model: GPT, patch: Patch, length: int) -> None:
    c = model.config
    if patch.kind not in KINDS:
        raise ValueError(f"There is no site kind {patch.kind!r}.")
    top = c.n_layer if patch.kind == "resid" else c.n_layer - 1
    if not 0 <= patch.layer <= top:
        raise ValueError(f"There is no {patch.kind} layer {patch.layer}.")
    if patch.kind == "mlp" and not c.use_mlp:
        raise ValueError("This model was built without MLP layers.")
    if (patch.kind == "head") != (patch.head is not None):
        raise ValueError("A head patch names its head, and only a head patch does.")
    if patch.head is not None and not 0 <= patch.head < c.n_head:
        raise ValueError(f"There is no head {patch.head}.")
    if not patch.positions or any(not 0 <= p < length for p in patch.positions):
        raise ValueError(f"A patch needs positions from 0 to {length - 1}.")


def _places(model: GPT) -> dict[tuple[SiteKind, int], tuple[nn.Module, bool]]:
    """Each site's module and whether its hook is a pre-hook (only the heads')."""
    places: dict[tuple[SiteKind, int], tuple[nn.Module, bool]] = {("resid", 0): (model.dropout, False)}
    for layer, block in enumerate(model.blocks):
        places["resid", layer + 1] = (block, False)
        places["attn", layer] = (block.attn, False)
        if block.mlp is not None:
            places["mlp", layer] = (block.mlp, False)
        places["head", layer] = (block.attn.proj, True)
    return places


def _ids(ids: Sequence[int], rows: int) -> Tensor:
    return torch.tensor([list(ids)], dtype=torch.long).expand(rows, -1)


def _stop_hooks(model: GPT, stack: ExitStack, check_stop: StopCheck | None) -> None:
    """Check for a stop before every block, as the microscope's prompt reader does."""
    if check_stop is None:
        return
    for block in model.blocks:
        handle = block.register_forward_pre_hook(lambda _module, _inputs: check_stop())
        stack.callback(handle.remove)


# [excerpt: patch_hooks]
def capture(model: GPT, ids: Sequence[int], check_stop: StopCheck | None = None) -> Activations:
    """Run `ids` once and keep a copy of every site's activations."""
    _require_disposable(model)
    seen: dict[tuple[SiteKind, int], Tensor] = {}
    with ExitStack() as stack, torch.inference_mode():
        for (kind, layer), (module, pre) in _places(model).items():
            def keep(_module, inputs, output=None, key=(kind, layer), pre=pre):
                value = inputs[0] if pre else output
                value = value[0] if isinstance(value, tuple) else value  # a block's or attention's first output
                seen[key] = value[0].detach().clone()  # (T, C) for the one prompt
            handle = (module.register_forward_pre_hook(keep) if pre
                      else module.register_forward_hook(keep))
            stack.callback(handle.remove)
        _stop_hooks(model, stack, check_stop)
        logits, _ = model(_ids(ids, 1))
    n = model.config.n_layer

    def layers(kind):
        return tuple(seen[kind, layer] for layer in range(n) if (kind, layer) in seen)

    return Activations(tuple(seen["resid", layer] for layer in range(n + 1)), layers("attn"), layers("mlp"),
                       layers("head"), logits[0, -1].clone())


def _source(source: Activations, kind: SiteKind, layer: int) -> Tensor:
    if kind == "resid":
        return source.resid[layer]
    return {"attn": source.attn, "mlp": source.mlp, "head": source.heads}[kind][layer]


def patched_logits(model: GPT, ids: Sequence[int], source: Activations, rows: Sequence[Sequence[Patch]],
                   check_stop: StopCheck | None = None) -> Tensor:
    """Run `ids` once per row, in one batch, with each row's patches copied in from
    `source`, and return the last-position scores (rows, V).

    Row r's hook replaces only row r's named positions (and, for a head, its columns);
    everything else in the module's output passes on unchanged.
    """
    _require_disposable(model)
    length = len(ids)
    if not rows:
        return torch.empty(0, model.config.vocab_size)
    by_place: dict[tuple[SiteKind, int], list[tuple[int, Patch]]] = {}
    for row, patches in enumerate(rows):
        for patch in patches:
            _check(model, patch, length)
            by_place.setdefault((patch.kind, patch.layer), []).append((row, patch))
    D = model.config.n_embd // model.config.n_head
    places = _places(model)
    with ExitStack() as stack, torch.inference_mode():
        for (kind, layer), patches in by_place.items():
            module, pre = places[kind, layer]
            values = _source(source, kind, layer)  # (T, C) from the other run

            def replace(value: Tensor, patches=patches, values=values) -> Tensor:
                value = value.clone()  # (rows, T, C): the module's own tensor is left as it was
                for row, patch in patches:
                    where = list(patch.positions)
                    columns = slice(None) if patch.head is None else slice(patch.head * D, (patch.head + 1) * D)
                    value[row, where, columns] = values[where, columns]
                return value

            if pre:
                def hook(_module, inputs, replace=replace):
                    return (replace(inputs[0]), *inputs[1:])
                handle = module.register_forward_pre_hook(hook)
            else:
                def hook(_module, _inputs, output, replace=replace):
                    if isinstance(output, tuple):  # a block's (x, pattern, kv) or attention's (out, pattern, kv)
                        return (replace(output[0]), *output[1:])
                    return replace(output)
                handle = module.register_forward_hook(hook)
            stack.callback(handle.remove)
        _stop_hooks(model, stack, check_stop)
        logits, _ = model(_ids(ids, len(rows)))
    return logits[:, -1].clone()


# [/excerpt]


def residual_rows(model: GPT, rows: Sequence[Sequence[int]], check_stop: StopCheck | None = None,
                  batch: int = 256) -> Tensor:
    """The residual stream at every layer for many prompts of one length: (n_layer + 1, N, T, C).

    The same hook places as `capture` (the output of `model.dropout`, then each block's
    first output), run in batches; the copying task's probe reads it.
    """
    _require_disposable(model)
    n = model.config.n_layer
    chunks: list[list[Tensor]] = []
    for start in range(0, len(rows), batch):
        seen: dict[int, Tensor] = {}
        with ExitStack() as stack, torch.inference_mode():
            for layer, module in enumerate([model.dropout, *model.blocks]):
                def keep(_module, _inputs, output, layer=layer):
                    seen[layer] = (output[0] if isinstance(output, tuple) else output).detach().clone()
                handle = module.register_forward_hook(keep)
                stack.callback(handle.remove)
            _stop_hooks(model, stack, check_stop)
            model(torch.tensor([list(row) for row in rows[start:start + batch]], dtype=torch.long))
        chunks.append([seen[layer] for layer in range(n + 1)])
    return torch.stack([torch.cat([chunk[layer] for chunk in chunks]) for layer in range(n + 1)])
