"""Attribution: which part of the model produced an answer.

The residual stream is a running sum: the embeddings, then every attention head, every
layer's attention bias and every MLP each add a vector to it, and the final stream is
what gets turned into next-token scores (see `ComponentAdapter.components`). The last
step is the final layer norm, then the output projection (the unembedding):

    logits = ((x - mean(x)) / std(x) * weight + bias) @ unembedding.T

with x the final stream (C,) at one position. Everything here is linear in x except
`std(x)`, the norm's scale. Holding that scale at the value it actually had, each
part p of x gets its own scores,

    ((p - mean(p)) / std * weight) @ unembedding.T,    (V,)

and these, plus the norm's bias through the unembedding, add up to the real logits
exactly. A part's score for one candidate token is its *direct* contribution: how far
it pushed that token's score up or down on its own.

Two cautions, both said on screen:

- Direct effects only. A head can matter mostly by changing what a later head or MLP
  reads; that shows up in the later part's contribution, not in its own. Switching a
  part off (an ablation, see `service.switch_off`) shows its total effect.
- A score only matters relative to the others: softmax is unchanged when every token's
  score goes up by the same amount. So each contribution also comes with
  `logit_minus_mean`, its push on this token less its average push over the whole
  vocabulary: a part that raises every token alike has a large `logit` and a
  `logit_minus_mean` near zero, and changes no probability.

All of it is one forward pass for the parts, one for the real logits, and a product of
a (N, C) matrix of parts with the (C, V) unembedding, N being about L * (H + 2): fast.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.errors import LabError
from modellab.inspect.service import DECIMALS, DEVICE, resolve_prompt
from modellab.kinds.base import ComponentAdapter, require_ability
from modellab.kinds.registry import load_adapter
from modellab.model.sampling import candidates
from modellab.tokenisers.base import Token

APPROXIMATION = (
    "These are direct effects only: each part's output is passed straight to the scores, "
    "with the final layer norm's scale held at the value it actually had. A part can also "
    "matter by changing what later parts do, which this does not show; switching it off "
    "shows its total effect."
)


def _component(kind: str, layer: int | None = None, head: int | None = None) -> dict:
    return {"kind": kind, "layer": layer, "head": head}


def _parts_at(adapter: ComponentAdapter, parts: dict, position: int) -> tuple[list[dict], Tensor]:
    """Every component's addition at `position`, named in reading order: the embeddings,
    then each layer's heads, attention bias and MLP. Returns `(names, vectors)`, the
    vectors (N, C), one row per name.

    The MLPs of a model built without them (all zeros in `parts`) are left out, as they
    are left out of what can be switched off.
    """
    arch = adapter.describe()
    has_mlps = "neurons" not in arch["unavailable"]  # as `service.switch_off` decides it
    names = [_component("embed")]
    rows = [parts["embed"][position]]  # each (C,)
    for layer in range(arch["n_layer"]):
        for head in range(arch["n_head"]):
            names.append(_component("head", layer, head))
            rows.append(parts["heads"][layer, head, position])
        names.append(_component("attn_bias", layer))
        rows.append(parts["attn_bias"][layer, position])
        if has_mlps:
            names.append(_component("mlp", layer))
            rows.append(parts["mlps"][layer, position])
    return names, torch.stack(rows).float()  # (N, C)


def _direct_scores(parts: dict, vectors: Tensor, position: int) -> Tensor:
    """Each part's own next-token scores (N, V): its vector (N, C) through the final
    norm, the norm's scale held at what it was for the whole stream at `position`, then
    through the unembedding. The norm's bias is left out: it is added once, not per part."""
    scale = parts["final_scale"]
    if scale["mean_removed"]:
        # Taking away the mean is linear: the mean of a sum is the sum of the means.
        vectors = vectors - vectors.mean(dim=-1, keepdim=True)  # (N, C)
    normed = vectors / scale["std"][position] * scale["weight"]  # (N, C): std is (1,) here
    return normed @ parts["unembedding"].float().T  # (N, V)


def _breakdown(names: list[dict], scores: Tensor, bias_logits: Tensor, logits: Tensor, probs: Tensor,
               token: Token) -> dict:
    """One candidate's score split by component: `{"candidate", "logit", "prob", "sum",
    "bias", "contributions": [{"component", "logit", "logit_minus_mean"}]}`."""
    id = token["id"]
    pushes = scores[:, id]  # (N,): each part's push on this token
    relative = pushes - scores.mean(dim=-1)  # (N,): less each part's average push over V
    return {
        "candidate": token,
        "logit": round(float(logits[id]), DECIMALS),
        "prob": round(float(probs[id]), DECIMALS),
        # Added up before rounding, in double precision, to show the parts agree with the logit.
        "sum": round(float(pushes.double().sum() + bias_logits[id].double()), DECIMALS),
        "bias": round(float(bias_logits[id]), DECIMALS),
        "contributions": [
            {
                "component": name,
                "logit": round(float(push), DECIMALS),
                "logit_minus_mean": round(float(rel), DECIMALS),
            }
            for name, push, rel in zip(names, pushes, relative, strict=True)
        ],
    }


def attribute(
    data_dir: Path,
    run_id: str,
    step: int | None,
    text: str | None,
    ids: list[int] | None,
    position: int | None,
    candidate: int | None,
    compare: bool = False,
) -> dict:
    """How much each component of `run_id`'s model at `step` pushed `candidate`'s score
    at token `position` (None for the last) up or down: its direct contribution.

    `candidate` None is the model's likeliest next token there. With `compare`,
    `runner_up` gives the same breakdown for the likeliest token other than the
    candidate, so the difference of the two says why this token rather than that one.

    Returns `{"tokens", "truncated", "position", "approximation", "runner_up"}` and the
    candidate's breakdown: `candidate`, `logit` (its real score), `prob`, `bias` (the
    final norm's bias through the unembedding), `contributions` and `sum` (the
    contributions plus `bias`, which equals `logit` to within rounding).

    Raises `ability_unavailable` for a model that cannot be split into parts,
    `bad_token` for a candidate outside the vocabulary, and the errors of
    `resolve_prompt` and `load_adapter`.
    """
    if text == "" and ids is None:
        raise LabError("empty_prompt", "The prompt is empty.", "Type some text to run through the model.")
    adapter = require_ability(load_adapter(data_dir, run_id, step, device=DEVICE), "components")
    tokeniser = adapter.tokeniser
    ids, truncated, position = resolve_prompt(adapter, text, ids, position)
    V = adapter.describe()["vocab_size"]
    if candidate is not None and not 0 <= candidate < V:
        raise LabError(
            "bad_token",
            f"There is no token {candidate}; this vocabulary's ids run from 0 to {V - 1}.",
            "Choose a candidate from the vocabulary.",
        )

    logits = adapter.forward(ids, set())["logits"][position].float()  # (V,): the real scores
    probs = F.softmax(logits, dim=-1)  # (V,)
    # Ranked as the odds panel ranks them, so "the top candidate" is the same token there.
    ranked = [c["id"] for c in candidates(logits, probs, tokeniser, 2)]
    if candidate is None:
        candidate = ranked[0]

    parts = adapter.components(ids)
    names, vectors = _parts_at(adapter, parts, position)  # N names, (N, C)
    scores = _direct_scores(parts, vectors, position)  # (N, V)
    bias_logits = parts["final_bias_logits"].float()  # (V,)

    def breakdown(id: int) -> dict:
        return _breakdown(names, scores, bias_logits, logits, probs, Token(id=id, text=tokeniser.token_text(id)))

    runner_up = None
    if compare and V > 1:
        runner_up = breakdown(next(id for id in ranked if id != candidate))
    return {
        "tokens": [Token(id=id, text=tokeniser.token_text(id)) for id in ids],
        "truncated": truncated,
        "position": position,
        **breakdown(candidate),
        "runner_up": runner_up,
        "approximation": APPROXIMATION,
    }
