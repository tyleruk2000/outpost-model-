"""The walkthrough: one token followed through every operation of the forward pass.

For a prompt, a chosen token and a chosen attention head, `trace` lists each
operation of `GPT.forward` in the order it happens, with the real numbers going in
and coming out for that token, the formula in the code's own names, a sentence about
what just happened, and the line of code that does it:

    tok_emb, pos_emb, add_emb,
    for each block: ln1, qkv, scores, mask, softmax, mix, proj, add_attn,
                    ln2, mlp_up, gelu, mlp_down, add_mlp,
    ln_f, unembed, softmax_out

A step for a part the model was built without is left out (no `pos_emb` or `add_emb`
without positions, no `mask` without the causal mask, no `ln*` without layer norm, no
MLP steps without MLPs); without residual connections the adds become `replace_attn`
and `replace_mlp`, since each output then replaces the stream.

The trace calls the model's own modules and parameters in the order `forward` does
(`block.ln_1`, the attention's `qkv` and `proj`, the MLP's `fc` and `proj`...), and
repeats only the single lines of arithmetic `forward` writes out itself (the scores,
the mask, the softmax, the weighted sum and the adds). Tests check it against the real
forward pass, so the two cannot drift apart. The line of each step is found from a
`# [step: ID]` marker on that line of the code (see `source/excerpts.py`).

Each value is a `Value`: a vector is the chosen token's (C, D, T or 4C numbers; the
V scores and probabilities are cut to the 50 highest, with their tokens as `labels`);
a matrix keeps at most 64 rows around the row in use (`row` is its index among the
rows kept, `labels` the tokens of the rows kept) and 64 columns; `shape` is always
the whole value's. Numbers are rounded to 4 places; a score masked to minus infinity,
which JSON cannot hold, is null.
"""

import math
from pathlib import Path
from typing import TypedDict

import torch
import torch.nn.functional as F
from torch import Tensor

from modellab.inspect.service import DECIMALS, DEVICE, check_head, resolve_prompt
from modellab.kinds.base import require_ability
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.kinds.registry import load_adapter
from modellab.model.sampling import candidates
from modellab.source.excerpts import step_line
from modellab.tokenisers.base import Token

TOP = 50  # how many of the V next-token scores and probabilities a step shows
MATRIX_CAP = 64  # the most rows, and columns, a matrix shows


class Value(TypedDict):
    """One input or output of a step, for the chosen token."""

    name: str
    shape: list[int]  # the whole value's shape, even where `values` holds only part of it
    kind: str  # "vector", "matrix" or "scalar"
    values: list
    row: int | None  # for a matrix, the index among the rows shown of the row in use
    labels: list[str] | None  # what each entry (or, for a matrix, each row shown) is


class TraceStep(TypedDict):
    """One operation of the forward pass, for the chosen token."""

    id: str
    title: str
    formula: str  # in the code's own names
    layer: int | None  # the block, for a step inside one
    head: int | None  # the head, for an attention step that is per head
    excerpt: str  # the excerpt holding the line that does it
    line: int  # that line, 1-based in the excerpt's file
    inputs: list[Value]
    output: Value
    note: str  # what just happened, in this prompt's numbers


# Helpers that turn tensors into values and numbers into words.


def _numbers(values: Tensor) -> list:
    """`values` as (nested) lists rounded to `DECIMALS` places, minus infinity as None."""
    # In double precision, so a rounded float32 does not reach JSON with stray digits.
    rounded = torch.round(values.double(), decimals=DECIMALS).tolist()
    if values.dim() == 1:
        return [None if math.isinf(number) else number for number in rounded]
    return [[None if math.isinf(number) else number for number in row] for row in rounded]


def _vector(name: str, values: Tensor, labels: list[str] | None = None) -> Value:
    """A whole vector."""
    return Value(name=name, shape=list(values.shape), kind="vector", values=_numbers(values), row=None, labels=labels)


def _scalar(name: str, number: int) -> Value:
    """A single number, such as a token id."""
    return Value(name=name, shape=[], kind="scalar", values=[number], row=None, labels=None)


def _matrix(name: str, values: Tensor, row: int | None, labels: list[str] | None) -> Value:
    """A matrix cut to at most `MATRIX_CAP` rows around `row` (the first rows if None)
    and its first `MATRIX_CAP` columns; `labels` names every row of the whole matrix."""
    rows = values.shape[0]
    start = 0
    if row is not None:
        start = min(max(row - MATRIX_CAP // 2, 0), max(rows - MATRIX_CAP, 0))
    stop = min(start + MATRIX_CAP, rows)
    return Value(
        name=name,
        shape=list(values.shape),
        kind="matrix",
        values=_numbers(values[start:stop, :MATRIX_CAP]),
        row=None if row is None else row - start,
        labels=None if labels is None else labels[start:stop],
    )


def _quoted(text: str) -> str:
    """A token's text as a sentence quotes it, with a newline or tab shown as `\\n` or `\\t`."""
    return repr(text)


def _largest(values: list, among: int | None = None) -> int:
    """The index of the first largest number in `values[:among]` (None counts as smallest)."""
    pool = values[:among] if among is not None else values
    return max(range(len(pool)), key=lambda i: -math.inf if pool[i] is None else pool[i])


def _length(values: list) -> float:
    """The length (Euclidean norm) of a vector of numbers."""
    return math.sqrt(sum(number * number for number in values))


def _spread(vector: Tensor) -> tuple[float, float]:
    """A vector's mean and spread (standard deviation), as layer norm measures them."""
    return float(vector.mean()), float(vector.std(unbiased=False))


class _Tracer:
    """Builds the steps one by one, each with its line of code."""

    def __init__(self, labels: list[str], position: int, head: int):
        self.labels = labels  # each token's text
        self.position = position
        self.head = head
        self.steps: list[TraceStep] = []

    def add(
        self,
        step_id: str,
        title: str,
        formula: str,
        inputs: list[Value],
        output: Value,
        note: str,
        layer: int | None = None,
        per_head: bool = False,
    ) -> None:
        where = step_line(step_id)
        self.steps.append(
            TraceStep(
                id=step_id,
                title=title,
                formula=formula,
                layer=layer,
                head=self.head if per_head else None,
                excerpt=where["excerpt"],
                line=where["line"],
                inputs=inputs,
                output=output,
                note=note,
            )
        )

    def token(self, index: int) -> str:
        """A token named as a note names it: its text and its index."""
        return f"{_quoted(self.labels[index])} (token {index})"

    def layer_norm(
        self, step_id: str, formula: str, before: Tensor, after: Tensor, layer: int | None, eps: float
    ) -> None:
        """A layer norm step, from the stream `before` (C,) to `after` (C,)."""
        mean, spread = _spread(before)
        centred_spread = spread / math.sqrt(spread**2 + eps)
        new_mean, new_spread = _spread(after)
        title = "Final layer norm" if layer is None else "Layer norm"
        self.add(
            step_id, title, formula, [_vector("stream", before)], _vector("normalised", after),
            f"The stream had mean {mean:.2f} and spread {spread:.2f}. Layer norm subtracts the mean and divides "
            f"by the square root of variance plus epsilon ({eps:g}), giving spread {centred_spread:.2f} before "
            f"the learned scale and shift. The output has mean {new_mean:.2f} and spread {new_spread:.2f}.",
            layer,
        )

    def stream_update(self, step_id: str, formula: str, what: str, stream: Tensor, out: Tensor, new: Tensor,
                      layer: int, residual: bool) -> None:
        """An add to the residual stream, or with residual connections off, a replacement of it."""
        stream_value, out_value, new_value = _vector("stream", stream), _vector(what, out), _vector("new stream", new)
        before, added, after = (_length(value["values"]) for value in (stream_value, out_value, new_value))
        if residual:
            self.add(
                step_id, "Add to the stream", formula, [stream_value, out_value], new_value,
                f"The {what} (length {added:.2f}) is added to the stream (length {before:.2f}), "
                f"which now has length {after:.2f}.",
                layer,
            )
        else:
            self.add(
                step_id, "Replace the stream", formula, [out_value], new_value,
                f"With the residual connection off, the {what} (length {added:.2f}) replaces the stream "
                f"(length {before:.2f}) instead of being added to it.",
                layer,
            )


def trace(adapter: GPTAdapter, ids: list[int], position: int, head: int) -> list[TraceStep]:
    """Every operation of the forward pass over `ids`, in order, for the token at
    `position` and, in attention, for head `head`: a list of `TraceStep`.

    `ids` must fit the model's context; `position` and `head` must exist (the route
    checks all three). Runs on whatever device the model is on; returns plain lists.
    Raises ValueError for a model in training mode.
    """
    model = adapter.model
    # Dropout in training mode would change the numbers from one call to the next, and
    # they would no longer be the model's own answer.
    if model.training:
        raise ValueError("The model must be in evaluation mode (`model.eval()`) to be traced.")
    config = model.config
    tokeniser = adapter.tokeniser
    labels = [tokeniser.token_text(token) for token in ids]
    tracer = _Tracer(labels, position, head)
    p = position
    T, C, H = len(ids), config.n_embd, config.n_head
    D = C // H
    device = next(model.parameters()).device
    # What a layer reads: the stream after its layer norm, or the stream itself without one.
    normed = "normalised" if config.use_layer_norm else "stream"

    with torch.no_grad():
        # Embeddings: as the `embeddings` excerpt of `GPT.forward`.
        idx = torch.tensor([ids], device=device)  # (1, T)
        positions = torch.arange(T, device=device)  # (T,)
        tok = model.tok_emb(idx)  # (1, T, C)
        token_vector = _vector("token vector", tok[0, p])
        tracer.add(
            "tok_emb", "Token embedding", "tok = tok_emb(idx)", [_scalar("token id", ids[p])], token_vector,
            f"Token {p}, {_quoted(labels[p])}, has id {ids[p]}, so its vector is row {ids[p]} of the "
            f"{config.vocab_size}-row table: {C} numbers, of length {_length(token_vector['values']):.2f}.",
        )
        x = tok  # (1, T, C)
        if config.use_position:
            pos = model.pos_emb(positions)  # (T, C)
            position_vector = _vector("position vector", pos[p])
            tracer.add(
                "pos_emb", "Position embedding", "pos = pos_emb(positions)", [_scalar("position", p)],
                position_vector,
                f"Position {p} has its own row in the position table: {C} numbers, of length "
                f"{_length(position_vector['values']):.2f}.",
            )
            x = tok + pos  # (1, T, C)
            stream = _vector("stream", x[0, p])
            tracer.add(
                "add_emb", "Add them", "x = tok + pos", [token_vector, position_vector], stream,
                f"The token's vector plus its position's starts the residual stream, of length "
                f"{_length(stream['values']):.2f}.",
            )
        x = model.dropout(x)  # (1, T, C): nothing is dropped in evaluation mode

        for layer, block in enumerate(model.blocks):
            attn = block.attn
            # Attention, as `Block.forward` and `CausalSelfAttention.forward` do it.
            h = block.ln_1(x)  # (1, T, C)
            if config.use_layer_norm:
                tracer.layer_norm("ln1", "self.ln_1(x)", x[0, p], h[0, p], layer, block.ln_1.eps)

            q, k, v = attn.qkv(h).split(C, dim=-1)  # each (1, T, C)
            q = q.view(1, T, H, D).transpose(1, 2)  # (1, H, T, D)
            k = k.view(1, T, H, D).transpose(1, 2)  # (1, H, T, D)
            v = v.view(1, T, H, D).transpose(1, 2)  # (1, H, T, D)
            query, key, value = q[0, head, p], k[0, head, p], v[0, head, p]  # each (D,)
            tracer.add(
                "qkv", "Query, key and value", "q, k, v = self.qkv(x).split(C, dim=-1)",
                [_vector(normed, h[0, p])],
                _matrix("query, key, value", torch.stack([query, key, value]), None, ["query", "key", "value"]),
                f"One layer makes a query, a key and a value for every head; head {head}'s are {D} numbers each, "
                f"and its query has length {float(query.norm()):.2f}.",
                layer, per_head=True,
            )

            scores = q @ k.transpose(-2, -1) / math.sqrt(D)  # (1, H, T, T)
            score_row = _vector("scores", scores[0, head, p], labels)
            # A token may see itself and the tokens before it, unless the mask is off.
            visible = p + 1 if config.use_causal_mask else T
            # The row holds a score against every token, later ones too (the mask comes
            # next), but the largest that matters is among those the token may see.
            best = _largest(score_row["values"], visible)
            largest = score_row["values"][best]
            if visible == 1:
                which = f"it may see only itself, and its score against its own key is {largest:.2f}"
            elif config.use_causal_mask:
                which = (f"the largest score among the tokens it may see (this one and those before it), "
                         f"{largest:.2f}, is against {tracer.token(best)}")
            else:
                which = f"the largest score, {largest:.2f}, is against {tracer.token(best)}"
            tracer.add(
                "scores", "Scores", "scores = q @ k.transpose(-2, -1) / math.sqrt(D)",
                [_vector("query", query), _matrix("keys", k[0, head], p, labels)], score_row,
                f"The query is compared with every token's key and divided by √{D} = {math.sqrt(D):.2f}; {which}.",
                layer, per_head=True,
            )

            if config.use_causal_mask:
                rows = torch.arange(T, device=device).unsqueeze(1)  # (T, 1)
                cols = torch.arange(T, device=device).unsqueeze(0)  # (1, T)
                allowed = cols <= rows  # (T, T): no cache here, so the offset is 0
                scores = scores.masked_fill(~allowed, float("-inf"))  # (1, H, T, T)
                hidden = T - visible
                # The pronoun follows how many scores are masked; the rest, how many remain.
                if hidden == 1:
                    masked = "The score against the one later token becomes minus infinity, so it gets no weight"
                else:
                    masked = f"The {hidden} scores against later tokens become minus infinity, so they get no weight"
                if hidden and visible == 1:
                    note = f"{masked}; only its score against itself remains."
                elif hidden:
                    note = f"{masked}; {visible} scores remain."
                elif T == 1:
                    note = "Nothing is masked: this is the only token, so its one score remains."
                else:
                    note = f"Nothing is masked: no token comes after token {p}, so all {visible} scores remain."
                tracer.add(
                    "mask", "Causal mask", 'scores = scores.masked_fill(~allowed, float("-inf"))', [score_row],
                    _vector("masked scores", scores[0, head, p], labels), note, layer, per_head=True,
                )
            score_input = _vector("masked scores" if config.use_causal_mask else "scores", scores[0, head, p], labels)

            pattern = F.softmax(scores, dim=-1)  # (1, H, T, T)
            weights = _vector("attention", pattern[0, head, p], labels)
            best = _largest(weights["values"])
            if visible == 1:
                note = f"It can see only itself, so all of its weight, {weights['values'][best]:.2f}, goes to itself."
            else:
                note = (f"The scores become weights that sum to 1; the largest, {weights['values'][best]:.2f}, "
                        f"goes to {tracer.token(best)}.")
            tracer.add(
                "softmax", "Softmax", "pattern = F.softmax(scores, dim=-1)", [score_input], weights, note,
                layer, per_head=True,
            )

            out = attn.attn_dropout(pattern) @ v  # (1, H, T, D)
            mixed = _vector("head output", out[0, head, p])
            attended = visible  # the tokens with any weight: this one and those it may see
            if attended == 1:
                note = "It can see only itself, so its output is its own value."
            else:
                note = (f"The head's output is the average of {attended} tokens' values, weighted by attention; "
                        f"the largest share, {weights['values'][best]:.2f}, is {tracer.token(best)}'s.")
            tracer.add(
                "mix", "Weighted sum of values", "out = self.attn_dropout(pattern) @ v",
                [weights, _matrix("values", v[0, head, :attended], p, labels[:attended])], mixed, note,
                layer, per_head=True,
            )

            joined = out.transpose(1, 2).contiguous().view(1, T, C)  # (1, T, C)
            attn_out = attn.proj(joined)  # (1, T, C)
            projected = _vector("attention output", attn_out[0, p])
            tracer.add(
                "proj", "Output projection", "out = self.proj(out)", [_vector("heads side by side", joined[0, p])],
                projected,
                (f"The {H} heads' outputs, side by side ({H} × {D} = {C} numbers), are mixed into one vector "
                 if H > 1 else f"The one head's output ({C} numbers) is mixed into a vector ")
                + f"of length {_length(projected['values']):.2f}.",
                layer,
            )
            attn_out = block.dropout(attn_out)  # (1, T, C)

            new_x = (x + attn_out) if config.use_residual else attn_out  # (1, T, C)
            tracer.stream_update(
                "add_attn" if config.use_residual else "replace_attn",
                "x = x + attn_out" if config.use_residual else "x = attn_out",
                "attention output", x[0, p], attn_out[0, p], new_x[0, p], layer, config.use_residual,
            )
            x = new_x

            if config.use_mlp:
                # The MLP, as `Block.forward` and `MLP.forward` do it.
                h = block.ln_2(x)  # (1, T, C)
                if config.use_layer_norm:
                    tracer.layer_norm("ln2", "self.ln_2(x)", x[0, p], h[0, p], layer, block.ln_2.eps)
                up = block.mlp.fc(h)  # (1, T, 4C)
                up_value = _vector("widened", up[0, p])
                above = sum(number > 0 for number in up_value["values"])
                tracer.add(
                    "mlp_up", "MLP up", "x = self.fc(x)", [_vector(normed, h[0, p])], up_value,
                    f"The first layer widens {C} numbers to {4 * C}; {above} of them are above 0.",
                    layer,
                )
                active = F.gelu(up)  # (1, T, 4C)
                active_value = _vector("after GELU", active[0, p])
                on = sum(number > 0 for number in active_value["values"])
                tracer.add(
                    "gelu", "GELU", "x = F.gelu(x)", [up_value], active_value,
                    f"GELU left {on} of the {4 * C} entries active (above 0) and squashed the rest to 0 or "
                    f"just below; the largest is {max(active_value['values']):.2f}.",
                    layer,
                )
                down = block.mlp.proj(active)  # (1, T, C)
                down_value = _vector("MLP output", down[0, p])
                tracer.add(
                    "mlp_down", "MLP down", "x = self.proj(x)", [active_value], down_value,
                    f"The second layer brings the {4 * C} numbers back to {C}: the MLP's output, of length "
                    f"{_length(down_value['values']):.2f}.",
                    layer,
                )
                mlp_out = block.dropout(down)  # (1, T, C)
                new_x = (x + mlp_out) if config.use_residual else mlp_out  # (1, T, C)
                tracer.stream_update(
                    "add_mlp" if config.use_residual else "replace_mlp",
                    "x = x + mlp_out" if config.use_residual else "x = mlp_out",
                    "MLP output", x[0, p], mlp_out[0, p], new_x[0, p], layer, config.use_residual,
                )
                x = new_x

        # The unembedding, as `GPT.unembed` does it, then softmax at temperature 1.
        final = model.ln_f(x)  # (1, T, C)
        if config.use_layer_norm:
            tracer.layer_norm("ln_f", "x = self.ln_f(resid)", x[0, p], final[0, p], None, model.ln_f.eps)
        logits = model.head(final)[0, p]  # (V,)
        probs = F.softmax(logits, dim=-1)  # (V,)

    # The highest scores, listed as the odds panel lists them (most likely first).
    top = candidates(logits.float(), probs.float(), tokeniser, TOP)
    top_labels = [candidate["text"] for candidate in top]
    V = config.vocab_size
    top_scores = _top_value("logits", [candidate["logit"] for candidate in top], V, top_labels)
    top_probs = _top_value("probabilities", [candidate["prob"] for candidate in top], V, top_labels)
    tying = (
        "each score is the dot product with that token's own embedding, since the output matrix is the token table"
        if config.tie_weights
        else "with weight tying off, the output matrix is separate from the token table"
    )
    tracer.add(
        "unembed", "Unembed", "logits = self.head(x)", [_vector(normed, final[0, p])], top_scores,
        f"One score for each of the {V} tokens ({tying}); the highest, {top_scores['values'][0]:.2f}, is for "
        f"{_quoted(top_labels[0])}.",
    )
    shown = sum(top_probs["values"])
    tracer.add(
        "softmax_out", "Softmax", "probs = F.softmax(logits / temperature, dim=-1)",
        [top_scores], top_probs,
        f"At temperature 1, the likeliest next token is {_quoted(top_labels[0])}, with probability {top_probs['values'][0]:.2f}; "
        f"the {len(top)} shown hold {shown:.2f} of it all.",
    )
    # The walkthrough reads `adapter.model`'s weights directly as well as through its modules.
    adapter.check_backing()
    return tracer.steps


def _top_value(name: str, numbers: list[float], vocab_size: int, labels: list[str]) -> Value:
    """The highest of a V-long vector, rounded, with their tokens as labels."""
    rounded = [round(number, DECIMALS) for number in numbers]
    return Value(name=name, shape=[vocab_size], kind="vector", values=rounded, row=None, labels=labels)


def walkthrough(
    data_dir: Path,
    run_id: str,
    step: int | None,
    text: str | None,
    ids: list[int] | None,
    position: int | None,
    head: int,
) -> dict:
    """The trace of `text` (or `ids`) through `run_id`'s checkpoint at `step` (None for
    the latest), for the token at `position` (None for the last) and head `head`:
    `{"tokens", "position", "steps", "truncated"}`.

    A prompt longer than the context is cut to its last tokens, and `truncated` says
    so. Raises `ability_unavailable` for a model without the walkthrough, and
    `bad_prompt`, `bad_token`, `empty_prompt`, `bad_position` or `bad_layer` (for the
    head), besides the errors of `load_adapter`.
    """
    adapter = load_adapter(data_dir, run_id, step, device=DEVICE, host_owned=True)
    require_ability(adapter, "walkthrough")
    ids, truncated, position = resolve_prompt(adapter, text, ids, position)
    check_head(adapter, head)
    tokeniser = adapter.tokeniser
    return {
        "tokens": [Token(id=token, text=tokeniser.token_text(token)) for token in ids],
        "position": position,
        "steps": trace(adapter, ids, position, head),
        "truncated": truncated,
    }
