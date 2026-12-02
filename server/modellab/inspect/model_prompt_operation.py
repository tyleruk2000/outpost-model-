"""Read one selected cell from the uncached eval pass and explain its bounded operands."""

import math
from contextlib import ExitStack

import torch
from torch import Tensor, nn

from modellab.errors import LabError
from modellab.inspect.checkpoint import Architecture
from modellab.inspect.model_prompt_types import (
    OPERANDS_PER_PAGE, OperationEvidence, OperationTerm, OperationView, RetainedPrompt, WeightCell,
)
from modellab.model.gpt import Capture, GPT


def _invalid(message: str) -> LabError:
    return LabError("prompt_operation_invalid", message, "Choose a cell inside the retained input and saved build.", status=422)


def validate_operation(view: OperationView, build: Architecture, retained: RetainedPrompt) -> None:
    """Reject out-of-range selections before the saved weights are loaded."""
    op = view.operation
    if view.layer is not None and view.layer >= build.n_layer:
        raise _invalid("The layer is outside this saved build.")
    if view.head is not None and view.head >= build.n_head:
        raise _invalid("The head is outside this saved build.")
    if view.key is not None and view.key >= len(retained.ids):
        raise _invalid("The key position is outside the retained input.")
    width = build.n_embd
    coordinate_limit = {
        "qkv_projection": width // build.n_head, "attention_mix": width // build.n_head,
        "vocabulary_logit": build.vocab_size, "mlp_expand": 4 * width, "gelu": 4 * width,
    }.get(op, width)
    if view.coordinate is not None and view.coordinate >= coordinate_limit:
        raise _invalid("The output coordinate is outside this operation.")
    size = {"attention_score": width // build.n_head, "mlp_project": 4 * width,
            "attention_mix": len(retained.ids), "attention_softmax": len(retained.ids)}.get(op, width)
    if op in {"attention_norm", "mlp_norm", "final_norm"} and not build.use_layer_norm:
        size = 0
    if op.startswith("mlp_") and not build.use_mlp:
        size = 0
    if view.start is not None and view.start >= size and view.start != 0:
        raise _invalid("This operation has no operands at that start coordinate.")


def _number(value) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise LabError("prompt_nonfinite", "The saved model produced a non-finite value in this operation.",
                       "Choose another saved step or another bounded input.", status=409)
    return result


def _products(left: Tensor, right: Tensor) -> tuple[OperationTerm, ...]:
    return tuple(OperationTerm(index, x, y, x * y)
                 for index, (x, y) in enumerate(zip(map(_number, left.tolist()), map(_number, right.tolist()), strict=True)))


def _sum(terms: tuple[OperationTerm, ...]) -> float:
    return math.fsum(term.contribution for term in terms if term.contribution is not None)


class OperationReader:
    """Capture only the modules needed for one cell on the already authorised model."""

    def __init__(self, model: GPT, view: OperationView, retained: RetainedPrompt, hooks: ExitStack):
        self.model = model
        self.view = view
        self.retained = retained
        self.hooks = hooks
        self.values: dict[str, Tensor] = {}
        self.attention = Capture(detailed=True,
                                 selected_attention=(view.head, retained.position) if view.head is not None else None)
        self.block = model.blocks[view.layer] if view.layer is not None else None
        self.watch()

    def before(self, module, name: str, select=lambda args: args[0]):
        def remember(_module, args):
            self.values[name] = select(args)
        self.hooks.callback(module.register_forward_pre_hook(remember).remove)

    def after(self, module, name: str, select=lambda result: result):
        def remember(_module, _args, result):
            self.values[name] = select(result)
        self.hooks.callback(module.register_forward_hook(remember).remove)

    def watch_linear(self, linear: nn.Linear):
        index = self.retained.position if self.view.key is None else self.view.key
        self.before(linear, "input", lambda args: args[0][0, index].clone())
        self.after(linear, "output", lambda result: result[0, index].clone())

    def norm(self):
        op = self.view.operation
        if op == "final_norm":
            return self.model.ln_f, "ln_f"
        if op == "attention_norm":
            return self.block.ln_1, f"blocks.{self.view.layer}.ln_1"
        return (self.block.ln_2 if self.block.mlp is not None else None), f"blocks.{self.view.layer}.ln_2"

    def watch(self):
        op, model, block = self.view.operation, self.model, self.block
        if op in {"token_lookup", "position_lookup", "embedding_sum"}:
            return  # The parent reader already captures both embeddings and their actual sum.
        if op in {"attention_norm", "mlp_norm", "final_norm"}:
            norm, _ = self.norm()
            if norm is not None:
                self.before(norm, "input")
                self.after(norm, "output")
        elif op == "vocabulary_logit":
            self.watch_linear(model.head)
        elif op == "qkv_projection":
            self.watch_linear(block.attn.qkv)
        elif op in {"attention_score", "attention_mask", "attention_softmax", "attention_mix"}:
            if op in {"attention_score", "attention_mix"}:
                D, C = block.attn.head_size, self.model.config.n_embd
                first = self.view.head * D
                if op == "attention_score":
                    self.after(block.attn.qkv, "query", lambda value: value[0, self.retained.position, first:first + D].clone())
                    self.after(block.attn.qkv, "key", lambda value: value[0, self.view.key, C + first:C + first + D].clone())
                else:
                    feature = 2 * C + first + self.view.coordinate
                    self.after(block.attn.qkv, "value", lambda value: value[0, :, feature].clone())
            if op != "attention_mix":
                # Use the model's existing detail capture on just this layer. The
                # scores and mask come from the evaluated forward, before softmax.
                def capture(_module, args, kwargs):
                    return args, {**kwargs, "capture": self.attention}
                self.hooks.callback(block.attn.register_forward_pre_hook(capture, with_kwargs=True).remove)
            if op in {"attention_mask", "attention_softmax", "attention_mix"}:
                self.after(block.attn.attn_dropout, "pattern",
                           lambda value: value[0, self.view.head, self.retained.position].clone())
            if op == "attention_mix":
                self.before(block.attn.proj, "joined_heads")
        elif op == "attention_projection":
            self.watch_linear(block.attn.proj)
        elif op in {"attention_residual", "mlp_residual"}:
            if op == "attention_residual":
                self.before(block, "incoming")
                self.after(block.dropout, "branch", lambda result: self.values.get("branch", result))
                if block.mlp is not None:
                    self.before(block.ln_2, "joined")
                else:
                    self.after(block, "joined", lambda result: result[0])
            elif block.mlp is not None:
                self.before(block.ln_2, "incoming")
                self.after(block.dropout, "branch")
                self.after(block, "joined", lambda result: result[0])
        elif block.mlp is not None:
            if op == "mlp_expand":
                self.watch_linear(block.mlp.fc)
            elif op == "mlp_project":
                self.watch_linear(block.mlp.proj)
            elif op == "gelu":
                self.after(block.mlp.fc, "input")
                self.before(block.mlp.proj, "output")

    def result(self, observed, reconstructed, *, state="active", facts=None, terms=(), weight=None, bias=None, attention_weights=None):
        if observed is not None:
            observed = _number(observed)
        if reconstructed is not None:
            reconstructed = _number(reconstructed)
        start = self.view.start or 0
        end = start + OPERANDS_PER_PAGE
        shown = terms[start:end]
        omitted = terms[:start] + terms[end:]
        return OperationEvidence(self.view.model_dump(exclude_none=True), state, observed, reconstructed,
                                 facts or {}, shown, len(omitted), _sum(omitted) if omitted else None, weight, bias, attention_weights)

    def linear(self, linear: nn.Linear, name: str, row: int, extra_facts=None):
        x = self.values["input"]
        observed = self.values["output"][row]
        weights = linear.weight[row]
        intercept = 0 if linear.bias is None else _number(linear.bias[row])
        terms = _products(x, weights)
        bias = None if linear.bias is None else WeightCell(f"{name}.bias", 0, row)
        return self.result(observed, _sum(terms) + intercept, terms=terms,
                           weight=WeightCell(f"{name}.weight", row, self.view.start or 0), bias=bias,
                           facts={**(extra_facts or {}), **({"bias": intercept} if bias else {})})

    def normalise(self):
        module, name = self.norm()
        if module is None:
            return self.result(None, None, state="disabled")
        p, c = self.retained.position, self.view.coordinate
        x, output = self.values["input"][0, p], self.values["output"][0, p, c]
        value = _number(x[c])
        if isinstance(module, nn.Identity):
            return self.result(output, value, state="pass-through", facts={"input": value})
        inputs = tuple(map(_number, x.tolist()))
        mean = math.fsum(inputs) / len(inputs)
        deviations = tuple(OperationTerm(i, number, number - mean, (number - mean) ** 2)
                           for i, number in enumerate(inputs))
        variance = _sum(deviations) / len(inputs)
        scale, shift = _number(module.weight[c]), _number(module.bias[c])
        denominator = math.sqrt(variance + module.eps)
        return self.result(output, (value - mean) / denominator * scale + shift, terms=deviations,
                           weight=WeightCell(f"{name}.weight", 0, c), bias=WeightCell(f"{name}.bias", 0, c),
                           facts={"input": value, "mean": mean, "variance": variance, "epsilon": module.eps,
                                  "denominator": denominator, "scale": scale, "shift": shift, "width": len(inputs)})

    def attention_result(self):
        view, block, p = self.view, self.block, self.retained.position
        op, head, key = view.operation, view.head, view.key
        head_width = block.attn.head_size
        first = head * head_width
        if op == "attention_mix":
            feature = first + view.coordinate
            pattern = self.values["pattern"]
            terms = _products(pattern, self.values["value"])
            if block.attn.causal:
                terms = tuple(term if term.index <= p else OperationTerm(term.index, None, None, None) for term in terms)
            return self.result(self.values["joined_heads"][0, p, feature], _sum(terms), terms=terms,
                               facts={"permitted_keys": p + 1 if block.attn.causal else len(terms)},
                               attention_weights=tuple(map(_number, pattern.tolist())))
        scores = self.attention.scaled_scores[0]
        if op == "attention_score":
            terms = _products(self.values["query"], self.values["key"])
            divisor = math.sqrt(head_width)
            return self.result(scores[key], _sum(terms) / divisor, terms=terms, facts={"divisor": divisor})
        excluded = self.attention.excluded[0].tolist() if block.attn.causal else [False] * len(scores)
        score = _number(scores[key])
        facts = {"score_before_mask": score, "permitted_keys": len(scores) - sum(excluded)}
        state = "masked" if excluded[key] else "active"
        pattern = self.values["pattern"]
        observed = pattern[key]
        weights = tuple(map(_number, pattern.tolist()))
        if op == "attention_mask":
            if excluded[key]:
                return self.result(None, None, state=state, facts={**facts, "weight_after_softmax": _number(observed)}, attention_weights=weights)
            return self.result(score, score, state=state if block.attn.causal else "pass-through", facts=facts, attention_weights=weights)
        permitted = tuple(None if hidden else _number(value) for hidden, value in zip(excluded, scores.tolist(), strict=True))
        maximum = max(value for value in permitted if value is not None)
        terms = tuple(OperationTerm(i, value, maximum, math.exp(value - maximum))
                      if value is not None else OperationTerm(i, None, None, None) for i, value in enumerate(permitted))
        denominator = _sum(terms)
        exponent = terms[key].contribution
        return self.result(observed, 0 if exponent is None else exponent / denominator, terms=terms, state=state,
                           attention_weights=weights,
                           facts={**facts, "row_maximum": maximum, "shifted_denominator": denominator,
                                  "selected_numerator": 0 if exponent is None else exponent})

    def finish(self, token, position, combined):
        model, block, view = self.model, self.block, self.view
        p, c, op = self.retained.position, view.coordinate, view.operation
        if op == "token_lookup":
            row = self.retained.ids[p]
            return self.result(token[c], model.tok_emb.weight[row, c], weight=WeightCell("tok_emb.weight", row, c))
        if op == "position_lookup":
            if position is None:
                return self.result(None, None, state="disabled")
            return self.result(position[c], model.pos_emb.weight[p, c], weight=WeightCell("pos_emb.weight", p, c))
        if op == "embedding_sum":
            facts = {"token": token[c]}
            if position is None:
                return self.result(combined[c], token[c], facts=facts, state="pass-through",
                                   weight=WeightCell("tok_emb.weight", self.retained.ids[p], c))
            return self.result(combined[c], token[c] + position[c], facts={**facts, "position": position[c]},
                               weight=WeightCell("tok_emb.weight", self.retained.ids[p], c))
        if op in {"attention_norm", "mlp_norm", "final_norm"}:
            return self.normalise()
        if op == "vocabulary_logit":
            name = "tok_emb" if model.config.tie_weights else "head"
            logits = self.values["output"]
            raw = tuple(map(_number, logits.tolist()))
            maximum = max(raw)
            return self.linear(model.head, name, c, extra_facts={
                "probability": _number(logits.softmax(dim=-1)[c]), "vocabulary_size": len(raw),
                "row_maximum": maximum, "shifted_denominator": math.fsum(math.exp(value - maximum) for value in raw),
            })
        prefix = f"blocks.{view.layer}"
        if op == "qkv_projection":
            width, head_width = model.config.n_embd, block.attn.head_size
            part = {"query": 0, "key": 1, "value": 2}[view.part]
            row = part * width + view.head * head_width + c
            return self.linear(block.attn.qkv, prefix + ".attn.qkv", row)
        if op in {"attention_score", "attention_mask", "attention_softmax", "attention_mix"}:
            return self.attention_result()
        if op == "attention_projection":
            return self.linear(block.attn.proj, prefix + ".attn.proj", c)
        if op.startswith("mlp_") or op == "gelu":
            if block.mlp is None:
                return self.result(None, None, state="disabled")
            if op == "mlp_expand":
                return self.linear(block.mlp.fc, prefix + ".mlp.fc", c)
            if op == "mlp_project":
                return self.linear(block.mlp.proj, prefix + ".mlp.proj", c)
            if op == "gelu":
                x = _number(self.values["input"][0, p, c])
                erf = math.erf(x / math.sqrt(2))
                return self.result(self.values["output"][0, p, c], 0.5 * x * (1 + erf), facts={"input": x, "erf": erf})
        branch = _number(self.values["branch"][0, p, c])
        incoming = _number(self.values["incoming"][0, p, c])
        return self.result(self.values["joined"][0, p, c], incoming + branch if block.residual else branch,
                           state="active" if block.residual else "replace", facts={"incoming": incoming, "branch": branch})
