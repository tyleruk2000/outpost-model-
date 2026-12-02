"""Bounded selected values from the actual training forward, never a rerun."""

import torch

from modellab.inspect.model_debugger_frames import ForwardArithmetic, NeuronArithmetic


class ArithmeticHooks:
    """Keep one query/head and one feed-forward neuron from a temporary CPU GPT."""

    def __init__(self, model, probe):
        self.model, self.probe = model, probe
        self.values = {}
        block = model.blocks[probe.layer]
        self.handles = [
            block.attn.qkv.register_forward_hook(self._qkv),
            block.attn.attn_dropout.register_forward_hook(self._attention),
            block.attn.proj.register_forward_pre_hook(self._mixed),
        ]
        if model.config.use_mlp:
            self.handles.extend([
                block.mlp.fc.register_forward_hook(self._neuron),
                block.mlp.proj.register_forward_pre_hook(self._gelu),
            ])

    def _qkv(self, module, args, result):
        p, c = self.probe, self.model.config
        d = c.n_embd // c.n_head
        q, k, v = result.detach()[p.batch_row].split(c.n_embd, dim=-1)
        selected = slice(p.head * d, (p.head + 1) * d)
        self.values.update(query=q[p.position, selected].clone(), keys=k[:, selected].clone(), values=v[:, selected].clone())

    def _attention(self, module, args, result):
        p = self.probe
        axes = (p.batch_row, p.head, p.position)
        self.values.update(probabilities=args[0][axes].detach().clone(), used_weights=result[axes].detach().clone())

    def _mixed(self, module, args):
        p, c = self.probe, self.model.config
        d = c.n_embd // c.n_head
        self.values["mixed_values"] = args[0][p.batch_row, p.position, p.head*d:(p.head+1)*d].detach().clone()

    def _neuron(self, module, args, result):
        p = self.probe
        self.values.update(neuron_inputs=args[0][p.batch_row, p.position].detach().clone(),
                           neuron_weights=module.weight[0].detach().clone(), neuron_bias=module.bias[0].item(),
                           before_gelu=result[p.batch_row, p.position, 0].item())

    def _gelu(self, module, args):
        p = self.probe
        self.values["after_gelu"] = args[0][p.batch_row, p.position, 0].item()

    def close(self):
        """Remove hooks even when the underlying forward fails."""
        for handle in self.handles:
            handle.remove()

    def finish(self, trace):
        """Convert only bounded values to immutable records before tensors are discarded."""
        p, data = self.probe, self.values
        vector = lambda value: tuple(value.tolist())
        matrix = lambda value: tuple(tuple(row) for row in value.tolist())
        # The unscaled dot products are a worked reconstruction from captured Q/K;
        # scaled_scores are captured directly from the native matmul/division.
        dots = data["keys"] @ data["query"]
        mlp = None if not self.model.config.use_mlp else NeuronArithmetic(
            inputs=vector(data["neuron_inputs"]), weights=vector(data["neuron_weights"]),
            bias=data["neuron_bias"], before_gelu=data["before_gelu"], after_gelu=data["after_gelu"],
        )
        scores = trace.scaled_scores[p.layer][p.batch_row, p.head, p.position]
        excluded = trace.excluded[p.layer]
        mask = excluded[p.position] if excluded.ndim == 2 else excluded[p.batch_row, p.head, p.position]
        return ForwardArithmetic(query=vector(data["query"]), keys=matrix(data["keys"]), values=matrix(data["values"]),
                                 dot_products=vector(dots), scaled_scores=vector(scores), excluded=tuple(mask.tolist()),
                                 probabilities=vector(data["probabilities"]), used_weights=vector(data["used_weights"]),
                                 mixed_values=vector(data["mixed_values"]), mlp=mlp)
