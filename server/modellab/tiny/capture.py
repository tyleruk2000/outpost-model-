"""Copy bounded evidence off the real worker model on either side of its AdamW call."""
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from modellab.model.gpt import Capture
from modellab.training.loop import check_finite, compute_gradients, update_weights


def values(tensor):
    return tensor.detach().reshape(-1).tolist()


def array(tensor):
    return {"shape": list(tensor.shape), "values": values(tensor)}


def initial(model):
    return {"parameters": {name: {"shape": list(p.shape), "after": values(p)} for name, p in model.named_parameters()},
            "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "optimiser_bytes": 0, "activation_bytes": 0}


def update(state, x, y, lr, clip, step, tokeniser, start):
    model, optimiser = state.model, state.optimiser
    named = dict(model.named_parameters())
    parameters = {}
    for group in optimiser.param_groups:
        for p in group["params"]:
            name = next(name for name, param in named.items() if p is param)
            old = optimiser.state.get(p)
            parameters[name] = {"shape": list(p.shape), "before": values(p), "decay": group["weight_decay"],
                                "betas": list(group["betas"]), "epsilon": group["eps"],
                                "m_before": values(old["exp_avg"]) if old else None,
                                "v_before": values(old["exp_avg_sq"]) if old else None}
    trace, forward = Capture(detailed=True), {}
    block = model.blocks[0]
    def observe(name, *, take_input=False):
        def hook(_module, args, result):
            forward[name] = array(args[0] if take_input else result)
        return hook

    with ExitStack() as hooks:
        def with_capture(_model, args, kwargs):
            return args, {**kwargs, "capture": trace}
        hooks.callback(model.register_forward_pre_hook(with_capture, with_kwargs=True).remove)
        for module, name, take_input in (
            (block.ln_1, "attention_input", False), (block.attn.qkv, "queries_keys_values", False),
            (block.attn.proj, "weighted_values", True), (block.attn.proj, "attention_output", False),
            (block.ln_2, "stream_after_attention", True), (block.ln_2, "mlp_input", False),
            (block.mlp.fc, "mlp_pre_activation", False), (block.mlp.proj, "mlp_activation", True),
            (block.mlp.proj, "mlp_output", False), (model.ln_f, "final_normalised_stream", False),
        ):
            hooks.callback(module.register_forward_hook(observe(name, take_input=take_input)).remove)
        logits, loss = compute_gradients(model, optimiser, x, y)
    for name, tensor in (("token_embedding", trace.tok_emb), ("position_embedding", trace.pos_emb),
                         ("block_input", trace.resid[0]), ("block_output", trace.resid[1]),
                         ("attention", trace.attn[0]), ("scaled_scores", trace.scaled_scores[0]),
                         ("excluded", trace.excluded[0]), ("logits", logits), ("probabilities", logits.detach().softmax(-1))):
        forward[name] = array(tensor)
    per_position = F.cross_entropy(logits.detach().flatten(0, 1), y.flatten(), reduction="none")
    for name, p in named.items():
        parameters[name]["gradient"] = values(p.grad)
    norm = update_weights(model, optimiser, lr, clip)
    check_finite(loss.item(), norm, step)
    for name, p in named.items():
        moment = optimiser.state[p]
        parameters[name].update(after=values(p), gradient_clipped=values(p.grad), m_after=values(moment["exp_avg"]),
                                v_after=values(moment["exp_avg_sq"]), t=int(moment["step"]))
    model.eval()
    try:
        with torch.inference_mode():
            after, after_loss = model(x, y)
            after_probabilities = after.softmax(-1)
    finally:
        model.train()
    return {"parameters": parameters, "forward": forward, "inputs": values(x), "targets": values(y),
            "decoded_input_and_final_target": tokeniser.decode(values(x) + [int(y.flatten()[-1])]),
            "start": start, "vocabulary": [tokeniser.token_text(i) for i in range(tokeniser.vocab_size)],
            "loss": loss.item(), "position_loss": values(per_position), "grad_norm": norm, "clip": clip, "lr": lr,
            "after_logits": array(after), "after_probabilities": array(after_probabilities), "after_loss": after_loss.item(),
            "weight_bytes": sum(p.numel() * p.element_size() for p in named.values()),
            "optimiser_bytes": sum(t.numel() * t.element_size() for s in optimiser.state.values() for t in s.values()),
            "activation_bytes": sum(len(a["values"]) * (1 if name == "excluded" else 4) for name, a in forward.items())}
