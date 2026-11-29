"""Read one complete GPT block as array arithmetic, from token ids to next-token scores."""
from math import erf, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def export_weights(checkpoint):
    """Read a one-block lab checkpoint on the CPU. Return arrays and the head count."""
    from modellab.training.loop import read_checkpoint

    saved = read_checkpoint(checkpoint)
    config = saved["config"]
    parts = ("use_position", "use_layer_norm", "use_causal_mask", "use_residual", "use_mlp")
    if config["n_layer"] != 1:
        raise ValueError("This example computes one block. Choose a checkpoint with n_layer=1.")
    for part in parts:
        if not config.get(part, True):  # Older checkpoints have the complete block.
            raise ValueError(f"This example needs {part}=True to compute the complete block.")
    return {name: tensor.numpy() for name, tensor in saved["model"].items()}, config["n_head"]


def numpy_logits(weights, heads, ids):
    """Score the next token after every position of one prompt. Return a (T, V) array."""
    def norm(x, name):
        centred = x - x.mean(axis=-1, keepdims=True)  # (T, C), each token separately
        scaled = centred / np.sqrt((centred ** 2).mean(axis=-1, keepdims=True) + 1e-5)
        return scaled * weights[name + ".weight"] + weights[name + ".bias"]

    def linear(x, name):
        # Each stored row measures one output, so transpose it for a row of inputs.
        return x @ weights[name + ".weight"].T + weights[name + ".bias"]

    x = weights["tok_emb.weight"][ids] + weights["pos_emb.weight"][:len(ids)]  # (T, C)
    T, C = x.shape
    D = C // heads
    qkv = linear(norm(x, "blocks.0.ln_1"), "blocks.0.attn.qkv")  # (T, 3C)
    q, k, v = [part.reshape(T, heads, D).transpose(1, 0, 2)
               for part in np.split(qkv, 3, axis=-1)]  # each (H, T, D)
    scores = q @ k.swapaxes(-1, -2) / sqrt(D)  # (H, T, T)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores[:, future] = -np.inf  # exp(-inf) gives a future token zero weight
    exp_scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    pattern = exp_scores / exp_scores.sum(axis=-1, keepdims=True)  # each row sums to one
    gathered = (pattern @ v).transpose(1, 0, 2).reshape(T, C)  # heads side by side
    x = x + linear(gathered, "blocks.0.attn.proj")  # (T, C)

    hidden = linear(norm(x, "blocks.0.ln_2"), "blocks.0.mlp.fc")  # (T, 4C)
    erf_array = np.vectorize(erf, otypes=[hidden.dtype])
    hidden = 0.5 * hidden * (1 + erf_array(hidden / sqrt(2)))  # GELU
    x = x + linear(hidden, "blocks.0.mlp.proj")  # (T, C)
    return norm(x, "ln_f") @ weights["head.weight"].T  # (T, V)


if __name__ == "__main__":
    from train_tiny import train

    with TemporaryDirectory() as folder:
        _, tokeniser, checkpoint = train(Path(folder))
        weights, heads = export_weights(checkpoint)
        prompt = "The "
        last = numpy_logits(weights, heads, tokeniser.encode(prompt))[-1]
        print(f"Top next tokens after {prompt!r} by NumPy logit:")
        for token_id in np.argsort(-last)[:5]:
            print(f"  {tokeniser.token_text(token_id)!r}: {last[token_id]:.5f}")
