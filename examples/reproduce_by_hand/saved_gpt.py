"""Read a lab GPT's saved files and run it by hand, with only PyTorch and the standard library.

The other scripts in this folder import this one. It does not import the lab: it reads
the saved checkpoint or snapshot, the run's settings and its training token file, and
writes the forward pass out line by line, as modellab/model/gpt.py computes it.
It handles the lab's default GPT (every "Break it" switch on, output weights tied to
the token table) and refuses any other.
"""

import json
import math
from array import array
from pathlib import Path

import torch
import torch.nn.functional as F


def load(data: Path, run_id: str, step: int) -> tuple[dict, dict, dict]:
    """The run's settings, the saved weights and the whole saved file for `step`."""
    run = data / "runs" / run_id
    config = json.loads((run / "config.json").read_text())["config"]
    switches = ("use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp")
    if not all(config.get(name, True) for name in switches):
        raise SystemExit("This script follows the default GPT; this run switches a part off.")
    for folder in ("checkpoints", "snapshots"):
        path = run / folder / f"step_{step}.pt"
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            weights = saved["model"] if "model" in saved else saved
            return config, weights, saved
    raise SystemExit(f"Run {run_id} has no saved step {step}.")


def training_ids(data: Path, config: dict) -> array:
    """Every token ID of the training split, as the run trained on it.

    Each ID is an unsigned whole number of 2 bytes, or 4 bytes when the vocabulary has
    more than 65,536 entries: the manifest's "dtype" says which.
    """
    folder = data / "datasets" / config["dataset_id"] / "encoded" / config["tokeniser_id"]
    manifest = json.loads((folder / "manifest.json").read_text())
    ids = array({"uint16": "H", "uint32": "I"}[manifest["tokeniser"]["dtype"]])
    for shard in manifest["splits"]["train"]["shards"]:
        ids.frombytes((folder / shard["file"]).read_bytes())
    return ids


def forward(w: dict, config: dict, ids: list[int]) -> tuple[torch.Tensor, list[dict]]:
    """Logits (T, V) for `ids`, and what each block computed on the way."""
    C, H = config["n_embd"], config["n_head"]
    T, D = len(ids), C // H

    def norm(x, name):  # layer norm: subtract the mean, divide by the spread, scale and shift
        return F.layer_norm(x, (C,), w[name + ".weight"], w[name + ".bias"])

    def linear(x, name):
        return x @ w[name + ".weight"].T + w[name + ".bias"]

    x = w["tok_emb.weight"][ids] + w["pos_emb.weight"][:T]  # token rows plus position rows
    hidden = torch.ones(T, T).tril() == 0  # True above the diagonal: later positions
    seen = []
    for layer in range(config["n_layer"]):
        block = f"blocks.{layer}."
        q, k, v = linear(norm(x, block + "ln_1"), block + "attn.qkv").split(C, dim=-1)
        q, k, v = (part.view(T, H, D).transpose(0, 1) for part in (q, k, v))  # (H, T, D)
        dot = q @ k.transpose(1, 2)  # (H, T, T): query times key, summed over D features
        pattern = (dot / math.sqrt(D)).masked_fill(hidden, float("-inf")).softmax(-1)
        x = x + linear((pattern @ v).transpose(0, 1).reshape(T, C), block + "attn.proj")
        before = linear(norm(x, block + "ln_2"), block + "mlp.fc")  # (T, 4C): every neuron's linear result
        x = x + linear(F.gelu(before), block + "mlp.proj")
        seen.append({"dot": dot, "pattern": pattern, "before_gelu": before, "out": x})  # out: (T, C) leaving the block
    return norm(x, "ln_f") @ w["tok_emb.weight"].T, seen  # the output weights are the token table
