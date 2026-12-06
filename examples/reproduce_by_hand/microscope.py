"""Recompute five Model microscope numbers from a run's saved files.

From the checkout root, with the lab's Python environment:

  cd server
  uv run --offline --no-sync python ../examples/reproduce_by_hand/microscope.py \
      <data folder> <run id> <saved step> <token IDs, comma separated> <position> <layer> <head>

Prints, for that save: one tensor cell and the whole tensor's statistics (Saved tensors),
the first token's embedding row (Saved tensors, row = its ID), one attention weight and
one target's loss (Prompt inspector, counting layers, heads and positions from 0), and
how often the target ID occurs in the training split (Token frequencies).
"""

import math
import sys
from pathlib import Path

import torch

from saved_gpt import forward, load, training_ids

data, run_id, step = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
ids = [int(part) for part in sys.argv[4].split(",")]
position, layer, head = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
config, w, _ = load(data, run_id, step)

table = w["tok_emb.weight"]
print("tok_emb.weight[0, 0]:", table[0, 0].item())
print("minimum, maximum:", table.min().item(), table.max().item())
print("mean, population standard deviation:", table.double().mean().item(), table.double().std(correction=0).item())
print(f"row {ids[0]}, columns 0-7:", table[ids[0], :8].tolist())

with torch.no_grad():
    logits, seen = forward(w, config, ids)
weights = seen[layer]["pattern"][head, position]
print(f"attention, layer {layer} head {head}, from position {position}:", weights[: position + 1].tolist())
target = ids[position + 1]
chance = logits[position].softmax(-1)[target].item()
print(f"chance of the next ID {target}:", chance, " loss = -ln(chance) =", -math.log(chance), "nats")

stream = training_ids(data, config)
print(f"ID {target} in the training split:", stream.count(target), "of", len(stream))
