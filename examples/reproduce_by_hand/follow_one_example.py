"""Recompute Follow one example's numbers, stage by stage, from a run's saved files.

From the checkout root, with the lab's Python environment:

  cd server
  uv run --offline --no-sync python ../examples/reproduce_by_hand/follow_one_example.py \
      <data folder> <run id> <saved full checkpoint> <start token> <width>

Uses the screen's default probe: the passage's first piece (its token-table row, column 0),
layer 0, head 0, position 0 and neuron 0, all counted from 0 as the server counts them
(the screen calls them layer 1, head 1, position 1). One update is made to a copy in memory,
as Capture one isolated update makes it; nothing is saved.
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from saved_gpt import forward, load, training_ids

data, run_id, step = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
start, width = int(sys.argv[4]), int(sys.argv[5])
config, saved_weights, saved = load(data, run_id, step)
if "optimiser" not in saved:
    raise SystemExit("A captured update needs a full checkpoint: it holds AdamW's running averages.")
if config.get("dropout", 0.0):
    raise SystemExit("This run uses dropout: the update zeroes randomly drawn numbers, which this program does not draw.")
w = {name: value.clone().requires_grad_() for name, value in saved_weights.items()}
stream = training_ids(data, config)
inputs = list(stream[start:start + width])
targets = torch.tensor(stream[start + 1:start + width + 1])  # stage 5: each target is the next ID
first = inputs[0]

print(f"stage 7, token-table row {first}, column 0:", w["tok_emb.weight"][first, 0].item())
print("stage 8, plus position-table row 0, column 0:", (w["tok_emb.weight"][first, 0] + w["pos_emb.weight"][0, 0]).item())
logits, seen = forward(w, config, inputs)
print("stage 9, leaving block 1 at position 0, columns 0-15:", seen[0]["out"][0, :16].tolist())
D = config["n_embd"] // config["n_head"]
dot = seen[0]["dot"][0, 0, 0].item()
print("stage 10, query 0 times key 0:", dot, " divided by sqrt", D, "=", dot / math.sqrt(D))
before = seen[0]["before_gelu"][0, 0].item()
print("stage 10, neuron 0 before GELU:", before, " after GELU:", F.gelu(torch.tensor(before)).item())
chance = logits[0].softmax(-1)[targets[0]].item()
print(f"stage 11-12, target ID {targets[0].item()}: score", logits[0, targets[0]].item(), " chance", chance)
loss = F.cross_entropy(logits, targets)
print("stage 13, position loss:", -math.log(chance), " batch mean:", loss.item())

loss.backward()
names = [name for name in saved_weights if name != "head.weight"]  # head.weight is the token table again
norm = math.sqrt(sum(w[name].grad.double().pow(2).sum().item() for name in names))
scale = min(1.0, config["grad_clip"] / (norm + 1e-6)) if config["grad_clip"] else 1.0  # as clip_grad_norm_
print("stage 14, gradient norm before clipping:", norm, " scale:", scale)

# Stage 15, written out for the 8 probed cells. AdamW's running averages for tok_emb.weight
# are the first entry of the saved optimiser state.
update = step + 1
base, final = config["learning_rate"], config["learning_rate"] * 0.1
if update < config["warmup_steps"]:
    lr = base * update / config["warmup_steps"]
else:
    progress = min(1.0, (update - config["warmup_steps"]) / max(1, config["steps"] - config["warmup_steps"]))
    lr = final + (base - final) * 0.5 * (1 + math.cos(math.pi * progress))
state = saved["optimiser"]["state"][0]
g = w["tok_emb.weight"].grad[first, :8] * scale
m = 0.9 * state["exp_avg"][first, :8] + 0.1 * g
v = 0.999 * state["exp_avg_sq"][first, :8] + 0.001 * g * g
old = saved_weights["tok_emb.weight"][first, :8]
decay = lr * config["weight_decay"] * old
adaptive = lr * (m / (1 - 0.9 ** update)) / ((v / (1 - 0.999 ** update)).sqrt() + 1e-8)
print("stage 15, learning rate:", lr, " decay term:", decay[0].item(), " adaptive term:", adaptive[0].item())
print("stage 16, largest change in the 8 cells:", (decay + adaptive).abs().max().item())

# Stage 17: the same update for every weight, by PyTorch's AdamW with the saved state, then the same input again.
for name in names:
    w[name].grad.mul_(scale)
groups = [{"params": [w[n] for n in names if w[n].dim() >= 2], "weight_decay": config["weight_decay"]},
          {"params": [w[n] for n in names if w[n].dim() < 2], "weight_decay": 0.0}]
adamw = torch.optim.AdamW(groups, lr=lr)
adamw.load_state_dict(saved["optimiser"])
for group in adamw.param_groups:
    group["lr"] = lr
adamw.step()
with torch.no_grad():
    after, _ = forward(w, config, inputs)
print("stage 17, mean loss after the update:", F.cross_entropy(after, targets).item(),
      f" chance of ID {targets[0].item()}:", after[0].softmax(-1)[targets[0]].item())
