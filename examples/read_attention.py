"""Read one row of the attention pattern for a short prompt."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from modellab.model.gpt import Capture
from train_tiny import train


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        model, tokeniser, _ = train(Path(directory))
        prompt = "water"
        ids = tokeniser.encode(prompt)
        captured = Capture()
        with torch.no_grad():
            model(torch.tensor([ids]), capture=captured)  # (1, T) token ids
        # (B, H, T, T). Pick one head and the query at position 2. The
        # mask gives every later position a weight of zero.
        position = 2
        row = captured.attn[0][0, 0, position]
        print(f"Block 0, head 0, reading {prompt[position]!r} at position {position}")
        for index, (token_id, weight) in enumerate(zip(ids, row)):
            print(f"  {index} {tokeniser.decode([token_id])!r:4} {weight.item():.5f}")
        print(f"Row sum {row.sum().item():.5f}")
