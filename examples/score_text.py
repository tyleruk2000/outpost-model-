"""Score the observed next characters of a text using the model's probabilities."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from train_tiny import train


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        model, tokeniser, _ = train(Path(directory))
        text = "Keep water."
        ids = torch.tensor([tokeniser.encode(text)])  # (1, T)
        # There is no earlier character to condition the first score on.
        with torch.no_grad():
            logits, _ = model(ids[:, :-1])  # (1, T-1, V)
        # Each row predicts the NEXT character. Select its log probability.
        log_probs = logits[0].log_softmax(dim=-1)  # (T-1, V)
        chosen = log_probs[torch.arange(len(text) - 1), ids[0, 1:]]
        print(f"Next-character scores for {text!r}")
        for position, log_p in enumerate(chosen, start=1):
            print(f"  {position:2d} {text[position]!r:4} probability {log_p.exp():.4f}"
                  f"   loss {-log_p:.4f} nats")
        print(f"Mean loss {-chosen.mean():.4f} nats per scored character")
