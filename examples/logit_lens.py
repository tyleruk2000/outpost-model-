"""Read the model's next-character guesses from each stage of its residual stream."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from modellab.model.gpt import Capture
from train_tiny import train


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        model, tokeniser, _ = train(Path(directory))
        prompt = "The "
        ids = torch.tensor([tokeniser.encode(prompt)])  # (1, T)
        captured = Capture()
        with torch.no_grad():
            model(ids, capture=captured)
            print(f"Most likely next characters after {prompt!r}")
            for stage, residual in enumerate(captured.resid):
                # Apply the same final layer norm and output weights each time.
                logits = model.unembed(residual)[0, -1]  # (V,) at the last position
                chances, token_ids = logits.softmax(dim=-1).topk(3)
                label = "Embeddings" if stage == 0 else f"After block {stage - 1}"
                guesses = [f"{tokeniser.decode([i])!r} {p:.1%}"
                           for i, p in zip(token_ids.tolist(), chances.tolist())]
                print(f"{label:15} {'   '.join(guesses)}")
