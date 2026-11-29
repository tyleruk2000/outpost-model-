"""Take one optimiser step and measure its effect on the same batch."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from modellab.model.gpt import GPT, GPTConfig
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import clip_gradients, make_optimiser
from train_tiny import training_text


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        text = training_text(Path(directory))
        tokeniser = CharTokeniser.train(text)
        ids = torch.tensor([tokeniser.encode(text[:33])])  # (1, 33)
        inputs, targets = ids[:, :-1], ids[:, 1:]  # (1, 32) with targets one place ahead
        model = GPT(GPTConfig(tokeniser.vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32))
        optimiser = make_optimiser(model, learning_rate=0.003, weight_decay=0.1)

        # The forward pass scores each next character against the one in the text.
        optimiser.zero_grad(set_to_none=True)
        _, before = model(inputs, targets)
        before.backward()  # Gradient of this loss with respect to each parameter.
        norm = clip_gradients(model, max_norm=1.0)
        optimiser.step()
        with torch.no_grad():
            _, after = model(inputs, targets)
        print(f"Input  {text[:32]!r}\nTarget {text[1:33]!r}")
        print(f"Gradient norm before clipping {norm:.4f} (limit 1.0)")
        print(f"Same-batch loss before {before.item():.4f}, after {after.item():.4f} nats per token")
