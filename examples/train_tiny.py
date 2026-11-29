"""Train a one-block GPT to predict the next character of the built-in sample."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from modellab.datasets.store import create_dataset, load_split
from modellab.model.gpt import GPT, GPTConfig
from modellab.tokenisers.char import CharTokeniser
from modellab.training.loop import get_batch, make_optimiser, training_step


def training_text(directory: Path) -> str:
    """Build the sample dataset in this directory and read its training split."""
    dataset = create_dataset(directory, name="Example")
    return load_split(directory, dataset.id, "train")


def train(directory: Path) -> tuple[GPT, CharTokeniser, Path]:
    """Train on the CPU and return the model, its tokeniser and its checkpoint."""
    torch.set_num_threads(1)  # These small matrices fit on one CPU thread.
    torch.manual_seed(7)
    batches = torch.Generator().manual_seed(7)
    text = training_text(directory)
    tokeniser = CharTokeniser.train(text)
    ids = torch.tensor(tokeniser.encode(text))  # (N,) training characters
    model = GPT(GPTConfig(tokeniser.vocab_size, n_layer=1, n_head=2, n_embd=32, block_size=32))
    optimiser = make_optimiser(model, learning_rate=0.003, weight_decay=0.1)
    for step in range(1, 41):
        # At each position the target is the character one place to the right.
        inputs, targets = get_batch(ids, 8, model.config.block_size, batches)  # (8, 32)
        loss, _ = training_step(model, optimiser, inputs, targets, lr=0.003, grad_clip=1.0)
        if step in (1, 40):
            print(f"Step {step:2d}   batch loss {loss:.4f} nats per token")

    checkpoint = directory / "tiny.pt"
    torch.save({"model": model.state_dict(), "config": asdict(model.config), "step": step,
                "optimiser": optimiser.state_dict(), "batch_rng": batches.get_state()}, checkpoint)
    return model.eval(), tokeniser, checkpoint


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        model, tokeniser, checkpoint = train(Path(directory))
        print(f"Saved {model.parameter_count():,} parameters to temporary checkpoint {checkpoint.name}.")
