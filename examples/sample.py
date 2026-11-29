"""Continue a prompt, changing how the next character is picked."""

from pathlib import Path
from tempfile import TemporaryDirectory

from modellab.model.sampling import generate
from train_tiny import train


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        model, tokeniser, _ = train(Path(directory))
        prompt = "The "
        ids = tokeniser.encode(prompt)
        # Keep the seed fixed. Temperature reshapes the odds and top-k keeps
        # only the k highest-scoring candidates before each draw.
        for temperature, top_k in [(1.0, None), (0.6, None), (1.0, 5)]:
            steps = generate(model, tokeniser, ids, max_new_tokens=60,
                             temperature=temperature, top_k=top_k, seed=2)
            continuation = tokeniser.decode([step["token"]["id"] for step in steps])
            print(f"Temperature {temperature}, top-k {top_k}: {prompt + continuation!r}")
