# Python examples

From the repository root, run an example with the server's Python environment.

```sh
cd server
uv run python ../examples/train_tiny.py
```

Replace `train_tiny.py` with any script below. Each builds the lab's sample dataset
in a temporary folder that Python removes when the script finishes. The examples
run on the CPU with a fixed seed. Each example that uses trained weights first runs
the short training loop in `train_tiny.py`.

| Script | What to look for |
| --- | --- |
| [train_tiny.py](train_tiny.py) | Draw batches from the training text, take 40 optimiser steps and save a checkpoint. The printed losses are from the first and last batches. |
| [sample.py](sample.py) | Continue the same prompt with three combinations of temperature and top-k. |
| [read_attention.py](read_attention.py) | Read one head's attention weights across “water”. Positions after the query receive zero weight. |
| [logit_lens.py](logit_lens.py) | See the three likeliest next characters when reading the embeddings and then the block's output through the same final layer norm and output weights. |
| [one_training_step.py](one_training_step.py) | Follow the loss through a backward pass, clip the gradients, update the weights and measure loss again on the same 32 targets. |
| [train_bpe.py](train_bpe.py) | Inspect the first byte-pair merges learned from the training split, then encode and decode a phrase. |
| [score_text.py](score_text.py) | Read the probability and loss for each character after the first and see how the losses average over the phrase. |
| [attention_numpy.py](attention_numpy.py) | Follow the checkpoint's weights through a whole GPT block in plain NumPy and read its top next-token guesses. |

The [attention in NumPy guide](../docs/concepts/attention-in-numpy.md) walks through
the arrays alongside the lab's PyTorch code.
