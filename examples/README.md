# Python examples

## Search notes and compare document answers

Use Python 3 and a local Model lab. From the checkout root, prepare the first
authored note and print its saved snapshot:

```sh
python3 examples/knowledge_base.py prepare --notes examples/knowledge_base_notes/falcon-3.txt --confirm-private
```

Continue with `search`, `preview`, `compare` and `show` to read the same
evidence as the browser. The search command can run BM25 or a saved scratch
encoder. The [Knowledge-base lab lesson](../docs/knowledge-base-lab.md#run-the-lesson-from-terminal)
shows each command, what it saves and how to use a local GPT or installed
Ollama model. [Read the complete client](knowledge_base.py).

## A complete lesson through the running application

Follow [Run the training lesson yourself](../docs/run-a-training-lesson.md)
for the setup and two Terminal windows. From the checkout root, the second
window runs:

```sh
python3 examples/lab_lifecycle.py --port 18321 --data-dir "$practice" --evidence "$practice/lesson.json"
```

Here `practice` is the new folder printed by the separate practice server,
not your normal lab data. The guide shows how to set it in both windows.
The [lab_lifecycle.py client](lab_lifecycle.py) checks that server before making a dataset, fitting a saved
Character tokeniser and training 24 real updates. It records the actual
comparison between saved steps 0 and 24 in `lesson.json`.

## Follow a reply from the saved model

After completing the lesson above, follow
[Chat from Terminal](../docs/chat-by-hand.md). The
[lab_chat.py client](lab_chat.py) sends the same message to the same saved
checkpoint using two choice settings, saves the real streamed decisions, and
reconstructs the first calculation. The guide gives the exact command, how to
find the run ID, what each result means, and how to inspect incomplete replies.

## Independent numerical examples

From the repository root, run an example with the server's Python environment.

```sh
cd server
uv run python ../examples/train_tiny.py
```

Replace `train_tiny.py` with any script below. By default the scripts use temporary data that Python removes afterwards. The GPT examples use the lab’s built-in sample. The counting example uses a small sequence you can check by hand. The examples
run on the CPU with a fixed seed. Each example that uses trained weights first runs
the short training loop in `train_tiny.py`.

| Script | What to look for |
| --- | --- |
| [ngram_baseline.py](ngram_baseline.py) | Reopen a count table, inspect seen and absent histories, make seeded draws and score held-back tokens. |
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

Open [N-gram lab](http://127.0.0.1:8321/ngram) to export your own counts. From
`server/`, run `PYTHONPATH=. uv run --offline --no-sync python ../examples/ngram_baseline.py`
for the worked fit. For a downloaded file add `--model /path/to/export.json
--prompt-ids 1 2 --candidate 1 --seed 0`, substituting your own IDs. Add
`--lab-data /path/to/original/lab/data` for verified held-back scoring. The
[counting guide](../docs/concepts/ngram-baseline.md) explains the calculation
and private-generation option.

## Reproduce the lab's numbers by hand

The programs in `reproduce_by_hand/` recompute numbers from the Model microscope,
Follow one example and the Outpost recorder using only PyTorch and the standard
library, from the lab's saved files. [Reproduce the lab's numbers by hand](../docs/reproduce-by-hand.md)
shows how to run each one and what it printed on a seeded lab.
