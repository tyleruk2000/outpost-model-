# Train and adapt a model with standard tools

The lab shows each calculation in its own hand-written GPT. This exercise follows
the same text-to-predictions workflow in a separate Python program. It uses Hugging
Face Tokenizers for byte-pair encoding, Transformers for a GPT-2 causal language
model, PyTorch for gradient updates and PEFT for a low-rank adapter. A causal
language model learns to predict the next token from earlier tokens.

```mermaid
flowchart TD
  accTitle: Train, save and reload outside the lab
  A[Local text documents] --> B[Split into training and validation documents]
  B --> C[Train the tokeniser on training documents]
  C --> D[Train the new GPT on training windows]
  B --> E[Score held-out windows before and after]
  D --> E
  D --> F[Save learned weights and the matching tokeniser]
  F --> G[Open the files in a new process]
  G --> H[Inspect predictions and generate]
```

To see these stages in the lab first, use
[Tokenisers](http://127.0.0.1:8321/tokenisers),
[Runs](http://127.0.0.1:8321/runs) and
[Explore](http://127.0.0.1:8321/explore). The example creates its own files.
[Script and environment reference](../examples/standard_tools/README.md)

The lab's [Short training experiment](http://127.0.0.1:8321/train/lesson) is a
visual starting point: it holds the text and tokeniser fixed, saves the actual
initial model and compares later predictions after 24 real updates. The program
below uses its own architecture, tokeniser and document split, so its numerical
results are separate. Both routes let you inspect the same idea: fixed examples
supply targets, an optimiser changes weights, and held-back text measures how
those predictions changed. [Read the comparison](concepts/one-training-step.md)

## Set up the separate environment

Use a terminal on an Apple Silicon Mac or a Linux x86-64 or AArch64 machine
with [uv](https://docs.astral.sh/uv/) installed. From this repository:

```sh
cd examples/standard_tools
uv sync --locked --python 3.13
```

The first command selects the example folder. The second installs the locked
packages in that folder’s own Python environment. If Python 3.13 or the
packages are missing, this installation step can download them. The commands
that follow use `--offline` and take local paths for the data and the model.
The smoke checks ran on an Apple Silicon Mac using one CPU thread. See the
[environment file](../examples/standard_tools/pyproject.toml) for exact pins.

## Make four small training documents

Keep each source document in a separate UTF-8 `.txt` or `.md` file. This block
creates a temporary working folder and four files. Keep using the same terminal
so `workspace` still points to that folder.

```sh
workspace=$(mktemp -d "${TMPDIR:-/tmp}/model-lab-standard.XXXXXX")
mkdir "$workspace/texts" "$workspace/adapt-texts"
printf '%s\n' 'Rain fills the barrel. Close the lid.' > "$workspace/texts/a.txt"
printf '%s\n' 'The barrel holds water. Open the tap.' > "$workspace/texts/b.md"
printf '%s\n' 'Rain on the roof fills the water barrel.' > "$workspace/texts/c.txt"
printf '%s\n' 'Use the water on the garden in the morning.' > "$workspace/texts/d.md"
```

The script reads the folder and its subfolders. It unifies line endings and
trims outer whitespace, skips empty documents and keeps one copy of each
identical text. It records the relative file names and hashes of those texts,
then splits whole documents with a fixed seed. For these names it holds out
`c.txt`. On your own corpus use a separate file per real document and keep
different versions of the same document on the same side when planning an
evaluation. Exact duplicate removal cannot identify rewrites and near-duplicates.

## Train from scratch and reopen the saved model

```sh
uv run --locked --offline python train.py --texts "$workspace/texts" \
  --output "$workspace/model" --steps 24
uv run --locked --offline python inspect_saved.py --model "$workspace/model" \
  --prompt 'Rain fills the'
```

Open `model/split.json` first. The tokeniser learned byte-pair merges only from
the three train documents. The starting alphabet covers every byte, so the
validation text already has a way to become IDs even if a particular sequence
was absent from training. `model/tokenizer.json` saves the tokeniser rules
and vocabulary, `config.json` describes the GPT architecture and
`model.safetensors` stores its learned weights. Keep them together. The model
config records the scratch tokeniser’s fingerprint and reload checks it.

For loss, the model reads windows of each document separately. One token
overlaps at adjacent window boundaries so the next target is counted once.
The end marker is also a target. With `B` windows of length `T`, GPT-2 outputs
scores of shape `(B, T, V)`, where `V` is the vocabulary size. It shifts the
labels one position inside its loss function. The script masks padded targets
and averages over actual targets. The held-out windows are scored before and
after training in evaluation mode. [Tokenizers quick tour](https://huggingface.co/docs/tokenizers/en/quicktour) · [Transformers GPT-2](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/gpt2) · [PyTorch optimiser tutorial](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)

In the measured CPU run, there were 275 vocabulary entries and 36,320 trainable
parameters. Over 24 updates, mean validation loss on the 22 held-out targets
moved from **5.563 to 3.177 nats**. `metrics.json` records the actual values,
configuration and versions from your run. The new inspection process prints
the actual prompt pieces and IDs, the leading logits and probabilities before
sampling, the generated IDs and text, and the stop reason.

For the measured prompt, `Rain` ended in a learned `in` piece and the space
before `the` was included in `Ġthe`. Here `Ġ` is a tokeniser display mark for
the space byte. The highest next candidate was `Ġthe` at probability 0.06386.
Greedy generation selected that piece, then seven space tokens, and stopped
at its eight-token budget. It can end sooner if it selects the model’s end
token. The run learned from three short training documents. The validation
loss above separately measures its predictions on the fourth document.

**Try a comparison.** Repeat `train.py` with the same source folder, `--steps 4`
and a new output folder such as `"$workspace/model-four-steps"`. Compare the
same validation text and the same prompt. Which metric can compare those
two checkpoints directly? Does the change in loss also make this prompt’s
continuation more useful? For a learning-rate comparison, keep the step count
fixed and change only `--learning-rate`.

## Adapt the saved model with LoRA

Use a second set of documents. LoRA learns a small pair of matrices beside
each selected layer while the original parameters stay frozen. The same
tokeniser keeps every input ID aligned with its original embedding row.

```sh
printf '%s\n' 'The shed has a blue door. Oil the hinges.' > "$workspace/adapt-texts/a.txt"
printf '%s\n' 'The blue gate swings into the garden.' > "$workspace/adapt-texts/b.md"
printf '%s\n' 'Close the blue gate before you water the plants.' > "$workspace/adapt-texts/c.txt"
uv run --locked --offline python adapt.py --model "$workspace/model" \
  --texts "$workspace/adapt-texts" --output "$workspace/adapter" --steps 12
uv run --locked --offline python inspect_saved.py --model "$workspace/model" \
  --prompt 'The blue'
uv run --locked --offline python inspect_saved.py --model "$workspace/model" \
  --adapter "$workspace/adapter" --prompt 'The blue'
```

The adapter folder contains the learned LoRA weights in
`adapter_model.safetensors`, an adapter config, the original tokeniser files
and the same split and metric records as the first stage. Reload needs both
`--model` and `--adapter`. It checks the base weights, configuration and tokeniser
fingerprint and checks that the required tensors loaded. You can move the
directories without changing their contents.

For the measured run, 1,024 LoRA parameters were eligible for training out of
37,344 total. The LoRA weights changed and the frozen weight bytes stayed the
same. Validation loss over
28 targets in the separately held-out adaptation document moved from
**4.560 to 4.183 nats**. The base and adapted models tokenised `The blue`
identically. The top next piece `d` increased from 0.00952 to 0.05128 probability
and the greedy continuation stayed `"ds the the    "`. A change in probability
can leave the top choice unchanged. The example checks that the adapter learns
and reloads. The text is still an unreliable continuation.
[PEFT LoRA](https://huggingface.co/docs/peft/v0.18.0/en/package_reference/lora)

**Try a comparison.** Keep the base, prompt and adaptation split fixed. Compare
the base and adapted next-token probabilities and generation on a held-out
prompt. If the vocabulary and prompt IDs stay fixed, what does a changed
probability tell you? What would you need to measure to decide whether an
adapter helped people find the right document?

## Use a compatible pretrained input

For another base, put its original files together in a local folder and use
that folder as `--model`. This example supports standard unquantised GPT-2
with a `config.json`, a single `model.safetensors` and its original fast
tokeniser with an end token. Check the model card, licence, memory requirement
and exact revision before obtaining a copy. These scripts always load from
a directory. A Hub name, a lab `.pt` file and a GGUF export require a
different route. The small CPU run on the example documents verified the
loading and adaptation workflow. Other local configurations need their own
compatibility check.

When a standard split record is available for the base, adapter training refuses
a validation document whose normalised text exactly matches a recorded base
training document. With a pretrained base of unknown provenance, the metric
is held out from the adapter’s updates only. It may already have appeared
in pretraining. Read the validation scope in the adapter’s `metrics.json`.
Use an independently designed task test when the distinction matters.

An architecture describes how arrays and operations fit together. A checkpoint
contains particular learned numbers. The tokeniser supplies the ID mapping
those numbers expect. A format such as safetensors stores the arrays, while a
runtime loads the format and implements the architecture. The lab’s [Ollama
export experiment](export-for-ollama.md) shows why a file in the right format
can still produce different scores when the runtime interprets it differently.

## Choose what to evaluate

| Goal | What changes | What to measure |
| --- | --- | --- |
| Train from scratch | Learn a vocabulary and new model weights. | Next-token loss on held-out documents, samples and a test for the final task. |
| Fine-tune | Update a pretrained model’s weights or train an adapter on top of them. | Compare base and adapted models on the same held-out task examples and check whether earlier capabilities were retained. |
| Embed documents | Use or train a model that turns each text into a vector for comparison. | How high the relevant document ranks for representative queries. |
| Retrieve and answer | Search an index and put selected passages into the generator’s input. The index can change independently of the model. | Measure retrieval relevance and check the answer against the retrieved passages and its cited sources. |
| Generate a continuation | Use the saved weights to write tokens for a prompt. | Read outputs and check task-specific requirements, speed and cost as needed. |

For a search test, write questions with known relevant documents, then compare
how often those documents appear near the top. For question answering, keep
the questions separate from updates and judge correctness and cited support.
The [Sentence Transformers evaluator documentation](https://www.sbert.net/docs/package_reference/sentence_transformer/evaluation.html)
shows the query, corpus and relevance labels needed for retrieval evaluation.

Larger work needs representative and permitted source text, enough
model capacity and training compute, and a repeatable evaluation. Increasing
the number of documents alone gives no quality guarantee. Use the app’s
[guided experiments](experiments.md) and [GPU guide](concepts/gpu-infrastructure.md)
to learn which settings and costs to measure. The embedding, tuning and
knowledge-base lab screens are planned projects. The optional scripts above
run outside the app.
