# Training and fine-tuning

[Real-world AI systems](README.md)

Training is a way to change what the model predicts. Start by saying
which predictions should improve and on which inputs. “Write the tool
description in our house style” could be a fine-tuning task. “Find the
current loan status” calls for a lookup. A measured gain on the former
does not make the model a reliable source for the latter.

## Start with a baseline you can read

A next-token model gives a probability to each possible next token.
An **n-gram model** can count short sequences from the training set and
predict from their relative counts. A unigram counts tokens
without neighbouring context. A bigram counts pairs and predicts the
next token from the last one.

```mermaid
flowchart TD
  accTitle: Two predictors share the same evaluation
  accDescr: The same training token IDs feed a pair counter and a transformer. An evaluator scores their next-token distributions on the same held-out targets.
  A[Training token IDs] --> B[Count token pairs]
  A --> C[Train a transformer]
  B --> D[Predict held-out targets]
  C --> D
  D --> E[Compare loss in nats per token]
```

The complete Python examples below run in a local Terminal using Python 3's
standard library. They need no Model lab server, model download or extra
packages. Their inputs are written in the programme so you can change them.

Start in any folder. In **Terminal**, make a fresh folder for these examples:

```sh
modellab_example="$(mktemp -d)"
printf 'Save the example files in: %s\n' "$modellab_example"
```

Keep this Terminal open. In your text editor, create the named `.py` file in
that printed folder and paste the complete Python block into it. The shell
command after each programme runs that file. The shell command and the Python
programme belong in different places.

**Run outside the lab.** Save and run this Python 3 example using the commands below. The artificial training sequence uses whole words as tokens.
Add-one smoothing gives every token in the fixed vocabulary some
probability. The assert checks that probabilities for a given previous
token add to one.

**In your editor:** save this complete programme as `count_predictions.py` in the
folder printed above.

```python
from collections import Counter
from math import isclose, log

training = "check tool return tool check tool".split()
vocabulary = sorted(set(training))
pairs = Counter(zip(training, training[1:]))
contexts = Counter(training[:-1])

def probability(previous, target):
    return (pairs[previous, target] + 1) / (contexts[previous] + len(vocabulary))

assert isclose(sum(probability("check", word) for word in vocabulary), 1)
for previous, target in [("check", "tool"), ("check", "return")]:
    p = probability(previous, target)
    print(previous, target, round(p, 3), round(-log(p), 3))
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/count_predictions.py"
```

When you have finished this chapter's local Python examples, delete the
printed temporary folder in your file manager. Keep it if you want to edit and
repeat the programmes; closing Terminal only forgets the folder variable.

In this **computed example**, after `check` the counts for
`check`, `return`, `tool` are 0, 0, 2. The smoothed probabilities
are 0.2, 0.2, 0.6. Loss on a held-out `tool` is about 0.511 nats and
on a held-out `return` about 1.609 nats. Mean loss over those two
targets is about 1.060 nats. To extend this script to arbitrary held-out
text, fix an unknown-token rule using training vocabulary and decide
whether to skip or mark document boundaries.

Compare predictors over the exact same held-out target IDs. Loss in
nats per token depends on how you divide the input into tokens. Report
results by tokeniser or compare using the same tokeniser. A bigram can
be strong on recurring local phrases. Questions that need a qualifier
many words earlier expose its short context. Score those separately
from overall next-token loss.

In [N-gram lab](http://127.0.0.1:8321/ngram) you can fit a bigram or trigram to your own prepared data, inspect each count and compare it with a saved GPT. The short-history GPT sees exactly the same recent tokens as the baseline. A second pass gives those same weights their saved context window. The [worked counting lesson](../concepts/ngram-baseline.md) shows a real export and how to reproduce its score in Python.

Choose the source to match the question. A local folder can hold a checkout of Outpost’s documentation or another collection of your choice. The **Outpost MCP** source saves selected passages returned by a running Outpost server, with their provenance. Its contents reflect that capture. Evaluate a next-token suggestion on held-back tokens, and a document assistant separately on answers, retrieval and citations. [Dataset sources](../data-pipeline.md)

## Batch, measure and save a training run

```mermaid
flowchart TD
  accTitle: A training step and the records it can leave
  accDescr: A batch of input and target windows produces a loss and gradients, then an optimiser updates the weights. Evaluation and checkpoint writing take place at selected steps.
  A[Pick input and target windows] --> B[Score the next tokens]
  B --> C[Average the target loss]
  C --> D[Backpropagate gradients]
  D --> E[Update weights and optimiser state]
  E --> A
  E --> F[Measure held-out loss]
  E --> G[Save resumable checkpoint]
```

For next-token training, `[check, tool, return]` can be the input and
`[tool, return, tool]` its shifted target. A batch groups several such
windows into one update. In a **computed example** with 8 windows of 64
scored positions and no masked targets, one update sees 512 targets.
400 updates give 204,800 target presentations. These presentations
can include the same underlying text many times. To compare batch 8
to batch 16, decide whether to hold the number of updates, number of
presented tokens or wall time fixed. Those comparisons answer
different questions.

When memory limits the size of each batch, a training program can
accumulate gradients over several smaller batches before one update.
Each smaller batch is a **microbatch**. Split the eight windows above
into four microbatches of two windows, with 128 scored positions each.
Backpropagate one quarter of each microbatch's mean loss, then take one
optimiser step. Together those gradients give the mean over all 512
positions when the weights stay fixed during accumulation. With uneven
valid token counts, weight each mean by its share of all scored
positions. Model behaviour, randomness and numerical precision can
also affect comparisons between the two workflows.

A **checkpoint** for continuation needs model weights, optimiser
state, position in the schedule, step number and whatever random or
data-cursor state determines the next batch. Save the data and
tokeniser identities too. Keep a completed checkpoint when publishing
the next one, so an interrupted write leaves a known recovery point.
A weights-only snapshot is useful for inference and comparisons.
[PyTorch's checkpoint example](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html#saving-loading-a-general-checkpoint-for-inference-and-or-resuming-training)

**Try in this lab.** Start a small run in [Train](http://127.0.0.1:8321/train).
In [Runs](http://127.0.0.1:8321/runs), note the most recent checkpoint,
then stop the run and compare its final checkpoint step. Stop works
between updates. Once at least one update has finished, Stop saves
the last completed step if needed. Continue restores the checkpoint
and starts with the following step. After an interruption before the newest work
was saved, Continue restores the last available checkpoint and takes
the later steps again. A pause holds the live run. Open One step to
examine how a batch update is calculated.

New full CPU saves also record the position of the dropout stream when dropout
is active, separately from the batch sampler. On a compatible CPU runtime,
Continue can use the same next dropout draws. If the older checkpoint lacks
that position, Continue starts a fresh dropout stream. Switching to another
training device follows that device’s continuation policy.

Random windows are the default. The epoch option uses shuffled,
non-overlapping windows in passes across the training text. Both
settings log an estimate of validation loss from fixed-seed evaluation
batches. Look for a repeatable change under the same validation
setup. [Training loop source](../../server/modellab/training/loop.py) ·
[One training step](../concepts/one-training-step.md)

If validation stalls while training loss falls, inspect overfitting and
the split. If both losses become unstable, inspect the learning rate,
gradient sizes and bad records. To test resumability in an experiment,
compare an uninterrupted run and one resumed from a known checkpoint
under the same environment and data order. Record elapsed training
work separately from time spent saving or paused.

## Pick the smallest adaptation that meets the task

| Approach | What changes | When to try it |
| --- | --- | --- |
| Start from scratch | The initial random weights learn from the available corpus | To study the training process or when you have a reason and the data to build a new model |
| Prompt or retrieve | The data sent with each request | For a required format with a few examples, or for changing facts with sources |
| Full fine-tuning | The selected base weights are all eligible for update | When measured behaviour requires training and you can support its storage and compute |
| LoRA | Small learned matrices modify selected layers while the base weights stay frozen | When you need a measured behaviour change and want to keep the adaptation separate |

```mermaid
flowchart TD
  accTitle: Train and reload a separate LoRA adapter
  accDescr: The optimiser learns the low-rank update using adaptation examples. The adapter is saved separately and is loaded with the exact base and tokeniser for evaluation.
  A[Frozen base model and tokeniser] --> B[Run adaptation batches]
  C[Adaptation training examples] --> B
  B --> D[Update the low-rank matrices]
  D --> E[Save adapter with base identity]
  A --> F[Reload base and adapter]
  E --> F
  F --> G[Compare on held-out cases]
```

For a linear layer with a weight matrix of shape `512 × 512`, a
rank-8 LoRA update can use two matrices of shape `512 × 8` and
`8 × 512`. It adds a scaled product of the two to the base operation.
This **computed example** gives 8,192 trainable matrix entries instead
of 262,144 entries in the original dense matrix for that one layer,
or 3.125%. It omits biases and other trainable parts. Total memory and
time also depend on the stored base, activations, training settings and
implementation. [Original LoRA paper](https://arxiv.org/abs/2106.09685) ·
[PEFT LoRA settings](https://huggingface.co/docs/peft/main/en/package_reference/lora)

**Run outside the lab.** Follow [the local standard-tools exercise](../standard-tools.md)
to train a tiny base, save it, fit a LoRA adapter and reload the exact
base with the exact adapter. The [adaptation code](../../examples/standard_tools/adapt.py)
uses the matching tokeniser and records the base identity. The exercise
uses continued next-token training on local text. For instruction
tuning, decide which turns are inputs and which assistant tokens get a
loss, preserve the model's chat template and score the final task as
well as token loss.

For the fictional library's house style, prepare an unseen set of
descriptions and a separate set of general prompts where the base
already works. Compare the existing prompt, unadapted base and adapter
on both sets. Record format validity, accuracy of facts and regressions.
Try a different rank only after identifying a failure on validation.
A nice-sounding sample can still change the meaning of the original
description. Keep the adapter, base revision, tokeniser, data split and
evaluation recipe together.
