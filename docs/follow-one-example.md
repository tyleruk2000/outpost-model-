# Follow one example

Open **Learning path → Follow one real example through the model**. Choose a
saved GPT and a saved step. The lesson keeps one verified window of training
pieces in view as you move through eighteen stages. **Next stage** reads the
lesson; it does not train a model or generate another reply.

## What is going into the model?

The training text stays in dataset files. It is converted into a stream of
numbers using the saved tokeniser. Those IDs select rows of the embedding table.
The rows contain adjustable numbers, initially random in this native GPT. The
model then performs calculations on these numbers to predict the next piece.
Training adjusts the reusable numbers; it does not insert the original document
into a named slot inside the model.

```mermaid
flowchart LR
    A[Prepared training text] --> B[Fixed tokeniser vocabulary]
    B --> C[Saved token IDs]
    C --> D[Input and shifted target]
    D --> E[Embedding lookup and position]
    E --> F[Transformer calculations]
    F --> G[Scores and probabilities]
    G --> H[Compare with the actual next piece]
    H --> I[Gradients and AdamW]
    I --> J[Changed numerical weights]
```

The diagram describes the sequence. The lesson's tables show values from your
selected example. Token IDs are dictionary addresses; an ID is not a measure of
meaning. An embedding is a row of model weights selected by that address.

## Choose the evidence you want

| Choice | What it actually does | What it does not establish |
| --- | --- | --- |
| Recreate the next training batch | Restores the saved batch-selection state and reads its next inputs | It is not a previously recorded historical training iteration |
| Choose a short passage from training text | Reads IDs at your selected offset in the same verified training split | It is not necessarily the batch the run would choose next |
| Calculate this prediction | Runs evaluation on the displayed input window using the pinned saved weights | It does not update weights; training dropout is disabled |
| Capture one isolated update | Performs a real temporary CPU training update and records selected values | It leaves the original run unchanged and does not save the temporary result as a checkpoint |
| Generate three pieces | Uses the explicitly named saved checkpoint to choose and append three actual tokens | It does not generate from the discarded post-update capture |

A chosen-window capture uses one row rather than the original saved batch size.
Its record names this override and preserves the original settings. It uses the
next learning rate from that checkpoint's existing schedule. A final checkpoint
has no scheduled next update; inspect its predictions or initialise another
experiment in the [Tiny laboratory](tiny-laboratory.md).

## How to read the arithmetic

**Start at token** chooses where the input window begins in the saved training
IDs: 0 means the first piece, 1 means the second. It counts token pieces, not
words or characters. The displayed input and target rows let you check the
actual text at that location before calculating anything.

At the loss stage, read the actual expected next token first. Its probability
is how much of the prediction's available probability the model assigned to
the correct answer. The table connects that probability to the selected
position's loss, then shows the captured mean across all scored batch positions.
One position's result and the whole batch's average answer different questions.
Neither is a held-back validation measurement: these are the inputs used for
this displayed calculation. Lower loss at one position means more probability
was assigned to that expected token. A lower batch mean means a smaller average
penalty; individual positions can still get worse. Neither result by itself
establishes better answers to new questions.

At **Mix and transform information**, a capture can show an actual selected
attention head and feed-forward neuron. Pick a key position. The query/key table
shows matching coordinates and their products. Adding these products gives a
comparison score. Dividing by the square root of the head width scales it.
Future positions are excluded when the causal mask is on. Softmax converts the
remaining scores into mixing probabilities.

The next table follows the value vectors. Each coordinate in the output is a
sum of mixing weight times value coordinate across all positions. Training
attention dropout can change the weights used for this sum, so the probabilities
before dropout and the actual weights after it are shown separately. A strong
connection is not evidence that the model reasoned about that word.

The neuron table follows one actual feed-forward neuron: multiply inputs by its
learned weight row, add the bias and apply GELU. These calculations explain how
numbers travel through a block. They do not assign a named concept to each
feature. Browser products are a reconstruction from captured float32 operands;
rounding can differ slightly from the native result, which is also shown.

At **Make an AdamW update**, inspect the saved moments, learning rate and decay
alongside the actual updated cells. This is AdamW arithmetic, not a substitution
of the simpler gradient-descent rule. The following weight maps compare matching
coordinates; their differences show movement, not proof of improved general
language ability.

## Keep your place and go deeper

Beginner explains the purpose of each stage first, using token blocks, the actual
architecture, heatmaps and signed product charts. Open the exact-arithmetic
disclosures to match the chart to query/key products, value contributions and
neuron calculations. A masked attention position has an explicit visual key. Technical reveals exact
records and coordinates. Developer links the implementation and manual commands.
The same source and IDs remain selected when you change depth or move between
stages. Selecting a new token needs a new corresponding calculation; the lab
cannot query the live state of a discarded temporary capture.

For an independently saved GPT, open **Model microscope → Architecture** and
choose the layer or head you want to inspect in the 2D or 3D map. Follow one
input through a [saved operation](inspect-model-numbers.md#calculate-one-saved-operation),
then open its exact saved weight coordinate. This CPU evaluation has fixed
weights and dropout off. The Tiny lesson above preserves the original
pre-update operands from its teaching run.

This lesson lasts fifteen minutes in the current tab and ends on reload or
**Clear lesson**. It does not write private text or weights into URLs or browser
storage. Saved datasets and checkpoints remain. A changed file, revoked access
or incompatible private-data permission prevents further use of that evidence.

Missing historical original files and vocabulary-fitting counts remain labelled
unavailable. Decoding stored IDs does not recover discarded source provenance.

## Run the same operations yourself

Use the [two-Terminal training lesson](run-a-training-lesson.md) to create a
separate practice server and actual initial checkpoint. Then follow
[inspect training inputs](inspect-training-inputs.md) and
[inspect one training update](inspect-training-update.md). These guides show
where to run each command, the API requests, the files written, and how to check
the resulting JSON after stopping the server.

For the extended arithmetic, add `"include_arithmetic": true` to the existing
`POST /api/model-debugger/start` JSON body. To choose a training window instead,
use `POST /api/model-debugger/start-window` with the same verified source and
probe, plus:

```json
{
  "chosen_window": {"version": 1, "start": 0, "width": 8},
  "include_arithmetic": true
}
```

These are additional fields, not a complete request. Keep the guide's `source`
and `probe`; set the chosen-window probe's `batch_row` to 0 and `position` within
the chosen width. The server derives the IDs from verified data; you do not send
untrusted tensors. Poll `/api/model-debugger/status` using the returned token and
same source. The ready record adds `arithmetic` and, for a chosen example,
`chosen_window`. Existing records without those fields remain readable.

The connected lesson reads complete saved input rows, up to 64 positions, even
when the inspection API supplies them in smaller pages. It verifies that every
page belongs to the same source before using the joined IDs. A UTF-8 character
split between byte tokens is decoded from the joined bytes.

At a captured stage, expand **Choose a layer, attention head and weight to capture**.
Read the saved weight names, then choose a tensor, row and first column. These
are draft choices: they do not execute an update. The currently displayed
recording retains its original labelled probe until a replacement succeeds.
Changing the input position keeps the old recording under **Previous recording**.
A final scheduled checkpoint or weights-only snapshot supports inspection but
cannot supply a next optimiser update; initialise a Tiny model to try that operation.
