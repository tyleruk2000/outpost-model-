# One training step

For a complete runnable sequence, use the [two-Terminal training lesson](../run-a-training-lesson.md).
It starts a separate practice lab and trains real weights, saving updates
0, 12 and 24 so you can compare them with the same input. This chapter opens
up the calculation inside an update.

## The idea

Training repeats **predict → check → adjust**. A token is one piece of text
represented by a number; a **batch** is a group of short stretches of those
pieces. The model predicts the next piece at each position, then checks its
predictions against the pieces that really followed in the text.

That check gives a penalty called **loss**. The model has adjustable numbers,
its **weights**. Backpropagation works out how a small change to each weight
would affect the loss; those sensitivities are **gradients**. The **optimiser**
uses them and its running history to adjust the weights. The next batch gets
the changed model. The sections below connect these names to actual calculations.

```mermaid
flowchart TD
  accTitle: One optimiser update
  accDescr: Read a batch to get examples, predict the next pieces, check them against the actual text, calculate how weights affect the penalty, apply an update and measure the same batch again.
  A["Read examples: a batch of text pieces"] --> B["Predict: give next pieces chances"]
  B --> C["Check: compare with actual next pieces"]
  C --> D["Work out how each weight affects the penalty"]
  D --> E["Adjust: apply an optimiser update"]
  E --> F["The same model with changed weights"]
  F --> G["Check again: measure this batch after the update"]
```

**One step** runs the lab’s training functions on a copy in memory. It also scores
the same batch after the update so you can see the change from that update.

## Where the expected next piece comes from

**The text supplies the answer.** For next-token training, the software takes a
stretch of real text, turns it into IDs with the saved tokeniser, then makes two
almost identical rows. The second row starts one piece later. That later piece
is the answer to check at each position. Nobody needs to write a separate label
for every piece. This is called **self-supervised learning**.

Here is a small **illustration**, using a character tokeniser that already knows
`c`, `a` and `t`. The IDs below are made-up labels for this diagram; the app shows
your saved tokeniser's actual IDs. A BPE tokeniser may cut this same word into
different pieces, so its rows can have different lengths.

```mermaid
flowchart TD
  accTitle: The source text supplies both the question and its answer
  accDescr: The illustrative text cat becomes three character tokens with example IDs. Inputs use the first two tokens, while targets use the last two. At the first position the model sees c and must predict a. At the second it sees c a and must predict t.
  S["Text: cat"] --> T["Tokeniser: c · a · t"]
  T --> I["Example IDs: 7 · 3 · 12"]
  I --> X["Inputs X: 7 · 3"]
  I --> Y["Targets Y: 3 · 12"]
  X --> Q1["Position 0: see c"]
  X --> Q2["Position 1: see c a"]
  Y --> A1["Expected next piece: a"]
  Y --> A2["Expected next piece: t"]
  Q1 -. "check prediction against" .-> A1
  Q2 -. "check prediction against" .-> A2
```

| Prediction position | Input at this position | Earlier input it may also use | Expected next piece |
| --- | --- | --- | --- |
| 0 | `c` | Nothing earlier in this window | `a` |
| 1 | `a` | `c` | `t` |

**Why keep the last extra token?** Two input positions need two expected answers.
The extra `t` supplies the second answer. A window with `T` input positions needs
`T + 1` consecutive source tokens to make both rows. The final target is still
in the original text even though it is outside that window's input row.

### Why the model cannot simply read the answer

The training software knows both rows. The prediction part of this GPT receives
only the input row. Its **causal attention mask** also prevents an earlier
position from looking at later positions within that row. In this illustration,
the prediction at `c` must not look ahead at the input `a`, because `a` is the
very answer it is being asked to predict.

| Position making a prediction | May use input `c` | May use input `a` |
| --- | --- | --- |
| `c` at position 0 | Yes | No: later input |
| `a` at position 1 | Yes | Yes: current input |

The computer can calculate both positions together. The mask controls which
information they can use; it does not require training to run one character at
a time. Targets are used afterwards to calculate loss. That loss supplies the
signal for changing weights.

The lab has a deliberate **Break it** setting that disables the causal mask.
With the causal mask disabled, earlier positions can use later input pieces. A low
training loss can then be misleading: the model had information that a
left-to-right generator would not have at that position. An inspector must show
the saved setting, rather than draw the usual triangle for every model.

### Why put several windows in a batch?

One window is a short practice sequence. A **batch** groups several windows so
the computer can process them together before one optimiser update. Each row
has its own one-position-shifted answers. The rows do not attend to one another.

```mermaid
flowchart LR
  accTitle: Several practice windows contribute to one update
  accDescr: Two independent source windows each produce an input row and a target row. The model predicts at all input positions, compares the predictions with their own target rows, averages the losses and makes one update.
  S1["Source window 0: T + 1 pieces"] --> R1["Input row 0 and target row 0"]
  S2["Source window 1: T + 1 pieces"] --> R2["Input row 1 and target row 1"]
  R1 --> P["Predict at every input position"]
  R2 --> P
  P --> L["Check each prediction against its own target"]
  L --> M["Average the position losses"]
  M --> U["One optimiser update"]
```

For example, a batch of two windows with four input positions each checks eight
next-piece predictions. The notation **B × T** says exactly that: **B** windows,
each with **T** input positions. It counts prediction positions, not unique
words or newly learned facts. The same source passage may appear in several
sampled windows.

### What changes between training, validation and generation?

| Activity | Where the expected answer comes from | Change the weights? |
| --- | --- | --- |
| Training | The next piece in the training split | Yes, after the batch loss and gradients are calculated. |
| Validation | The next piece in the held-back split | No. Measure the predictions using the current weights. |
| Generating a reply | There is no supplied correct next piece | No. Select a predicted piece, append it to the input and predict again. |

During this form of training, later positions receive the real earlier pieces
from the text, rather than a chain of the model's own guesses. This is often
called **teacher forcing**. During generation, a selected output becomes part
of the next input. That difference helps explain why a model can score better
on prepared examples yet still make mistakes in a long generated answer.

A selected excerpt is useful for learning the shift. It is not automatically a
record of a batch used during training. Exact batch claims need the saved input
stream, sampling rule and relevant random state. In particular, re-encoding a
short BPE excerpt can produce different boundary pieces from the original full
stream. Keep the displayed evidence label with the numbers you are interpreting.

## What changes, and what stays fixed?

A **parameter**, also called a weight, is an adjustable number inside the model.
A training step changes these numbers. A token ID is a label for a piece of text;
training the model does not give that piece a new ID. Keep the saved tokeniser
with the model so its labels continue to select the correct rows.

```mermaid
flowchart LR
  accTitle: Training changes weights while the vocabulary stays fixed
  accDescr: Saved text uses a fixed tokeniser to supply input IDs and target IDs. The current weights produce predictions. Comparing predictions with targets supplies an update to the weights, while the text and tokeniser stay fixed.
  S["Saved training text"] --> T["Fixed tokeniser: pieces and IDs"]
  T --> B["A batch: inputs and true next pieces"]
  W["Current weights: adjustable numbers"] --> P["Predict next-piece chances"]
  B --> P
  P --> L["Compare with the true next pieces"]
  B --> L
  L --> U["Work out and apply an update"]
  U --> W
```

**Why predict an answer already present in the text?** It gives the training
process something to check. In the illustrative text `the cat sat`, the text
`the cat` is followed by a space and then `sat`. The tokeniser determines how
that text is cut into pieces. Training predicts the next **piece**, which need
not be a whole word. The real batch checks a next piece at every position,
not just the end of a sentence.

**Why separate validation text?** An update practises on the training examples.
Validation measures predictions on the held-back split without making another
update. The lab holds back part of each source document by default; that is not a
promise of independent documents or unseen topics. See the
[data pipeline](../data-pipeline.md) and [evaluation guide](../real-world/evaluation.md).

### A saved starting model versus a reconstructed one

The guided training run saves its actual initial weights at **step 0**, then
makes 24 updates and saves measurements at **steps 12 and 24**. These are full
checkpoints: weights, optimiser state and the batch generator's position. Step 0
has no previous optimiser updates. The small fixed run makes the changes practical
to inspect on a CPU; it is not a promise that 24 updates produce useful language.

```mermaid
flowchart LR
  accTitle: Three actual saved states in one training run
  accDescr: Save the real initial model at step zero, make twelve updates and save step twelve, then make twelve more and save step twenty-four. The same evaluation recipe and held-back windows measure each saved state.
  A["Step 0: save before any update"] --> B["12 updates on training text"]
  B --> C["Step 12: save and measure"]
  C --> D["12 more updates"]
  D --> E["Step 24: save and measure"]
  R["Same evaluation recipe and text windows"] -.-> A
  R -.-> C
  R -.-> E
```

### What one update processes in this lesson

| Part | Fixed lesson setting | What it means |
| --- | --- | --- |
| One input window | 64 tokens | A short stretch cut from the prepared training text. |
| One batch | 4 windows | The model checks 256 next-piece predictions together. |
| Whole short run | 24 updates | 6,144 training prediction positions, including repeated source text. |
| Each loss measurement | 20 batches per split | 5,120 checked positions in training and 5,120 in validation. |

The windows are sampled with replacement, so the same passage can appear again.
These totals count work, not unique tokens or distinct facts learned. The fixed
evaluation seed selects the same window sequence at each measured step when the
encoded data and recipe match.

The initial measurement is saved with the starting weights. Measuring does not
advance the training batches or update the weights. Each later measurement is
saved with its own step. Matching the evaluation recipe and encoded data lets us
compare prediction loss on the same windows in each split.

### Before training: an existing model with no practice yet

A new model is not an empty file waiting for the training text to be copied into
it. The training software first constructs arrays of numbers with the sizes you
selected. Embedding and linear weights start with random values. Biases start
at zero, and normalisation has its own fixed starting values. The model can
already make predictions using these numbers, but it has not practised on your
text.

```mermaid
flowchart TD
  accTitle: How a model starts before it learns
  accDescr: The fitted tokeniser supplies the vocabulary size. Model settings determine the arrays. Initialisation fills them with starting numbers. A saved step zero preserves those numbers before examples are used for an update.
  V["Already fitted tokeniser: fixed pieces and IDs"] --> S["Choose sizes: vocabulary, width and layers"]
  S --> I["Construct the model: fill its arrays with starting numbers"]
  I --> Z["Optional step 0: save those exact starting numbers"]
  I --> P["Use training examples to predict and check"]
  P --> U["First update: change the numbers using the prediction errors"]
```

**Where does the text go?** A batch of token IDs enters as temporary input.
Looking up each ID reads a row from the embedding table. The model calculates
predictions, compares them with the next IDs in the source text, then adjusts
its parameters. The checkpoint saves those parameters and the state needed to
continue. It does not store each batch as a new row of knowledge. Repeated
updates can nevertheless teach patterns and sometimes memorise text.

On **Train**, **Save starting weights** is checked for new GPT runs. It saves
an actual full checkpoint at step 0 before the first update, using extra disk
space. Open **Runs → Checkpoints → step 0** to inspect it. An ordinary run does
not automatically record a loss measurement at zero, so its empty loss cells
mean **not measured**. The guided 24-step lesson separately measures its baseline.

**No saved model yet** means a run has not published a checkpoint or snapshot:
it may be queued, preparing inputs, or have stopped before saving. **Saved step 0**
means these weights were saved before any training updates, even if the run has
since trained further. **Saved step N** means those weights were saved after N
updates. These are different states.

Older runs may have no saved step 0; the lab cannot recover an actual historical
file that was never saved. **Fresh weights** in One step deliberately constructs
a new model from its settings and seed in memory. In Python,
`lab.trainer(run_id, step=None)` requests that fresh copy. `step=0` loads the
actual initial checkpoint when present. For the guided lesson and runs with
**Save starting weights** enabled, a missing requested zero is an error. Legacy
or explicitly opted-out ordinary runs retain their earlier missing-zero fresh
copy behaviour. Use `None` when you mean a fresh copy.

One step starts its own CPU dropout stream from the seed. To inspect an update
using the dropout state recorded in a full CPU checkpoint, use the
[training debugger](../inspect-training-update.md).

For commands you can run yourself, start with the
[two-Terminal training lesson](../run-a-training-lesson.md). It identifies which
terminal runs the server, which runs the Python script, and where the saved
files are written.

### Read a comparison without guessing what the numbers mean

The comparison asks both saved models the same question: **given these exact
input IDs, what piece might come next?** It shows the IDs that actually fit in
the model's input window. If your prompt is longer, the earliest IDs are dropped;
both models still receive the same remaining IDs.

```mermaid
flowchart LR
  accTitle: The same input tested against two saved models
  accDescr: One prompt is encoded once with the saved tokeniser. Identical retained IDs go through the earlier and later weights. Each model returns chances for the next token, which are aligned by token ID for comparison.
  P["Your prompt"] --> T["Saved tokeniser"]
  T --> I["Same retained IDs"]
  I --> A["Earlier saved weights"]
  I --> B["Later saved weights"]
  A --> C["Earlier next-piece chances"]
  B --> D["Later next-piece chances"]
  C --> E["Compare the same token IDs"]
  D --> E
```

| Evidence | What to look for | What it cannot establish |
| --- | --- | --- |
| Next-piece bars | The same piece can gain or lose probability after training. Both bars use the same scale. | A higher chance does not make a statement true. |
| One weight | An actual adjustable number in the input lookup table, before and after the updates. | This one number does not explain the whole change; many weights act together. |
| Training loss | How much penalty the saved model received for predictions on sampled practice text. Lower means it assigned greater probability to the actual next pieces overall. | It is not a percentage of correct answers. |
| Validation loss | The same kind of measurement on the held-back split. | It does not prove the model can handle new topics or reliably answer questions. |
| Recorded sample | One continuation drawn from that exact saved model using its recorded prompt and settings. | A fluent-looking sample does not replace evaluation. |

The bars include the leading five pieces from each model. A piece can appear in
only one model's leading five and still have a non-zero probability under the
other. The displayed probabilities come from the whole vocabulary; the small
visible selection does not have to add up to 100%.

**Why compare matched windows?** If you changed both the model and the test text,
you would not know which change caused a different loss. The lesson checks the
saved recipe and input identity before claiming the losses use matching windows.
An unavailable measurement stays unavailable. A sample or loss from a nearby
step is not a substitute for the selected step.

**Try to predict first.** Choose a short phrase from your training text. Before
comparing, name the piece you expect to become more likely. Check whether it
did, then try different text. Keeping the same top choice, producing nonsense,
or increasing validation loss are all possible results of a short real run.

To repeat this outside the app, see the [standard-tools guide](../standard-tools.md)
for a separate PyTorch and Transformers project. Keep the data split, tokeniser,
saved weights and evaluation settings together there too. The mechanism being
tested is the same: actual optimiser updates followed by measured predictions.

## The arithmetic

`B` is the number of windows in a batch, `T` the tokens in each input window and
`V` the vocabulary size. `get_batch` returns `inputs (B, T)` and `targets (B, T)`.
Each target is the token one place to the right in the source window. See the
input and target rows side by side in the app.

1. The forward pass returns `logits (B, T, V)`. Cross-entropy reads the target
   probability in each row and takes its negative natural logarithm. It averages
   those `(B, T)` losses into one number for the batch.
2. `loss.backward()` uses the chain rule to send the effects of the loss backwards
   through the operations. A weight array stores a gradient of the same shape.
   For a single weight, the gradient says how steep the local change is.
3. The global gradient norm is the square root of the sum of squared gradient
   entries across all parameters. If clipping is enabled and the norm exceeds
   its limit, the lab scales the gradients together before the update.
4. AdamW updates a running average of gradients and one of squared gradients.
   For a selected weight, the displayed bias-corrected averages determine the
   gradient update, scaled by the learning rate. Where the weight’s group has
   weight decay, a separate term reduces the old weight in proportion to its
   value. The view shows both terms and the new weight.
5. The before and after comparison uses the same batch. If the training run uses
   dropout, the lab measures both sides of this particular comparison with dropout
   turned off. The backpropagation calculation still uses training-mode dropout.

See [loss and gradients](loss-and-gradients.md) and
[the optimiser and learning rate](optimiser-and-learning-rate.md) for the separate
sums.

## See it

For a short run with permanent saved results, open
[Short training experiment](http://127.0.0.1:8321/train/lesson). Its run page
compares actual saved models. This is separate from **One step**, which lets you
inspect and change a working copy in memory.

Open a [run](http://127.0.0.1:8321/runs) and choose **One step**. Start from **Fresh
weights** or choose a full checkpoint. A snapshot carries the weights for
inspection and lacks the optimiser state needed to resume that saved step. The
view also needs the run’s dataset and tokeniser. Restore an archived run before
stepping it.

Move through the batch, forward pass, gradients, update and after panes. Pick a
weight and check the update with the numbers shown. Then press **Step again**.
Does the step number advance? Are the next batch’s positions the same? Try
**New batch** to reset the lesson’s start with a new batch seed and compare
the gradients. Use **Reproduce this** to get the current calculation as code.

## Read it

- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `get_batch`, builds a shifted set of target IDs.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `training_step`, clears gradients, computes new ones, clips them and updates weights.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `optimiser`, defines the AdamW weight groups.
- [`one_step`](../../server/modellab/training/one_step.py) reuses those operations and keeps the session in memory.
- [`training/lesson.py`](../../server/modellab/training/lesson.py) defines the saved evaluation recipe used by the training loop. The loop stores each observation with its checkpoint.
- [`inspect/training_lesson.py`](../../server/modellab/inspect/training_lesson.py) is the server's comparison operation: it opens the selected saved states, checks their identities and measures the same input with each. The browser draws the returned probabilities and weights; it does not invent them.

## Common misunderstandings

- One step updates on a batch of windows. An epoch is a pass through a dataset.
- A lower loss on the just-updated batch measures that batch. Use held-out
  validation data and task examples to check whether a change helps elsewhere.
- A large gradient and a large weight update can differ because of clipping,
  the optimiser’s running averages and weight decay.
- **Step again** changes the lesson’s working copy. To continue the saved training
  run, use **Continue from step N** on the run's page.
