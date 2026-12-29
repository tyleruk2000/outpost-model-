# Model lab

A local web app for learning how language models work by making one. Gather some text,
cut it into tokens, train a small GPT from nothing and measure its predictions, then open
the trained model and follow a prompt through every layer, token by token, and chat
with it. Guided lessons connect diagrams and saved numerical values to the
calculations and source code behind them.

![Explore: one checkpoint opened up, a prompt followed through the model](docs/screenshots/explore.png)

The model, tokenisers, training loop and sampler are written out in Python and
PyTorch. You can trace a number on screen to the calculation that produced it.
The lab runs on your machine, and its small GPT models train on a CPU. After
installation, browsing the lab and working with local text can run offline.
Downloads begin when you choose a remote source and can continue in the
background.

The built-in models are small enough to train and inspect while you experiment.
Their output usually resembles the source text's punctuation, spacing and word
patterns. These short training runs provide a way to examine how text generation
works. Use measured tests on suitable data to judge whether a model is useful
for a task.

## Ways to run it

| Way | When to choose it |
| --- | --- |
| **Directly on your machine** | Recommended on Apple Silicon macOS or Linux. Use `scripts/start.sh`. On a Mac, direct installation gives the lab access to the Apple GPU. [Install and first run](#install-and-first-run) |
| **In Docker** | Choose a container if you already use Docker and want its own environment and data volume. The lab uses the CPU on a Mac. An NVIDIA GPU is an option on Linux with the GPU override. The image does not yet hold every file chat tuning, the embedding examples and the standard-tools example read, so those may not work in a container (ticket `lab-9bu`). [Docker guide](docs/docker.md) |
| **On another machine, used from this one** | Connect to a lab already running on the other machine through an SSH tunnel. On a trusted home network you can also start it in network mode and sign in with its token; **Settings → Sign out of this browser** signs that browser out. A proxy that serves the lab over `https://` and forwards plain `http://` is refused. [Remote use guide](docs/running-on-another-machine.md) |

## Contents

- [Ways to run it](#ways-to-run-it)
- [Requirements](#requirements)
- [Install and first run](#install-and-first-run)
- [Connected teaching laboratories](#connected-teaching-laboratories)
- [A first model in five minutes](#a-first-model-in-five-minutes)
- [Learn by following the data](#learn-by-following-the-data)
- [Training on Outpost's guides](#training-on-outposts-guides)
- [The screens](#the-screens)
- [Experiments and practice](#experiments-and-practice)
- [Reading the code](#reading-the-code)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Licence](#licence)

## Requirements

For a direct installation:

- Apple Silicon with macOS 14 or later, or Linux. A CPU is enough for the
  exercises and Tiny runs. Train shows which device **Auto** would choose for
  those settings. Runs shows the device actually recorded.
- Python through [uv](https://docs.astral.sh/uv/). The start script checks
  the Python environment and uv can fetch a supported interpreter.
- [Node.js](https://nodejs.org/) and [pnpm](https://pnpm.io/) for the web
  application build. The lab is tested with Node.js 24; the start script checks
  only that Node.js is installed, not its version.
- About 1 to 2 GB for the tools, plus space for datasets and saved steps.

## Install and first run

On an Apple Silicon Mac with Homebrew:

```sh
brew install uv node pnpm
```

On Linux, install uv, Node.js and pnpm using their instructions above. In a
terminal on the lab machine, clone the repository and start the lab:

```bash
git clone https://github.com/tyleruk2000/outpost-model-.git
cd outpost-model-
scripts/start.sh
```

`scripts/start.sh` checks for uv, Node.js and pnpm (and says how to get any that are
missing), installs the server's and the web app's packages, builds the web app, and
starts the lab. Open <http://127.0.0.1:8321>. **Ctrl-C** stops it; a run in progress
saves a checkpoint if it can within two seconds, and can carry on next time (see
[Troubleshooting](#troubleshooting)).

The first start can download PyTorch and the web app’s packages. Once installed,
you can use the lab with local datasets and checkpoints offline.

The local catalogue and default outputs live in the repository’s git-ignored
`data/` folder. `MODELLAB_DATA` selects a different folder, `PORT` changes the
port, and `MODELLAB_THREADS` sets the CPU thread count for PyTorch. The default
thread count is half the CPU’s logical cores.

```bash
MODELLAB_DATA=~/model-lab-data PORT=9000 scripts/start.sh
```

The default server listens locally at `127.0.0.1`. It checks the address and
origin of requests. To reach it from another machine, use an SSH tunnel or
enable the separate token-protected network mode described in the
[remote use guide](docs/running-on-another-machine.md). To choose where
encoded tokens and weights go, see [Storage and training time](docs/storage-and-timing.md).

Start with **Learning path** for a visual introduction from tokens to a
real saved checkpoint, or read [the learning path](docs/learning-path.md).
Open **Guides** in the app to search the same documents and their source links.

You can also use a Notion **Markdown & CSV** ZIP: choose **Datasets → Import ZIP**, select the pages inside it, then make the dataset. [ZIP import steps and limits](docs/data-pipeline.md#import-a-notion-zip-or-another-local-text-archive). To clear lab-managed data, use **Settings → Delete lab data → Preview deletion**; the preview explains what is removed and kept.

## Connected teaching laboratories

**New tokeniser** compares Character, Whole-word and Byte-pair beside the actual
choice. The same fixed lesson text shows how each cuts `hello heloo`, including
the whole-word unknown token. Your selected dataset produces its own vocabulary.
A pretrained model must keep its matching tokeniser and ID assignments.

![Three tokeniser choices and their measured cuts of the same example](docs/screenshots/tokeniser-choices.png)

**Learning path → Follow one real example** keeps the same verified training
window across eighteen stages. Follow its dictionary IDs into embedding rows,
attention, predictions, loss and a real isolated AdamW update. Each stage explains
what happens, why it exists, what enters and leaves, and which values change.
Each stage's **Goes in / stage / Comes out** strip shows the selected example's own
values; a value not recorded yet names the action that records it.
Technical detail reveals actual tables and worked calculations; Developer links
show where the Python runs and how to reproduce it from a terminal.
Start in **Learn** with the actual training text and reveal its next token.
**Explore** connects the selected example to the model diagram; **Inspect** keeps
the detailed numerical readers available. Switching modes does not run training.
[Follow-one-example guide](docs/follow-one-example.md).

![Following one actual training example into attention arithmetic](docs/screenshots/follow-example-light.png)

The loss stage connects the actual expected next token to its predicted chance,
its individual penalty and the captured batch average. These are separate
measurements, rather than one unexplained loss number.

![Actual target probability, position loss and batch average in Follow](docs/screenshots/follow-actual-batch-loss-light.png)

[Dark view](docs/screenshots/follow-example-dark.png).

**Tiny laboratory** creates a native one-layer, one-head, width-8 CPU Transformer
without performing a training update. Inspect its starting parameters, capture
one actual update, compare matching cells, continue deliberately and reopen the
saved evidence. Select a network block to open its actual arrays: signed weight
heatmaps, changes, gradients, attention, temporary activations and paired prediction
bars. Exact-value tables sit alongside the visuals. The planned update count is
chosen before initialisation; step 0 is saved before learning and later steps
come from real updates. Twenty short lessons follow the selected text position,
from the original tokens through embedding lookup, attention, normalisation,
predictions, loss and weight updates. Choose a lesson directly or replay the
explanations; replaying does not repeat the update. Token-labelled attention tables and connection diagrams show who
contributes to whom. Feed-forward nodes expose their recorded values; projection
tables show input × pre-update weight, products, bias and the saved result.
Choose **Set up starting weights**, then **Initialise**. The saved result comes
into view. Up to three models saved earlier are linked under **Continue a saved
model** (**Lesson run** lists them all), and the open model, the reading mode and
the followed position stay in the page address (`?mode=`, `?position=`), so a reload
or a shared link keeps them; switching mode computes nothing. Use **Begin with starting weights** before training to see an actual
saved weight and open its numerical table.
Every checkpoint opens in **Learn** and keeps all twenty lessons available.
**Run one update and capture** opens its matching recording when it finishes,
showing what the model practised, its guesses and an observed weight change.
The connection graph lives in **Learn → 10. Feed-forward networks** and
**Explore → GELU**. Its layout stays fixed during training; the selected saved
weights change, and a capture also supplies input-dependent values.
Use **Open captured lesson** to revisit an earlier capture without applying
another update. In Follow, select an embedding feature to read its actual table
cell and carry that column into the token-plus-position calculation.
For a new model on the built-in text, choose **Character** or **Whole-word**.
The comparison shows how words, spaces and punctuation occupy the model's
input positions.
[Tiny laboratory guide](docs/tiny-laboratory.md).

![Tiny Learn starts with an actual captured training window and its next token](docs/screenshots/tiny-learn.png)

![The network before training, with actual saved connections and coefficients](docs/screenshots/tiny-starting-network.png)

![Actual weights and captured learning in the Tiny laboratory](docs/screenshots/tiny-laboratory-light.png)

[Dark view](docs/screenshots/tiny-laboratory-dark.png).

![Actual attention connections and token-labelled percentages](docs/screenshots/tiny-attention.png)

[Feed-forward network with actual dimensions and selected values](docs/screenshots/tiny-feed-forward.png).

**Coding laboratory** lets you edit a real small PyTorch language model in
CodeMirror, set breakpoints, step Python and inspect actual tensor slices using
Python's debugger, directly on the main Coding laboratory page. Python runs on
the lab computer through a separately enabled local helper in a bounded, offline
container. The runner has its own key even when ordinary viewing needs no token;
LAN execution requires an exact address and admitted devices. The editable copy is separate from app code and saved
models. [Setup, limits and manual commands](docs/coding-laboratory.md).

Choose **Open the Python editor** to jump to the editable source without running
anything. The page also shows the bundled program’s actual character IDs and shifted
targets, before the editor. At a breakpoint, its weight arrays explain which
character each row belongs to and how to compare a weight before and after the
update. Edited programs retain the generic debugger; the original walkthrough
is labelled separately.

![Editing and stepping a real model in the coding laboratory](docs/screenshots/coding-lab-1440-light.png)

[Dark desktop](docs/screenshots/coding-lab-1440-dark.png) ·
[Narrow light](docs/screenshots/coding-lab-390-light.png) ·
[Narrow dark](docs/screenshots/coding-lab-390-dark.png).

**Embeddings** offers **Use my own documents**, **Train an embedding model from
scratch** and **Adapt a pretrained embedding model**, alongside the field-station
example. An encoder is an embedding model: it turns text into numbers for search,
rather than writing chat replies. Your own Markdown/text folder or supported
JSONL corpus can supply passages; training also needs eligible questions and
relevance grades. The example already includes those relationships. Opening it
prepares local data; it does not train a model.

For your own documents, Prepare explains the next step: import reviewed
question–passage grades tied to that saved corpus. Train leads with the selected
corpus and its eligible examples. A saved evaluation can carry its exact
question, passage and model step into Inspect; you choose when to calculate.
[From notes to an embedding training example](docs/embedding-lab.md#from-your-notes-to-an-embedding-training-example).

![Embedding preparation offers your own documents and both model-training paths alongside the optional example](docs/screenshots/embedding-entry-actions.png)

The **Knowledge-base lab** can compare saved word-search, scratch-encoder and
verified local MiniLM results on the same notes and question. Inspect the actual
encoder inputs, 32D or 384D vectors, scores, relevance judgements and separate
2D/3D PCA maps. Projection is an approximation; distances between maps from
different encoders are not comparable. No model or package downloads on page load.
Follow a selected passage from its search rank through your selection to its
numbered reference and recorded first-window fit. Each answer can open its own
exact saved model input without running again. The lab keeps plain search,
model-only generation and generation with retrieved text distinct, so you can
judge whether the answer-writing step helped.

![Plain search, actual model replies and each passage's route into the saved RAG input](docs/screenshots/rag-answer-input-path-light.png)

This screenshot uses a tiny three-update GPT. Search finds an answer at rank 1;
this attempt leaves that passage unselected and supplies rank 2 as reference
`[1]`. Both real replies are `::::`. Finding passages and supplying them does
not train the answer model to use them.
[Knowledge-base lab guide](docs/knowledge-base-lab.md). [Follow the Falcon question through Chat,
Knowledge and an offline tool example](docs/concepts/context.md#follow-one-question-through-saved-inputs).

In **Chat → Explore context**, inspect the selected reply's latest prediction.
The window distinguishes earlier tokens that no longer fit, tokens available to
the prediction and the new token it wrote. Open the full script, the actual token
IDs or the parts table in place. Reading this evidence does not generate another
reply or update the weights. [Try the context experiment](docs/concepts/context.md#try-it-in-the-lab).

![A real Chat context window with kept, dropped and newly written tokens](docs/screenshots/chat-context.png)

![Real 384-dimensional vectors projected into an inspectable 3D map](docs/screenshots/knowledge-minilm-3d-1440-dark.png)

[Narrow view](docs/screenshots/knowledge-minilm-3d-390-light.png).

**Knowledge-base lab → Change a note experiment** holds one answer model fixed
while you import an original note, inspect an unpublished edit against the old
search snapshot, publish a new snapshot and optionally leave the note out of a
later edition. Compare the actual source passages, model inputs and replies;
refreshing the notes does not train the model. Old evidence remains available.
[Changed-note guide](docs/changed-note-experiment.md).

![The same model reading stale and refreshed note editions](docs/screenshots/changed-note-1440-light.png)

[Narrow dark view](docs/screenshots/changed-note-390-dark.png).

**Knowledge-base lab → Try RAG patterns** opens a recorded public example
with actual word and vector ranks, reranking moves, selected context and
Qwen replies. Inspect what happened when the right note fell below the
two-passage answer limit. Select a passage in the diagram to follow its
position, read its exact text and see whether the model received it.
[Practical retrieval guide](docs/real-world/rag.md#follow-a-real-comparison-in-the-lab).

![A real supporting passage moves from first to third and is left out of the model input](docs/screenshots/rag-passage-paths-1440-dark.png)

[Narrow view](docs/screenshots/rag-passage-paths-390-light.png).

**Chat → Explain this reply → Play back this reply** follows the actual recorded
input, lookup, layer work, probabilities, draw and appended token. Playback does
not generate another answer. Exact retained IDs and server-decoded text stay
attached to the original reply; unavailable or unverified details are labelled.
[Reply playback guide](docs/follow-a-chat-decision.md).

Saved run comparisons link to each run's recorded sampling settings where
available. Historical sample text alone does not establish a controlled
before-and-after test. [Read the measurement boundaries](docs/read-training-measurements.md#read-saved-samples-beside-the-losses).

![Recorded next-token chances and interactive reply playback](docs/screenshots/reply-playback.png)

**Model microscope** retains the selected prompt and verified numerical evidence
when moving between its panels. Attention connections and tables share a selected
query and key; before, after and difference heatmaps share a selected cell. The
stage table connects each operation’s actual dimensions to its next consumer.
Expensive calculations still start only when requested.

## A first model in five minutes

If you already have a saved lab GPT, **Train → Fine-tune a saved model** starts
a separate child on new text while preserving the original weights and
dictionary. Preview actual coverage first, then compare the child's starting
and later saved states. [Guide and executable Terminal exercise](docs/fine-tune-your-model.md).
The separate **Fine-tune a chat model** lesson follows fixed authored Qwen examples
through answer targets, saved adapter updates and held-back replies.
[Read its measurement boundaries](docs/chat-model-fine-tuning.md).
Local GPT-2 fine-tuning is built and stays off until the owner activates it: earlier
versions of its code passed acceptance runs, the current one has not yet. Your own Qwen
chat examples train, compare and export only in a practice lab the owner switches on
([roadmap](#roadmap)).

1. Open **Datasets → New dataset**. Name it, choose the built-in sample and
   make the dataset. Wait for **Ready**, then read its training and validation
   split.
2. Open **Tokenisers → New tokeniser** and choose that dataset. Choose
   **Character** to reproduce the example below. Try **Byte-pair** to learn
   common subword tokens and follow the merge replay.
3. Open **Train**. Choose the dataset and tokeniser, select **Tiny** and
   **Start training**. The preset uses 500 updates. The time depends on the
   computer, tokeniser and settings. Before you start, **Learning-rate
   schedule, calculated from these settings** draws the rate each step will use.
4. In **Runs**, watch the loss on training batches and held-out text. Under
   the loss chart, **What this loss measures** puts the run's first losses
   beside ln V, the loss of an even guess over its vocabulary. Compare
   samples from two steps. Open a saved step in **Explore**, enter a prompt
   and choose a token.
5. Use **Walkthrough** to follow the calculation or **Step through** to
   generate a continuation. In **Chat**, turn on **Inspect reply tokens**,
   send a short message and read the candidates as the reply appears. Open
   **Generation speed** under the reply for the times the server recorded
   while writing it.

One Tiny run with character tokens on the sample generated this continuation:

```text
Cie enow sin a not enothere cintaid curt. If hous writh of hounde on waters.
```

It has familiar spacing and punctuation alongside invented words. Follow
the [walkthrough](docs/walkthrough.md) for the calculations behind those results.

## Learn by following the data

Start in **Learning path** if the terms are new. Each lesson has a visual sequence,
a short explanation and a link to try it. Open **Read the full lesson and try the
exercises** for the deeper explanation. The main screens follow this sequence:

```mermaid
flowchart LR
    accTitle: From example text to a model you can inspect
    accDescr: Collect text in Datasets, turn it into numbered tokens in Tokenisers, train a model, then open its saved results in Explore or Chat.
    D["Datasets: collect text"] --> T["Tokenisers: text into numbered tokens"]
    T --> L["Train: predict, check, adjust"]
    L --> R["Runs: measurements and saved models"]
    R --> E["Explore: follow a calculation"]
    R --> C["Chat: choose a token, append, repeat"]
```

| What you want to understand | Try this |
| --- | --- |
| What was actually saved? | Open a dataset's **View data** tab. Browse the training text and the held-back validation text. Choose **Show all saved text** to read both together for datasets up to 100,000 characters. |
| Why are tokens sometimes letters? | Start with **Learning path → Text and tokenisation → Run lesson**. Follow the real pair counts and joins, then compare `hello` and `heloo` with Character and Byte-pair. On a saved tokeniser, edit **Try it**. Character tokenisers use individual characters; byte-pair tokenisers can join frequent neighbouring tokens into longer ones. **View dataset as tokens** uses that tokeniser on a page of the saved text. |
| What does “parameters” mean? | Read the definition beside the count on **Train**, then follow **What are parameters?** to a diagram showing how adjustable numbers change a calculation. The guide links to actual saved weights. |
| What are layers, and what changes during training? | Open **Model microscope → Architecture** for a saved model. Follow its actual layers, open a component and inspect its named arrays. **Training data and targets** shows the real input/answer pairs. **Train** also has an illustrative preview before a model exists. |
| Does an answer depend on one place inside the model? | Open **Swap one activation** (under Look closer) for a saved GPT. Check a clean and a corrupted prompt, then **Patch every place**: each cell is the corrupted prompt run again with one vector copied in from the clean run, and shows how much of the clean answer came back. Section 8 makes a copying task to try it on; section 9 shows the lab's own runs. |
| Is training improving its predictions? | Open **Runs**, then choose an individual run. Its loss chart compares prediction penalties on practice text and held-back text. Read samples too; a lower loss does not establish factual accuracy. |
| What actually changes during training? | Open **Train → Short training experiment**. Keep a saved dataset and its tokeniser fixed while a real CPU model makes 24 updates. Compare its actual saved starting weights with steps 12 and 24: identical input IDs, changed next-token chances, one learned number, matched losses and recorded samples. |
| How did that reply happen? | In **Chat**, send a message and choose **Explain this reply**. **Inside this reply** follows the retained input, scores and choice. Move between tokens, then choose **Calculate this token’s path** to reconstruct its internal calculation from the saved weights. |
| Why does the same model answer differently? | In **Chat → Try a temperature experiment**, enter one message and choose **Run both replies**. The lab holds the saved model, message and seed fixed, then changes temperature. Compare the recorded first tokens and their own chances; **Explain this reply** opens the real decision inspector. |

### Follow each stage in the Model microscope

Open **Model microscope** beside Explore, or use a saved checkpoint's microscope
link in Runs. Choose the saved model you want to inspect, then select a stage in
**From text to updated weights**. Each stage explains what it does, why it matters,
its inputs and outputs, and what stays fixed or changes during training.

![The Model microscope showing an actual saved starting model and the embedding stage](docs/screenshots/model-microscope-dark.png)

The summary shows verified file sizes and parameter counts, with help beside each
term. Choose a second saved step to compare its build and file details. Training
can change the numbers while their count stays the same. Open the phase disclosure
for before-training, training and inference explanations, or the raw manifest for
the exact server response. **Source and terminal guide** links to the Python code
and runnable training instructions. [Light-theme view](docs/screenshots/model-microscope-light.png).

This authored CPU run has an actual starting checkpoint at step 0, a weights-only
snapshot at step 2 and a final full checkpoint at step 3. The screenshot compares
0 and 3. The workspace's summary describes those saved files; use its separately
labelled Explore links to follow a prompt's calculation through the model.

### Follow the same next tokens through a run's saves

Open a run's **Timeline** in **Runs** and choose **Follow the next-token chances**.
The panel takes the five likeliest next tokens after the attention prompt at the
last saved step, then reads those same tokens' chances at every saved step. Move the
step control to see the table for that step; its last row is every other token's share.

![The run timeline's step control at step 30 of 0 to 60, with the five tokens likeliest at step 60 and their chances at every saved step](docs/screenshots/timeline-chances-1440-light.png)

The picture comes from an authored CPU run with a Character tokeniser, saved at
steps 0, 15, 30, 45 and 60. [Dark view](docs/screenshots/timeline-chances-1440-dark.png) ·
[Narrow view of the panel](docs/screenshots/timeline-chances-390-light.png).

### Follow your text into the training questions

In **Model microscope → Training data and targets**, choose a readable text
example, a verified saved token-stream window or the next batch from an eligible
full save. Coloured input and target rows show the one-token shift. Move between
positions to see which earlier tokens are visible and which next token supplies
the expected answer. The source text itself supplies these answers.

![Actual training input and target rows, with the visible prefix and expected next token highlighted](docs/screenshots/training-targets-dark.png)

This authored Character-tokeniser run has a saved batch of six rows by 32 input
positions. The inspector displays four rows by 24 positions at once. At the
selected third position, the visible tokens are `d`, `s` and a space; the next
token in this real stream is `f`, ID 22. Windows can start partway through a word.
The view describes the actual causal-mask setting and provides exact ID tables.
It reproduces an input from saved state without updating the model.

The evidence labels distinguish a newly encoded excerpt from actual saved IDs
and from a reproduced next batch. Missing historical inputs remain unavailable.
Read [where the answers come from](docs/concepts/one-training-step.md#where-the-expected-next-token-comes-from)
or run [the training-input terminal lesson](docs/inspect-training-inputs.md).
[Light-theme view](docs/screenshots/training-targets-light.png).

### Follow one real weight update

In **Model microscope → Training debugger**, choose a supported full CPU save
and **Capture next update**. Follow nine stages: the actual next input/target
batch, embedding lookup, transformer, prediction, loss, gradients, AdamW,
changed weights and a separate evaluation on the same input.

![Actual saved weights, weights after one isolated update and their signed differences](docs/screenshots/training-debugger-light.png)

These four cells changed during one real captured update. The before/after
maps share a scale; the difference map uses the smaller range of their changes.
Other stages show probability bars and embedding, attention, loss and gradient
maps. Expand the numerical tables and source details to inspect the exact
values, shapes, learning rate and optimiser state.

Previous, Next and Replay read the recording; they perform no further model
updates. A new capture explicitly starts another isolated experiment and leaves
the saved run unchanged. Training dropout and the final evaluation are labelled
separately, so their difference is not presented as learning alone.

[Run the capture from a terminal and inspect its recording offline](docs/inspect-training-update.md).
The guide explains the first update, each stage's purpose and supported saves.
[Dark-theme desktop view](docs/screenshots/training-debugger-dark.png) · [Narrow dark](docs/screenshots/training-debugger-dark-390.png) · [Narrow light](docs/screenshots/training-debugger-light-390.png).

### Follow a prompt through an actual model

In **Model microscope → Prompt inspector**, enter text and choose **Follow the
input**. The token strip connects the text to its exact IDs. Predictions show
raw scores and full-vocabulary probabilities; Attention shows a selected head's
matrix and token connections; Activations follows a selected position through
the real layers. Use the same input at step0 and a later save to inspect what
training actually changed.

![Actual next-token probabilities at an initial and later saved model](docs/screenshots/prompt-predictions-1440-dark.png)

![One real attention head shown as a matrix and weighted token connections](docs/screenshots/prompt-attention-1440-dark.png)

![The selected token's temporary representations inside the saved model](docs/screenshots/prompt-activations-1440-dark.png)

[Narrow prediction view](docs/screenshots/prompt-predictions-390-light.png) ·
[Narrow attention view](docs/screenshots/prompt-attention-390-light.png) ·
[Narrow activation view](docs/screenshots/prompt-activations-390-light.png).
These images use an authored small CPU model and actual selected input; the
later state is a real snapshot, not an interpolated animation.

Generation is a separate explicit action. Its recorded choices retain the
input window, base chances and sampling settings. An input-dependent activation
is temporary; the saved weight that helped calculate it stays unchanged during
this inspection. Attention alone is not an explanation of reasoning.

[Follow the diagrams and run the same prediction from a terminal](docs/follow-a-prediction.md).
The second programme recalculates softmax and checks causal rows from exported
numbers after the server stops.

To follow an existing Chat answer, select a token under **Explain this reply**
and choose **Open this token in Explore**. Its original message, exact formatted
prompt and complete reply stay visible. A deliberate calculation uses the saved
revision and retained input IDs; it does not generate a replacement answer.
Continue writing through a separately labelled action, or open deeper microscope
views. Return to the same historical conversation without generating again.

The bounded receipt stays in this tab for 15 minutes. **Save reply as JSON** keeps
an explicit portable copy; **Open a saved reply file** reads it locally. Imported
claims are labelled, and a new model calculation requires current access and the
matching saved model. **Measure native inference for new replies**, turned on before
sending, records CPU phase timings,
cache status and sampled server-process memory. These process measurements can
include concurrent work; they are not exclusive per-answer CPU or GPU readings.
[Follow an actual Chat decision, including a Terminal exercise](docs/follow-a-chat-decision.md).

![The original reply preserved alongside its explanation in Explore](docs/screenshots/chat-reply-explore-1440-dark.png)

![Optional native CPU and sampled process memory measurements](docs/screenshots/chat-native-measurements-1440-dark.png)

[Reopening a saved reply at 390 px](docs/screenshots/chat-reply-import-390-light.png).

![One recorded Chat decision: the retained input, saved model, chances and chosen token](docs/screenshots/chat-origin-1440-dark.png)

[Light desktop view](docs/screenshots/chat-origin-1440-light.png) ·
[Narrow dark view](docs/screenshots/chat-origin-390-dark.png) ·
[Narrow light view](docs/screenshots/chat-origin-390-light.png).
These captures use an authored practice model at its initial save. The selected
token is the second one actually generated; it was not added to that decision's
input. The recorded choice and a later inspection remain separate evidence.

### Read measurements around a saved model

**Model microscope → Training measurements** places selected-save markers on
the existing loss, learning-rate, gradient, speed and resource charts. It names
which readings came from the practice batch, a separate evaluation or a hardware
sample. Missing historical measurements remain unavailable.

![Training measurements at actual saved steps, with chart markers and separate evidence scopes](docs/screenshots/training-measurements-1440-dark.png)

[Light desktop view](docs/screenshots/training-measurements-1440-light.png) ·
[Narrow dark view](docs/screenshots/training-measurements-390-dark.png) ·
[Narrow light view](docs/screenshots/training-measurements-390-light.png).

For a new supported CPU GPT run, **Measure weight updates** records the actual
before/after distance across unique parameters. This optional setting is off
by default and its extra tensor memory appears in the training estimate. A
large update is movement, not proof of improvement. Compare actual prediction
and held-back loss measurements to assess the result.

[Read the measurement scopes and train a small instrumented run by hand](docs/read-training-measurements.md).
The guide explains the computer work, extra memory, perplexity and live timing
estimate, with raw recorded fields and an offline calculation.

### Replay actual saved training states

The Model microscope's **Previous**, **Next**, slider and **Play** share one
selected save across its views. The slider moves through existing files and
names their actual training steps; missing intermediate weights stay missing.
A save the run recorded whose file has since gone (snapshots deleted, files removed
by a saved-file limit or by hand) is labelled as no longer among the run's saves, on
the slider, the run's timeline and its checkpoint list; the label cannot say whether
it was removed on purpose. Archived runs show no such labels.
The comparison save remains a separate reference. Playback waits for the
visible view's verified values before advancing.

![Keyboard-accessible saved-step playback showing actual saved step 2](docs/screenshots/saved-playback-1440-dark.png)

A followed prompt can be recalculated using the same retained IDs at each saved
state, without generating another reply or updating weights. Embedding maps keep
their chosen reference and analysed saves. Stopping, expiry or a changed file
ends playback. When the lab's two-minute copy of an analysis expires, a map read from
public saves stays drawn in 2D with a line saying what needs calculating again; a
private model's map is dropped. The [saved-model playback guide](docs/replay-saved-models.md)
explains the gaps, initial state and exact-file checks, and includes a Terminal
exercise that reads actual embedding coordinates at steps 0, 12 and 24.

<details>
<summary>Saved-step controls in light theme and at narrow width</summary>

![Saved-step playback in light theme](docs/screenshots/saved-playback-1440-light.png)
![Saved-step playback at 390 px in light theme](docs/screenshots/saved-playback-390-light.png)
![Saved-step playback at 390 px in dark theme](docs/screenshots/saved-playback-390-dark.png)

</details>

### Watch embedding rows change between real saves

**Model microscope → Embedding maps** projects the selected saves' actual token
embedding tables into two or three dimensions. Rotate, pan, zoom, search for a
token or highlight groups. Open a point's original vector and full-dimensional
cosine neighbours, then follow its link to the same row in Saved tensors.

![Actual initial and final token embeddings from a three-update practice run, using shared 3D projection directions](docs/screenshots/embedding-map-3d-1440-dark.png)

This authored run has 32 vocabulary entries and 32 numbers per embedding row.
It saved initial step 0, snapshot 2 and final step 3. Playback selects those
real frames. One reference mean and set of PCA directions keep the axes stable;
the graph does not invent the missing frame at step 1. The shown spread fraction
describes the projection, not accuracy or how much the model understands.

[Follow the lookup → vector → point diagrams and reproduce the coordinates from a terminal](docs/inspect-embedding-movement.md).
The second programme works from exported numbers with the lab stopped.
[2D light desktop](docs/screenshots/embedding-map-2d-1440-light.png) · [3D narrow dark](docs/screenshots/embedding-map-3d-390-dark.png) · [2D narrow light](docs/screenshots/embedding-map-2d-390-light.png).

### Open the actual model structure

**Model microscope → Architecture** draws the selected saved model's components
and connections. Choose 2D or rotate the 3D map, then open a component to see its
purpose, input and output sizes, and weight arrays. The boxes use diagram
coordinates. The component list provides the same access by keyboard.

![A real saved model with two transformer layers, two heads per layer and its verified parameter counts](docs/screenshots/model-architecture-dark.png)

This authored model has two layers, two heads per layer, 64 values per token
representation and 106,240 unique parameters. Its parameter arrays occupy
424,960 bytes; running or training it needs additional memory. Help beside those
figures explains the difference. Shared arrays count once. Other saved builds
show their own layer count and switches, including stored arrays that are unused
when a branch is disabled.

Choose an operation, a token occurrence and an output coordinate, then select
**Calculate this cell**. The receipt shows the model's observed FP32 value and
the reconstruction from its actual operands. It accounts for unshown terms and
links to the matching saved weight coordinate. Dropout passes through during
this evaluation. A recorded Chat reply keeps its original sampled choice.

[3D architecture with layer 2 selected](docs/screenshots/model-architecture-spatial.png) ·
[A query projection for “Three red boats turn slowly.” with measured operands](docs/screenshots/model-architecture-operation.png).

Follow [the architecture and numerical inspection guide](docs/inspect-model-numbers.md#start-with-the-architecture-map)
for definitions and a terminal command that prints the same saved build and
array catalogue. [Light-theme view](docs/screenshots/model-architecture-light.png).

### Inspect the numbers inside a model

In **Model microscope → Saved tensors**, choose a named parameter array and a
window of rows and columns. Move through its cells with the arrow keys to read
exact values. Select two saved steps for matching A and B grids, their difference,
and a distribution of each complete selected tensor. Help explains the shape,
colour scale, statistics and shared weights.

![Actual token embedding cells before training and after three updates, with differences and full-table distributions](docs/screenshots/saved-tensors-dark.png)

In this authored CPU example, the grids show 64 cells from the token embedding
table at steps 0 and 3. Each histogram summarises all 1,056 numbers in that table.
The difference is B minus A across those three updates. Blue and red describe
numerical sign and magnitude.

A full checkpoint can also expose verified AdamW moment arrays and their counters;
the starting checkpoint may have no moment history yet. Export a selected window
as JSON, CSV or a NumPy archive with its source coordinates and revision. Follow
[the terminal inspection guide](docs/inspect-model-numbers.md) to read actual
saved values yourself and open an exported array after stopping the practice
server. [Light-theme view](docs/screenshots/saved-tensors-light.png).

### Compare what two saved models predict

Choose two runs in **Runs → Compare selected** and verify their actual saved
steps. Read the same written prompt through each model and see its actual
tokens and next-token chances. A common chart needs the same frozen vocabulary
and retained occurrence. Independently trained arrays have their own feature
coordinates, so their values and distributions stay separately labelled.
A decoder predicts the next token. A retrieval encoder ranks passages for a question.

**Check the same held-back targets** compares two saved causal GPTs on verified
validation tokens and identical preceding IDs. The target table shows the
actual next token and each model’s penalty in nats. Check the source and context
before deciding what the result supports. [Run the same matched score from a terminal](docs/manual-training-requests.md#5-score-both-saves-on-the-same-held-back-targets).

[Actual held-back comparison with the shared context and exact loss table](docs/screenshots/matched-held-back-comparison.png).

### See a model before it has learned

New GPT runs have **Save starting weights** checked on Train. Open the run's
**Checkpoints** table and choose **step 0** to see the actual model before its
first update, then compare a later saved step. The tokeniser already knows its
tokens and IDs; the model's adjustable numbers have not yet practised predicting
the next token. [Follow initialisation and the first update](docs/concepts/one-training-step.md#before-training-an-existing-model-with-no-practice-yet).

![An ordinary run with actual starting weights at step 0 and later saves at steps 2 and 3](docs/screenshots/starting-checkpoint.png)

This authored three-update CPU run saved real files at 0, 2 and 3. Its blank
loss cells mean no evaluation was recorded at those saved steps. Saving weights
does not itself measure loss. Older runs without a saved zero keep their real history;
the lab does not invent a missing starting checkpoint.

### Prepare the evidence for search

Open **Embeddings → Open the field-station example**. A corpus is the collection
being searched; a passage is one extract from it. Try `BRINE-410`, inspect its
two matching passages and follow their highlights back to the original text.
Then try a question without the code to see the limitation of exact lookup.
[See the three preparation stages](docs/screenshots/embedding-corpus-prepare.png).

```mermaid
flowchart LR
    accTitle: From a source document to a testable search question
    accDescr: Preserve the original document, extract passages with source locations, record questions and grade useful answers. The saved collection is the input to later search experiments.
    D["Document: original text"] --> P["Passage: selected words"]
    P --> L["Source locations: check the extraction"]
    Q["Question: what do you need?"] --> G["Grades: which passages help?"]
    P --> G
    G --> S["Save the collection and judgements"]
```

![An exact code finds two passages, with the selected passage highlighted in its original source](docs/screenshots/embedding-corpus-source.png)

A question can have several useful answers. An ungraded passage means its
usefulness is unknown. The colours label recorded grades, not model predictions.

![Two direct answers, a related equipment passage and an unrelated alternative, each with its recorded grade](docs/screenshots/embedding-corpus-grades.png)

These screenshots use the authored field-station example. Its invented device
codes make the distinctions easy to inspect. Read [the corpus lesson](docs/embedding-lab.md) for
why those distinctions matter, family splits, changed boundaries and repeating
the preparation outside the browser. Next, choose **Train an embedding model from scratch**
to follow a technician who needs to find the pump priming instructions.

### Follow a search model from text to a ranked passage

In **Train**, choose **Embedding model from scratch** and a prepared corpus. The
form shows which questions have usable answers and reviewed alternatives.
Start a run, then open embedding inspection at a saved update. Step 0 holds its
actual starting weights; later updates hold the weights after training.

```mermaid
flowchart LR
    accTitle: From a question's characters to a passage score
    accDescr: The saved encoder reads numbered tokens, calculates a row of values for each position, averages the real rows and normalises the result. It compares that vector with a passage vector calculated using the same saved weights.
    T["Text → numbered tokens"] --> H["One layer → a row per position"]
    H --> M["Average real rows; leave padding out"]
    M --> V["Normalise → one vector"]
    V --> C["Compare with the passage's vector"]
```

Choose a token to inspect its attention weights. Choose a coordinate to follow
the actual row values through their sum, average and normalisation. Adding
padding repeats the calculation and reports the measured difference.

![Actual token rows, attention, masked averaging and vector comparison from saved starting weights](docs/screenshots/encoder-inspect.png)

Open **Replay the next update**, then select **Replay a second copy at another
temperature** to compare two practice updates from the same saved state.
Replay leaves the saved checkpoint and the run untouched. The inspector shows
the allowed passages, known-answer chances, loss, gradient and one weight change.

In **Evaluate**, compare the starting model with a later saved model on the
same question and passage inventory. Read each candidate’s grade, score and
rank at both saved steps, then open the source passage. Follow the link to
**Knowledge** to pin the later encoder and search notes with it.

![A held-back question with passage grades, paired ranks and cosine scores at updates 0 and 24, and a link to reuse the encoder in Knowledge](docs/screenshots/encoder-ranking.png)

Read [the encoder lesson](docs/embedding-training.md) for the reason behind each
calculation, worked diagrams and complete terminal and NumPy walkthroughs.
The [pretrained encoder chapter](docs/pretrained-encoders.md) explains how this
differs from starting with an existing model.

### Adapt an existing search encoder

On **Train**, choose **MiniLM encoder**. Verify the pinned local model, choose
a saved question-and-passage bundle, and check which examples fit before
starting. This uses a separate Python environment on the CPU. Opening the page
does not download packages or model files.

Training adjusts MiniLM's existing weights. It still turns text into a search
vector; it does not write a chat reply. Each full checkpoint keeps the weights,
optimiser, random states and frozen input evidence needed to continue. Starting
weights are saved at step zero. **Inspect** follows actual WordPiece tokens,
attention and layer values into the passage vector. **Evaluate** compares the
same judged passages against step zero and lets you read the source text beside
its rank. A changed score does not by itself establish better search.

**Save FP32 inference export** writes a separate local copy of the tuned model
and its file identities. Keep the full checkpoint if you want to continue
training. **Check the exported encoder in the worker** writes two ONNX graphs
and measures them using a private offline copy of the unchanged Outpost worker.
The fixed checks show the file sizes, vector agreement and score changes on the
same saved question. An export can pass the numeric checks and still change the
order of close passages. Read the [adaptation and export guide](docs/embedding-training.md#check-the-exported-encoder-in-the-worker)
and [offline setup and terminal commands](examples/embeddings/minilm/README.md#export-to-onnx-and-check-the-unchanged-worker).

![MiniLM's inspection guide connects WordPiece tokens, six layers, averaging and search, explaining why each stage exists](docs/screenshots/minilm-search-vector.png)

### Follow a measured search result

In **Embeddings → Evaluate**, choose **Open recorded example** to inspect a
public development comparison without installing the optional model tools.
Choose a question, follow its search diagram, then open the ranked passages
and their recorded relevance grades. The table explains which questions count
towards each result and which passages have not been judged.

![A recorded question followed through matching, rank, relevance grade and the measured result](docs/screenshots/retrieval-development-flow.png)

The example separates full-vector encoder comparisons from the unchanged
Outpost hybrid search route. Its two hybrid arms use different thresholds;
their results compare those complete search policies. They do not prove that
one encoder alone is better. [Read the measurement and repeat it locally](docs/embedding-training.md).

### Compare search and answers from the same notes

Open **Knowledge-base lab**. Prepare a snapshot of a ready dataset, find
passages with word search or a saved scratch encoder, and review the passages
before asking a model. Search only shows the ranked source text. Compare an
answer using the question alone with an answer using the same question and
the selected passages. Read the exact model input and check whether the
answer follows from its citations. The input table shows where each segment
came from, why it is included and how many tokens overlap it in the full input
and first model window. The model reads the selected passages without training
on them. [Review the exact model input](docs/knowledge-base-lab.md#build-model-input).

**Preview model input** checks what fits. With a saved native GPT, when the
default Context policy, **Keep input through output**, cannot fit the question or
the passages, the lab keeps the newest tokens instead and says so before Preview and
in the reviewed input; a policy you choose yourself is refused when it cannot fit.
**Compare answers** becomes available
after the current input has been checked. Use it to start generation and save
the private attempt.

![The checked input and next Compare answers action in the narrow Knowledge view](docs/screenshots/knowledge-preview-next-action.png)

The lesson uses a saved native GPT or an explicitly connected installed
local Ollama model. An updated import gives the model new evidence without
training again. The [Falcon notes exercise](docs/knowledge-base-lab.md#try-the-falcon-notes)
keeps both snapshots and compares the results without rewriting their
history. [Run the same steps from Terminal](docs/knowledge-base-lab.md#run-the-lesson-from-terminal).

The lab keeps the search model and answer model separate. The scratch encoder
turns short passages and the question into vectors for comparison. The answer
model reads the selected passages as text. **RAG does not update either model’s
weights.** Word search is also a valid retrieval method; use it when it finds
what you need.

```mermaid
flowchart LR
    Notes["Your imported notes"] --> Chunks["Saved passages"]
    Question["Your question"] --> Search["Word or vector search"]
    Chunks --> Search
    Search --> Read["Search only: read the passages"]
    Search --> Input["Question + selected passages"]
    Input --> Model["Answer model: unchanged weights"]
    Model --> Answer["Original answer + source checks"]
```

![Search-only passages, the original model-only answer and the answer with supplied passages, side by side](docs/screenshots/knowledge-answers-1440-dark.png)

This screenshot uses real output from a tiny GPT after just three training
steps. Its punctuation is not a useful answer: **adding passages does not
teach an untrained model to follow instructions**. The search result still
contains the answer for you to read. Try the same question with an installed
local instruction model, then compare its answer with the actual source.
[Light-theme answer comparison](docs/screenshots/knowledge-answers-1440-light.png).

<details>
<summary>See exactly which input fits inside the model</summary>

![The assembled passages, crossed-out omitted prefix, actual decoded first window and passage visibility table](docs/screenshots/knowledge-input-window-1440-dark.png)

This real 256-token model receives only the final 256 of the assembled 333
input tokens in the optional rolling-window experiment. The original text
stays visible, but 77 leading tokens are outside its first window. Unknown
characters are shown as the saved tokeniser represents them. Strict mode
instead reserves room for output and leaves out whole passages that do not fit.
[Light-theme input inspection](docs/screenshots/knowledge-input-window-1440-light.png).

</details>

![Actual saved passage vectors and the question projected onto two dimensions, with matching numerical coordinates and search scores](docs/screenshots/knowledge-vector-map-1440-dark.png)

Select a point to follow its passage into the score table and inspect all 32
vector coordinates. The diamond represents the question. The map uses PCA to
show two directions of variation; **search ranks use the full vectors**, and
closeness on this map can be misleading. A cosine score is not a percentage
chance that a passage or answer is correct. These are measured vectors from a
small scratch encoder, not invented topic clusters.

[Light-theme vector map](docs/screenshots/knowledge-vector-map-1440-light.png).
Screenshots use authored test notes and a real saved encoder; the app header is
hidden in these component captures so it does not cover the chart.

The lab uses manual imports and supports word search, a saved scratch encoder,
or the verified local MiniLM reader. Compare their actual rankings on the same
notes and question. MiniLM's 384-dimensional vectors also have an interactive
3D projection, with the original vectors and score calculations available.
Each projection describes its own encoder space; coordinates from different
encoders are not directly comparable.
See the [release handoff](docs/superpowers/handoff/2026-12-01-knowledge-base/RESUME.md)
for verification and deployment status.

### Where does a token come from?

In **Learning path → Text and tokenisation**, run the small example and choose a
bar in **Count pairs**. Its matching letters light up in the practice text.
Step through the real joins: a connection diagram shows which tokens became one,
and two charts show the text getting fewer tokens while the vocabulary gains entries.

![Recorded pair counts linked to exact practice text, with a join diagram and fitting charts](docs/screenshots/tokeniser-pair-counts.png)

In **Vocabulary**, choose a finished token. Follow its tree back to the original
bytes, or select a Character entry to highlight every occurrence in the source.
Then try `hello heloo` in **Encode**. The new text supplies the letters; the fitted
rules decide how to group them. Changing that input leaves the rules unchanged.

![The hello token traced through its actual joins to bytes and highlighted source text](docs/screenshots/tokeniser-source-ancestry.png)

On a dataset, choose **Read the saved text** to open the text that was actually
saved. In **Pipeline**, choose a cleaning bar to see that rule’s recorded
before-and-after or removed passage beside its counts.

![A selected cleaning rule, its recorded counts and the actual discarded text](docs/screenshots/dataset-selected-cleaning.png)

On a saved tokeniser, choose **View dataset as tokens**, select a document
excerpt and choose **Tokenise this excerpt**. Selecting a token highlights the
matching source text and shows its saved rule. Follow either smaller token or
find exact text matches in the current training split. **Use this excerpt in
Try it** lets you change the spelling while keeping the vocabulary fixed.
[See the saved-source inspector](docs/screenshots/tokeniser-saved-source.png).

A token ID labels a vocabulary entry, not a document location. New tokenisers
record the scope and fingerprint of the text used to fit their vocabulary.
**Verify fitting text** checks the relevant current text against that record;
opening the viewer alone does not establish a match. Older tokenisers may have
no fitting record. The [tokens guide](docs/concepts/tokens.md)
connects source preparation, fitting, new-input encoding and the matching
tokeniser a saved model needs.

The saved vocabulary also has a token-length chart. Select a length to filter
entries, then choose an ID to inspect the actual saved join and its operands.
The chart counts vocabulary entries; a recorded pair count describes the
merge when it was learned, not its frequency in today's dataset.

![Actual saved vocabulary entries grouped by byte length, with a visual path from starting bytes through learned rules](docs/screenshots/vocabulary-overview.png)

### Compare the same text with two tokenisers

Open **Tokenisers → Compare saved tokenisers**, choose two ready entries and
submit one text. Select a token to see its exact input bytes. Underlines mark
overlapping tokens in the other tokeniser, and a table names their saved
vocabularies, IDs and byte spans. Try adding one space, then compare the cuts
again with the same saved rules.

![The same submitted bytes shown as one Character token and four Byte-pair tokens, with exact spans](docs/screenshots/same-source-bytes.png)

In this authored example the smiley occupies bytes 8 to 12, with the end
excluded. Character uses its unknown ID 0. Byte-pair keeps those four bytes in
four tokens, so it can reconstruct the smiley. The example compares how each
saved vocabulary represents the same text.

[Compare saved tokenisers from a terminal](docs/compare-tokenisers.md), including
fitting a BPE tokeniser in a separate practice lab. [Another authored example in
light](docs/screenshots/tokeniser-comparison-light.png) and
[dark](docs/screenshots/tokeniser-comparison-dark.png).

In a saved tokeniser, choose **Verify fitting text** to check the current training
text against the recorded fitting input. Older tokenisers can show that this
evidence was unrecorded. [Read what each tokeniser fits](docs/concepts/tokens.md).

### Count the tokens actually saved for training

**Model microscope → Token frequencies** counts the IDs in the run's verified
training or validation stream. The bars show common and rare tokens; the
searchable table includes every frozen vocabulary entry, including zero counts.
Selecting a token reveals its exact ID and bytes.

![Actual BPE occurrence counts from an authored run's saved training input](docs/screenshots/token-frequencies-1440-dark.png)

This example contains 1,423 saved IDs and 270 vocabulary entries. ID 257,
the token consisting of a space followed by `ab`, appears 1,336 times.
The two top charts label their separate scales. The lower chart counts how many
vocabulary entries fall in each occurrence band; it is a different quantity.
These are counts in one stored split, not probabilities for the next output or
the number of times training sampled each position.

[Follow the text → IDs → counts diagram and run the same count from a terminal](docs/count-saved-tokens.md).
It explains why tokeniser fitting, vocabulary size and training exposure differ.
[Light desktop](docs/screenshots/token-frequencies-1440-light.png) · [Narrow dark](docs/screenshots/token-frequencies-390-dark.png) · [Narrow light](docs/screenshots/token-frequencies-390-light.png).

### Understand preparation and memory

In a dataset's **View data**, the split selector explains practice text and
held-back validation text. The nearby help opens deeper examples without
changing the selected data. **Pipeline** explains what extraction, cleaning,
splitting and saving do and why, using the dataset's recorded history. An
import that kept an earlier split is described differently from fresh text.

![Dataset split help beside the saved text viewer](docs/screenshots/dataset-split-help.png)

Open **Build report** to see what the latest preparation attempt used.
It separates elapsed time, observed CPU time, sampled worker memory and saved
record bytes. The report also shows what cleaning kept or skipped. Older
datasets cannot supply those past measurements. [Read the build report and its saved values](docs/data-pipeline.md#build-report).

![A saved build report for authored station notes with preparation stages, CPU and worker-memory observations, and saved record sizes](docs/screenshots/dataset-build-report.png)

In **Train**, follow the configured practice batch from token IDs through rows
of features to next-token scores. Change the context length to see how many
positions the model will read. **Start training** creates a run and opens its
progress in Runs. [See the practice batch diagram](docs/screenshots/train-practice-batch.png).

Each control explains what it changes and why you might change it. Numeric
controls describe higher and lower values; model switches explain keeping and
removing a part. Seeds and source choices use meaningful alternatives instead
of suggesting that a larger number is always better.

![Width explains what the numbers mean, higher and lower trade-offs, and deeper technical detail](docs/screenshots/train-width-guidance.png)

**Train → Before you start training → Memory to run after training** shows
the accounted model-array subtotal before you start: saved weights plus the
reported inference cache where available. The card states which extra working
memory is outside that subtotal. **Memory and saved files** separates training
arrays, runtime arrays and disk files. These figures are scoped payloads, not a
promise that the whole process will fit. Expand the explanation for exact bytes.

![The accounted memory for running a configured model, with extra process memory explicitly outside the subtotal](docs/screenshots/train-runtime-memory.png)

[See the expanded memory breakdown](docs/screenshots/train-memory-expanded.png).

**Training data loading → Read token windows from disk** uses the existing
read-only memory-mapped token files. It avoids eagerly loading the whole split;
recent file pages and the model's calculations still need memory. It does not
offload weights or optimiser state to disk.

### Watch training change a model

In **Runs**, select a loss point and open the layer measurements for that exact
step. At a step without a recorded evaluation, the layer readings show what is
unavailable. [Select a recorded loss](docs/screenshots/matching-loss-step.png) ·
[Read the matching layer measurements](docs/screenshots/matching-layer-step.png).

The **Short training experiment** saves the actual starting model before any
update, then saves steps 12 and 24. Compare the same prompt on two of those
saved states. The aligned bars show how its next-token probabilities changed;
the weight view follows one adjustable number. The tokeniser's tokens and IDs
stay fixed throughout the run.
[See the setup and its visual stages](docs/screenshots/training-setup.png).

```mermaid
flowchart LR
    accTitle: Follow a real model through a short training experiment
    accDescr: Keep the dataset and tokeniser fixed, save the initial model, practise on training text and save later models. Compare the same input and measured text at the selected steps.
    D["Saved text + fixed tokeniser"] --> A["Step 0: starting weights"]
    A --> U["24 updates: predict, check, adjust"]
    U --> B["Saved steps 12 and 24"]
    A --> C["Same prompt and measured text"]
    B --> C
    C --> R["Compare odds, weights, losses and samples"]
```

Loss measures the probability assigned to the actual next tokens. It is not
percent accuracy. A short run can keep the same favourite token, produce
unreadable text or increase validation loss; the lesson displays those actual
results. Read [one training step](docs/concepts/one-training-step.md) for why
each stage exists and how to repeat the experiment with standard tools.

New full checkpoints from ordinary GPT runs record the CPU dropout state when
dropout is active. **Continue** can restore that stream on a compatible CPU
runtime. [Follow a training update from a saved checkpoint](docs/inspect-training-update.md).

![The same real input compared at steps 0 and 24, with aligned next-token chances, an actual changed weight, measured losses and saved samples](docs/screenshots/training-comparison.png)

This recorded lesson uses a small authored river notebook and a Character
tokeniser. Its values belong to that run; your text can produce different
results. [View the comparison in the light theme](docs/screenshots/training-comparison-light.png).

### Read how a count becomes a chance

In **N-gram**, enter the beginning of some text and choose **Inspect counts**.
Select a returned bar to follow the saved history, count and added share into
its exact calculation. Try another bar to compare two tokens on the same row.
Change the prompt ending to look up a different history.
[Work through the counting lesson](docs/concepts/ngram-baseline.md).

![The real count for a selected N-gram token becomes a chance in three stages](docs/screenshots/ngram-count-teaching.png)

### Compare two ways to choose the next token

Chat’s temperature experiment sends two fresh requests with the same saved
checkpoint and message. One picks the highest score; the other draws from the
adjusted chances. It checks the recorded model identity and retained input before
calling the first decisions comparable. Later tokens can diverge because each
reply then reads its own earlier choices. Matching replies are also a valid result.

![Two real replies from the same saved model and message, with their first-choice probabilities](docs/screenshots/chat-temperature.png)

The experiment keeps its results in the current page and has a separate short
reply budget. Ordinary Chat retains its own settings. Read the
[Chat guide](docs/chat-and-generation.md#try-a-temperature-experiment) for the
steps and how to interpret a stopped, failed or incomplete comparison.

Each visual learning stage includes a short **Why?** explanation of its purpose.
The desktop layout keeps the first action near the process diagram. Full explanations,
worked examples and colour-highlighted Python are available in labelled expandable
sections. Diagrams use text labels as well as colour; their controls work by keyboard.
Guides retain the longer lessons and links to standard tools for working outside the lab.

Chat distinguishes evidence **recorded while generating** from calculations
**reconstructed afterwards**. The recorded choice includes its generation settings;
internal reconstruction checks that the saved weights and vocabulary still match.
Rounding can differ when replaying a cached calculation. Older replies or other model
types may lack this evidence, and the screen says so. These are calculations, not a
record of thoughts. [Chat and generation](docs/chat-and-generation.md) explains the
context window, sampling and stopping behaviour.

## Training on Outpost's guides

For another small local corpus, use [Outpost’s documentation](https://github.com/tyleruk2000/outpost).
If you want to download a copy, run this from the folder above this repository:

```sh
git clone https://github.com/tyleruk2000/outpost.git
```

In **Datasets → New dataset → Folder**, choose `../outpost/docs` if Outpost is
next to the lab. The path must be available to the server. An earlier run
trained the **Small** preset for 600 steps on about 1.1 MB of Outpost Markdown
with a character tokeniser. Validation loss moved from about 5.2 to about
2.3 nats per character token. The samples picked up Markdown headings and
fragments of words. Evaluate actual answers separately if the goal is a
document assistant.

To use other data, add a local folder, upload a file, paste text or explicitly
choose a remote source. The [data pipeline guide](docs/data-pipeline.md) explains
linked and copied text, supported file formats, Hub datasets, cleaning, search
and portable dataset export.

## The screens

| Screen | What you can do there |
| --- | --- |
| [Start here](http://127.0.0.1:8321/start) | Opens by itself while the lab holds no dataset and no run. Its one button, Take the guided course, opens the first lesson of "How a language model writes"; after that a strip at the top of each screen names the course you are in, says which of its lessons you are on and links back to it, until you hide it. The menu groups the screens under Start, Make a model, Look closer, Build with models, Practise and reference, and Lab, and folds behind a Menu button on a phone. |
| [Courses](http://127.0.0.1:8321/courses) | Three courses of short lessons on the lab's real screens: "How a language model writes", "How a model learns" and "From model to assistant". One idea per step, an exercise with feedback that says why on most steps (choose one or several, put in order, fill a number or word, predict and then see what your own model does, do something in the lab and have the lab check it), a hint one action away and review of the answers you got wrong; each course ends in a build. Answers that depend on your lab are worked out from your own tokeniser and runs; "How a model learns" reads your newest finished run trained from scratch. Steps that quote an outside document link it. Of the 128 steps in 18 lessons, 95 are hands-on on your own lab and 33 are text with a quiz, most of them in "From model to assistant" (18 of its 52). No scores or streaks: progress only, kept by the lab in its data folder, listed and deleted per course under Storage. |
| [Datasets](http://127.0.0.1:8321/datasets) | Add text (files, ZIPs, CSV, JSON and Parquet tables, a Notion export kept as numbered snapshots, a Hugging Face dataset split; the source types are grouped under On this computer, From Outpost and From the web), browse the saved training and validation text, inspect its source and open the pipeline. **One format for every source** lines up the first saved row of each source under the same columns. |
| [Tokenisers](http://127.0.0.1:8321/tokenisers) | Fit a character, whole-word or byte-pair vocabulary, try your own text and view a page of the dataset as tokens. |
| [N-gram lab](http://127.0.0.1:8321/ngram) | Count which tokens follow a short history, generate from a saved table and compare it with a GPT on the same held-back targets. [Worked lesson](docs/concepts/ngram-baseline.md) |
| [Classic models](http://127.0.0.1:8321/classic) | Fit logistic regression, decision trees, gradient boosting, k-means and least squares in NumPy on one question about your text, and compare them with the count model. [Classic models](docs/concepts/classic-models.md) |
| [Model tree](http://127.0.0.1:8321/model-tree) | From a finished fine-tune, make an adapter (LoRA), merge it, average two fine-tunes and store 8-bit and 4-bit copies, each saved as a file and measured on the same held-back text; delete a tree on its own. [The model tree](docs/concepts/model-tree.md), [which tool runs which model](docs/which-tool-runs-which-model.md) |
| [Train](http://127.0.0.1:8321/train) | Choose a preset or change settings, see the learning-rate schedule they give before Start, then start one run or a paired experiment. **Fine-tune → Own chat examples for Qwen** checks, shows and saves your own chat examples; preparing them with the real tokeniser, a short training, a comparison on the held-back rows and the export to Ollama run only in a practice lab the owner switches on (`MODELLAB_QWEN_PREPARATION=1`, off by default). [Own chat examples for Qwen](docs/own-qwen-examples.md). **Run elsewhere** says whether an adapter trained here could run on Cloudflare Workers AI, and draws the path from training here to running there with what your lab's records hold for each step. Of the adapters the lab trains, only one on Mistral 7B Instruct v0.2 could: Workers AI accepts adapters only for its own base models, and Qwen3-0.6B, GPT-2 and the lab's own GPT are not among them. It checks each kind of adapter and each saved one against Cloudflare's rules as recorded in the lab on 26 December 2026, with every quotation. Downloading Mistral 7B (14.5 GB, from huggingface.co) happens only when you press Download; its training is a command you run in a terminal, and it has not yet run on the owner's Mac (its one probe was stopped by its memory guard while the model was loading, before any update). An Export button is offered only for a saved Mistral step; the export writes the two files Workers AI asks for in the lab's data folder after checking every rule. Its deploy part shows every request a deploy would send before anything is sent, and only Send to Cloudflare, Run on Workers AI and Delete it on Cloudflare connect out to Cloudflare, each with your own account ID and API token, which the lab never stores; no deploy from the lab has reached Cloudflare yet. [Run an adapter elsewhere](docs/run-an-adapter-elsewhere.md). |
| [Runs](http://127.0.0.1:8321/runs) | A run opens with a summary strip and its loss curve; every other measurement (samples, learning rate, speed, gradients, weights, hardware, where the time goes) is a tile that opens in place. Compare the loss with ln V, compare runs and follow one training step. With **Record gradients by layer** on (it is off by default), a run also draws each layer's gradient size at every step. The run's timeline follows one prompt through its saved steps; its **Next-token chances** panel, when asked, takes the five likeliest next tokens at the last step it reads and shows those same tokens' chances at every step it reads, each from a softmax over the whole vocabulary, with every other token's share beside them (`POST /api/runs/{id}/timeline/chances`). Saves that are missing or cannot be read are named. Pause, Resume and Stop are explained only while the run can use them. |
| Experiment page (`/experiments/<id>`) | Opened from **Train → Guided experiments** when you start one: the question, what to look for, both runs' status as they train, then this pair's result beside the one measured when the catalogue was written (three seeds on the built-in sample), why it happens, and the comparison of the two runs. A run that failed, was stopped or was deleted is said plainly. [Experiments](docs/experiments.md) |
| [Explore](http://127.0.0.1:8321/explore) | One panel at a time, chosen from an index grouped by the question it answers: follow one checkpoint's calculation, turn scores into chances by hand, switch a component off, score surprise, inspect neurons and step through generation. A panel's teaching texts are tabs after the panel's own content. |
| [Model microscope](http://127.0.0.1:8321/microscope) | Open one saved step of a run and choose a view from an index grouped by question: its stages, architecture (with each block's feed-forward layer drawn to scale), saved tensors, training data and targets, token frequencies, embedding maps, a prompt and the training debugger. The debugger puts its capture button first and, once a capture is ready, its replay; choosing or clearing **Compare with** keeps the typed prompt and its token IDs; the Saved text stage names the dataset the run recorded, its cleaning steps and its splits. |
| [Inside a reply](http://127.0.0.1:8321/inference) | On a saved lab GPT, each part measured in a process of its own with the load beside it: the first and second step of a reply with the key-value cache and without, what the cache holds layer by layer, which stored keys change when one prompt token changes, several prompts written together against one after another, one next-token distribution under three settings, many seeds under up to four, and replies forced to a JSON shape by the lesson's own grammar beside free ones. The same record cards can be asked of an installed `qwen3:0.6b` or `qwen3:1.7b` in Ollama, without and with a schema, from the outside. [Inside a reply](docs/concepts/inference-internals.md) |
| [Chat](http://127.0.0.1:8321/chat) | Send a message, inspect an actual token decision, read the reply's generation speed and follow its retained input through a saved model. **Read the input** names the last input token and counts the IDs that are the unknown token; for a character tokeniser it lists the characters its training text never contained, which is how the "You:" and "Model:" labels can reach a character model as the unknown token. It asks before clearing the conversation. |
| [Embeddings](http://127.0.0.1:8321/embeddings) | Prepare a searchable corpus, train a scratch encoder, inspect real attention and pooling, replay an update, and compare saved passage rankings. [Corpus lesson](docs/embedding-lab.md) · [Encoder lesson](docs/embedding-training.md) |
| [Knowledge-base lab](http://127.0.0.1:8321/knowledge) | Inspect word or vector search, compare answers with and without passages, and reopen the exact saved evidence. With the lab's own GPT answering, a reply budget left empty is lowered to fit the 600 million multiply-add limit, and a Context policy left at **Keep input through output** that cannot fit falls back to **Keep newest tokens when full**; the page says so, and the saved comparison records both. A value you choose is never changed. [Falcon exercise](docs/knowledge-base-lab.md). **Thinking on and off** asks an installed local Ollama model one fixed question with thinking on and then off, and saves both runs; it needs Ollama. **Can a small model learn to show its working?** trains the lab's Tiny GPT on the CPU on sums written as answers only, as worked steps and as dots, and checks each on held-back sums; it needs nothing extra. [Thinking models](docs/concepts/thinking-models.md). **Learn or look up** asks the same seven questions about five short notes of a small GPT trained on the notes and of the same base given the best-matching note in its input, then changes one note and asks again; it trains on the CPU in several minutes and needs nothing extra. Its Qwen3-0.6B arms ask the same questions of the chat model lesson's verified Qwen copy alone, with the best note in its input, and with an adapter trained on the notes, in their own sandboxed process; they need that copy set up and the chat lesson's training tools ready (Train, Fine-tune a chat model, which runs on macOS only). [Learn or look up](docs/concepts/learn-or-look-up.md) |
| [Agents lab](http://127.0.0.1:8321/agents) | Run a fixed workflow, a tool-use loop, ReAct and plan-then-execute with an installed local Ollama model, read each run step by step and the context of every call; a second tab splits a task between a planner, workers and a judge; a third, **Workflows**, runs prompt chaining, routing, parallel sections and votes, an evaluator loop and an approval point beside one call and the agents, and its **Durable steps** lesson interrupts a run and resumes it from a journal to show which calls were replayed and that the write happened once (a run left running when the lab stopped can be resumed too); a fourth, **Browser agent**, gives a model a goal on a small authored shop seen through a simulated browser (no network), shows each page as the model reads it and each action with the host's verdict, stops for approval before an order and checks the outcome on the shop's own state; a fixed script runs it without a model; a fifth, **An agent that sleeps**, keeps one agent as a folder of files with no process between messages, wakes it in a new process on a message or a timer it set, and carries on after a real kill of that process without repeating a call or a change; and a sixth, **MCP and code mode**, lists an MCP server's tools with the exact bytes, shows how they enter the model's request, and runs three tasks by tool calls and by code mode, where the model writes one program that the lab's own interpreter for a small part of Python runs with limits, on authored practice records or this lab's own records; and a seventh, **A gateway**, puts a request log, an exact-match cache, a rate limit per caller, time limits and a fallback model in front of the local Ollama, with four experiments, a cost table and real runs recorded on a busy Mac; and an eighth, **When text gives orders**, plants fixed text in what an agent reads on a practice task, judges in code whether the model was steered, did harm or still did the task, and measures seven defences beside a clean twin, with a recorded pilot on two small models. Any saved run is deleted beside it after a preview. [Agents](docs/concepts/agents.md), [Agentic workflows](docs/concepts/agentic-workflows.md), [Designing an agentic workload](docs/concepts/designing-an-agentic-workload.md), [What runs this in real work](docs/concepts/what-runs-this-in-real-work.md), [Browser agents](docs/concepts/browser-agents.md), [Agents that sleep](docs/concepts/agents-that-sleep.md), [Agents and MCP](docs/concepts/agents-and-mcp.md), [An AI gateway](docs/concepts/an-ai-gateway.md), [When text gives orders](docs/concepts/agent-safety.md), [the Airflow example](docs/airflow-pipeline.md) |
| [Evaluation lab](http://127.0.0.1:8321/evaluation) | Build a test set with a part kept unseen, score an installed local Ollama model on it by four code scorers side by side, and read each pass rate with its 95% interval; compare two prompts or models case by case on the same cases, see how many cases a difference needs, measure a judge model against the code scorer, and check the chosen prompt once on the held-out cases, each look counted for the whole lab. Runs stop and resume from the saved replies. The cases and saved runs open without Ollama. [Is it better?](docs/concepts/evaluation.md) |
| [Teach a small model](http://127.0.0.1:8321/distil) | The local `qwen3:1.7b` writes and labels search queries for seven topics, the lab's code cleans them step by step, and a word counter and the lab's small GPT learn from them; each is scored once on authored test queries the teacher never wrote, beside the run recorded on 28 December 2026, with what each kept, lost and copied of the teacher, its confusion matrix, and the teacher's 20 tokens for a labelling call. The recorded run shows without Ollama; a new set needs `qwen3:1.7b`. [Distillation](docs/concepts/distillation.md) |
| [A narrow model for a search box](http://127.0.0.1:8321/narrow) | One job from Outpost's search box, correcting one typed word, done by Outpost's rule written again, a counted corrector and the lab's Tiny GPT trained on slips made by code; each is scored once on 260 slips written one by one by an AI agent that had not seen the slip generator. The recorded read of 28 December 2026 leads: the rule right on 204, the counted corrector 207, the GPT 145 to 158 over three seeds. Found after the read: 5 of the 260 slips were also typed words in the GPT's new-words training lines (7 lines, each answered with another word), and 3 lines had a word of a scored nonsense string typed; the read cannot be repeated and which way that moved it was not measured. Trained again without those lines and counted on the 441 development slips only, the GPT held to the list (new words) was right on 243, 243 and 246 (251, 253 and 264 before), still below the rule's 361. A last section asks an installed local `qwen3:0.6b` or `qwen3:1.7b` to correct the development slips, only when its button is pressed, beside the rule on the same slips (recorded on 29 December 2026: 98 and 121 of 441 development slips, the rule 361; not comparable with the read and not part of the pass rule); it never reads the authored test. Nothing else connects out. [A narrow model for a search box](docs/concepts/narrow-models.md) |
| [Outpost recorder](http://127.0.0.1:8321/recorder) | Ask a separate offline Outpost a question, inspect the messages sent to local Ollama and compare the reply with Outpost’s citations. **What was in the context** counts each part of a turn's request in tokens beside Ollama's own total; **Compare models** freezes recorded turns into a case set and sends each saved request, changed only in its model, to other installed models. [Setup and experiments](docs/outpost-recorder.md), [Context and model comparison](docs/concepts/context-and-comparison.md) |
| [Learning path](http://127.0.0.1:8321/learn) and [Guides](http://127.0.0.1:8321/guides) | Learn from saved checkpoints and read these documents in the app, including the exercises and their hints. Eight lessons carry a worked example from the built-in sample ("Being ready"), labelled as an illustration, not a measurement of your lab; a test recomputes its numbers. |
| [Tiny laboratory](http://127.0.0.1:8321/tiny-laboratory) and [Coding laboratory](http://127.0.0.1:8321/coding-laboratory) | Make a one-layer model and capture single updates; read and, with the separate runner enabled, step through a small PyTorch program. [Tiny guide](docs/tiny-laboratory.md) · [Coding guide](docs/coding-laboratory.md) |
| [Downloads and tasks](http://127.0.0.1:8321/downloads) | Track transfers, pause or retry them and see background work. Plan a Hugging Face dataset split (files, sizes, SHA-256, licence, whether it fits) and start its downloads. A dataset made from the same split in Datasets reads these files where they are when each still matches its size and SHA-256, and fetches any that changed or have gone. [Downloads and tasks](docs/downloads-and-tasks.md) |
| [Storage](http://127.0.0.1:8321/storage) | Choose file locations, test speed and archive or restore saved weights. **Saved files and their limit** previews which saved files a limit would remove; removing them is off unless the owner enrols the data folder (`scripts/retention-tryout.sh` makes a disposable copy to try it on), the starting save is always kept, and **Finish the save records** completes saves an interruption left unrecorded. **Other saved records** lists practice attempts, thinking runs, worked-steps runs, learn-or-look-up comparisons, embedding corpora, MiniLM exports and comparisons, older reports, chat model exports (a model imported into Ollama stays there: `ollama rm` removes it), model trees, notes snapshots, knowledge evidence, recorder captures, Outpost case sets and comparisons, GPT-2 copies and preparations, the Qwen copy, own example sets, and own-example preparations and training runs, and exports for Workers AI, each deleted after a preview of exactly what goes; runs and their snapshots, tokenisers, datasets and n-gram models are deleted the same way, here or on their own screens. [Saved-file limits](docs/saved-file-limits.md) |
| [Map](http://127.0.0.1:8321/map) and [Resources](http://127.0.0.1:8321/resources) | See how an application fits together, distinguish text generation from embedding search, see which engineering patterns run here (**Engineering patterns** tab), and find exercises and further reading. [Model jobs](docs/screenshots/map-model-jobs-light.png). |
| [Settings](http://127.0.0.1:8321/settings) | Enable the local chat API or the MCP server for other programs, see the Outpost connection steps, preview a data reset or, in network mode, sign this browser out. |

Every setting and every button that acts shows a short line saying what it does,
with a help button that opens the detail. Buttons that only open a view, choose,
page or move elsewhere are exempt, each with a recorded reason. The list, and how
it was checked, is in the [settings inventory](docs/settings-inventory.md).
Each field's limits come from the server's `GET /api/limits`, the same limits the
routes enforce (among them pasted text and its title, and how many ZIM articles or
titles a dataset source may ask for), so text is counted in UTF-8 bytes as the server counts it and a value
outside a limit is refused with a message rather than changed.
Layers, blocks, attention heads, neurons, token positions and the rows of a batch are
numbered from 0 on every screen, as the saved weights name them (`blocks.0`); things
counted in order, such as lessons, steps and replies, count from 1.

| | |
| --- | --- |
| ![Datasets](docs/screenshots/datasets.png) | ![Tokenisers: byte-pair merge replay](docs/screenshots/tokenisers-bpe.png) |
| ![Train](docs/screenshots/train.png) | ![Runs: a run's loss and learning rate](docs/screenshots/run.png) |
| ![Explore: attention](docs/screenshots/explore-attention.png) | ![Explore: step through](docs/screenshots/explore-step-through.png) |
| ![Chat](docs/screenshots/chat.png) | ![Runs, in the light theme](docs/screenshots/run-light.png) |

In a run’s **Loss** chart, choose a saved step and select **Open model diagram**
or **Follow a training example**. The links retain the selected checkpoint or
weights-only snapshot, including when both exist at one step. Back keeps that
choice. Starting weights can be inspected at step 0 when saved; missing loss
measurements remain explicitly unavailable. The Follow example uses those saved
weights, but it is not necessarily the batch that produced the plotted loss.
[See the selected reading and its diagram link](docs/screenshots/run-selected-snapshot.png).

In **Downloads → Download plan**, choose a file to highlight its time bar and
read the matching start, transfer end and remaining bytes. Times are estimates;
unknown values remain unknown. [See the forecast table](docs/screenshots/download-plan-estimates.png).

## Experiments and practice

Open **Train → Guided experiments** to choose a question and run a baseline
beside one change. **Break it** on the regular Train form exposes architecture
switches, including the causal mask and residual connections. Keep the seed,
data and relevant settings fixed, then read both loss and samples. The
[experiment guide](docs/experiments.md) records results and their conditions.

To write parts yourself, open [Build your own](docs/build-your-own.md) and
the [Python examples](examples/README.md). To train and reload an independent
GPT-2 on a small local corpus with Tokenizers, Transformers and PEFT, follow
[the standard-tools guide](docs/standard-tools.md).

To call a saved model from another program, enable **Local chat API** in
Settings and use the shown base URL and exact model name. The same page describes
how to configure Outpost on a compatible local setup. [Chat and generation](docs/chat-and-generation.md)
The **Send test message** button requests up to 32 new tokens for a short
connection check. **Open Chat** starts an ordinary conversation view without
sending a message. [See the connection test](docs/screenshots/settings-connection-test.png).

To let another program that speaks MCP read your runs' names, settings and recorded
losses and your datasets' counts, switch on **MCP server for other programs** in
Settings; it answers at `/mcp` on the lab's address, to programs on this computer (and,
in network mode, to others that send the access token), and never gives dataset text,
file paths, source addresses, generated samples or a private dataset's name. The card
lists the calls since the lab started. [Agents and MCP](docs/concepts/agents-and-mcp.md)

## Reading the code

The teaching code is in `server/modellab/`. Read it in the order a model is made and
used:

1. [`tokenisers/char.py`](server/modellab/tokenisers/char.py) and
   [`tokenisers/bpe.py`](server/modellab/tokenisers/bpe.py): text to ids.
2. [`model/gpt.py`](server/modellab/model/gpt.py): the whole GPT, top to bottom, with
   the shape of every tensor at every step.
3. [`training/loop.py`](server/modellab/training/loop.py) and
   [`training/schedule.py`](server/modellab/training/schedule.py): batches, loss,
   backpropagation, AdamW, the learning-rate schedule, evaluations and checkpoints.
4. [`model/sampling.py`](server/modellab/model/sampling.py): temperature, top-k, the
   random pick, the generation loop and the key-value cache.

Each file opens with a plain account of what it does. The rest of the server (routes,
storage, the training worker, inspection) is ordinary application code; the
[architecture guide](docs/architecture.md) maps it.

### Run a displayed calculation yourself

On a supported GPT inspection panel, open **Reproduce this in Python**. The
expanded instructions show three stages: prepare the tools in Terminal, save
the complete programme in a plain-text editor, then run that file in Terminal.
It names the working folder, setup command, filename, expected output and
recovery steps. The generated programme uses the selected run and inputs.

![The three-stage Terminal and editor workflow for running a real selected-token calculation](docs/screenshots/run-this-yourself.png)

Use the machine that can read the data paths written in the programme. The
lab server can be stopped while the file runs. Some calculations also need
the saved dataset splits and may prepare encoded token files. Implementation
excerpts are labelled as source to read; they are not automatically complete
programmes. The wider playground-specific terminal lessons remain in progress.

### Run a complete practice workflow

On Datasets, Tokenisers and the GPT Train and Runs screens, open **Practise
this workflow in Terminal**. Its diagram separates the server, the script
that requests work, and the browser used to inspect results. Copy the complete
commands to make a separate sample-data practice lab and a real 24-update run.
The printed IDs connect its saved results back to the screens.

![Terminal 1 runs the practice server, Terminal 2 requests the lesson, and the browser displays its saved results](docs/screenshots/terminal-practice.png)

The [follow-on request lesson](docs/manual-training-requests.md) opens the
settings for an ordinary run or a pair with one change. The
[dataset export lesson](docs/export-a-dataset-by-hand.md) makes a real ZIP
and reads its text. Both explain which application runs each command and
what the resulting files contain. The
[Chat from Terminal lesson](docs/chat-by-hand.md) follows two real replies
from the same checkpoint, saves the recorded decisions, and reconstructs
the first calculation.

### Try the open-source data tools

In **New dataset → Split processor**, Python remains the default. Choose
**Apache Spark (local)** after the separate optional setup to divide text
using real Spark. The dataset's **Pipeline** tab shows which processor ran
and its saved measurements. Tokenisation and model training happen later.
The [Spark lesson](docs/spark-processing.md) explains each stage and gives
the complete Terminal exercise.

![The optional local Spark choice, its purpose, limits and setup link](docs/screenshots/spark-processor-choice.png)

The [Delta Lake lesson](docs/delta-lake.md) writes a real table, corrects one
record and reads both versions. Upload either exported snapshot to make a
separate dataset. Its diagrams explain why changing source data does not
rewrite an earlier training run. These tools run locally without a Databricks
account; the [data platforms chapter](docs/real-world/data-platforms.md)
explains where managed services fit around them.

The [local MLflow lesson](docs/mlflow-tracking.md) copies selected settings
and final losses from two completed practice runs into a separate experiment
tracker. Compare the changed setting and the real measured results in its
browser interface. The lesson distinguishes chosen settings from learned
weights, and tracking-copy timestamps from actual training time.

![Two actual practice runs compared in local MLflow, showing the changed setting and measured losses](docs/screenshots/mlflow-comparison.png)

The [Airflow example](docs/airflow-pipeline.md) writes the lab's build, fit, train
and evaluate steps as four tasks in a graph. Its plain Python version and its tests ran
on the machine it was written on; Airflow itself was not installed there, so its Dag
file was not loaded. The example's README says how to install it yourself.

## Documentation

- [Current state](docs/CURRENT-STATE.md): one page on what works, what is measured,
  what needs model files, Ollama or Docker, and what is left.
- [Learning path](docs/learning-path.md) orders the ideas for someone new to them.
- [Walkthrough](docs/walkthrough.md) follows a first model and shows the app.
- [Run the lesson in Terminal](docs/run-a-training-lesson.md) explains the two
  Terminal windows, makes a separate practice dataset and model, and maps its
  recorded results back to the browser.
- [Concept guides](docs/concepts/README.md) show the calculations and link to
  their code and screens.
- [Real-world AI systems](docs/real-world/README.md) follows documents through
  search and cited chat, with examples for training, tools, evaluation and serving.
- [Knowledge-base lab](docs/knowledge-base-lab.md) follows prepared notes through
  search, model input, answers and citations in the browser and Terminal.
- [Data platforms](docs/real-world/data-platforms.md) uses eight diagrams to
  explain Spark, Delta Lake, MLflow and managed Databricks features. Follow
  the optional [Spark](docs/spark-processing.md), [Delta Lake](docs/delta-lake.md)
  and [MLflow](docs/mlflow-tracking.md) exercises without a hosted account.
- [Data pipeline](docs/data-pipeline.md), [Downloads and tasks](docs/downloads-and-tasks.md)
  and [Storage and training time](docs/storage-and-timing.md) explain the path from
  source files to saved weights.
- [Clear the lab](docs/data-reset.md) explains the preview and reset scope.
- [Ollama export experiment](docs/export-for-ollama.md) records what the tested
  runtime did with exported checkpoints.
- [Settings inventory](docs/settings-inventory.md) lists every control, the help it
  shows, and what the browser walk of 5 December 2026 reached.
- [Glossary](docs/glossary.md), [architecture](docs/architecture.md),
  [contributing](CONTRIBUTING.md) and [adding a model kind](docs/adding-a-model-kind.md)
  explain terms and interfaces.

### More visual explanations

The **Resources** page links [Dentro’s visual learning collection](https://dentro.de/ai/visualizations/),
its [next-token loop](https://dentro.de/ai/visualizations/next-word-prediction/graphic.html),
[Polo Club’s Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
and [Brendan Bycroft’s model walkthrough](https://bbycroft.net/llm).
Each selected reference explains what to try, which model or example its numbers
belong to, and where to practise with your own saved model. These external links
are optional; opening Model lab does not fetch their examples or send your text.
See the [reference guide](docs/resources.md#visual-learning-library).

## Roadmap

1. **Deeper look and scratch GPT.** Built in this lab, with tokenisers,
   hand-written training, inspection and text generation.
2. **Other models and comparison.** Partly built. The Knowledge-base lab, its
   **Thinking on and off** screen and the Outpost recorder talk to a local Ollama.
   Comparing other runtimes' outputs, inspections and costs is planned.
3. **A fleet of machines.** First release built: send a GPT run to another lab, follow
   it and compare it with the same run here ([guide](docs/concepts/a-fleet-of-machines.md)).
4. **Embedding model lab.** Corpus preparation, exact lookup, scratch encoder
   training, pinned MiniLM adaptation, exact saved inspection and comparison of
   passage rankings are built. Optional ONNX export is checked against the
   unchanged offline Outpost worker. Recorded development comparisons expose
   actual encoder and hybrid retrieval results, including their failures and
   judgement coverage. No live Outpost model is replaced.
5. **Tuning lab.** Partly built. **Fine-tune a saved model** continues a lab GPT on
   new text. **Fine-tune a chat model** trains a LoRA adapter on Qwen3-0.6B with fixed
   authored examples and needs the model files. The GPT-2 acceptance run for `c1575a7d…` passed on
   25 December 2026. See `reacceptance-2026-12-25-batch-4.md` in
   `docs/superpowers/handoff/2026-12-03-local-gpt2/` for the checks and their limits,
   and its independent review in `reacceptance-2026-12-25-batch-4-independent-review.md`.
   The 5-second exit wait of 26 December made the identity `95ea89d3…`; its
   run (`reacceptance-2026-12-26-exit-grace.md`) passed without the older-copy stage
   and has not yet been independently reviewed. The same evening the lab's shutdown
   wait for a GPT-2 job went from 3 to 15 seconds, which made the identity
   `1a91366a…`; no acceptance run passed for it. On 29 December the supervisor's
   reading of a close reply written just before its child exits (lab-cug) made the
   current identity `a618ab06…`; no acceptance run has passed for it yet.
   Local GPT-2 fine-tuning stays off until the owner activates it.
   GPT-2 copies made by the older code can no longer be opened and
   can be deleted from the fine-tune page or Storage. **Own chat examples for Qwen**
   checks and saves your examples; preparing, a short training, a comparison on the
   held-back rows and merge, convert and the reference check run only in a practice lab the owner switches on
   (`MODELLAB_QWEN_PREPARATION=1`, off by default). Exporting a tuned chat model to
   Ollama: Merge, Convert and the reference check are buttons on the lesson page, each
   one guarded process, or the same Terminal commands
   (`examples/standard_tools/chat_export/`, with a pinned llama.cpp checkout in the
   git-ignored `tools/llama.cpp`); the previewed **Import into Ollama** button was
   verified against a separate temporary Ollama and with fakes, not yet against your own
   Ollama store. The chat lesson saves on Stop: a run stopped between its
   scheduled saves saves the step it reached, and **Continue from latest save** carries
   on from it; such a save is not exported.
6. **Knowledge-base lab.** Compare word, scratch-encoder and verified local
   MiniLM retrieval, plus native or local Ollama answers on manually imported documents. Hybrid search,
   reranking and adaptation comparisons remain future work.
7. **Agents lab.** Built with a local Ollama model: four agent patterns, a team with a
   judge, workflow patterns with a durable-steps lesson, and a browser agent on a
   simulated browser over authored pages. A real browser and public-internet tasks are
   not built.

The next projects the owner chose on 6 December 2026 are built: thinking models,
Outpost chat through the lab, more data sources in one format, an engineering patterns
tab, the agents lab, models that are not neural networks, notes against retrieval
(**Learn or look up**, on the lab's own small GPTs and on Qwen3-0.6B), the model tree
and a browser agent. **Use a model from the Hub** (`/hub-model`) reads CLIPSeg's card and
example code, runs it on your own picture (macOS with the optional `examples/hub_models`
environment) and reproduces it with a script; SAM 3 is explained and not run. Everything stays local: no hosted model API is planned.
What is left is in [the current state](docs/CURRENT-STATE.md#what-is-left).

The [model-kind interface](docs/adding-a-model-kind.md) supports future adapter
work. The optional [standard-tools example](docs/standard-tools.md) trains
and adapts a real GPT-2 outside the app using a separate environment.

## Troubleshooting

**Training, Explore or Chat is slow while the computer is busy.** The lab lets PyTorch
use half of the computer's CPU threads, leaving the rest for everything else. When
every core is busy, PyTorch's threads wait on one another and a small model slows down
badly. Set `MODELLAB_THREADS` to choose the number yourself:

```bash
MODELLAB_THREADS=1 scripts/start.sh   # a busy computer: one thread is plenty for a tiny model
MODELLAB_THREADS=8 scripts/start.sh   # try more threads, then compare the measured time
```

The device in the header is the preferred processor. Point at it to see the
thread count. On a phone, the computer and device fold behind the header's **Device**
button. Open a run's hardware or timing panel for its recorded device.

**CPU or Apple GPU?** Both completed a real 100-step Tiny GPT check on an Apple
Silicon Mac with 32 GiB memory, Python 3.15.2 and PyTorch 2.15.0 on 30 November
2026. With one CPU thread, batch size 4 and context length 64, elapsed time from
starting the run to observing completion was 1.51 seconds on CPU and 5.27 seconds
on MPS. This was one short run per device, CPU first, including preparation,
evaluation and saving; it is not a general benchmark or a measured crossover
point. A small model can be faster on CPU because accelerator setup and dispatch
have a cost. Compare your own workload in the hardware and timing panels.

**The Hardware panel shows no GPU busy figure on a Mac.** PyTorch's `torch.mps` gives
memory counters but no utilisation or temperature, so on Apple's GPU those two are
shown as not measured. On NVIDIA the lab reads them through `nvidia-smi` when it is
available.

**Network mode refuses the browser behind an `https://` proxy.** The lab accepts a
browser request only from a page at the same scheme, name and port the request was
sent to. A proxy such as Tailscale Serve that receives `https://` and forwards plain
`http://` fails that check and is not supported. Open the lab's own address and port.
[Remote use guide](docs/running-on-another-machine.md)

**A run fails on the Mac's GPU (`mps`).** Apple's GPU backend does not implement
every PyTorch operation. The Tiny check does not cover every model or setting.
Choose **cpu** as the device on the Train screen and start the run again.

**Ctrl-C in the middle of a run.** The lab gives the run two seconds to save a
checkpoint and stop. If it has not finished by then, the lab stops anyway, and the run
shows as interrupted next time; carry it on from its last checkpoint.

## Development

```bash
scripts/dev.sh                                   # server on :8321, web app with hot reload on :5173
cd server && uv run pytest                       # server tests (CPU only, no network)
cd web && pnpm test && pnpm typecheck            # web tests and type check
pnpm --dir e2e exec playwright test --trace off  # end to end, on the built app
```

See [CONTRIBUTING](CONTRIBUTING.md) for set-up, running one test, and the conventions.

## Licence

MIT; see [LICENSE](LICENSE). Third-party packages and their licences are listed in
[THIRD-PARTY.md](THIRD-PARTY.md).
