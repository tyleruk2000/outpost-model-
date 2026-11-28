# Model lab: design

Date: 2026-11-28. Status: awaiting approval.

## Intent

A local web app for learning how language models work by doing it: set up a training
run, watch a model being trained from nothing on Outpost's text, open the model and see
what happens inside it token by token, then chat with it. Later, do the same with small
open models: fine-tune them and see what changed.

It is for one person (the repository owner) on their own machine. The point is
understanding, in deep technical detail. The quality of the resulting model does not
matter; a cheap model that babbles in Outpost's voice is a success if every step that
produced it can be seen and explained.

## Several projects, in order

The owner wants the main kinds of language model, not only a chat model. Each is its
own project with its own design; they share one framework and one app.

1. **Scratch lab: a text-generating model** (this design, in full): tokeniser, a
   hand-written GPT, training, Explore, inference shown step by step, Chat, and the
   shared framework (datasets, runs, checkpoints, model kinds, UI shell).
2. **Embedding model** (own design later): a hand-written encoder trained on Outpost
   text to turn passages into vectors, with a view of the vector space and a search by
   meaning over the guides. This is the kind of model behind Outpost's own "search by
   meaning".
3. **Tuning lab** (own design later): load a small open model, fine-tune it on Outpost
   text, compare before and after, chat.
4. **Further kinds** (own designs later, order to be agreed): a masked-word model
   (BERT-shaped), a classifier, an encoder-decoder (for example summarising a section
   to its heading).

Models of images and sound are out of scope for now: Outpost's data is text. This is
the builder's proposal for what "the main ones" means.

This design only fixes the socket the later projects plug into (see "Model kinds and
adapters").

## Goals

- Go from "no model" to "chatting with a model I trained" entirely in the web UI.
- Every stage is visible: text to tokens, tokens to vectors, attention, what each layer
  contributes, next-token probabilities, the sampling choice.
- Training is watchable live and can be paused, resumed and stopped. Any checkpoint can
  be opened later, and two checkpoints can be compared on the same prompt.
- Each screen explains what it shows and names the source file that does it, and that
  source is short, plain and commented for a learner.
- A first run completes in about a minute on a CPU, so trying things is cheap.
- Works offline once installed.
- Inference is shown as its own process, not only as a result: the loop that feeds the
  text back in, what is recomputed and what is reused at each step, and how one token
  is chosen. It is acceptable for the model's output to be poor; the workings must be
  clear.
- The repository is public and is itself a teaching resource: a stranger can clone it,
  follow the README to a first trained model, and read the code and docs to learn the
  same things the app shows.

## Non-goals

- A good or useful model.
- More than one user, sign-in, or running anywhere but localhost.
- Distributed or multi-GPU training, mixed precision tricks, model compilation.
- An AI tutor inside the app. The app calls no outside AI service. (Claude Opus is used
  for the agents that build it, nothing more.)
- Reusing Outpost's code or design system. This is a separate repository that only
  reads Outpost's text.

## Anti-goals

- **Black boxes.** The scratch model, tokeniser, training loop and sampler must not be
  a library call (`nn.Transformer`, `nn.MultiheadAttention`, a `Trainer`, a ready-made
  tokeniser). PyTorch supplies tensors, autograd, `nn.Linear`, `nn.Embedding`,
  `nn.LayerNorm` and the optimiser; everything above that is written out.
- **Pictures that teach nothing.** A chart with no explanation of what it means, or
  numbers the person cannot trace back to code.
- **Needing a GPU, a download or an account to try it.**
- **Clever code.** Readability beats speed everywhere in the model code.

## Constraints

- Owner's machine: a Mac with Apple Silicon. Device is chosen automatically
  (`mps`, else `cuda`, else `cpu`) and shown in the UI; it can be forced to `cpu`.
- Built and tested in a cloud container with no GPU and 15 GB of memory, so the test
  suite must pass on CPU in a few minutes using very small models.
- Training text is small: Outpost's guides are about 1.1 MB, all its Markdown about
  7 MB.
- The server binds to `127.0.0.1` only.

## Approaches

1. **Python server (FastAPI + PyTorch) with a React web UI.** *Chosen.* PyTorch is what
   real training uses, so what is learned carries over; it uses the Mac's GPU; the same
   server can load open models for the tuning lab.
2. **Everything in the browser** (TypeScript, WebGPU). Nothing to install, but slow,
   cannot realistically fine-tune real models, and teaches a toolchain nobody trains
   with.
3. **Notebooks.** Quickest to make, but a pile of cells, not a test bed; weak for live
   training views and click-through exploring.

The owner described outcomes and left the how to the builder; option 1 is the
builder's call.

## Architecture

```
Browser (React + Vite + TypeScript)
   │  HTTP JSON for actions and inspection, one SSE stream for live events
   ▼
Server (Python, FastAPI, 127.0.0.1)
   ├── datasets/     text gathered from a folder, cleaned, split train/validation
   ├── tokenisers/   character-level and byte-pair encoding, both hand-written
   ├── model/        the GPT, hand-written, with capture points for inspection
   ├── training/     the loop, run as one background worker; metrics and checkpoints
   ├── inspect/      forward passes that return internals for Explore and Chat
   └── kinds/        model kinds and adapters: the socket later projects plug into
Disk: data/  (git-ignored)
   ├── datasets/<id>/   source list, cleaned text, split, stats
   ├── tokenisers/<id>/ vocabulary, merges, training log
   └── runs/<id>/       config.json, metrics.jsonl, samples.jsonl, checkpoints/step_N.pt
```

Repository layout: `server/` (Python package and tests), `web/` (React app and tests),
`docs/`. Plain files on disk hold all state; there is no database. One training run at
a time; a second request while one is running is refused with a clear message.

### Datasets

A dataset is made from a folder the person names. The default is a checkout of Outpost
beside this repository (`../outpost/docs`), and the screen says plainly what to do if it
is not there. The server reads `.md` and `.txt` files under it, keeps the text as
written (Markdown marks included, since they are part of what the model learns), joins
files with a separator, and holds back the last 10% of each file for validation. The
dataset screen shows files, sizes, character counts and a sample. Nothing in the source
folder is changed.

A tiny built-in sample text ships in the repository so the app and its tests work with
no Outpost checkout.

### Tokenisers

- **Character-level**: one token per distinct character. The simplest thing that works
  and the default for a first run.
- **Byte-pair encoding**: trained from the dataset to a chosen vocabulary size (default
  1,024), hand-written. Training is a background task that records each merge so the
  UI can replay how the vocabulary was built.

Both encode and decode exactly (round trip returns the original text).

### Model

A decoder-only transformer, GPT-2 shaped: token embedding plus learned position
embedding; N blocks of (layer norm, causal self-attention, residual add, layer norm,
MLP with GELU, residual add); final layer norm; output projection sharing weights with
the token embedding. Attention is written as explicit matrix arithmetic (queries, keys,
values, mask, softmax) so the attention pattern can be captured and shown.

Presets, all editable field by field:

| Preset | Layers | Heads | Width | Context | Roughly | For |
| --- | --- | --- | --- | --- | --- | --- |
| Tiny | 2 | 2 | 64 | 64 | 0.1 M parameters | A minute on CPU; tests |
| Small | 4 | 4 | 128 | 128 | 1 M | A few minutes on a Mac |
| Medium | 6 | 6 | 288 | 256 | 6 M | Tens of minutes on a Mac |

### Training

Hand-written loop: random windows from the training split, cross-entropy loss on the
next token, AdamW, learning-rate warm-up then cosine decay, gradient clipping. Settings
on the Train screen: dataset, tokeniser, model preset and fields, batch size, steps,
learning rate, warm-up, weight decay, dropout, seed, how often to evaluate, sample and
checkpoint. Each setting has a short explanation of what it does and what happens if it
is too high or too low.

The loop runs in a background worker in the server process. It emits to the event
stream and writes to disk: training loss per step; at each evaluation, validation loss,
a text sample from a fixed prompt, and per-layer weight and gradient norms and
histograms; checkpoints at their interval and at the end. Pause, resume and stop are
honoured between steps. A run interrupted by the server stopping can be resumed from
its last checkpoint.

### Explore

Opens any checkpoint of any run. Type a prompt; the server runs a forward pass that
captures internals and the screen shows, in the order data flows:

- **Tokens**: the prompt split into pieces with ids; the vocabulary; for BPE, the merge
  replay.
- **Embeddings**: token and position vectors as heat strips; nearest neighbours of a
  chosen token; a 2-D projection (PCA, computed on the server) of the vocabulary.
- **Attention**: for a chosen token, what each head in each layer attended to, as a
  grid of heads and a token-to-token view.
- **Layers**: the size of the residual stream after each block, and a "logit lens":
  the model's top next-token guesses if it had to answer after each layer, so it is
  visible where the answer forms.
- **Next-token odds**: the ranked candidates with probabilities at the chosen position,
  and how temperature and top-k reshape them.
- **Step through**: generate one token at a time; at each step all of the above is
  available; click a different candidate to branch the text from there.
- **Compare**: the same prompt on any two checkpoints side by side (for example step
  100 and the final step, or two different runs). Views line up token for token when
  the two share a tokeniser; otherwise each side is shown on its own terms.

### Chat

A conversation view over a chosen checkpoint. For a scratch model this is honest text
continuation: the conversation is laid out as plain text and the model continues it;
the screen says so. Tokens stream as they are produced. A side panel shows the current
token's candidates and probabilities, and any generated token can be opened in Explore
at that exact point. Controls: temperature, top-k, maximum new tokens, seed.

### Inference view

Part of Explore's step-through and of Chat. It shows generation as a loop: the tokens
so far go in, one probability list comes out, one token is picked and appended, and it
repeats. Two ways of running the loop are implemented and can be switched between, with
timings shown: recomputing everything each step, and reusing the keys and values from
earlier steps (a key-value cache), with a picture of what is reused. Both must produce
identical output for the same seed.

### Model kinds and adapters (socket for later projects)

The framework does not assume a text generator. A **model kind** declares: its
settings form, how it is trained (its loop and what it reports), what it can do once
trained (generate text, embed text, fill a blank, classify), and which Explore panels
apply. Runs, checkpoints, datasets, tokenisers, live events and the Train screen are
shared by all kinds. The scratch GPT is the first kind and the only one built here.

Explore and Chat talk to a model through an **adapter**: tokenise, detokenise, describe
the architecture (layers, heads, widths), and run a forward pass returning its outputs
and, on request, embeddings, per-head attention and per-layer residual streams. It
also exposes the vocabulary, the embedding table (for nearest neighbours and the 2-D
projection) and the final norm and output projection (for the logit lens), so open
models can later use every view. Merge replay and the weight and gradient histograms
are specific to models trained here. The
tuning lab will add an adapter for open models loaded through Hugging Face
`transformers`. Nothing else about later projects is decided here; the test of this
socket is that a second kind can be added without changing the first.

### Teaching content

Every screen carries a "What you are looking at" panel written in plain language that
goes down to the arithmetic, and a "Where this happens in the code" link that shows the
relevant source excerpt in the app. Text is written once, by hand, and ships with the
app.

### Documentation (the repository is public)

- **README**: what this is and is not, a picture of each main screen, install and first
  run in a few commands for macOS and Linux, and where to go next.
- **Walkthrough**: from an empty app to chatting with a model you trained, explaining
  each step.
- **Concept guides**, one per idea (tokens, embeddings, attention, the residual stream,
  loss and gradients, the optimiser and learning rate, sampling, the key-value cache),
  each tied to the screen that shows it and the file that implements it.
- **Glossary** of every term the app uses.
- **Architecture and contributing guides**, including how to add a model kind.
- **Code**: model, tokeniser, training and sampling code carries comments that explain
  why as well as what, with tensor shapes noted at each step. Every public function has
  a docstring.
- MIT licence (already in the repository). Third-party licences are listed.

## Error handling

Errors a person can act on (no dataset, folder not found, a run already in progress,
out of memory on the device, context longer than the model allows) are shown in place
with what to do next. A failed run keeps its metrics and last checkpoint and shows the
error. Every screen has loading, empty and error states.

## Testing

- **Server** (pytest, CPU only, no network): tokenisers round-trip; BPE merges are
  deterministic; model output shapes; the causal mask holds (changing a later token
  does not change earlier outputs); a Tiny model overfits a small text (loss falls
  below a threshold in a fixed number of steps); checkpoints save and resume to the
  same loss; captured attention rows sum to 1; logit-lens at the last layer equals the
  real output; generation with and without the key-value cache gives identical tokens;
  API tests for each route including refusals.
- **Web** (Vitest and Testing Library): each screen's loading, empty and error states;
  charts given fixed data; step-through and branching logic.
- **End to end** (Playwright): build a dataset from the sample text, train Tiny for a
  few steps, open Explore, send a chat message.

## Calls the builder made (not decided by the owner)

- Python with FastAPI and PyTorch; React, Vite and TypeScript; SSE for live events;
  `uv` for Python dependencies and `pnpm` for the web app.
- Files on disk, no database; one training run at a time.
- Markdown kept as written in the training text; 10% held back for validation.
- Character-level as the default tokeniser, BPE as the second; default BPE vocabulary
  1,024.
- The three presets and their sizes.
- The app has its own plain, dense, technical look with light and dark themes; it does
  not copy Outpost's design system. British spelling in user-facing text, as in Outpost.
- Chat for scratch models is labelled as continuation, not dressed up as an assistant.

## Left to the builder

Chart library, component structure, exact API routes and payloads, file formats inside
`data/`, visual design, wording of the teaching panels, and how source excerpts are
located and shown.
