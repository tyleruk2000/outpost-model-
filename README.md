# Model lab

A local web app for learning how language models work by making one. Gather some text,
cut it into tokens, train a small GPT from nothing and watch its loss fall, then open
the trained model and follow a prompt through every layer, token by token, and chat
with it. Every screen explains what it shows, down to the arithmetic, and shows the
code that does it.

![Explore: one checkpoint opened up, a prompt followed through the model](docs/screenshots/explore.png)

**What it is:** a learning tool. The model, tokenisers, training loop and sampler are
written out by hand in plain, commented Python and PyTorch, with no ready-made
transformer, trainer or tokeniser, so every number on screen can be traced to a few
lines of code. It runs entirely on your machine, on a CPU, with no GPU, account or
download beyond installing it. It goes online only when you ask it to (to fetch a text
or a dataset you chose; a large one is downloaded in the background, resumably, and
carries on after a restart until it is finished, paused or cancelled).

**What it is not:** a way to get a good model. The models here are tiny (0.1 to 6
million parameters, against billions for the assistants you may have used) and trained
for minutes on a megabyte of text. They learn the look of their text, not its meaning.
That is enough to see every part of how a language model works, which is the point.

## Contents

- [Requirements](#requirements)
- [Install and first run](#install-and-first-run)
- [A first model in five minutes](#a-first-model-in-five-minutes)
- [Training on Outpost's guides](#training-on-outposts-guides)
- [The screens](#the-screens)
- [Reading the code](#reading-the-code)
- [Documentation](#documentation)
- [Roadmap](#roadmap)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Licence](#licence)

## Requirements

- macOS 14 (Sonoma) or later on Apple Silicon, or Linux. The macOS PyTorch wheels the
  lab is locked to need macOS 14. No GPU needed. On a Mac, the Device setting's
  **Auto** trains models of 1,000,000 parameters or more on the Mac's GPU (`mps`) and
  smaller ones on the CPU, where for a model that small the GPU usually gains nothing.
  The lab was built and tested without a Mac: the `mps` path has not been run or timed,
  so if a run fails there, choose **cpu** as the device (the error says so too).
- Python 3.13, through [uv](https://docs.astral.sh/uv/) (uv fetches Python for you).
- [Node.js](https://nodejs.org/) 22 or later and [pnpm](https://pnpm.io/), to build the
  web app.
- About 1 to 2 GB of disk, mostly for PyTorch.

On a Mac with Homebrew: `brew install uv node pnpm`. On Linux, see each tool's install
page; with Node.js installed, `corepack enable pnpm` gives you pnpm.

## Install and first run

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

The first start downloads PyTorch and the web app's packages, which takes a few
minutes. Later starts are quick, and the lab itself never needs the
network.

Everything you make is kept as plain files in `data/` in the repository (git-ignored).
Set `MODELLAB_DATA` to keep it somewhere else, `PORT` to serve on another port, and
`MODELLAB_THREADS` to choose how many CPU threads PyTorch uses (half the CPUs by
default):

```bash
MODELLAB_DATA=~/model-lab-data PORT=9000 scripts/start.sh
```

The server listens on `127.0.0.1` only, so nothing outside your machine can connect to
it. It also answers only requests addressed to `127.0.0.1`, `localhost` or `[::1]` (any
port) and, when the browser says which page sent a request, only pages on those names.
That stops a web page you visit from renaming itself to your machine ("DNS rebinding")
and reading your files through the lab.

New to models? Open **Learning path** in the app for a visual, step-by-step introduction, or read [the same guide](docs/learning-path.md). It starts with datasets and tokens, then covers training, inference and how a real document assistant fits together.

## A first model in five minutes

The screens are numbered in the order a model is made. With the built-in sample text
(about 20,000 characters of plain prose about being prepared for emergencies):

1. **Datasets → New dataset.** Name it, choose **Use the built-in sample**, **Make
   dataset**. You see the text split 90% for training and 10% held back for validation.
2. **Tokenisers → New tokeniser.** Choose the dataset and **Character**. It is ready at
   once: 57 tokens in all, one for each of the 56 distinct characters in the sample's
   training text and one (id 0) for unknown characters.
3. **Train.** Choose the dataset and tokeniser, press **Tiny** (2 layers, width 64,
   about 108,000 parameters) and **Start training**. It trains for 500 steps: roughly a
   minute or two on a laptop's CPU, though it depends on the machine; the Train screen
   shows its own estimate.
4. **Runs.** The run's page opens and updates live. The loss starts at about 4.0 (a
   model that knows nothing, guessing evenly among 57 characters) and falls to about
   1.9 on the validation text. Under **Samples**, move the slider: the text goes from
   random letters to word-shaped groups with spaces, then to common short words.
5. **Explore.** From the run, open the last checkpoint. Type a prompt and follow it
   through the model: its tokens, their vectors, what each attention head looks at,
   what the model would guess after each block, and the odds of every next token. Under
   **Step through**, press **Next token** a few times, then click a less likely
   candidate to branch the text.
6. **Chat.** Choose the run and send a message. The reply is babble in the sample's
   style: the model is continuing a script, not answering you, and the screen says so.

What you will see from a model this size: after 500 steps, sample text such as

```
Cie enow sin a not enothere cintaid curt. If hous writh of hounde on waters.
```

Real short words, spaces and full stops in sensible places, invented longer words, no
meaning. The [walkthrough](docs/walkthrough.md) goes through each screen in detail,
with pictures.

## Training on Outpost's guides

The lab was made to learn from [Outpost](https://github.com/tyleruk2000/outpost)'s
documentation: about 1.1 MB of Markdown in 80 guides. Clone Outpost beside this
repository:

```bash
cd ..                       # the folder that holds outpost-model-
git clone https://github.com/tyleruk2000/outpost.git
```

so that `outpost/` sits next to `outpost-model-/`. **New dataset** then offers
`../outpost/docs` as its folder (the screen says so if it is not there). Any folder of
`.md` or `.txt` files works the same way; the lab only reads it.

With a character tokeniser (174 tokens for those guides) and the **Small** preset (4
layers, width 128, about 0.8 M parameters), 600 steps bring the validation loss from 5.2
to about 2.3. How long that takes depends on the machine (the Train screen estimates
it); on an otherwise idle 4-core cloud CPU it took about 80 seconds. Expect text with
the *look* of the guides: Markdown headings and bold marks, tables and code spans,
indented lines, common words (`the`, `and`, `this`, `in`) between invented ones. Do not
expect sentences that mean anything, facts about the guides, or answers to questions. A
megabyte is a speck beside the tens of gigabytes large models read, and a model of a
million parameters has room for spelling and rhythm, not knowledge. A character-level
model can now and then write its unknown token, shown as `�`: that id is in its
vocabulary, though it never appears in the training text. Longer runs, the Medium preset
and a byte-pair tokeniser can make the text more word-like; none of them makes it
reliable.

## The screens

| Screen | What you do | What you see |
| --- | --- | --- |
| **1 Datasets** | Make a dataset from a folder of text or the built-in sample. | Files, sizes, the training and validation split. |
| **2 Tokenisers** | Train a character or byte-pair tokeniser. | The vocabulary, any text as tokens, and BPE's merges replayed one by one. |
| **3 Train** | Choose a preset, adjust any setting, start a run. | Every setting explained, with what happens when it is too low or too high; the model's size. |
| **4 Runs** | Watch, pause, resume, stop or carry on a run. | Live loss, learning rate, gradient norm and speed; samples at each evaluation; per-layer weights and gradients; checkpoints. |
| **5 Explore** | Open a checkpoint, type a prompt, choose a token. | Tokens, embeddings, attention, the residual stream and logit lens, next-token odds, step-by-step generation with the key-value cache, and two checkpoints compared. |
| **6 Chat** | Talk to a checkpoint. | The reply token by token, each token's candidates, and a way into Explore at any token. |

| | |
| --- | --- |
| ![Datasets](docs/screenshots/datasets.png) | ![Tokenisers: byte-pair merge replay](docs/screenshots/tokenisers-bpe.png) |
| ![Train](docs/screenshots/train.png) | ![Runs: a run's loss and learning rate](docs/screenshots/run.png) |
| ![Explore: attention](docs/screenshots/explore-attention.png) | ![Explore: step through](docs/screenshots/explore-step-through.png) |
| ![Chat](docs/screenshots/chat.png) | ![Runs, in the light theme](docs/screenshots/run-light.png) |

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

## Documentation

- [Clear the lab](docs/data-reset.md): preview and delete local learning data from Settings.

- [Walkthrough](docs/walkthrough.md): from an empty app to chatting, screen by screen.
- [Concept guides](docs/concepts/README.md): [tokens](docs/concepts/tokens.md),
  [embeddings](docs/concepts/embeddings.md), [attention](docs/concepts/attention.md),
  [the residual stream](docs/concepts/residual-stream.md),
  [loss and gradients](docs/concepts/loss-and-gradients.md),
  [the optimiser and learning rate](docs/concepts/optimiser-and-learning-rate.md),
  [sampling](docs/concepts/sampling.md), [the key-value cache](docs/concepts/kv-cache.md)
  and [context](docs/concepts/context.md).
  Each has the idea in plain words, the arithmetic with shapes, where to see it in the
  app and where to read it in the code.
- [The guided experiments, measured](docs/experiments.md): what each experiment shows
  at Tiny size on a CPU, with the numbers, and how to measure them again.
- [Use your trained checkpoint outside the lab](docs/export-for-ollama.md) and see what the Ollama export experiment measured.
- [Glossary](docs/glossary.md): every term the app uses.
- [Architecture](docs/architecture.md): processes, data on disk, the API, and why.
- [Contributing](CONTRIBUTING.md): set-up, tests, and the rules for teaching code.
- [Adding a model kind](docs/adding-a-model-kind.md): how a new kind of model plugs in.
- [The design](docs/superpowers/specs/2026-11-28-model-lab-design.md) the lab was built
  from.

## Roadmap

This repository is the first of several projects sharing one framework and one app.
**Only the first is built.**

1. **Scratch lab: a text-generating model.** *Built: this.* Tokenisers, a hand-written
   GPT, training, Explore, inference step by step, and Chat.
2. **Embedding model.** *Not built yet.* A hand-written encoder trained on Outpost's text
   to turn passages into vectors, with a view of the vector space and a search by
   meaning over the guides.
3. **Tuning lab.** *Not built yet.* Load a small open model, fine-tune it on Outpost's
   text, compare before and after, and chat with it.
4. **Further kinds.** *Not built yet; order to be agreed.* A masked-word model
   (BERT-shaped), a classifier, an encoder-decoder (for example, summarising a section to
   its heading).

The socket they will plug into, model kinds and adapters, is in place and tested with a
dummy second kind; see [adding a model kind](docs/adding-a-model-kind.md). Models of
images and sound are out of scope.

## Troubleshooting

**Training, Explore or Chat is slow while the computer is busy.** The lab lets PyTorch
use half of the computer's CPU threads, leaving the rest for everything else. When
every core is busy, PyTorch's threads wait on one another and a small model slows down
badly. Set `MODELLAB_THREADS` to choose the number yourself:

```bash
MODELLAB_THREADS=1 scripts/start.sh   # a busy computer: one thread is plenty for a tiny model
MODELLAB_THREADS=8 scripts/start.sh   # an idle one with 8 or more cores: train faster
```

The device in the header shows the number in use when you point at it.

**A run fails on the Mac's GPU (`mps`).** Apple's GPU backend does not implement
every PyTorch operation, and this lab has not been tested on it. Choose **cpu** as the
device on the Train screen and start the run again.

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
