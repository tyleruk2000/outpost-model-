# Architecture

How the lab is put together: its processes and how data flows between them, what it
keeps on disk, the API, the socket other kinds of model plug into, and why things are
the way they are. The design it was built from, with the full intent and the calls
made along the way, is in
[`superpowers/specs/2026-11-28-model-lab-design.md`](superpowers/specs/2026-11-28-model-lab-design.md).

## Processes and data flow

```
Browser: React + TypeScript web app (web/), built by Vite
   │   HTTP JSON for actions and inspection
   │   one SSE stream (/api/events) for live events
   │   SSE responses from /api/generate and /api/chat
   ▼
One Python process, bound to 127.0.0.1 (server/modellab/)
   ├── FastAPI app (app.py): every route, error handling, and the built web app
   ├── event bus (events.py): in-process publish/subscribe, fanned out to SSE streams
   ├── training worker thread (training/worker.py): at most one run at a time
   ├── download threads (downloads/service.py): a queue, and one thread per transfer
   └── tokeniser processes (tokenisers/bpe_process.py): one child process per byte-pair
       tokeniser being trained, each watched by a thread (tokenisers/store.py)
          │
          ▼
   data directory: plain files (MODELLAB_DATA, default <repo>/data)
```

There is one server process (plus a short-lived child while a byte-pair tokeniser
trains). `scripts/start.sh` builds the web app into `web/dist` and starts the server,
which serves both the API (under `/api`) and the built app on `http://127.0.0.1:8321`
(or `PORT`). Three environment variables configure it: `MODELLAB_DATA` (the data
folder), `PORT` (8321 by default) and `MODELLAB_THREADS` (how many CPU threads PyTorch
may use; half the CPUs by default). In development, `scripts/dev.sh` runs the server and
Vite's dev server on `:5173`, which forwards `/api` to the server, so the browser only
ever talks to one origin on this machine.

A typical journey through the code:

1. **Datasets.** `POST /api/datasets` reads its sources (`datasets/sources.py`): folders
   (`.md`, `.txt`, `.html`, `.htm` and `.pdf`, and any other extension named, as plain
   text), files sent to `POST /api/uploads`, pasted text, the built-in
   `datasets/sample.txt`, a web address (`fetch.py`), one of a few public texts, or one
   split of a dataset on the Hugging Face Hub (`hub.py`: the text columns of its rows,
   from the Hub's own Parquet conversion, a file at a time, decoded with `pyarrow` in
   the child process, stopping at `max_bytes` and recording "first N rows of M"). HTML
   keeps its text; a PDF's text layer is read (a scan is skipped with that reason);
   anything that is not text is skipped with a reason (`extract.py`). Each file is split
   90/10, and characters, words and lines are counted. Source folders are only ever
   read. A small dataset (no PDF, no download, at most 5 MB) is made in the request
   (`builds.py`); any other is listed at once as "building", downloads on a background
   thread and reads its files in a child process (`build_process.py`: a memory cap of
   about 2 GB where the system allows one, ended after 120 seconds), with
   `dataset.progress` events, ending in `dataset.ready` or `dataset.failed`. Only a
   ready dataset can be used. A building dataset can be cancelled, a failed one retried,
   and one nothing uses deleted. *Changed with this:* an older request that names only
   `source_dir` now also reads the `.html`, `.htm` and `.pdf` files in that folder.
2. **Tokenisers.** `POST /api/tokenisers` trains a character tokeniser at once, or
   starts a byte-pair tokeniser in a child process of its own (byte-pair training is
   plain Python, which would otherwise hold the server's interpreter for minutes); a
   watcher thread relays its progress as `tokeniser.progress` events, stores the
   result and ends with `tokeniser.ready` or `tokeniser.failed`.
3. **Training.** `POST /api/runs` checks the settings against the model kind, loads the
   tokeniser, encodes both splits into id tensors, creates the run directory and hands
   a `TrainContext` to the kind's `train` on the worker thread. Every row the loop
   reports (`run.step`, `run.eval`, `run.checkpoint`) is appended to `metrics.jsonl`
   *and* published; status changes are written to `status.json` and published as
   `run.status`. The web app draws the charts from `GET /api/runs/{id}/metrics` and
   appends live rows as they arrive.
4. **Explore.** `POST /api/inspect` loads a checkpoint through the run's kind as an
   adapter, runs one forward pass with a `Capture`, and returns only the parts asked for
   (embeddings, an attention row or one head's pattern, the residual stream and logit
   lens, the odds).
5. **Step through and Chat.** `POST /api/generate` and `POST /api/chat` stream one
   event per generated token, each with its candidates and timings.

Every screen's "Where this happens in the code" panel reads `GET /api/source/{name}`:
the server scans its own source for regions marked `# [excerpt: name]` (see
[CONTRIBUTING](../CONTRIBUTING.md#source-excerpts)).

## The data directory, on disk

All state is files under the data directory: `MODELLAB_DATA` if set, else `data/` in
the repository (git-ignored). After making a dataset, a character and a byte-pair
tokeniser and one run, it looks like this (ids are 12 hex characters):

```
data/
├── datasets/<id>/
│   ├── info.json          the manifest: name, sources (with each address and fetch time), files
│   │                      read and skipped, cleaning steps and their funnel, the record files with
│   │                      sizes, rows and SHA-256, split rule and sizes, fingerprint, preview,
│   │                      statistics, status (building/ready/failed)
│   ├── data/
│   │   ├── train-00000-of-00001.parquet       the first 90% of every file, a row per passage
│   │   └── validation-00000-of-00001.parquet  the last 10% of every file
│   ├── sources/           a copy of each uploaded, pasted or downloaded file, as it came
│   │                      (for a Hub source, the text taken from its rows, not the Parquet files)
│   ├── request.json       what was asked for, kept until the dataset is ready (to retry it)
│   └── encoded/<tokeniser>/
│       ├── manifest.json  dtype, tokeniser hash, each split's tokens, shards and what they were made from
│       ├── train-00000.bin       that split as token ids, flat uint16 (or uint32), made once
│       └── validation-00000.bin  (a byte-pair encode in a child process, shard by shard)
├── uploads/<id>/         an uploaded file and its info.json, until a day after it was last used
├── downloads/
│   ├── <id>.json          a download: address, state, bytes, size and checksum expected and found,
│   │                      validators, attempts, error, what it is for, where it was put, history
│   ├── <id>.samples.jsonl the bytes on disk about once a second, for its speed chart
│   ├── settings.json      speed limit and how many run at once
│   └── files/<id>/<name>.part   the file as it arrives; renamed to <name> once whole and checked
├── tokenisers/<id>/
│   ├── info.json          type, dataset, vocabulary size, status (training/ready/failed), error
│   └── tokeniser.json     char: {"type", "chars"}; bpe: {"type", "merges": [{left, right, count}]}
├── experiments/
│   └── <id>.json          a guided experiment started: catalogue id, title, run ids, its wording then
└── runs/<id>/
    ├── config.json        id, kind, settings, total steps, created_at, experiment tag; written once
    ├── status.json        status, last step, last evaluation's losses, error; rewritten as it changes
    ├── metrics.jsonl      every reported row, one JSON object per line
    ├── checkpoints/
    │   └── step_<N>.pt    model weights, optimiser state, step, config, batch generator state
    ├── snapshots/
    │   └── step_<N>.pt    model weights, step, config: for exploring, not for carrying on
    └── neurons/
        └── step_<N>.pt    neuron index of that step: header, sampled windows, top examples, firing counts
```

For scale: the Outpost guides' dataset is about 1.1 MB of text; a Small run of 600
steps writes about 420 kB of metrics, and each of its checkpoints is 9.6 MB (the
weights are a third of that; AdamW's two running averages are the rest). That run was
set to save every 100 steps; the default is every 250.

A dataset made before records existed has `train.txt` and `val.txt` instead of `data/`
(and may have `encoded/<tokeniser>.<split>.pt`, an older cache, replaced by shards the
next time it is used); it is read as it is, and converted only on request. Each stage
is described in [the data pipeline](data-pipeline.md).

Files are written to a temporary name and renamed into place, and a dataset is built in
a hidden staging folder and renamed, so a reader never sees half a file and a
half-made item is never listed.

## The API, in outline

Every error a person can act on comes back as
`{"error": {"code", "message", "hint"}}` with a suitable status; the message says what
happened, the hint what to do.

| Area | Routes |
| --- | --- |
| System | `GET /api/system` (`device`, `devices`, `torch_version`, `data_dir`, `threads`) |
| Live events | `GET /api/events` (SSE) |
| Datasets | `GET /api/datasets`, `POST /api/datasets` (`{name, sources?: [{type: "folder", path, extensions?} \| {type: "upload", id} \| {type: "text", title, text} \| {type: "sample"} \| {type: "url", url} \| {type: "public", id} \| {type: "hub", id, config, split, column \| columns, max_bytes?, join?}], source_dir?}`), `POST /api/uploads` (multipart, one file, at most 50 MB → `{id, name, bytes}`), `GET /api/datasets/default-source`, `GET /api/datasets/public-texts`, `GET /api/datasets/{id}`, `DELETE /api/datasets/{id}` (not while building or in use by a tokeniser or run), `POST /api/datasets/{id}/cancel`, `POST /api/datasets/{id}/retry`; a new dataset may name `cleaning: [{name, ...options}]` (none by default); `GET /api/datasets/{id}/pipeline` (each stage with its counts and an example of each file format), `POST /api/datasets/{id}/convert` (an older dataset to records, its text files kept), `DELETE /api/datasets/{id}/old-files`, `GET /api/runs/{id}/trained-on` (what a run trained on, and whether that is unchanged) |
| Hugging Face Hub | `GET /api/hub/datasets?search=&limit=20` (`{results, filtered}`: public text datasets with id, description, downloads, likes, licence, size category, gated; `filtered` counts those left out as not text), `GET /api/hub/datasets/{owner/name}?config=&split=` (licence, card, revision, `renamed_from`, configurations with splits, row counts, Parquet sizes, the largest file and whether any of it can be taken now, columns marked text or not, and a 20-row preview). Each fetches from the Hub when called, and only then. A busy or rate-limiting Hub is `hub_busy` (503), never "unusable"; a configuration or split is checked by name against the dataset's own list first |
| Downloads | `GET /api/downloads` (`{in_progress, needs_attention, history, history_total}`), `GET /api/downloads/history?offset&limit`, `GET /api/downloads/plan`, `GET`/`PUT /api/downloads/settings` (`{concurrency, rate_limit_bytes_per_second}`), `POST /api/downloads/pause-all`, `POST /api/downloads/resume-all`, `POST /api/downloads/check` (`{url}` → its size, and whether it needs a download and fits), `GET /api/downloads/{id}` (its page), `POST /api/downloads/{id}/pause`, `/resume`, `/cancel`, `/retry`, `DELETE /api/downloads/{id}` (finished only); events `download.updated`, `download.removed`, `downloads.settings`. See [downloads and tasks](downloads-and-tasks.md) |
| Tasks | `GET /api/tasks` (`{tasks}`: the background work under way and waiting, read-only) |
| Tokenisers | `GET /api/tokenisers`, `POST /api/tokenisers`, `GET /api/tokenisers/{id}`, `GET /api/tokenisers/{id}/vocab`, `GET /api/tokenisers/{id}/merges`, `POST /api/tokenisers/{id}/encode` |
| Model kinds | `GET /api/kinds` (each kind's capabilities, Explore panels and settings form), `POST /api/kinds/{id}/estimate` (`{config}` → `parameters`, `device`, `disk`) |
| Runs | `GET /api/runs`, `POST /api/runs`, `GET /api/runs/{id}`, `GET /api/runs/{id}/metrics`, `GET /api/runs/{id}/losses` (losses and samples only, with `tokens_per_step`, for comparing runs), `POST /api/runs/{id}/pause`, `…/resume`, `…/stop`, `…/continue`, `DELETE /api/runs/{id}`, `DELETE /api/runs/{id}/snapshots` |
| Experiments | `GET /api/experiments/catalogue`, `POST /api/experiments` (`{catalogue_id, dataset_id, tokeniser_id, variant_tokeniser_id?, overrides?}` → the record with its two `runs`), `GET /api/experiments`, `GET /api/experiments/{id}` |
| Explore | `POST /api/inspect`, `POST /api/runs/{id}/encode`, `GET /api/runs/{id}/vocab`, `GET /api/runs/{id}/vocab-map`, `POST /api/runs/{id}/neighbours` |
| Generation | `POST /api/generate` (SSE), `POST /api/chat` (SSE) |
| Code excerpts | `GET /api/source`, `GET /api/source/{name}` |

Anything else under `/api` is a `not_found` error; any other path gets the web app.

The essentials of the main requests and answers:

- **A run** (`GET /api/runs/{id}`; also the answer to starting, pausing, resuming,
  stopping and carrying on a run, and each item of `GET /api/runs`): `id`, `kind`,
  `config` (the settings), `status` (`queued`, `running`, `paused`, `stopped`,
  `finished`, `failed` or `interrupted`), `step` (the last step reported),
  `total_steps`, `checkpoints` (the steps with a full checkpoint), `snapshots` (the
  steps with a snapshot), `steps_available` (both, for Explore), `disk_bytes` (what its
  folder holds), `last_train_loss`
  and `last_val_loss` (the latest evaluation's, or null), `error`
  (`{code, message, hint}` or null), `created_at`, `experiment` (`{id, name, role}`
  with `role` `baseline` or `variant`, for a run started from a guided experiment, or
  null) and `queue_position` (1 for the next to train, null unless queued).
  `POST /api/runs` takes `{kind, config}`; while another run trains, the new run is
  `queued` (at most 10 wait: `queue_full`).
- **`POST /api/inspect`** takes `run_id`, `step` (null for the latest checkpoint), the
  prompt as `text` *or* `ids` (exactly one), `position` (null for the last token),
  `parts` (any of `embeddings`, `attention_row`, `attention_layer`, `layers`, `odds`),
  `layer` and `head` for `attention_layer`, and `temperature` and `top_k` for `odds`.
  It answers with `tokens`, `arch`, `truncated`, `unknown`, `position` and each part
  asked for.
- **`POST /api/generate`** takes `run_id`, `step`, the prompt as `text` *or* `ids`
  (exactly one), `max_new_tokens` (up to 500), `temperature`, `top_k`, `seed`,
  `use_cache` and `forced` (step index to token id).
- **`POST /api/chat`** takes the same sampling options and `messages`, a list of
  `{role: "you" | "model", text}` ending with yours.

Set `"private": true` in `POST /api/datasets` to mark a dataset as private. A run
records the dataset's flag as `config.trained_on.dataset_private`, along with its name
and id. The record stays with the run when it is continued or the dataset is unavailable.
For these runs, `POST /api/chat` and `POST /api/generate` require `"confirm_private": true`.
Without confirmation, they return HTTP 403 with `private_training_data` and name the
dataset before loading the model or opening a stream.

In the OpenAI-compatible API, `GET /v1/models` and `GET /v1/models/{model}` include a
`privacy_warning` with `code`, `dataset_id`, `dataset_name` and `message` for models
trained on a private dataset. The warning names the dataset because a model may repeat
its contents word for word. `POST /v1/chat/completions` responds with HTTP 403 and
the error code `private_training_data` before loading the model or opening a stream
unless the request includes `"confirm_private": true`. Clients using the OpenAI Python
SDK can send this field with `extra_body={"confirm_private": True}`.

**Live events** on `/api/events`, one JSON object per `data:` line, with a comment line
every 15 seconds when nothing happens:

| Type | Fields | When |
| --- | --- | --- |
| `run.status` | `run_id`, `status`, `error` | a run is queued, starts, pauses, resumes, stops (or leaves the queue), finishes or fails |
| `run.step` | `run_id`, `step`, `loss`, `lr`, `grad_norm`, `tokens_per_s` | after every training step |
| `run.eval` | `run_id`, `step`, `train_loss`, `val_loss`, `sample`, `layers` | at every evaluation |
| `run.checkpoint` | `run_id`, `step` | when a checkpoint is saved |
| `tokeniser.progress` | `tokeniser_id`, `done`, `total` | every 16 merges of a byte-pair tokeniser |
| `tokeniser.ready` | `tokeniser_id` | a tokeniser has been stored |
| `tokeniser.failed` | `tokeniser_id` | a byte-pair tokeniser's training failed |
| `dataset.progress` | `dataset_id`, `stage`, `label`, `done`, `total` (and `source` while downloading) | `stage` "download": at most ten times a second while a source downloads (bytes; `total` null when the server does not say); `stage` "read": after each file is read (files); for a Hub source also "decode" (rows of one Parquet file) and "rows" (rows taken so far of the split's) |
| `dataset.ready` | `dataset_id` | a dataset that downloaded something is complete |
| `dataset.failed` | `dataset_id` | it could not be made, or was cancelled; the dataset's `error` says why |

**The streaming endpoints**, `/api/generate` and `/api/chat`, answer with their own
`text/event-stream`: one event per generated token (`index`, `token`, `candidates`, `ms`,
`cache_used`, `computed_positions`, `reused_positions`), then
`{"done": true, "text", "total_ms"}`. Chat sends `{"prompt"}` first, the exact script
the model was given, and stops at the first token holding a new line. Anything wrong
with a request is refused before the stream starts; a failure while writing ends the
stream with an `{"error": {...}}` event.

## Model kinds and adapters

The framework does not assume a text generator. A **model kind**
(`kinds/base.py` `ModelKind`) declares its settings form, its checks, its training
loop, what a trained model can do (`capabilities`, such as `"generate"`) and which
Explore panels apply. Runs, checkpoints, datasets, tokenisers, live events and the Train
screen are shared. Kinds register in `kinds/registry.py`; each run stores its kind's id.

Explore and Chat talk to a trained model through an **adapter**
(`ModelAdapter`: describe, tokenise, forward with optional embeddings, attention and
residual streams, and the embedding table; `GeneratingAdapter` adds `unembed` and
`generate`). The hand-written GPT (`kinds/gpt_kind.py`) is the only kind built so far.
How to add another is in [adding a model kind](adding-a-model-kind.md).

The deeper views are optional **abilities** (`ABILITIES` in `kinds/base.py`): a kind
lists the ones it can offer at best (`ModelKind.abilities`, in `GET /api/kinds`), and a
loaded model the ones its build allows (`ArchInfo.abilities`, in every `arch`), with a
sentence saying why for each one it lacks (`ArchInfo.unavailable`). A GPT built without
the causal mask offers no surprise; one without residual connections cannot be split
into components; one without MLPs has no neurons. `require_ability` refuses the rest
with `ability_unavailable`, using that sentence. A
`ComponentAdapter` adds `components` (each embedding, head, attention bias and MLP's own
addition to the residual stream, and the final norm's scale), `mlp_activations`,
`neuron_readout` (what a layer's neurons write, and how the stream is read out as
scores), and an `ablation` argument to `forward` and `generate` (`model/edits.py`). The
GPT's adapter reads these with forward hooks on the model's own modules.

The **neuron index** (`inspect/neurons.py`) is built on request, one at a time, on a
background thread: it reads up to 2,000 windows of a run's training text through one
checkpoint and keeps each neuron's strongest passages and firing rate in
`runs/<id>/neurons/step_<N>.pt`, with `neurons.progress` events as it goes. It goes
with its step: deleting snapshots or carrying a run on past a step removes it.

`modellab/lab.py` is a small public module for using a trained run from Python outside
the app (`open_lab().load(run_id, step)`, then `encode`, `forward`, `decode`). Importing
it starts nothing and does not import the app.

## Why things are the way they are

- **Files, not a database.** Everything a person makes is a folder they can open, copy,
  back up or delete by hand: text, JSON and PyTorch files. There is one user and little
  data, so a database would add a dependency and hide the state for no gain.
- **One run at a time, and a queue.** Training uses all of a laptop's CPU or GPU; two
  runs would each go at half speed and make timings meaningless. A run started (or
  carried on) while another trains waits as `queued`, and the next queued run starts
  whenever the active one ends, however it ends. The queue is not a separate file: it
  is the runs whose status is `queued`, first in, first out by when each joined it (a
  run carried on joins at the back), so it survives a restart. The next run's inputs
  load without holding up other requests or the lab's start. A queued run whose
  dataset or tokeniser has gone, or whose settings no longer pass, is marked failed
  when its turn comes. Stopping a queued run takes it out of the queue.
- **Training in a thread of the server process.** No job queue or second process to
  install or keep alive. Pause and stop are honoured between steps, so a step is never
  cut in half. A run cut off by the server stopping is marked `interrupted` next time
  and can carry on from its last checkpoint, drawing the same batches.
- **Inspection and generation on the CPU.** They are one forward pass, or a few hundred
  small ones, for small models: quick enough on a CPU, and it leaves the accelerator to
  a training run that may be using it.
- **Token ids, not text, between steps.** Step through sends the token ids the model
  wrote back to the server (`ids` instead of `text` on `/api/generate` and
  `/api/inspect`), not the decoded text. Re-encoding text can cut it differently from
  how the model wrote it (with BPE, half a character, or two tokens that encoding would
  merge), and every panel would then show a different input from the one the model
  generated from. Chat does the same: `/api/chat` builds the script as token ids, line
  by line, and a finished earlier reply is sent back with its own `ids` (from its `done`
  event), which go into the script exactly as the model wrote them; the `prompt` event
  carries the ids the model read. Its link into Explore carries those ids in the
  address (`ids=`, which Explore uses instead of `text`), up to a length an address can
  safely hold; past that the link carries the text alone and says that Explore cuts it
  into tokens again. With a character tokeniser ids and text give the same tokens.
- **Only 127.0.0.1, and outbound requests only when asked.** The server listens on this machine only,
  and `modellab/hosts.py` refuses, before any route (API, event stream or web page), every
  request whose `Host` is not `127.0.0.1`, `localhost` or `[::1]` with any port
  (`bad_host`, 400) and every request whose `Origin`, when there is one, is not a page on
  one of those names (`bad_origin`, 403). Listening on 127.0.0.1 keeps other machines
  out; the name check keeps out web pages that rebind their own name to 127.0.0.1. The
  Vite dev server's page (`http://127.0.0.1:5173`) passes, as it is on a loopback name.
  The app reaches the internet only as the direct result of something the person does:
  fetching a web address or a public text for a dataset, checking a file's size,
  searching, opening or taking a dataset from the Hugging Face Hub (huggingface.co and
  its dataset viewer, datasets-server.huggingface.co, and the storage hosts their
  downloads redirect to, each checked like any other address). A download the person
  started keeps going by itself, pausing and trying again, and carries on when the lab
  starts again unless they paused or cancelled it: that is the only thing that happens
  on the network at start-up. No fonts, scripts or analytics from a CDN, and FastAPI's
  own documentation pages (which load from a CDN) are switched off. A fetch is http or
  https only; every address
  the name resolves to, and every redirect (at most 5), must be on the public internet
  (never loopback, private, link-local or otherwise reserved, so a pasted address cannot
  read the lab's own API or the router) and the connection goes to the address checked;
  50 MB is counted as the bytes arrive; the first byte must come within 30 seconds, the
  rest at 50 kB a second or more over any 20 seconds, and all of it within 10 minutes,
  held to by a watchdog that shuts the connection. A download (`downloads/`) goes
  through the same checks on every attempt and resumed range, with its own time rules:
  no limit on the whole, and a stall (under 1 kB a second for a minute) tried again
  after a wait rather than failed. The tests
  fetch from a server on this machine; the end-to-end test blocks and fails on any
  request off the machine.
- **No black boxes.** The model, tokenisers, training loop and sampler are written out;
  PyTorch supplies tensors, autograd, a few basic layers, `F.cross_entropy`, `F.gelu`,
  `F.softmax` and AdamW. A test checks no ready-made transformer, attention, trainer or
  tokeniser is imported.
