# Architecture

How the lab is put together: its processes and how data flows between them, what it
keeps on disk, the API, the socket other kinds of model plug into, and why things are
the way they are. The design it was built from, with the full intent and the calls
made along the way, is in
[`superpowers/specs/2026-11-28-model-lab-design.md`](superpowers/specs/2026-11-28-model-lab-design.md).

## Processes and data flow

```mermaid
flowchart TD
  accTitle: Model lab processes and files
  A[Browser and bundled guides] --> B[FastAPI server]
  B --> C[Training worker and saved run queue]
  B --> D[Background data, token and download work]
  B --> E[CPU inspection and generation]
  C --> F[Local run records and selected file locations]
  D --> F
  F --> E
```

`scripts/start.sh` builds the React and TypeScript web app into `web/dist`.
FastAPI serves it with the JSON API at `/api` and a shared server-sent event
stream at `/api/events`. Generation and Chat have their own response streams.
The default listener is `127.0.0.1:8321`. `PORT` changes the port,
`MODELLAB_DATA` selects the catalogue folder and `MODELLAB_THREADS` controls
the PyTorch CPU thread budget. In development, `scripts/dev.sh` uses Vite on
port 5173 to serve the browser and forward API calls to port 8321.

1. **Datasets.** The source request can name folders, uploads, pasted text,
   the sample, a URL, public texts, Hub Parquet rows, a bounded site crawl,
   an Outpost library, a Model lab dataset export or a ZIM archive. The
   pipeline extracts text, records skips, optionally cleans it, and writes
   or links training and validation records. Local folder text can be read
   in place or copied. Large or remote builds run in background work, with
   a child process for file reading and decoding where needed. Only ready
   datasets can supply training. A build can be cancelled or retried.
   [Data pipeline](data-pipeline.md)
2. **Tokenisers.** The character tokeniser learns its IDs in the request
   for training splits of up to 50 million characters. A larger split
   returns a tokeniser in the training state while a background thread
   finishes it. Byte-pair tokeniser training runs in a child process, watched
   by a server thread. It reports progress and writes the finished rules.
   The dataset and tokeniser pair can also produce reusable encoded shards.
3. **Training.** The worker validates settings, prepares the token sources and
   hands a `TrainContext` to the run’s model kind. One run owns the training
   slot at a time. A paused run still owns it. Waiting runs are persisted
   as `queued` and start in queue order when the worker can run them. Kept
   checkpoints supply optimiser and batch state for continuing. The worker
   records step, evaluation, checkpoint and status events. Hardware and
   optional phase timings have their own readings.
4. **Explore.** Inspection opens a saved step through the model kind’s
   CPU adapter. Requests ask for specific captured values or run a bounded
   calculation such as Walkthrough, attribution, ablation, Surprise or
   Timeline. The neuron index is a separate background task. The Learning
   path’s neuron arithmetic follows one real MLP row from one saved GPT.
5. **Generation.** Step through and Chat reuse a saved model. Each event
   supplies one token, candidates and work done. Chat also returns the
   exact script and retained context. Settings can expose a separate
   OpenAI-compatible chat API under `/v1`.

The **short training experiment** uses the ordinary run queue with a fixed Tiny
CPU recipe: 24 updates and full saved states at 0, 12 and 24. Admission is
`POST /api/training-lesson/runs`, with a ready dataset ID and matching tokeniser
ID. The server stamps the lesson version into both settings and recorded
provenance. Each saved state includes its exact loss/sample observation and
evaluation recipe; publication follows the atomic checkpoint save. Step 0
contains the real initial weights and random state, so continuing it restores
that saved state rather than rebuilding a new model.

New ordinary full GPT saves after an update carry a versioned `training_rng`
receipt naming the actual training device. With active CPU dropout, the separate
`cpu_rng` tensor records the dropout stream after the last completed update.
`batch_rng` records batch sampling. The CPU worker validates and restores the
recorded streams before continuing. When an older ordinary save lacks dropout
state, Continue uses a fresh stream from seeded model construction. An exact
capture then reports the historical state as unavailable. CPU dropout continuity
uses a compatible runtime on the CPU, and accelerator RNG remains unrecorded.

`POST /api/runs/{id}/training-lesson` compares two ordered saved steps from a
settled lesson run. It captures both file versions before reading either,
checks the opened files and rechecks both versions before returning. With one
model in memory at a time, it runs identical retained input IDs through each
model and returns actual next-token probabilities, one embedding coordinate
and available exact-step observations. It checks the stored private-data flag
before loading weights. Missing measurements stay unavailable, and a matched
loss claim requires matching saved evaluation recipes and immutable input
evidence. The original dataset need not still be mounted to inspect this
recorded comparison.

The **scratch passage encoder** is the `embedding` model kind. It uses the same
run queue and storage controls, with a typed corpus input instead of a GPT
dataset/tokeniser pair. Its character table is fitted on all train-split
passages and eligible training questions, before taking input prefixes.
One bidirectional layer produces hidden rows, masked mean pooling
combines real positions, and unit normalisation produces a 32-coordinate
vector. A shared encoder reads each question and passage separately. Training
uses all permitted positives and reviewed negatives for each selected question.

Each full encoder checkpoint retains its immutable corpus and judgements,
token table, training manifest, weights, optimiser and random state. The
bounded reader verifies these against the run before restoring it. Train and
validation rank observations are saved with the weights; `run.embedding_eval`
is only a refresh hint carrying the exact saved revision and safe counts.
Encoder observations do not populate GPT loss/perplexity measurements.

The three explicit POST operations under `/api/runs/{id}/embedding/` are
`inspect`, `next-update` and `evaluate`. They share a bounded inspection slot,
require run-scoped acknowledgement for private evidence, and recheck selected
file revisions before returning. Replay changes an isolated clone. Evaluate
compares two exact full states on a fixed question and candidate inventory;
final questions require a deliberate post-run measurement. Missing saved
observations stay unavailable. Query/passage inspection, replay, evaluation
and Continue verify the lab's saved corpus bundle. Manual text embedding can
use the checkpoint's weights and token table without that catalogue bundle;
it then returns no corpus rank observation.

The terminal encoder example uses an explicitly separate offline data folder
and the ordinary worker. Its in-process ownership guard prevents concurrent
standalone train and resume calls on the same canonical folder from
interrupting one another.
The offline folder must not also be used by another app or training process.
[Encoder calculations and workflow](embedding-training.md)

**Guides** renders the repository’s learner Markdown and known source links
from bundled files. Code panels use `GET /api/source/{name}` for marked
regions in the running server. Reproduce this supplies bounded Python
and JSON snippets from known templates. [Source excerpts](../CONTRIBUTING.md#source-excerpts)

## The data directory, on disk

The local catalogue is files under `MODELLAB_DATA`, or the repository’s
git-ignored `data/` folder by default. This example shows the main entries
for locally placed files.

```
data/
├── settings.json          chat API and MCP server switches, location registrations and benchmarks, archive identity
├── access-token           owner-only token when network mode is enabled
├── fleet-key              owner-only fleet key, made at the first start with MODELLAB_FLEET_PEER=1
├── fleet-machine-id       this lab's fleet identity (a machine's, or a control lab's at its first add)
├── fleet/                 the fleet's records (folders 0700); Delete lab data removes it, never the two files above
│   │                      on a control lab:
│   ├── machines/<identity>.json  name, address, pinned identity, short key id, last check and its time
│   ├── keys/<identity>.key       that machine's fleet key, owner-only (0600), never shown again
│   ├── sends/<request id>.json   one send: what was shown and confirmed, the step reached, errors, resends
│   ├── outbox/<request id>/dataset.zip  the export a send would upload; removed once accepted or ended
│   ├── runs/<identity>/<run id>/ a remote run: record.json (what was sent), status.json (last report),
│   │                             metrics.jsonl and hardware.jsonl (the copy as fetched, each row with its time)
│   │                      on a machine:
│   ├── incoming/          uploads being received, unpacked and built into datasets
│   └── received/          <control lab>/runs/<run id>.json (who sent each run); requests/ and refused/
│                          (each request id's outcome, so a repeat gives the same answer)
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
│   ├── received.json      only on a machine, for a dataset a control lab sent: that lab's identity
│   │                      and name, when, and the announced split hashes; never part of info.json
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
│   ├── tokeniser.json     char: {"type", "chars"}; bpe: {"type", "merges": [{left, right, count}]}
│   └── received.json      only on a machine, for a tokeniser a control lab sent: that lab's identity
│                          and name, when, its hash and the dataset's split hashes; never part of info.json
├── embedding_corpora/
│   ├── bundles/<pair_id>.jsonl  immutable sources, passages, questions and grades
│   └── staged/outpost-docs/    verified local copy of selected pinned documentation
├── knowledge_bases/
│   ├── snapshots/<id>/      evidence.json and summary.json for prepared text and word statistics
│   ├── searches/<id>/       the question, ranked candidates and score calculations
│   └── comparisons/<id>/   exact model input, original output and terminal state
│   └── thinking/<id>.json   one thinking run: exact Ollama request, timed pieces, counts, answer check
│   └── learn_lookup/<id>.json  one learn-or-look-up comparison: every answer, input, search and check; weight digests and costs
├── courses/<course id>.json  progress through one course: steps done, answers kept for review, the step to continue from
├── agents/runs/<id>/     record.json (trajectory, verdicts, answer, check) and calls/NNN-request.json, NNN-response.json, the exact bytes
├── ngram/<id>.json       a saved count model, frozen tokeniser and both split fingerprints
├── experiments/
│   └── <id>.json          a guided experiment started: catalogue id, title, run ids, its wording then
└── runs/<id>/
    ├── config.json        id, kind, settings, total steps, created_at, experiment tag; written once
    ├── status.json        status, last step, last evaluation's losses, error; rewritten as it changes
    ├── metrics.jsonl      training rows, one JSON object per line
    ├── hardware.jsonl     hardware samples and optional completed training-phase intervals
    ├── environment.json   GPT runs made since 21 December 2026 only: lab, PyTorch and Python versions,
    │                      devices, operating system, processor, threads when the run was queued; written once
    ├── checkpoints/
    │   └── step_<N>.pt    model weights, optimiser state, step, config, batch generator state
    ├── snapshots/
    │   └── step_<N>.pt    model weights, step, config: for exploring, not for carrying on
    └── neurons/
        └── step_<N>.pt    neuron index of that step: header, sampled windows, top examples, firing counts
```

With a named token or weights location the local records retain the chosen
location’s identity. The selected location holds the encoded shards or saved
weights in a lab-managed folder. Linked datasets retain references to their
sources. The catalogue records an archive in `runs/<id>/archive.json`. Storage
can archive eligible runs’ local weights, leaving their settings and metrics
local. Reconnect the original location to read any external files. A snapshot
can supply Explore or Chat. A full checkpoint can also be used for continuing
training or for One step from local storage or a connected named weights
location. Restore an archived run before using either action.
[Storage and training time](storage-and-timing.md)

A dataset made before records existed has `train.txt` and `val.txt` instead of `data/`
(and may have `encoded/<tokeniser>.<split>.pt`, an older cache, replaced by shards the
next time it is used); it is read as it is, and converted only on request. Each stage
is described in [the data pipeline](data-pipeline.md).

Files are written to a temporary name and renamed into place, and a dataset is built in
a hidden staging folder and renamed, so a reader never sees half a file and a
half-made item is never listed. A record written whole goes through `downloads/safefs.py`:
`Folder.write` in a folder already open, or `write_atomic` and `write_json_atomic` by
path. Both write `.<name>.tmp` without following a link. `write_atomic` and
`write_json_atomic` by default, and `Folder.write` when asked (`durable=True`), fsync the
file and its folder before saying it is saved, so a run's `status.json` and `config.json`,
a tokeniser's files, a local shard manifest and a dataset's `info.json` survive a power
cut alike once their folder exists. (A newly made run or tokeniser folder is not itself
fsynced into its parent, so a power cut just after one is made can still lose it whole.) A run rewrites `status.json` at every reported step; the fsync added about
0.1 ms to each (median, on the owner's Mac on 25 December 2026, with the machine busy),
where a one-layer model of width 16 on the CPU took about 13 ms a step.

Each N-gram fit writes one versioned JSON artefact under `ngram/`. Its header records the model ID, original dataset identity and privacy, tokeniser bytes, input fingerprints, smoothing amount and fit measurements. Ordered sparse rows hold histories, their totals and positive next-token counts. Publication validates a temporary file before renaming it. An export downloads those same checked bytes. Inspection and generation can reopen that file independently. Held-back evaluation verifies the original catalogue, sources and encoded splits and, for a comparison, one saved causal GPT step. Evaluation results belong to the current job. [Count model guide](concepts/ngram-baseline.md)

### Search corpus snapshots

`embeddings/` prepares immutable `PairBundle` records. Source families are
assigned to train, validation or final before extraction. Passage identities
bind source locations and text; corpus identities add extraction and split
settings; bundle identities also bind questions, grades and privacy. All are
content-derived. Original UTF-8 bytes remain reconstructible from stored text,
including byte-order marks and line endings. Plain text preserves literal
markup-looking lines; Markdown uses its section reader.

The compiler validates exact and lexical cross-split overlap, explicit
no-answer declarations, grading coverage and usable training alternatives.
Missing judgements remain unknown. Canonical JSONL exports preserve source
text and questions; private exports require acknowledgement. Label-only imports
produce a new private bundle. Saving never overwrites an existing damaged
bundle; the catalogue reports unavailable entries beside healthy records.

Preparation is bounded and uses one build slot. Preview returns the proposed
corpus identity; save checks that the source still produces that identity.
An idle reset includes the lab-owned corpus collection. Reset does not follow
import paths back to original folders. Originals deliberately stored underneath
a lab-owned collection still fall within that collection’s deletion scope; keep
source folders outside those collections to preserve them. Pinned Outpost preparation reads
only a verified lab-owned stage; the browser cannot choose a Git checkout or
run staging commands. [Corpus lesson](embedding-lab.md)

## The API, in outline

### A fleet of machines

Two sides, in `server/modellab/fleet/`. A lab started with `MODELLAB_FLEET_PEER=1` is a
machine: `peer_auth.FleetPeerMiddleware` checks every request under
`/api/fleet/peer/v1/` (header syntax, protocol, key id, the HMAC-SHA256 signature over the
headers and the body's hash, then the target, time and nonce) before any body is read, and
signs every answer after that. Fleet protocol 2 signs the target, the identity of the
machine a request is for, so a machine refuses a request signed for another
(`fleet_wrong_machine`); only an add's first `hello` names none
(`docs/superpowers/specs/2026-12-26-fleet-protocol-target-binding-design.md`). The path
keeps `v1` so that a lab on protocol 1 answers with its protocol mismatch. The operations are `hello`, `status`, `have` (`peer_routes.py`),
receiving a dataset export and a tokeniser (`peer_data_routes.py`, `peer_receive.py`), and
queuing, reading and stopping the runs a control lab sent (`peer_run_routes.py`,
`received.py`); a sent run joins the machine's own queue through the same admission checks
as the browser's. A received dataset is an ordinary dataset with one more file,
`received.json` (`datasets/received_mark.py`), which the Datasets screen, the retry
refusal and the machine's rules for its sender read. It is kept beside `info.json`, not
in it, because `DatasetInfo` is stored whole and the source-locked GPT-2 preparation
admits a dataset only if its `info.json` equals that record exactly
(`server/tests/test_dataset_record_shape.py`). A received tokeniser has its own
`received.json` (`tokenisers/received_mark.py`) for the same reason: `TokeniserInfo` is
read with `TokeniserInfo(**record)`, by the source-locked training worker too
(`server/tests/test_tokeniser_record_shape.py`). A machine keeps at most 16 received
tokenisers and 16 received datasets from one control lab and 48 of each in all (`peer_receive.py`), takes a run from a
control lab only within the size limits of `run_limits.py` (context, tokens a step,
steps, parameters, and its estimated peak memory while training, `kinds/memory.gpt_training_peak`, activations counted, 1 GiB more for a run it would train on MPS, against half the memory it reports),
and keeps at most 30 sent runs from one control lab and 100 in all, stopped ones
included; only its person deleting one frees a place. The control lab is any lab: its browser API under `/api/fleet/`
(`controller_routes.py`) adds and checks machines (`machines.py`), previews and advances
sends (`send.py`), follows, stops and copies remote runs (`remote_runs.py`) and compares
them (`compare.py`). It connects to a machine only while answering a request from its own
page, through `client.FleetClient` (address rules in `addresses.py`, at most 8 exchanges at
once, 15 s each, 120 s for an upload), and reads every answer through `schemas.py`. No
machine ever connects to a control lab. [A fleet of machines](concepts/a-fleet-of-machines.md)
explains it with a measured example.

### Knowledge-base lab

Knowledge-base lab reads a ready dataset's checked saved splits. Preparation
copies bounded records and their source labels, cuts Unicode character spans,
counts normalised words and seals the snapshot. An expected digest connects
the save to its preview. The evidence store publishes verified local files
atomically and remains separate from the training corpus and runs.

Search reads one snapshot and writes a receipt. BM25 uses its lexical
statistics. The scratch encoder reads a pinned checkpoint to calculate
question and passage vectors for this search and records their exact values
and cosine scores. A two-axis PCA view fits valid passage vectors and projects
the question into the same basis. The full vector search determines the ranks.
The answer stage reads a saved search. It adds checked
selected text to the baseline input and runs both arms with one pinned
model and matching settings. The native adapter uses the GPT sampler.
The optional Ollama adapter sends validated messages to the operator's
loopback daemon. It records payloads and reported values, while internal
tokenisation and actual window fit remain unverified.

Every Ollama call the lab makes goes through one transport,
`server/modellab/knowledge/ollama_transport.py`: the knowledge-base lab and the
thinking lesson (`OllamaProvider` in `ollama.py`, which reads bounded JSON and NDJSON
and checks the model's tag and digest before and after generating), Outpost chat's
replay, the agents lab and the speed, size and quality lesson's reference reply
(`edge/ollama_reference.py`) (`stream_chat`, which sends a body's exact bytes to
`/api/chat` and keeps the reply's bytes as they arrive). It holds the guards they
share: a numeric loopback address only (`endpoint`), no proxy settings from the
environment, no redirects, an identity encoding, the cloud-alias filter for installed
models (`local_tag`, `remote_fields`, `installed_models`) and the refusal without
`MODELLAB_OLLAMA_LOCAL_ONLY=1` (`local_only_required`). Its one constants block names
each wait and byte budget with its reason: the knowledge-base calls wait at most 60 s
for the next bytes and 180 s in all, with 2 MiB per reply; the replay (`REPLAY`) waits
120 s for the next bytes and 15 minutes in all (Stop ends it sooner) and keeps up to
8 MiB; its warm-up (`WARM_UP`) is read as it arrives, at most 64 KiB and 3 minutes;
the agents lab (`AGENTS`) sends with `stream: false` and so waits up to 180 s for the
first byte, 4 minutes in all, with 2 MiB; the lesson's reference reply (`EDGE_REFERENCE`)
streams at most 64 tokens, 120 s for the next bytes, 4 minutes in all, 1 MiB, and its
`/api/show` and `/api/ps` calls (`EDGE_METADATA`) 30 s and a minute. On the synchronous clients every socket wait
(the connect, each write, each read) is cut to the time left before the overall limit,
so the limit ends a request whatever the daemon does (silent, headers or body a byte at
a time, a request it never reads), with the caller's time-limit message; a read wait
that ends first is reported as "Ollama is not answering". The knowledge provider reads the local-only statement when the
lab starts; the replay and the agents lab read it on each request.

The API prefix is `/api/knowledge`.

| Method and suffix | Input and result |
| --- | --- |
| `GET` at the prefix | Paged `snapshots`, `searches` and `comparisons` lists and `limits`. Supply independent `snapshot_after`, `search_after` and `comparison_after` cursor values as needed. |
| `POST /preview` | `dataset_id`, `recipe` with `size` and `overlap`, and optional `confirm_private` produce the proposed snapshot and digest. |
| `POST /prepare` | Same fields plus `expected_digest` start snapshot preparation. |
| `POST /search` | `snapshot_id`, `question`, `retrieval`, `top_k` and optional `confirm_private` start retrieval. Retrieval is `{kind:"bm25"}` or `{kind:"scratch_encoder",run_id,step,expected_revision}`. |
| `POST /models/pin` | `kind` (`native` or `scratch_encoder`), `run_id`, `step` and optional `confirm_private` read the exact saved revision. |
| `POST /ollama/connect` | An empty object asks the operator-configured daemon for its version and eligible local installed completion models. |
| `POST /prompt-preview` or `POST /prompt` | `search_id`, `selected_chunk_ids`, `model`, `generation`, `window_policy`, `mode` and optional `confirm_private` return exact input and its digest. Model is `{kind:"native",run_id,step,expected_revision}` or `{kind:"ollama",model,digest}`. |
| `POST /compare` | Same selection plus `expected_prompt_digest` start generation. |
| `GET /work/{id}` or `DELETE /work/{id}` | Read status or request Stop. The prepare, search and compare POSTs return this work object with HTTP 202. A terminal job may offer `result_id`, including a saved failed or cancelled comparison. |
| `GET /{collection}/{id}` or `POST /{collection}/{id}/export` | Read exact saved evidence or download its JSON. Export of a private record requires `confirm_private:true`. |
| `GET` or `POST /api/deletions/knowledge-{snapshot,search,comparison}/{id}` | Deletion goes through the shared preview and confirmation (below): the preview lists the dependent evidence in the store's order, the token binds it, and the store's receipted removal deletes exactly that cascade. Dataset originals and models are outside this deletion. |

One active operation holds its work slot through publication and finalisation.
Reset waits for idle. A comparison stores a recovery record with verified
input before generation. If the lab is interrupted, it can reopen that input
as a failed comparison without calling the model again. It cannot recover
unsaved output. A stopped job can keep actual partial evidence. Knowledge-base
records count towards Storage and are covered by the lab's reset preview.
Comparison exports are private because questions and answers can include user
data. The local or network-mode app uses one shared catalogue.
[Routes](../server/modellab/knowledge/routes.py) · [Terminal example](knowledge-base-lab.md#run-the-lesson-from-terminal)

**Thinking on and off** (`/api/thinking`) asks an installed local Ollama model one of
five authored questions with Ollama's `think` field true or false. Connect reads the
models and their chat templates and marks the lines that switch thinking. A run holds
the knowledge-base work lease, streams into a job the screen polls (`GET` or `DELETE
/api/thinking/jobs/{id}`), and saves the exact request, each streamed piece with the
lab's arrival time, Ollama's counts and the answer check under
`knowledge_bases/thinking/`. Stop keeps the text that arrived. Opening the screen
contacts nothing. [Thinking models](concepts/thinking-models.md)

**Learn or look up** (`/api/learn-lookup`) trains three small GPTs in the server
process on the CPU (a base on practice text, one from scratch and a copy of the base on
the lesson's notes), asks seven fixed questions of four arms (scratch, base alone, base
trained on the notes, base with BM25 retrieval), then asks again after a note changes
with a retrained copy. It holds the knowledge-base work lease, reports its stage to a
job the screen polls (`GET` or `DELETE /api/learn-lookup/jobs/{id}`) and saves one record
under `knowledge_bases/learn_lookup/`; no model files are kept. Stop saves nothing.
[Learn or look up](concepts/learn-or-look-up.md)

### Courses

**Courses** (`/api/courses`) keeps the learner's progress through the courses on the
server: `GET /api/courses/progress` reads every course's record, `POST
/api/courses/{course}/steps` records one step (seen, done, right or wrong, and whether
it was answered in review) and writes `courses/<course id>.json` whole under a temporary
name before renaming it into place. The lessons themselves are typed content in the web
app (`web/src/content/courses/`); its content test writes
`server/modellab/courses/manifest.json`, so the server accepts only real course, lesson and
step ids. A do-it step is recorded as done only when its named check in
`server/modellab/courses/checks_*.py` passes against what the lab holds now (`POST
/api/courses/{course}/{lesson}/{step}/check` runs it without recording anything). Storage
lists each course's record under Other saved records and deletes it with the shared
preview-then-confirm deletion (`course-progress`); Delete lab data removes the folder.
`POST /api/courses/chat-script` lays a system line and one message (each at most 200
characters) out as the lab's chat lays them out for a run (`chat.routes.script_with_system`,
the same function the chat API uses for a system message), with that run's tokeniser: the
exact text, every token's ID and which tokens are which line. It only tokenises: no model
is loaded or run and nothing is saved.
`POST /api/courses/word-scores` scores a question (at most 200 characters) against a saved
knowledge-base snapshot with the knowledge-base lab's own `rank_bm25`, word by word, and
`POST /api/courses/meaning-scores` ranks it with a scratch encoder's saved step
(`rank_dense`, holding the one encoder-inspection slot) beside BM25; both refuse a private
snapshot or encoder unless `confirm_private` is a real `true`, and save nothing.
`POST /api/courses/agent-loop` reads a saved browser-agent run step by step and rebuilds the
messages the agent loop sends after each action with `browser_runs.messages_to_send`,
measuring them with every page and with only the latest page; it reads the record only.
`POST /api/courses/agent-try` sends at most 12 actions through `agents.browser.Browser.act`
on a fresh copy of the shop that lives only in the request, stops at Confirm order (never
approved there) and applies a task's check to the state it leaves; nothing is saved and no
model is called.
`POST /api/courses/agent-request` runs the browser agent's own loop (`browser_runs.agent`)
for one task on an unsaved copy of the shop, with a stand-in for the model that asks for
the task's first scripted action and then for none, and returns the two requests the loop
sent (every message with its role); no model is called and nothing is saved.
`POST /api/courses/chat-reply` has a run answer one message with a system line before it,
at temperature 0, for at most 40 tokens, by the chat API's path (`chat.routes.prepare_chat`,
`reply_steps`), with its context length and the script's and system line's token counts so
the course can say when the line was cut off the front of what the model read; a run
trained on private data needs `confirm_private`, and nothing is saved.
`POST /api/courses/rag-input` lays a saved word search's question and kept passages out as
the knowledge-base lab's model input (`knowledge.prompts.assemble_text`) without a model;
a private snapshot or search needs `confirm_private`. `meaning-scores` also sums every
passage's cosine (`every_cosine`).

### Embedding corpus preparation

`/api/embeddings/bundles` lists saved records and bounded unavailable-record
warnings. The authored, preview, prepare and JSONL-import actions build or save
bounded input. Each saved bundle exposes paged passages and questions, exact
source excerpts, grades, exact-identifier lookup and confirmed private export.
The route does not train or query an encoder. Catalogue pagination counts both
healthy and unavailable records, so clients follow `next_after` even when a
page contains no healthy entries.



### Isolated Outpost recorder

Model lab launches an unchanged, disposable Outpost and a local Ollama in separate offline Docker network namespaces. Outpost’s relay accepts only its session’s fixed model routes. It crosses a private Unix socket to a recorder beside Ollama. The lab controls these processes through fixed local Docker commands. Opening the screen reads local status and saved evidence. Model downloads, Prepare, Start, Check, document import, questions, cancellation and Stop setup each require a user action. [Runtime layout](../runtime/recorder/README.md)

The recorder writes its manifest and raw model exchange files in `captures/<session_id>/` inside the lab’s data directory. The host writes document records, turn bindings and independent confirmed Outpost rows there. The paired `recorder/` directory holds runtime ownership and preparation state. Stopping the temporary runtime preserves captures. Deleting a stopped capture removes its evidence. An idle data reset includes both directories in the preview. [Recorder guide](outpost-recorder.md)

The explicit model preparation action uses `POST /api/recorder/model-assets`.
It shares the recorder worker and task board with setup operations. Its temporary
Ollama container can reach the registry and accepts fixed control requests
only on its own loopback listener. The host verifies staged files, publishes
the curated tag into the shared Ollama store and remembers the runtime image
identity. The offline experiment uses the published files read-only.
[Model preparation](../server/modellab/recorder/model_assets.py)

The screen reads `GET /api/recorder` for status and history and `GET /api/recorder/sessions/{sid}` for one capture. Operation receipts carry an ID. Events named `recorder.operation` signal admission, cancellation requested and settlement. The task board lists active operations. The host’s confirmed Outpost result at `/turns/{tid}/result` beneath the session can survive an interrupted capture. The session’s `/exchanges/{eid}/{kind}` route supplies a bounded preview or exact attachment and `/export` supplies a settled session ZIP. A saved capture is deleted through the shared preview, `/api/deletions/recorder-session/{sid}` (below). [Recorder routes](../server/modellab/recorder/routes.py)

### Outpost chat: context and comparison

`server/modellab/outpost_chat/` reads recorder captures; it never changes them. The context view (`GET /api/outpost-chat/context/{sid}/{eid}`) splits one saved native chat request into labelled parts (system prompt, tool definitions, earlier turns, retrieved passages, the question, tool calls and results). When the request's model is in the local Ollama model folder with the checked Qwen3 template, it reads the tokeniser from the start of the GGUF model file (`tokeniser.py`, settings only), writes the template out part by part (`template.py`) and counts tokens per part (`context.py`), checking the total against Ollama's `prompt_eval_count`. Tool definitions are worked out from Ollama's total, because Ollama's text for a tool list could not be reproduced. [Concept guide](concepts/context-and-comparison.md)

`POST /api/outpost-chat/sets` freezes recorded turns into a case set in `outpost_chat/sets/` (the exact request bytes, base64, with their SHA-256). `POST /api/outpost-chat/sets/{id}/runs` replays each saved request to each chosen installed model with only `model` changed, in one background thread (`outpost-chat-replay`), and saves the exact request and response bytes in `outpost_chat/runs/{id}/`. It needs `MODELLAB_OLLAMA_LOCAL_ONLY=1` (the operator's statement, not a check), as the knowledge-base lab's generation does. Requests go model by model; an optional loading request per model (`warm_up`) is saved as `warmup-{n}.request` and `.response`. Replies to questions that are word for word in Outpost's `apps/server/test/eval/questions.ts` (read-only, from the checkout beside the lab or `MODELLAB_OUTPOST_CHECKOUT`; git is asked read only for the commit and tree state) are graded by a re-implementation of Outpost's judge (`outpost_eval.py`), which translates each JavaScript pattern construct by construct and refuses any it does not translate; the rest wait for `PUT /runs/{id}/grades`. A case set (with its comparisons) or one comparison is deleted through the shared preview and confirmation (`outpost-chat-set`, `outpost-chat-comparison` in `deletion_evidence_kinds.py`): the token is bound to the listing and its sizes, so a comparison that grew or was graded since the preview is refused as stale; one lock (`_custody`) covers the deletion, the start of a comparison and saving grades, and a running comparison refuses with `deletion_busy`. A comparison saved as running that no run in this lab is behind (the lab was closed or killed during it) is saved as `interrupted` when the lab starts (`settle_left_running`), with its saved replies kept, and reads that way if it could not be saved. `GET /api/outpost-chat/models` asks Ollama for its installed models only when the person presses a button.

### Agents lab

`server/modellab/agents/` runs a local Ollama model in a loop with three read-only tools over authored data in `fixtures/` (`tools.py`: `calculate` without `eval`, `lookup_note`, `read_file`), each request checked by the host before it runs. It has its own Ollama client (`ollama_tools.py`), because the knowledge-base client refuses replies with `tool_calls`, but it goes through the lab's one Ollama transport (`knowledge/ollama_transport.py`, described with the knowledge-base lab), so it has the same guards. `POST /api/agents/runs` starts one batch at a time in a thread named `agents-run` (workers are `agents-worker-*`; the data reset waits for both): a pattern (`runner.py`: fixed workflow, tool-use loop, ReAct, plan then execute) or the team (`team.py`: planner, parallel workers, gather in code, judge, single agent) on a fixed task (`tasks.json`, checked by `tasks.py`), repeated with seed 1, 2, 3 and so on. Every request and reply is saved byte for byte in `agents/runs/<id>/calls/`, with its SHA-256 in the record. `GET /api/agents/runs/{id}/calls/{n}/context` reads a saved request with the Outpost chat context code (`outpost_chat/context.py` `describe`); `.../{request|response}` returns the saved bytes. Reading a run never calls the model or a tool. `DELETE /api/agents/active` stops a batch between calls. [Concept guide](concepts/agents.md)

Workflows (`workflows.py`, data in `workflows.json`) are a third kind of batch on the same `Run`: one call with the facts, prompt chaining with gates in code, routing, parallel sections and votes (threads named `agents-worker-*`), evaluator-optimiser, and an approval point. Each run's record gains `workflow.stages`, the steps the screen draws. An approval run saves its pending action with state `waiting` and ends its thread; `POST /api/agents/runs/{id}/approval` writes one line to `agents/runs/<id>/notes.txt` (or nothing, on rejection) and refuses a second decision; `GET .../note` reads the file back. [Concept guide](concepts/agentic-workflows.md)

Browser runs (`browser.py`, `browser_runs.py`, tasks in `browser_tasks.json`, pages in `fixtures/shop/`) are a fourth kind of batch on the same `Run`. `browser.py` is a simulated browser with no network code: it renders the authored HTML with the run's state filled in, reads it with `html.parser` into a numbered observation, and checks each action (`click`, `type_text`, `submit`, `go_back`) before doing it; only the shop's own paths open. The model chooses one action per call through Ollama's `tools` field, or a fixed script acts by element text with no model. The shop's state is saved as `agents/runs/<id>/site-state.json` after every action, and the task's rule is checked on it. Clicking Confirm order saves the run as `waiting`; `POST /api/agents/runs/{id}/approval` rebuilds the browser from that file and clicks once (or not). [Concept guide](concepts/browser-agents.md)

MCP runs (`mcp_runs.py`, tasks in `mcp_tasks.json`) are a fifth kind of batch on the same `Run`. The agent's MCP client (`mcp_client.py`) builds each MCP request's exact bytes and hands them to the lab's MCP handler (`mcp_server/protocol.py` `handle`) in this process; it imports no network library and never opens a socket; it serves the authored practice records (`fixtures/practice_records.json`) or, while the `mcp_server` setting is on, this lab's own records. Exchange 1 of a run is `tools/list`; each `tools/call` passes the host's checks (`mcp_tools.py`) and is saved as `calls/NNN-mcp-request.json` and `-response.json`. Method `tool_loop` sends the listed tools as Ollama's `tools` field; method `code_mode` (`code_mode/pattern.py`) puts a typed interface written from the listing (`code_mode/interface.py`) in the system message, takes the first fenced program from the reply and runs it in a child process (`code_mode/host.py`, `child.py`) whose interpreter (`code_mode/interpreter.py`) walks the parse tree of a small Python subset with step, size, time and tool-call limits; model text never reaches `exec`, `eval` or `compile`. `GET /api/agents/mcp` gives the tasks, methods, limits and the interpreter's rules; `POST /api/agents/mcp/list` lists one source's tools with the exact bytes; `GET /api/agents/runs/{id}/mcp/{n}/{request|response}` returns a saved exchange; `GET /api/agents/mcp/compare` groups the saved MCP runs by task, method, model, digest, source and every setting but the seed, with medians, ranges and the fewest calls each task allows. Only calls to this lab's own records enter the MCP server's call log. [Concept guide](concepts/agents-and-mcp.md)

### Shared endpoints

Every error a person can act on comes back as
`{"error": {"code", "message", "hint"}}` with a suitable status; the message says what
happened, the hint what to do.

| Area | Routes |
| --- | --- |
| System | `GET /api/system` (`device`, `devices`, `torch_version`, `data_dir`, `threads`) |
| Limits | `GET /api/limits` (read-only, the same for every request): `generation`, each kind's sampling limits (`gpt`, `microscope_sample`, `ngram`, `ollama`, `knowledge`) with each setting's `minimum`, `maximum`, `default` and `whole`, a whole number beyond 2^53 − 1 written as a decimal string; and `text`, each text field's limit in UTF-8 `bytes` (and `characters` where the route counts both). Defined once in `server/modellab/generation_limits.py` and `text_limits.py`, which every route validates with; the web app's fields read them from here |
| Live events | `GET /api/events` (SSE) |
| Datasets and uploads | `GET` or `POST /api/datasets`, `GET /api/datasets/{id}` (deleted through `/api/deletions/dataset/{id}`, below), `POST /api/uploads` (one multipart file, at most 50 MB), plus dataset `/pipeline` and `/sample` (GET), `/search`, `/export`, `/cancel`, `/retry`, `/convert` (POST) and `/old-files` (DELETE). `GET /api/runs/{id}/trained-on` reads recorded training provenance. |
| Hugging Face Hub | `GET /api/hub/datasets?search=&limit=20` (`{results, filtered}`: public text datasets with id, description, downloads, likes, licence, size category, gated; `filtered` counts those left out as not text), `GET /api/hub/datasets/{owner/name}?config=&split=` (licence, card, revision, `renamed_from`, configurations with splits, row counts, Parquet sizes, the largest file and whether any of it can be taken now, columns marked text or not, and a 20-row preview). Each fetches from the Hub when called, and only then, and only with the header `X-Modellab-Page: 1` that the lab's own page sends (see Explicit outbound actions below). A busy or rate-limiting Hub is `hub_busy` (503), never "unusable"; a configuration or split is checked by name against the dataset's own list first |
| Downloads | `GET /api/downloads` (`{in_progress, needs_attention, history, history_total}`), `GET /api/downloads/history?offset&limit`, `GET /api/downloads/plan`, `GET`/`PUT /api/downloads/settings` (`{concurrency, rate_limit_bytes_per_second}`), `POST /api/downloads/pause-all`, `POST /api/downloads/resume-all`, `POST /api/downloads/check` (`{url}` → its size, and whether it needs a download and fits), `GET /api/downloads/{id}` (its page), `POST /api/downloads/{id}/pause`, `/resume`, `/cancel`, `/retry`, `DELETE /api/downloads/{id}` (finished only); events `download.updated`, `download.removed`, `downloads.settings`. See [downloads and tasks](downloads-and-tasks.md) |
| Tasks | `GET /api/tasks` (`{tasks}`: the background work under way and waiting, read-only) |
| Tokenisers | `GET /api/tokenisers`, `POST /api/tokenisers`, `GET /api/tokenisers/{id}`, `GET /api/tokenisers/{id}/vocab`, `GET /api/tokenisers/{id}/merges`, `POST /api/tokenisers/{id}/encode` (vocabulary, merges and encoding support opt-in `with_revision=true` for a matching content identity), `POST /api/tokenisers/lesson` (bounded in-memory fitting and encoding for the guided lesson, without catalogue writes) |
| Model kinds | `GET /api/kinds` (each kind's capabilities, Explore panels and settings form), `POST /api/kinds/{id}/estimate` (`{config}` → `parameters`, `device`, `disk`, `memory`, and for a GPT `training_peak`: the sent-run check's estimated peak while training, `fleet/run_limits.training_peak`, for the device this lab would train on, with this machine's memory) |
| Runs | `GET` or `POST /api/runs`, `GET /api/runs/{id}`. Read `/metrics`, `/losses`, `/hardware` or `/phases` under a run. Post to `/pause`, `/resume`, `/stop`, `/continue` or `/one-step`. A run, or only its snapshots, is deleted through the shared preview, `/api/deletions/run/{id}` and `/api/deletions/run-snapshots/{id}` (below). `GET /api/schedule/preview?learning_rate=&warmup_steps=&steps=` returns the learning rate for each step from `lr_at`, the function the loop calls (every step up to 1,000, then evenly spaced steps plus the turning points); it reads and changes nothing. |
| Checkpoint retention | `POST /api/runs/{id}/retention/preview` (read-only: the saved files and what a policy would remove), and `/check`, `/propose`, `/apply` and `/settle`, which refuse with `retention_not_enrolled` unless the data folder was enrolled by hand. See below. |
| Experiments | `GET /api/experiments/catalogue`, `POST /api/experiments` (`{catalogue_id, dataset_id, tokeniser_id, variant_tokeniser_id?, overrides?}` → the record with its two `runs`), `GET /api/experiments`, `GET /api/experiments/{id}` |
| Explore | `POST /api/inspect` for the selected values, plus POST `/api/inspect/trace`, `/api/inspect/attribution` and `/api/inspect/surprise`. Run-scoped routes return tokenisation, vocabulary, neighbours, maps, neurons and timelines. Under `/api/runs/{id}/neurons`, `GET /layer` reads a layer's indexed firing counts, `POST /stop` stops that step’s active build and `POST /calculation` returns the complete row arithmetic for the Learning path. |
| Generation | `POST /api/generate` (SSE), `POST /api/chat` (SSE) |
| Settings and access | `GET` or `PUT /api/settings`, `GET /api/settings/reset-preview`, `POST /api/settings/reset`; `POST /api/access` exchanges the token for the sign-in cookie and `POST /api/access/sign-out` tells this browser to drop it (other browsers stay signed in); `GET /api/roots` and `GET /api/browse` supply shared folder lists in network mode. |
| Storage | `GET /api/storage`, `GET` or `POST /api/storage/locations`. Post to a location's `/benchmark`; runs have `/archive` and `/restore` POST actions. `/api/storage` returns the stored items and `rest`: one row per other top-level entry of the data folder (embedding corpora, saved n-gram models, model trees, notes, downloads, settings and the files of the item folders the items do not count), measured without following a link, so the two add up to the data folder once; "Where the space goes" draws both. |
| Deleting saved records | `GET /api/deletions/{kind}` lists a kind's saved records with sizes measured now; `GET /api/deletions/{kind}/{id}` previews one deletion (each file or folder inside the data folder, its files and bytes, what still uses it, work running on it, and a `token`); `POST /api/deletions/{kind}/{id}` with `{token}` deletes exactly that listing. See "One way to delete" below. Kinds: `practice-attempt`, `thinking-run`, `upload`, `embedding-corpus`, `minilm-file`, `model-tree`, `agent-run`, `notes-snapshot`, `ngram-model`, `tokeniser`, `dataset`, `run`, `run-snapshots`, `recorder-session`. |
| OpenAI-compatible chat | `GET /v1/models`, `GET /v1/models/{model}`, `POST /v1/chat/completions` after the setting is enabled. |
| MCP server | `POST /mcp` (read-only tools over runs and datasets, `mcp_server/endpoint.py`) only while the `mcp_server` setting is on; off, `/mcp` is answered as a path the lab does not have. On, it takes only POST with JSON from this computer, or in network mode from another computer with the access token as a bearer token, and refuses any `Origin`, a `Sec-Fetch-Site` other than `none`, forwarding headers and repeated security headers. `GET /api/mcp-server` gives the switch, who may call and the last 100 calls, kept in memory only. |
| Code and examples | `GET /api/source`, `GET /api/source/{name}`, `GET /api/snippets`, `POST /api/snippets/{name}`. |
| Outpost chat | `GET /api/outpost-chat`, `GET /api/outpost-chat/models`, `GET /api/outpost-chat/outpost-questions`, `GET /api/outpost-chat/context/{sid}/{eid}`, `POST /api/outpost-chat/sets`, `GET /api/outpost-chat/sets/{id}`, `POST /api/outpost-chat/sets/{id}/runs`, `GET /api/outpost-chat/runs/{id}`, `POST /runs/{id}/stop`, `PUT /runs/{id}/grades`, `GET /runs/{id}/evidence/{index}/{request,response}`, `GET /runs/{id}/warm-up/{n}/{request,response}`; deletion through `/api/deletions/outpost-chat-{set,comparison}`. |

Unknown `/api` paths return `not_found`. The separate `/v1` router handles
chat API errors. Other paths can serve the browser app and bundled assets.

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
- **`POST /api/inspect`** takes `run_id`, `step` (null for the latest saved step), the
  prompt as `text` *or* `ids` (exactly one), `position` (null for the last token),
  `parts` (any of `embeddings`, `attention_row`, `attention_layer`, `layers`, `odds`),
  `layer` and `head` for `attention_layer`, and `temperature` and `top_k` for `odds`.
  It answers with `tokens`, `arch`, `truncated`, `unknown`, `position` and each part
  asked for.
- **`POST /api/generate`** takes `run_id`, `step`, the prompt as `text` *or* `ids`
  (exactly one), `max_new_tokens` (1 to 500, 100 by default), `temperature`, `top_k`, `seed`,
  `use_cache` and `forced` (step index to token id). A recorded Chat continuation
  supplies `expected_revision`, a concrete saved step and exact retained IDs.
- **`POST /api/chat`** takes the same sampling options and `messages`, a list of
  `{role: "you" | "model", text}` ending with yours. Native Chat offers optional
  `inspect_reply` for the revision and draw evidence and `measure_inference` for
  process-scoped measurements. Both are off by default at the API.
- On the lab's own GPT, `POST /api/generate` keeps to a limit of 1.2 trillion estimated
  multiply-adds (`generation_limits.py GENERATION_MAX_MACS`, sized so every preset can
  write a full 500-token request with any byte-pair or whole-word vocabulary, or a
  character one of up to 8,743 characters; the microscope, Runs scoring and the Knowledge lab keep
  to 600 million, `MAX_MACS`), estimated before the stream as the sampler runs
  (`step_macs`), and refuses a request over it with HTTP 413 and
  `generation_work_limit`, whose hint says how many new tokens fit. `POST /api/chat`,
  `POST /v1/chat/completions` and `POST /api/courses/chat-reply` do not apply the
  limit: a chat reply's maximum is a ceiling that ends at its first line break, and a
  long conversation would otherwise stop working on larger models.
- **`POST /api/chat/inspect-token`** checks `run_id`, `step`, `revision`, the exact
  retained `ids` and current `confirm_private` before returning a reconstruction.
  **`POST /api/chat/check-point`** checks the same inputs and returns decoded
  starting text, tokens and architecture for a deliberate continuation.

Set `"private": true` in `POST /api/datasets` to mark a dataset as private. A run
records the dataset's flag as `config.trained_on.dataset_private`, along with its name
and id. The record stays with the run when it is continued or the dataset is unavailable.
For these runs, `POST /api/chat` and `POST /api/generate` require `"confirm_private": true`.
Without confirmation, they return HTTP 403 with `private_training_data` and name the
dataset before loading the model or opening a stream.

In the OpenAI-compatible API, `GET /v1/models` and `GET /v1/models/{model}` include a
`privacy_warning` with `code`, `dataset_id`, `dataset_name` and `message` for runs
whose training input is marked private. This includes runs with only an initial
save at step 0. A model trained on the named dataset may repeat parts of its
writing word for word. `POST /v1/chat/completions` responds with HTTP 403 and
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
`{"done": true, "text", "total_ms"}`. Raw generation also records whether the
model was ablated. Chat’s first event contains the script, IDs, segments and
initial context window. Each Chat token includes the `reply_prefix`, decoded
by the tokeniser from all generated IDs so far and formatted as the displayed
reply. Incomplete UTF-8 uses a replacement character until another ID completes
it. The final event includes the reply IDs. Chat ends at a newline if one is
generated before the work limit. Anything wrong
with a request is refused before the stream starts; a failure while writing ends the
stream with an `{"error": {...}}` event.

Opt-in native measurements appear in the `measurement` field of the prompt,
token and final events. Version 1 covers server wall intervals, process CPU
time, prompt and generated counts, and resident memory sampled at least 100 ms
apart. A final event can carry up to 600 sample rows and an aggregate of later
readings. The browser can keep the last received summary after Stop. These
process measurements are separate from the model's per-step compute times and
Ollama's provider-reported counters.

Chat, Explore and the microscope share one receipt in the browser tab. The URL
contains an opaque key. A person can export the retained conversation as local
version 1 JSON and import one file of up to 2 MiB with explicit permission.
Opened files are labelled as imported evidence. The file carries no live tab
key or consent and reading it contacts no model service.

### One way to delete

`server/modellab/deletion.py` is the lab's shared preview-then-confirm deletion, and
`web/src/components/ConfirmDeletion.tsx` its page half. A kind of record
(`deletion_kinds.py`) says which files and folders inside the data folder one deletion
removes, which saved records still point at each (from the records themselves, such as a
run's `pair_bundle_id`), and what work may be using it. The preview measures each item
without following any link and returns a token: an HMAC-SHA256, keyed with a secret
chosen when the process started, of the listing and the time it was issued. The
confirmation lists again under one lock (and the kind's own lock), and deletes only when
nothing is working on it, the token is under ten minutes old and matches the new listing
exactly, and nothing uses any item. Each item is renamed to `.deleting-confirmed-<32 hex>`
in its own folder, then removed; a link inside is removed as a link. A removal cut short
by a crash leaves that hidden entry behind. The next start (`deletion.finish_interrupted`,
called by `create_app`), and the next confirmation of any kind, under the same lock as
every removal, empty exactly that name in the folders the kinds declare (`Kind.staging`);
the confirmation's reply says how many it finished (`finished`). The preview changes
nothing: as the retention plan puts it, a read-only preview never performs recovery or
deletion, and start-up may finish a removal already confirmed. Only a
confirmed removal makes the name (the knowledge store's own `.deleting-<32 hex>` and
anything else are left alone), a link with the name is never followed or removed, and
nothing outside those folders is looked at.

Model copies and the work made from them (`deletion_model_kinds.py`): the GPT-2 copies
(`gpt2-assets/<id>`), GPT-2 preparations, the Qwen copy (`chat-tuning-assets/<revision>`;
the chat lesson's prepared inputs beside it stay), and own-example Qwen preparations and
training runs, each with its job folder in the archive or work folder. Their users come
from the saved records (a GPT-2 run's lineage names its copy and preparation revision, a
preparation's `info.json` its copy, a chat lesson run and own-example records the Qwen
asset revision, a training run its preparation); an unreadable record counts as a user.
Their custody lock takes the training worker's one heavy model slot
(`training/auxiliary.operation`, which also checks that every earlier native job's child
is recorded as ended), so no queued or running run, GPT-2 job, own-example job or chat
lesson run can start while the files are removed; the GPT-2 kinds also take the asset
service's lock or the storage transfer lock, and the Qwen copy the chat assets'
operation. A deleted GPT-2 copy is dropped from the asset service (`forget`).

A kind's `staging` place may hold a `*` part, which stands for each plain folder at that
level (`("notes", "*", "snapshots")`), so a record kept one folder deeper per owner is
covered too. A kind that already had its own receipted removal passes `delete`: the
helper does the preview, token, locks and checks, then calls that removal in place of
its own rename (tokenisers: `staged_delete`; datasets: `store.delete_dataset`, which also
removes the dataset's token files on named locations and forgets its downloads;
temporary uploads: `staged_delete`, finished at start-up as the uploads' old route's was).

The kinds today: knowledge practice attempts, temporary uploads, embedding corpora (with
their grading draft), MiniLM exports, ONNX comparisons and older development reports,
thinking runs, worked-steps runs (`thinking-steps-run`: `knowledge_bases/thinking_steps/<id>.json`,
refused while a worked-steps run trains), model trees (`model_tree/<id>/`, refused while a tree grows or while
another tree or a run's settings name it), agents lab runs (`agent-run`:
`agents/runs/<id>/` of any kind the store holds, refused while its batch is going or
while a durable run started again from it names it in `copy_of`; the agents lab's lock
is held), notes snapshots (`notes-snapshot`, id `<collection>-<n>`: the snapshot's
folder and only the page text no other snapshot of the collection names, none when
another manifest cannot be read; refused while a dataset's source names
"<collection>, snapshot <n>"; the collection records its highest number in
`highest-number` so a later import never reuses it), saved n-gram models
(`ngram-model`, refused while work is on it), tokenisers (refused while training or
while a run names it) and datasets (refused while being built, converted or read, or while a
tokeniser or run names it). Storage lists practice attempts, thinking runs, worked-steps runs,
learn-or-look-up comparisons (`learn-lookup-run`), embedding corpora, MiniLM files, chat model exports
(`chat-export`: one saved step's export folder, refused while an Ollama import runs; a model
already imported stays in Ollama), model trees and notes snapshots under "Other saved records";
temporary uploads are listed with the datasets and as Storage rows, both deleted through
the preview. Agents runs are deleted beside the shown run in the agents lab,
n-gram models on the n-gram page, tokenisers in Storage and datasets on their page and in
Storage. The older direct `DELETE /api/datasets/{id}`, `/api/tokenisers/{id}` and
`/api/ngram/models/{id}` routes, which skipped the preview, were removed on 6 December 2026
once nothing but their own tests called them, and `DELETE /api/uploads/{id}` after
security review 5: these four are deleted only through the
preview and confirmation, whose refusals are `deletion_busy` (training, building,
converting or read) and `deletion_in_use` (a tokeniser or run names it); an upload a
dataset is being made from is still refused with `upload_in_use`. A run whose settings
cannot be read still refuses its dataset's or tokeniser's deletion with `run_references_unknown`
(409), as before. What changed with the move: a dataset, tokeniser or upload folder replaced
by a link is now refused with `deletion_not_ours` (409) and the link and what it points to
stay (the old dataset route removed the link; the old tokeniser and upload routes answered
404); a saved n-gram model file that is a symbolic link or a FIFO is refused the same way,
and one that is a hard link loses only its own name. The GPT-2 and Qwen model
copies, own-example preparations and own example sets are now (`deletion_model_kinds.py`,
above). An own example set (`qwen-example-set`: `qwen-examples/examples_<32 hex>/`) is
refused while an own-examples preparation, training run or comparison names its
`examples_revision` (an unreadable record counts), and while a read of that set is open
(`qwen_data.reading`; a read of another set does not count); reads open the files under
`qwen_data.DATA_LOCK`, which the deletion holds, so a read that starts during a removal waits
and then finds the set gone.

Runs, their snapshots and recorder captures moved onto the helper on 18 December 2026
(`deletion_run_kinds.py`; `recorder-session` in `deletion_kinds.py`), and their direct
`DELETE /api/runs/{id}`, `/api/runs/{id}/snapshots` and `/api/recorder/sessions/{sid}`
routes were removed. Each passes its own removal as `delete` (`TrainingWorker.delete` and
`delete_snapshots`, `RecorderService.delete`), which checks everything again under the
worker's or the recorder's lock, so every refusal those routes had still reaches the page
with its own code (an archive that is not connected, a transfer under way, an interrupted
removal, a GPT-2 publication waiting for recovery, a recorder store paired elsewhere). What
the preview can see first is shown before the button: a run that trains or waits in the
queue, an archived run's snapshots, a recorder session still running or unsettled; their
confirmation is refused with `deletion_busy`. A run's deletion also reaches outside the
data folder (its copy in the archive folder, its weights on a named location): the kind
names that in words (`Kind.elsewhere`), the page lists it under the measured items, and
the token binds those words; a deletion whose files are all outside (the snapshots of a
run that keeps its weights on a named location) is still previewed and confirmed. What
changed with the move: a run folder replaced by a link is refused with `deletion_not_ours`
(the old route removed the link), and deleting the snapshots of a run that has none is
`deletion_not_found` (the old route answered 200). A capture's catalogue is listed on
Storage under "Other saved records".

Outpost chat case sets and comparisons and knowledge-base evidence (snapshots, search
receipts, answer attempts) moved onto the helper on 18 December 2026
(`deletion_evidence_kinds.py`), and their own preview and delete routes were removed.
Knowledge passes `store.delete` with the previewed cascade as `delete`, under the
knowledge service's lock; a damaged record or an unfinished recovery still refuses with the
store's own codes. Nothing outside the three knowledge collections depends on that evidence
(searched on 19 December 2026; course progress names what a passed step found but nothing
reads it back), so its preview lists nothing that uses it; `test_deletion_knowledge.py` fails when code
outside the knowledge package starts naming it. Not on it yet: the lab's
folder on a storage location keeps its totals check (its page uses the shared component). Two
removals stay on their own stricter protocols on purpose, as the helper's docstring
says: Delete lab data (`reset_data.py`: an expiring preview of the whole data folder and
a typed phrase) and retention's removal of saved steps (`training/retention/`:
enrolment, preview, check, proposal, apply and settle).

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
with `ability_unavailable`, using that sentence. Walkthrough and One step use
the hand-written GPT’s operations directly. Timeline compares observations
from a sequence of saved steps. The Learning path’s complete neuron calculation
is GPT-specific even when another kind can expose an activation index.

A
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

- **Files as records.** Text, JSON and saved weights can be inspected and
  backed up as files. Include the local catalogue with external placements
  when taking a backup. Use Storage and Settings to remove lab-managed data.
- **One canonical JSON form for digests.** A digest one module writes and another checks
  matches only if both encode the value alike, so `modellab/canonical.py` holds the form:
  `canonical_bytes` and `digest` (keys sorted, no spaces, UTF-8) for anything new, and
  `canonical_ascii` and `digest_ascii`, the same with every character past ASCII escaped,
  for the records first hashed that way (a tokeniser's fitting input, a native tuning
  receipt, the N-gram artefact and the fleet's remote-run copies), whose stored digests
  must not change. `file_sha256` hashes a file. Code under a source lock keeps its own
  copy until it is accepted again; a few older records hash JSON with the default spacing
  (a dataset's fingerprint, retention records) and keep it for the same reason.
- **One place that knows where the lab's folders are.** The server runs from a folder
  holding `server/modellab/` beside `runtime/`, `examples/` and `web/`: a checkout, a copy
  unpacked with `git archive`, or `/app` in the container. `modellab/paths.py` works out
  `PACKAGE`, `SERVER` and `REPOSITORY` once, from its own resolved file, and every module
  that reads those folders starts from them (`tests/test_repository_paths.py` pins what each
  resolves to, in a checkout and in a copy placed elsewhere). Source-locked modules keep
  their own computation of the same folder, and the scripts in `scripts/` find `server/`
  themselves to make the package importable.
- **Public names between modules.** A module uses another module's names only if they have
  no leading underscore; `tests/test_private_imports.py` lists the exceptions left (in
  source-locked files, the retention modules' uses of helpers in `storage`, `inspect` and
  `training`, `hardware._disk_free`, which the locked training worker calls by that name, and
  helpers shared by modules of one package) and fails on a new one.
- **The catalogue lock has its own package.** `modellab/catalogue/` (`admission`, `runtime`,
  `owner`) lets one running lab own an enrolled data folder while other processes read it,
  and keeps that lab's lease until its background work has settled; datasets, tokenisers,
  runs, Explore and downloads all use it, so it is not part of checkpoint retention, which
  lives in `training/retention/`. Until lab-hhq.22 these were `modellab/retention_*.py` and
  `training/retention_*.py`. The old top-level names still import as the same module
  objects (`sys.modules` aliases): `retention_host` and `retention_runtime` for the
  source-locked files that import them, and `retention_admission` for the enrolment command
  the Storage page shows. The retention package's continuation proof child is started as
  `modellab.training.retention.continuation_worker`.
- **One run at a time, and a queue.** Training uses all of a laptop's CPU or GPU; two
  runs would each go at half speed and make timings meaningless. A run started (or
  carried on) while another trains waits as `queued`, and the next queued run starts
  when the worker is free and the queue can proceed. A low-disk stop can hold the queue. The queue is not a separate file: it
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
  carries the ids the model read. Its link into Explore keeps the retained ids in this tab’s memory, with a reference
  in the address. A reload requires reopening the Chat point. A reply from an older
  server that supplied only text identifies the re-encoding. With a character tokeniser ids and text give the same tokens.
- **Local access by default.** The server checks Host and Origin before
  serving pages or APIs. The loopback listener accepts loopback names, for
  example `127.0.0.1` or `localhost`. A request that names an Origin must come
  from the address it was sent to: the same scheme, name and port as its Host.
  A page served by another program on the same computer, on another port, is
  refused. A request with no Origin, such as one from curl, is checked on its
  Host alone. A browser also marks where a request came from in `Sec-Fetch-Site`:
  an `/api` or `/v1` request it marks `cross-site` or `same-site` is refused
  (`cross_site_request`), whatever its Origin, because an image, a script or a
  link on another site sends a GET with no Origin. The lab's own pages send
  `same-origin` and the address bar `none`; curl and the lab's scripts send no
  such header and pass on Host and Origin as before. Every response, refusals and
  static files included, carries `X-Frame-Options: DENY` and a
  Content-Security-Policy (`hosts.CONTENT_SECURITY_POLICY`) with
  `frame-ancestors 'none'`, so no other page can show the lab in a frame and
  take the person's clicks. The policy allows scripts, styles, fetches and event
  streams from the lab only, `data:` images (the page icon, the guides' Mermaid
  diagrams shown as images, the code editor's underlines) and inline styles
  (Mermaid, d3 and the code editor add them while they work); nothing from
  another address. `e2e/content-security-policy.spec.ts` loads every screen under
  it and fails on any violation. In opt-in network mode the configured
  addresses and shared roots define what can be reached. The browser signs
  in with a session cookie and non-loopback chat API calls use a Bearer token.
  The right token or cookie is accepted even from an address that is being slowed
  for wrong attempts, and loopback is never counted. The cookie is derived from the
  token, so replacing the token file signs every browser out. A proxy that serves
  the lab over `https://` and forwards plain `http://` fails the Origin check and is
  not supported.
  The Settings API switch controls availability. The listener, request and
  access checks control who can reach it. [Run on another machine](running-on-another-machine.md)
- **Explicit outbound actions.** Dataset and download requests check remote
  HTTP(S) addresses and redirects. Fetching, crawling, Hub lookups and Outpost
  library reads follow their own allowed paths. A request that makes the lab
  connect out is a POST (which a browser sends with its Origin, so another site's
  is refused), or a GET that needs the header `X-Modellab-Page: 1`, which only the
  lab's own pages send (`web/src/api/client.ts`) and another site cannot send
  without a preflight the Origin check refuses: the Hub search and dataset lookups
  (`GET /api/hub/datasets`, `GET /api/hub/datasets/{id}`), Outpost chat's list of
  the local Ollama's models (`GET /api/outpost-chat/models`) and the coding
  runner's status (`GET /api/coding-runner/status`), all through
  `hosts.require_page`. A GET without it is refused with `page_request_required`
  and connects nowhere. Train, Run elsewhere connects to `api.cloudflare.com` only
  from three POSTs carrying the person's account ID and API token
  (`/api/remote-run/exports/{id}/deploy`, `/api/remote-run/compare` with `side: there`,
  `/api/remote-run/deploys/{id}/delete`), through `server/modellab/remote_run/cloudflare.py`:
  an injected transport, no redirects followed, the system's proxy settings ignored,
  only `https://api.cloudflare.com/client/v4/` addresses, only the headers the plan shows
  (httpx's own are removed), and overall time and reply-size limits. Those three POSTs also
  need `X-Modellab-Page: 1` (`require_page`). In the browser tests' lab a stand-in answers
  instead, and every deploy reply and record says `stand_in`. Its other routes, the plans included, build no client. Downloads that were already
  started can retry and resume later. Guides, scripts and diagram assets are
  served with the local build. [Downloads and tasks](downloads-and-tasks.md)
- **One rule for what Continue must confirm.** `training/continue_confirmation.py`
  says whether carrying on a run needs `confirm_private` (a private fine-tuning input,
  a private MiniLM corpus or GPT-2 inputs). The run page is told its answer, and the
  worker refuses an unconfirmed Continue through the same function, so the two cannot
  disagree.
- **No black boxes.** The model, tokenisers, training loop and sampler are written out;
  PyTorch supplies tensors, autograd, a few basic layers, `F.cross_entropy`, `F.gelu`,
  `F.softmax` and AdamW. A test checks no ready-made transformer, attention, trainer or
  tokeniser is imported.

### Source locations in dataset pages

`GET /api/datasets/{id}/data?split=train&with_origin=true` preserves the usual
512-code-point page and opaque continuation. It adds `segments`: contiguous
page-relative `[start, end)` slices labelled `document`, `separator` or `legacy`.
Document slices include the recorded source index, document index, display name
and starting code-point offset in the cleaned document. Dataset separators have
no document owner. Flattened legacy text has no invented document coordinates.
These are locations in the current saved split, not evidence that a historical
BPE merge fired at those positions. Ordinary page responses remain unchanged.


### Dataset build measurements

`datasets/build_report.py` records one preparation attempt in the optional
`DatasetInfo.build_report`. It measures the orchestration thread's own CPU and
identified child processes, including observed descendants. Child terminal
messages can supply CPU work missed between polls. The shared server's resident
memory and separate download workers are outside the measurement. Memory is a
sampled sum of observed workers' resident bytes, which can count shared pages
more than once. Missing sensors remain unknown.

The collector keeps at most 240 graph samples, plus cumulative observed CPU and
the peak across all observations. Build registration and physical directory
identity guard stage and terminal writes: an old attempt cannot overwrite a
retry or recreate a deleted dataset. Cancellation saves existing observations;
restart recovery cannot invent an unobserved end time. Ready measurements end
after prepared files are written, before final metadata publication and cleanup.
The existing dataset read API supplies the report without starting new work.
The [Build report guide](data-pipeline.md#build-report) describes its units,
coverage and numerical tables. Older datasets have no historical measurements.

## Exact saved-model observations

`POST /api/runs/{run_id}/model-state` reads an explicitly selected saved GPT
checkpoint or snapshot. The strict JSON body has `step`, optional
`expected_revision`, and `confirm_private` (false unless explicitly supplied).
It returns a prompt-free manifest: the exact run, step and revision, saved
format and file bytes, the verified model shape and unique parameter bytes,
selected numerical training settings, frozen tokeniser identity and read-only
model-view capabilities. It does not claim that training can resume just because
a full checkpoint contains an optimiser and generator record.

The reader in `server/modellab/inspect/checkpoint.py` observes one or two
independently authorised sources. A callback can copy bounded windows of actual
CPU parameter values. It must retain only bounded results; the model expires
when the callback ends. Nothing is kept in the older path-only adapter cache.
Two-source results are published only after both sources pass their final checks.

A revision identifies the selected saved version and frozen tokeniser; it is
compatible with Chat's existing revision identifier, not a portable file hash.
Missing explicit steps never fall back to the latest. Privacy and source identity
are checked before each arm's bytes are read and again before native decoding
and after calculations. Registered and archived placements retain their existing
storage checks. Inspection neither recovers pending placement nor changes the
live training model, its adapters or its random-number stream.

The exact reader opens the local run's `config.json` and `status.json` as
plain single-link files. It captures at most 4 MiB of configuration and 256 KiB
of status, with one extra byte to detect growth up to each limit. It checks the
open files and their directory entries before and after decoding JSON. The
same checks apply before publishing an observation or releasing a ready job.
Oversized records return `run_metadata_too_large`. Unreadable records return
`run_unreadable`. Both responses leave the requested saved revision unverified.
These two limits apply to exact GPT inspection, including the training debugger,
embedding projections and token frequencies. The ordinary Runs catalogue and
training use their existing readers. The registered and archive inventories
have separate storage policies.

The reader admits one observation at a time. Each source file is limited to
96 MiB and unique float32 parameters to 32 MiB; a copied window contains at most
1,024 cells. There are additional GPT shape and container metadata limits.
These bounds control work, not total operating-system memory consumption: a full
checkpoint also contains training state, and decoding needs temporary copies.
The native writer's supported ZIP records are validated and republished into a
single bounded container before CPU weights-only decoding. The endpoint does
not accept arbitrary uploaded checkpoints or paths. Unsupported formats and
model kinds require deliberate implementation.

An oversized unpinned file returns `checkpoint_too_large`. If a caller supplies
an expected revision but the file exceeds the inspection limit, the response is
`checkpoint_revision_unavailable`: the reader cannot establish whether that
revision still matches without reading the frozen tokeniser evidence. The UI
must not describe this as proof that the file changed. Refresh the available
steps and explicitly choose an inspectable state. The route adds
`Cache-Control: no-store` to successful responses and its handled errors.


### Uploaded text archives

`GET /api/uploads/{id}/archive` lists a bounded local ZIP directory. Explicit
`POST` to the same route with `{"members":["relative/path.md"]}` validates the
selection and creates ordinary upload receipts. The shared book archive reader
checks directory allocation, unsafe/duplicate names, special files, compression,
actual expansion and checksums. A process-wide reader gate limits concurrent
archive memory. Files are staged under generated upload IDs, never extracted to
archive-specified paths. Failure rolls back every new upload from that request.

Ordinary dataset preparation retains optional `archive_name` and `archive_path`
from server-owned upload metadata in the source record. This records a local
import's origin, not a live Notion page identity or synchronisation guarantee.


## Connected teaching workspaces

`web/src/features/follow/` composes the existing exact-revision model-state,
training-input, prompt and isolated-capture APIs. A bounded tab-memory lesson
retains its source and selection for fifteen minutes; navigation does not execute
model work. `/api/model-debugger/start-window` accepts a versioned source-window
selection; the server derives one-row inputs from the verified saved training
split. Optional selected attention/MLP arithmetic comes from hooks on the actual
training forward, with a 1 MiB output budget. Original next-batch admission stays
separate. Captured temporary updates do not publish checkpoint files.

`modellab.tiny` owns the deliberately durable native Tiny laboratory lifecycle.
It uses the native worker/checkpoint path and journals operation identities so
reopening a request cannot apply an update twice. The UI distinguishes durable
states from isolated capture replay. See [Tiny laboratory](tiny-laboratory.md).

`modellab.coding_laboratory` keeps Python execution in a separate local helper.
The main CodeMirror page sends explicitly requested commands through the optional
`/api/coding-runner` bridge. Execution is disabled by default. When enabled, the
bridge checks the exact origin, admitted peer and independent per-launch runner
key, then forwards bounded commands over a private local socket. A separate
supervisor owns the offline container, execution deadline and durable ownership
journal. It confirms removal before another experiment starts, including after
helper failure. The standalone editor uses the same execution and journal rules.
No experiment mounts the app source or saved models. See
[the coding boundary and setup](coding-laboratory.md).

Learn, Explore and Inspect are presentations of the same authorised observation.
The Tiny and Follow readers retain the selected occurrence while switching modes.
Lesson playback changes the reading stage only; capture, training and generation
have separate explicit controls. Source revision and expiry checks still apply.

Knowledge retrieval adds `/api/knowledge/minilm/setup` and a `base_minilm` search
variant using the separately pinned offline reader runtime. Its 384D evidence is
versioned separately from scratch-encoder receipts. Saved three-method comparisons
read existing receipts; opening them does not run the encoders again.

## Control explanations in the web app

Every setting and every button that acts is wrapped in `Explained`
(`web/src/components/ControlHelp.tsx`), which shows a short line under the control and
a help button whose panel gives the detail. The words live in one registry,
`web/src/content/controls/<feature>.ts`, one entry per id; buttons that only open a
view, choose, page or navigate are listed with a reason in `exempt/<feature>.json`. Two
drift tests fail on a control with neither: `controls.test.ts` in the web app, and
`server/tests/test_controls_registry.py`, which also checks each Train field's entry
against the server's own settings through the generated `registry/<feature>.json`.
The rules for adding an entry are in `web/src/content/controls/README.md`; the
[settings inventory](settings-inventory.md) counts them.

## The web app's layers

`web/src` has four shared layers and the features that use them:

- `api/`: the client, the live events, the API's types (`types/`, one file per area,
  such as `types/runs.ts`, all re-exported by `types/index.ts`, so code imports them
  from `api/types`) and the queries more than one screen needs:
  `queries.ts`, `runQueries.ts`, `datasetQueries.ts`, `tokeniserQueries.ts`,
  `trainQueries.ts` and `locationQueries.ts`, the access session store
  (`accessSession.ts`) and how long each kind of record's short id is (`idLengths.ts`).
  It is the lowest layer: its code imports nothing from another layer.
- `components/`: the shared pieces of a page, such as the charts, `ControlHelp`,
  `ArchiveNotice`, the dataset picker's options, `recordNames.ts`, `format.ts`,
  `useWidth`, `useNarrowScreen` and `useDebounced`. They may use `api`.
- `content/`: teaching text and what reads it: the control explanations, the courses,
  the guide links (`guideSlugs.ts`), the glossary linker (`guideGlossary.ts`) and the
  resources catalogue (`resources.ts`).
- `app/`: the shell (`Layout.tsx`), the route table (`routes.tsx`) and the page frame's
  styles.

Each folder under `features/` is one area of the lab. A feature uses the shared layers;
a shared layer's product code never uses a feature, except that the shell and the route
table put the features' screens on the page (a few shared-layer tests render real screens
and are listed). A feature that needs another's code imports it from that
feature's `index.ts`, which re-exports only what other features use.

An index loads every module it re-exports, so a wide one would pull modules into other
code-split chunks and into what the browser loads at the start. A module is in its
feature's index only where every module stays in the chunk it was in (chat's index adds
one 37-byte chunk, fetched on Explore and the microscope). A feature may also have narrow
entries beside its index, `index.<topic>.ts`, each loading only the few modules it names
(the microscope has seven, train four, explore and tokenisers three each, runs, learning and
embeddings two each, and chat one); each was kept only where the build put every module in
the chunk it was in and made no new chunk. The boundary test lists each
narrow entry and the modules it loads, so a new one, or one that loads more, fails it until
the build has been measured again. Types cross through the index
itself, as an import of a type is erased from the build. The other imports across features
name the file. `web/src/importBoundaries.test.ts` lists the existing cases,
each with its reason, and fails on a case that is not listed and on a listed case that
has gone. A case names the importing file and the imported file, so the list can only
shrink. It also fails when `api` imports another layer: `components` uses `api`, never the
reverse (the short id lengths moved to `api/idLengths.ts`, so `api/runQueries.ts` and
`components/recordNames.ts` no longer import each other).
`node web/src/test/importGraph.ts` prints the counts.

## Code in the tree that the app does not use yet

- **Checkpoint retention** (`training/retention/`, and the catalogue lock it needs, `catalogue/`). The
  preview works on every data folder, on the Storage page. Its other buttons (check,
  propose, apply, settle and finish the save records) appear only on a data folder that
  was enrolled by hand, and finishing an interrupted snapshot removal at start-up
  (`training/retention/retire.py` `settle_at_startup`, called from `app.py`) acts only there. Nothing
  starts a removal by itself: the owner's decisions of 6 December 2026 are a button, a
  preview and a confirmation every time.
- **Your own Qwen chat examples** (`fine_tuning/qwen_*.py`). Checking and saving are
  routes on every lab. Preparation, training, the held-back comparison and the export
  of a run's save have routes too, but run only in a practice lab made by
  `python -m modellab.fine_tuning.qwen_activation create` and started with
  `MODELLAB_QWEN_PREPARATION=1` (`qwen_activation.open_service`, read once at start-up,
  off by default); elsewhere their status lists the reasons.

Functions that only tests call (lab-hhq.17, measured on 25 December 2026 by searching
`server`, `web/src`, `scripts`, `examples`, `e2e` and `docs`, including paths the web
builds at run time). Each stays on purpose; a "test hook" lets a test reach one part of
the product's own path directly, and "recovery, no command exposes it" is a routine kept
for a person to run by hand, which no route, button or command reaches.

| Function | Kind | What the product uses instead |
| --- | --- | --- |
| `training/retention/publication.py` `reconcile_local` | Recovery, no command exposes it | It settles one interrupted save record with the lab stopped. A running lab uses `reconcile_held` ("Finish the save records" on the Storage page). |
| `training/retention/retire.py` `retire_snapshot` | Test hook | `apply` in `training/retention/apply.py` reaches the same `_retire` under the admission it already holds. |
| `knowledge/projection.py` `project_vectors` | Test hook | `project_spaces`, which it wraps. |
| `training/embedding.py` `load_embedding_encoder` | Test hook | The lab opens a saved encoder through `Lab.load_embedding`. |
| `datasets/extract.py` `find_files` | Test hook | `discover_files`, which it wraps. |
| `datasets/fetch.py` `fetched_text` | Test hook | Dataset builds pass `fetched_kind` and `fetched_encoding` to their own readers (`datasets/builds.py`, `datasets/site.py`). |
| `datasets/records.py` `iter_rows` | Test hook | Readers open the Parquet files with checks of their own (`records.iter_split_text`, `datasets/export_read.py`). |
| `tuning/chat_lesson_contract.py` `training_messages`, `load_rubric`, `rubric_digest`, `contract_schemas`; `tuning/chat_results.py` `read_comparison` | Test hook, source-locked | Left as they are: the files are in `runtime/chat_tuning_evaluator/source-hashes.json`. |
| `qwenContractFixtures` in the generated `features/fineTuning/qwenTypes.ts` | Test fixtures | Written by `fine_tuning/qwen_contracts.py`, which is in `runtime/gpt2_product/source-hashes.json`; web tests read them. |

## Local GPT-2 descendants

The GPT-2 product path is a separate model kind, `gpt2_lora`. Its final full-size
acceptance is still pending. `fine_tuning/gpt2_services.py` composes the configured
asset catalogue, explicit background jobs, run service and saved-state comparison
provider on the same `TrainingWorker`. Reset replaces those references together
and preserves the startup authority of an isolated acceptance instance.

Scan, admission, preparation and comparison use the worker's shared auxiliary
lease. Training uses the ordinary run queue with a generation-bound run lease.
Concrete native owners are registered before construction and remain owned until
process exit, inherited lock release and watchdog settlement are confirmed. An
affirmative no-native receipt is possible only for a permanently sealed scheduler
ledger that has never registered a native owner; missing process evidence is not
a substitute.

The optional model interpreter runs behind the checked macOS guard. The server
loads only verified parent helper bytes and keeps optional model packages out of
passive reads. Training advances through fresh native segments that write staged
saved states and exit. The parent publishes only after confirmed settlement, retaining checked
checkpoint and journal identities through the final index write. All segments in
an attempt share one absolute deadline; Continue retains the original goal and
restores the latest committed state.

Memory, storage and time limits for a GPT-2 attempt (the numbers are in
`runtime/gpt2_product/policy.json`; the rule is the owner's decision of 6 December 2026):

- **Free memory to open or continue: 8 GiB** (`minimum_parent_available_bytes_before_open`).
  It is checked for the first segment of each Start or Continue attempt: before its
  child is launched, and again before that child's `inspect` and `open` or `restore`.
  Scan, admission, preparation and comparison children are held to it the same way.
- **Free memory while running: 4 GiB** (`parent_available_stop_below_bytes`). Every
  later segment of the attempt, from its launch through `restore`, `update` and `save`,
  and every `update` and `save` of the first one, is held only to this limit. It is
  checked before each command and by the watchdog every 125 ms; below it the child's
  group is killed, nothing from that segment is published and the committed states stay.
- **Storage:** 6 GiB free on the volume, plus the segment's reserve, before a segment
  starts, and 4 GiB while it copies its inputs and runs. The attempt's working files
  and the run's saved states together at most 2 GiB, the working files at most 1 GiB:
  reserved before each segment copies its inputs, checked again just before launch,
  and by the watchdog.
- **Time:** one 900-second budget for the whole attempt, and a limit for each command.

The supervisor puts a bounded reason with these numbers on the error it raises, the
attempt adds its last committed step, and the run's error says which limit ended it,
for example "Stopped: free memory fell below 4 GiB. Saved states up to step 21 are
kept." with "Close other apps, then Continue." Anything else shows the general message.

Comparison opens exact child-zero and selected saves in sequential native children.
It measures the same held-back targets and fixed prompt IDs, then returns bounded
loss and probability observations. The provider retains its checked inputs through
parent publication. Slow validation happens outside the job status lock so Stop
remains responsive. The detailed user flow is in
[fine-tune a saved model](fine-tune-your-model.md).

## Guarded native children

The GPT-2 product (`examples/standard_tools/gpt2_product/supervision.py`), GPT-2
tuning (`examples/standard_tools/gpt2_tuning/supervision.py`), chat tuning
(`tuning/chat_process.py`, with the chat evaluator and the chat device probe built
on it) and own-Qwen preparation (`examples/standard_tools/qwen_examples/supervision.py`)
each start their child with the pinned optional interpreter under macOS
`sandbox-exec`, in a new session, with no inherited environment. The GPT-2 product
child runs as `python -I -B worker.py <job>`: `-I` ignores the environment and the
user's site folder, and `-B` stops it trying to write `__pycache__`, which its profile
refuses (it compiles its eight modules, about 25 ms, on each launch). The profile text is
passed inline (`-p`); `profile.sb` in the job folder is a record of it, not what is
applied. Paths in the profile are written as UTF-8 with only `"` and `\` escaped,
and a path with a control character is refused before launch. (Until 6 December
2026 the three older pilots wrote `\uXXXX`, which the profile language reads as a
plain `u`, so a rule for `…/café` applied to `…/cafu00e9`. Their deny rules name fixed
ASCII roots and were not affected; only allow rules for non-ASCII paths were.)

Every profile starts from `(allow default)` and adds:

- no network;
- no file reads under `/Users`, `/Volumes`, `/private/var/root`,
  `/private/var/folders` and `/private/tmp`, except the job folder, the named source
  files or folders and the interpreter's folders;
- writes only to the job's `output/` and `cache/` folders and `/dev/null`.

Every child the lab launches (the GPT-2 product, GPT-2 tuning, the chat tuning
worker, the chat evaluator, the chat device probe and own-Qwen preparation) also
allows exec only of the interpreter's files (the venv link, the binary it resolves
to and a framework build's `Python.app` binary; the device probe also
`/usr/sbin/sysctl`, which it runs to read the CPU name), and signals only to the
child itself. A real child of each was shown to run under these rules. On 6 December
2026 GPT-2 tuning ran prepare, open, three updates, saves and a comparison on the
authored GPT-2 fixture; the chat tuning worker ran 12 updates on MPS with its five
saves; and the chat evaluator ran both arms, the tuned arm to a clean exit. The base
arm ended the same way under the earlier profile (the parent raised a ValueError and
stopped the child after it had written replies), so that is not caused by these rules.

What every profile still allows: creating processes (`fork`), Mach and XPC lookups
(so a child can reach launchd and other system services), reading files outside the
protected roots (for example `/etc`, `/Library` and `/System`), and running code that
is not hash-pinned (the venv's site-packages, including `.pyc` and `.pth` files, and
the standard library).

Teardown, in all four: the parent observes the child's exit with
`waitid(…, WEXITED | WNOWAIT)`, which does not collect it, so its process ID and
group ID stay reserved. Before any signal it checks the same way that the child is
still its own and not yet collected; a child that another waiter has already
collected is unknown, because its process ID may now belong to another process, so
nothing is signalled and the job fails closed and keeps its custody. On every path,
including a clean close, it then sends SIGKILL to the child's process group and to
every recorded descendant, and collects the child only once none of them is alive;
if that cannot be confirmed within two seconds (five for the GPT-2 product, whose
child took up to 3.5 seconds to exit on a heavily loaded Mac on 26 December 2026)
the job is reported as unconfirmed
and keeps its custody. Descendants (process ID and start time) are recorded by each
watchdog sample, every 125 ms, and again by teardown, just before it signals and on
each pass of its wait.

A grandchild that calls `setsid()` leaves the group, but it stays the child's own
child until the child exits, so it is killed if a watchdog sample saw it or if the
child was still alive when teardown recorded descendants. What can still escape: a
grandchild created and detached after the last record, or one already handed to the
system's first process because the child exited before teardown recorded it. Such a
process survives the job. It keeps the inherited native lock if it was passed one
and did not close it, which stops the next native job from starting: that job fails
with a message saying that another local model job, or a process left by an earlier
one, still holds the model slot, and what the person can do.

Source locks: each `runtime/*/source-hashes.json` names files and their SHA-256, and
the identity is the hash of that list. The chat tuning worker's lock
(`runtime/chat_tuning/source-hashes.json`) covers only the child's code under
`examples/standard_tools/chat_tuning/` and its `policy.json`; its checker refuses
any other path. It does not cover the supervisor that starts the child
(`tuning/chat_process.py`): the measured numerical history in
`runtime/chat_tuning/numerical-history.json` is bound to that identity, which names
the code that did the arithmetic. The supervisor is pinned instead by the chat
evaluator's and the chat device probe's locks, so a change to it changes those two
identities and leaves the chat tuning identity as it was. The GPT-2 product and
GPT-2 tuning locks include their supervisors. The learn-or-look-up lesson's Qwen arms
run a second child in the same fence, `NativeWorker(role='notes')`, whose lock
(`runtime/chat_notes/source-hashes.json`, checked by `checked_notes_sources`) names its
code under `examples/standard_tools/chat_notes/` and the three chat-tuning files it
imports or reads; it is separate so the chat tuning identity, and the numerical history
bound to it, do not change. Each role has its own entry script, read folders and
commands (`ROLES`, `ROLE_COMMANDS`); the parent refuses any other command before
writing it. Its job folders are `worker-*` in `chat-tuning-jobs`, so the prior-job guard
counts them. The chat export's lock
(`runtime/chat_export/source-hashes.json`, checked by
`tuning/chat_export_sources.py`) names the merge, convert and check programs under
`examples/standard_tools/chat_export/`, the guard that fences them and the pinned
toolchain record; a changed, missing or linked file refuses. The Hub lesson's lock
(`runtime/hub_models/source-hashes.json`) names its child and `segment` code, their
environment's `pyproject.toml` and `uv.lock`, the Reproduce commands (`reproduce.json`),
the supervisor (`hub_lesson/process.py`) and `tuning/chat_process.py`, from which it
takes the sandbox's base rules and the child's environment, and the pinned manifest; `runtime/hub_models/measurement.json`, the first real
measurement on the owner's Mac, records that identity and the rule behind each limit in
`process.Limits`, and `test_hub_lesson_measurement.py` fails if either drifts. It allows
one gap: since 29 December 2026 (lab-cug) the lock is `e0f1c846…`, which differs from
the measured `685b81c2…` only in `tuning/chat_process.py`, until the lesson is measured
again.

Own-example Qwen operations share one ledger shape (`fine_tuning/qwen_constructor.py`,
`KINDS`): preparation (two tokeniser-only roles, `qwen-prepare-work`), training (one
role, `qwen-train-work`, scheduler ticket `train`) and the held-back evaluation (a
base arm then a tuned arm, `qwen-evaluate-work`, ticket `compare`). A launch plan
for training or evaluation must say it reads the weights, so it always needs the
check that hashed every byte of them. The prior-job guard
(`tuning/chat_ownership.py`) walks all three folders, and `chat-export-jobs`, where
a job folder without a supervisor receipt confirming the child's exit refuses. The
evaluation's two arms (`qwen_examples/evaluate.py`) answer the held-back rows one
`generate` command each; its records are in `qwen-evaluations`.

The export's merge, convert and reference steps run from the app
(`tuning/chat_export_jobs.py`) as one child each, under the export guard
(`chat_export/guard.py`) with an inline profile: the heavy auxiliary lease (kind
`export`, which runs the prior-job guard first), the export source lock, every
fallible check, then `launch.json` and Popen with the shared native lock inherited.
Teardown sees the child's exit with `waitid(WNOWAIT)`, kills its group and every
descendant seen, collects it only when none is alive, checks the native lock is free
and only then writes `supervisor.json` in `chat-export-jobs/export-<id>`. Convert and
the reference check start their own children with `--nested`: those run inside the
step's fence and process group, not under a second sandbox. A teardown that cannot be
confirmed leaves no receipt and keeps the lease, so nothing else native starts. A step
refused before `launch.json` exists (a failed check, Stop, or the native lock held) never
started a child, so it removes its own job folder and frees the lease.

## Helper children with one bounded exchange

Four smaller helpers are not sandboxed or source-locked: the training debugger's
capture (`inspect/model_debugger_process.py`), the continuation proof for a kept full
save (`training/retention/continuation.py`), the embedding projections
(`inspect/model_projections_process.py`) and the MiniLM search
(`knowledge/minilm_process.py`). Each starts one child, writes it one request, reads
one reply and stops it, all through `exchange` in `modellab/child_exchange.py`:

- the request has a size limit, checked before the child starts, and so has the
  reply; a reply past its limit stops the child;
- the deadline covers the whole exchange, and the caller's stop check runs at least
  every 50 ms; a stop that arrives as the child finishes discards the reply;
- the child gets a new session and a minimal environment that sets
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and
  `VECLIB_MAXIMUM_THREADS` to 1 (`THREAD_LIMITS`); the lab's own workers also get
  `PYTHONPATH` set to the installed server source, and they start with `-B -P` so the
  working directory cannot choose the code. The child's error output is discarded;
- the child's exit is observed with `waitid(…, WNOWAIT)`, which does not collect it.
  On every path, including the caller's stop check raising, the parent sends SIGTERM
  to the child's process group, waits up to 0.25 s, sends SIGKILL to the group, then
  collects the child and closes both pipes. A child that something else has already
  collected is not signalled, because its process ID may belong to another process.

Each caller turns the exchange's failure kinds (could not start, pipe error, deadline,
size limit, non-zero exit) into its own error codes. The continuation proof keeps the
debugger's framing and `debugger_*` codes. The MiniLM sessions in
`embeddings/optional.py` hold one child for many commands, so they use their own
loop and reap; they share only `THREAD_LIMITS`.
