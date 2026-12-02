# Knowledge-base lab: build and inspect a document assistant

Status: approved by the owner on 1 December 2026 ("Yeah I approve", followed
by "With rag"). Implement the real RAG lab below. Automatic Notion
synchronisation is cancelled; live Outpost and existing user data stay unchanged.

## Purpose and success

Teach a beginner how a business puts an existing language model to work on its
own documents. The learner builds a real system, asks real questions and follows
the evidence through every stage. Use their own compatible saved model or an
installed Ollama model. Compare actual answers with and without retrieved text.
Small models may fail; successful answers must never be fabricated.

RAG supplies information in a request. It does not put documents permanently into
the answer model's weights. The search encoder, search index, answer model,
temporary context and saved experiment are separate objects, shown separately.

Success is a reproducible local journey using imported notes: inspect the saved
source, chunks and search results; see which passages entered the request;
inspect the answer and its source markers; change one choice and explain the
observed difference. The same saved experiment must reopen without regenerating.

## Approach

The owner chose manual imports and model comparisons with a deep visual teaching
experience. Implementation choices below are the builder's proposal.

1. **Extend the existing app with a dedicated Knowledge-base lab (chosen).**
   Reuse dataset uploads, checked record readers, encoder mathematics, saved-model
   readers, sampling, design tokens and microscope links. Add a small orchestration
   and evidence layer. This permits complete source-to-answer inspection.
2. Route everything through the isolated Outpost recorder. It demonstrates an
   existing application well but couples this new lab to Outpost's retrieval and
   Docker lifecycle and cannot freely select the learner's native model.
3. Make a separate LangChain application. Useful later as a reproduction example;
   requiring another framework now would obscure the operations being taught and
   duplicate the existing catalogue and inspection tools.

No Outpost source, configuration or running service is changed. No Notion account
connection, automatic sync, automatic model download, paid provider, tuning or
continued pretraining belongs to this release. lab-djc.4's full trained-versus-
retrieved comparison remains separate; this release compares unchanged models
with and without evidence. No claim of a production multi-tenant service.

## Existing capabilities and gaps

| Existing code | Reuse and limitation |
| --- | --- |
| Dataset uploads, ZIP preview and `datasets/store.py` | Import once through the existing flow; a ready dataset is the starting point. |
| `datasets/export_read.py`, `records.py`, `builds.py` | Read checked saved records in the bounded child reader. Keep split-scoped origin. A training split is not a RAG relevance grade. |
| `embeddings/corpus.py` and `store.py` | Reuse safe publication patterns, not the pair-bundle schema: it represents training/evaluation families and can omit Markdown elements needed by business documents. |
| `model/encoder.py`, `training/embedding_saved.py` | Real scratch-encoder vectors and cosine scores from an explicit saved checkpoint. Show truncation and unknown pieces. |
| `inspect/checkpoint.py`, `model/sampling.py` | Read a pinned native GPT on CPU and generate with the existing sampler. Never update weights. |
| `chat/routes.py` | Reuse sampling conventions; do not use chat's newline-stopping script as a business assistant. Its raw generation endpoint silently uses a rolling suffix, so the new lab must expose context loss. |
| Model microscope, recorder evidence and context components | Reuse concepts/components where interfaces fit; keep original answer and experiment identity. A new calculation is labelled reconstructed, not original hidden history. |
| Ollama recorder | Runtime is isolated and coupled to Outpost. Add an independent, explicit local connection for this lab; do not start the recorder or Outpost. |
| Reset, storage, tasks and private confirmation | Include all new persisted copies and active jobs in their existing lifecycle. |

## What the learner sees

New left-navigation entry **Knowledge-base lab**, route `/knowledge`.

```text
Knowledge-base lab — answer using your documents
Documents: Radio notes v1    Search: Word search    Answer model: My run, step 500

[1 Prepare documents] → [2 Find passages] → [3 Build model input] → [4 Answer and check]

Question: [What antenna is recommended for ...?                           ]
[Find passages]  [Compare answers]                              [Stop]

Selected stage: Why this step exists             Actual input → operation → output
               What changes / stays fixed       Diagram ↔ numbers ↔ source text

[Beginner] [Technical] [Developer]               Saved comparisons and changes
```

The four large stages expand into the detailed operations below. Keep dataset,
snapshot, question, search settings, model, checkpoint and selected passage in
one session; changing inputs makes an old result visibly historical rather than
relabelling it. Selecting a diagram item highlights its table row and text span.
Desktop is the primary layout; retain keyboard, both themes, 390px fallback,
non-colour labels and reduced-motion behaviour. No animation needed to read data.

Every stage answers: what happens, why, source of input, actual input, operation,
actual output, next consumer, plain-English interpretation, what is saved and
whether weights change. Beginner is the default. Technical adds arithmetic and
tables. Developer adds real request JSON, source links and executable terminal
steps with prerequisites, filenames and the application in which to run them.

### 1. Prepare documents

Choose a ready saved dataset, or follow the existing New dataset / ZIP import
flow and return. Explicitly build an immutable knowledge-base snapshot. Preview
counts and exclusions before saving. Show source → prepared record → chunk →
search index, with source/split labels, characters, UTF-8 bytes, chunk boundaries
and overlap highlighted. All counts are measured, with units.

The initial implementation reads both saved splits as independently identified
records. It must not invent original document ordering or merge split-local
document indices. Original raw files may no longer exist; label the actual text
as saved/prepared text and link known archive/source provenance. Do not follow
archive names or source paths to read arbitrary originals.

Chunk size and overlap are explicit controls. Default: 600 Unicode characters,
80 overlap; selectable size 32–2000 and overlap 0–half the size. Offer a named
48-character / 8-overlap preset for the small encoder. Prefer a nearby
paragraph/word boundary without omitting text; show exact spans and the fallback
for a long unbroken string. Hash snapshot content/settings/provenance. New imports
create new snapshots; never rewrite the source behind an old comparison.

Builder's initial interactive bounds: 512 KiB total UTF-8 prepared text, 512
chunks, 128 source records, 8 MiB stored snapshot, with explicit refusal before
publication. These protect a local teaching inspection workload, not a claim
about the scale of RAG in industry. Never silently sample a larger dataset.

### 2. Find passages

Provide two real retrieval choices:

- **Word search (BM25)** works without an embedding model. Show query terms,
  matches, document frequency, length correction, each term contribution and
  final rank. Explain what synonyms can miss. Defaults k1=1.2, b=0.75; deterministic
  ties by chunk ID. Display formula only after the plain explanation.
- **Saved scratch encoder** uses the learner's compatible embedding checkpoint,
  independently selected from the answer model. Reuse its actual tokeniser,
  32-dimensional vectors and cosine mathematics. Show question/chunk token IDs,
  omitted input, unknown pieces, vector cells, dot product/norm calculation,
  score bars and source-linked ranks. A small encoder is not promised useful
  semantic retrieval. A future pretrained search adapter can use the same contract.
  The existing encoder reads at most 64 Unicode code points. Show that prefix
  against the full chunk, offer the smaller chunk preset through explicit rebuild,
  and never imply that its vector represents text beyond the encoded prefix.

Search the selected snapshot only. Top passages 1–10, default 3; show candidate
count, ranked results and exact selected passages. Allow deliberate inclusion/
exclusion within the candidate set and retain those decisions in the experiment.
Never equate a score with probability of truth. No matching words and invalid
encoder vectors have clear states. Do not insert random passages to hide failure.
Reranking and hybrid retrieval are explained/linked but are not presented as
implemented controls in this release.

### 3. Build model input

Render linked coloured segments: application instructions, numbered reference
passages, question, model-specific wrapper where observable. Show selected and
omitted passages separately, and how the context allowance affects inclusion.
Treat document text as data, not instructions; no document can enable tools or
change source scope. This is a defence, not a promise against prompt injection.

For native GPT, show exact token IDs, capacity, effective first window and any
rolling-window loss during generation. Default to refusing overflow and offer
an explicit educational suffix/truncation choice with actual omitted spans.
Very small models may not fit a useful RAG question; make that constraint visible.
Never silently show passages as read when their tokens fell outside the window.

For Ollama, show exact submitted messages/options and the reported input count.
The runtime applies its own template/tokenisation; do not label the payload as
an exact internal token sequence. Model-reported context information, configured
context and estimates must remain distinct. If exact fit cannot be verified,
show that uncertainty and any reported truncation; do not invent exact counts.

Ollama generation defaults to 256 new tokens (adjustable 1–2048). Native
generation initially offers min(256, one quarter of the selected context size),
rounded down with a minimum of one, adjustable 1–500 subject to the visible
context/work budget. Explain this as an output/work budget, show stop/limit/error
reason, and let users stop. No hidden 100-token limit or newline stop.

### 4. Answer and check

Generate **without passages** and **with passages** as two separate, sequential
requests with the same question, selected model revision and sampling settings.
Show both raw answers, explicit stop reasons, source markers and source text.
Keep failures and partial cancellation evidence. A valid marker proves only that
it points to a supplied passage; the learner checks whether that passage supports
the claim. No automatic assertion that the RAG answer is better or correct.

Record source version, retrieval recipe/ranks, selected/omitted chunks, prompt,
model identity, settings, output, timings and measurement scope. Native token
events can link to probability views and the microscope using exact checkpoint
and prompt identity. External model internals are unavailable unless an adapter
actually supplies them. Do not fabricate attention or weights for Ollama.

Save comparisons locally. Reopen an old result without making model requests.
Permit comparison with a second model or manually reimported snapshot, explicitly
showing which variables differ. A guided authored fixture changes 'Falcon has
3 servers' to 'Falcon has 5 servers', retaining stale and refreshed experiments.
No money-valued fictional example. No automatic sync or tuning.

## Models, resources and application boundary

Native support begins with saved GPT states accepted by the checked microscope
reader. Use explicit step and revision, shared CPU admission and cancellation.
Unsupported kinds show why they cannot answer here; no implied all-format support.

Ollama connection is explicit, to a loopback service on the lab machine. The
operator sets `MODELLAB_OLLAMA_URL` before starting the lab; default
`http://127.0.0.1:11434`. Accept numeric loopback IPs and a port only. The UI and
API cannot supply or change the destination. Existing authorised LAN clients
can use this operator-configured service. Reject
credentials, query/fragment, non-root paths, redirects and environment proxies.
No LAN/public target, cloud model, account authentication, pull or model install
in this first adapter. Use installed local models; pin digest before a comparison
and recheck afterwards. A changing or missing digest invalidates comparison
identity. Because `/api/chat` uses a tag, this is observed tag identity, not
cryptographic proof that the daemon executed a particular weight file.
Connection and model listing only follow a user action, never page render.
The daemon must be operator-controlled with cloud features disabled. Reject
remote/cloud tag metadata before transmitting document text. Pin/recheck the
exact installed tag digest and inspect completion capability with `/api/show`.
Loopback metadata is not proof that an untrusted local service stays offline.
Require operator startup setting `MODELLAB_OLLAMA_LOCAL_ONLY=1` before generation;
the UI cannot set this attestation. Default is disabled. Discovery alone does not
authorise private text to be sent. Document `OLLAMA_NO_CLOUD=1` daemon setup.

Use native `/api/chat` for Ollama answers. Explain observability using the
[official chat API](https://docs.ollama.com/api/chat) and installed model identity
from [the model list](https://docs.ollama.com/api/tags), checked 1 December 2026.
Do not depend on optional log-probability fields unless the actual server supports
them. Existing host Qwen3 0.6b files may be reused for an explicitly launched
disposable local test; no host Ollama listener was observed during this audit.
Do not claim the recorder's Docker-only service is a host connection.

Show measured wall time for preparation/search/assembly/generation, native
process CPU time where isolatable, and model-reported Ollama evaluation counters.
RAM/process readings must state scope; whole-process RSS is not per-question
allocation. GPU attribution and inaccessible remote memory are unavailable,
not zero. Detailed resource attribution remains linked to lab-3cn.

Deployment lesson: browser → lab application → stored documents/index → model
runtime. Demonstrate locally first. Explain business additions—authentication,
per-user document filtering before retrieval, secret handling, backups, update
policy, monitoring and evaluation—without claiming the shared home-network app
already enforces production tenant permissions. Include complete local CLI
reproduction and an architecture diagram with actual component roles.

## Storage, execution and errors

New `knowledge_bases` collection contains immutable snapshots and comparison
records, using descriptor-safe bounded reads, atomic writes and strict IDs.
Private source/model confirmation applies before copies/generation; preserve
privacy flags and avoid payloads in logs. Export is explicit and confirms private
content. Add the collection to Settings reset preview and storage totals.

One knowledge-base operation at a time. Expensive preparation, encoder work and
generation run outside the event loop, with explicit start/status/stop. Reuse
checked CPU admission and worker patterns, not the live training loop. Surface
busy state in tasks, reset and shutdown so cancellation cannot race publication.
Completed evidence can be saved/reopened; failed/cancelled work cannot masquerade
as a completed comparison. Do not publish partial indexes.

Bound request bodies, corpus reads, response lines, vectors, model output and
stored evidence. Use 5-second connection and 60-second idle-read timeout for
Ollama, 180-second overall experiment deadline; keep limits visible and return
actionable errors. A stop closes the connection and prevents publication as completed; terminal
partial-attempt evidence follows the cancellation contract below. Do not promise
immediate termination inside a separately owned Ollama process.

Handle missing/deleted datasets, stale hashes, unavailable checkpoints, linked
files, malformed JSON/streams, no source match, unsupported models, unknown tokens,
context overflow, model changes, non-finite scores, interrupted generation and
disk errors. Existing data and running Outpost remain untouched.

## Acceptance and release

Automated tests must prove source-to-chunk coverage and hashes (including Unicode,
split-local IDs and imported provenance), actual BM25/cosine arithmetic, bounded
safe publication, context selection, model identity, failure/cancellation/reset
behaviour, stored original output and no unsolicited external connection.

An actual small native run with a 256-token context and a short authored passage
proves the lifecycle even if its answer is nonsense. Assert that a nonempty whole
passage and question reach generation, and remain in view for strict-mode output.
The existing 64-token preset also gets an honest too-small-context test.
A real installed Qwen3 smoke test proves the Ollama path separately; mocks alone
cannot establish runtime compatibility. Authored fixtures test no-evidence,
conflicting facts, changed notes and instructions embedded in documents. Browser
tests cover the full journey, all four stages, detail levels, keyboard, desktop
and narrow widths, source/answer continuity and reload. Inspect screenshots.

Update README, architecture, glossary, API guide and real-world RAG guide with
actual supported behaviour, screenshots and manual commands. Run full repository
gates and independent review before commit/push/deployment. Preserve the owner's
saved data and idle-check before restarting the app. Later features retain their
Beads and must not be reported complete because this first lab ships.


## Builder-check resolutions (1 December)

These settle implementation details, not new owner requirements.

- **Native fit:** strict mode requires encoded input length plus requested new
  tokens to fit in the native context; retained evidence therefore survives the
  entire requested output. Explicit rolling-suffix mode is a separate teaching
  choice with per-step omitted ranges. When no complete passage fits, do not run
  a misleading RAG arm: explain which budget failed and offer shorter question,
  shorter chunks, less output or another model. Empty retrieval similarly offers
  an explicitly labelled model-only run, not a fake two-arm RAG comparison.
- **Stop and failure:** a saved comparison has terminal state complete, cancelled
  or failed and independently labelled arm states. A cancelled/failed attempt may
  retain verified input and actual partial output; it is never a completed
  comparison. Stop and final publication race under the service lock: if Stop wins,
  commit only a cancelled terminal attempt; if completion wins, Stop reports that
  it was already completed. Hold the work lease through finalisation. Reset waits
  for the worker to leave; crash recovery marks unfinished attempts interrupted,
  without making another model request. Do not publish partial snapshots/indexes.
- **Index identity:** the immutable snapshot stores exact prepared chunks and the
  lexical corpus statistics. Dense vectors are produced when the learner selects
  the encoder and runs Search, and are saved in that SearchReceipt under the exact
  encoder revision. No unversioned dense cache. Compare consumes that immutable
  receipt and the selected candidate IDs, never silently reruns retrieval. A new
  search or encoder selection creates a new receipt.
- **Historical evidence:** snapshots/receipts/attempts contain sufficient copied
  text, numeric evidence and outputs to reopen without original datasets/models.
  A later microscope calculation may become unavailable if its checkpoint is gone.
  The UI explains these independent private copies. Deleting a comparison removes
  its copy only; deleting a snapshot with dependent receipts requires explicit
  listed cascade confirmation. Settings reset lists and deletes all new copies.
- **Ollama trust and output:** the endpoint is server-configured, not selected by
  LAN callers. The operator confirms the daemon is locally controlled and runs
  with cloud features disabled. Reject remote metadata; this cannot attest a
  hostile daemon. Request `think:false` for the tested Qwen runtime and retain any
  separately returned thinking as labelled runtime output, never as the final
  answer or a proof of the model's reasoning. Verify final `message.content` in
  the real smoke test. Marker checks bind to submitted source text; when internal
  tokenisation/context is unavailable, consumption remains unknown. Version-test
  no-truncation/no-shift behaviour and show compatibility limits explicitly.

- **Microscope links:** current prompt inspection caps windows at 128 tokens and
  generated evidence at eight steps. Preserve the original full RAG receipt and
  explain when the exact window cannot be reconstructed. Never silently shorten
  the original request to make a deep link appear supported.
- **Unknown Ollama fit:** gate verified-fit claims on actual runtime evidence. If
  unavailable, label the fallback unverified instead of claiming that the model
  consumed every passage.


## Owner teaching clarification after approval

Make search-only, model-only and RAG visible side by side for the same question.
Search-only is the actual ranked passages with links, no language-model answer.
Explain when it is sufficient (finding a precise fact or reading the source),
when generation helps (summarising/combining supplied passages), and added failure
modes/latency. It is not inevitable that RAG beats plain search. The same saved
retrieval receipt supplies the search-only baseline and the RAG arm. Compare
other supported models while preserving question/corpus/settings provenance.
Use extensive connected diagrams, source tables, score graphs, input-segment
views and real examples, with why/what/how throughout. If an application database
becomes necessary, use SQLite; PostgreSQL is later. Existing immutable local
file records are acceptable and avoid an unnecessary database dependency.
