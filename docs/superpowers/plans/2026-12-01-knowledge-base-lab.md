# Knowledge-base lab implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a real, local document assistant lab with a connected beginner-to-advanced view of preparation, retrieval, model input, answers and comparisons.

**Architecture:** Immutable knowledge-base snapshots and evidence receipts live under a fixed lab-owned collection. A single cancellable worker performs bounded preparation, search and comparison work. Existing dataset readers, encoder/checkpoint readers, sampling and UI primitives are reused; the new lab coordinates them.

**Tech stack:** Existing Python/FastAPI/PyTorch server, React/TypeScript client and local Ollama HTTP API; no new framework dependency or downloaded model.

**Spec:** `docs/superpowers/specs/2026-12-01-knowledge-base-lab-design.md` (pending owner review; implementation waits for agreed new-lab design).

## Global constraints

- Owner's latest scope: manual imports only; no Notion sync, no Outpost changes.
- Preserve original data, model weights and saved historical answers.
- Actual evidence only; distinguish submitted payload, effective tokens, recorded observations, new calculations and unknown values.
- No unsolicited connection, model installation, cloud provider or payment.
- Native GPT and separately selected scratch search encoder must pin explicit steps/revisions. Ollama must pin installed local tag/digest.
- Bounds, cancellation, privacy, lifecycle and UI rules are those in the spec. No silent sampling or omissions.
- British spelling, existing design tokens, beginner default and Technical/Developer disclosure; desktop-first with keyboard and narrow-width fallback.
- Current owner-authorised checkout is main; preserve unrelated `.beads/interactions.jsonl` and the pre-existing untracked Outpost design. Explicit path commits only.

## Review focus

1. Dataset imports can reuse document IDs independently across splits: source coordinates must not silently merge different records.
2. Scratch encoder reads 64 characters; native GPT may have only 64 tokens: pictures must show actual retained content rather than the full selected passage.
3. Cancellation, reset and shutdown can race persistence: Stop must select a cancelled terminal attempt, never a completed result, and reset must wait for finalisation.
4. A local Ollama tag may be remote or mutate, and a runtime can silently truncate: reject remote tags, record observed identity and test context refusal or an explicitly unverified fallback without false fit claims.
5. Selection changes or reopening a historical result must not replace its model/source identity, rerun inference, lose the reply or imply a citation proves correctness.

## File and interface map

New server package `server/modellab/knowledge/`:

- `types.py`, `limits.py`: strict request and evidence records, advertised bounds.
- `source.py`, `chunks.py`: checked dataset record extraction and exact-span chunking.
- `store.py`: immutable snapshots, searches and comparisons, descriptor-safe atomic persistence.
- `lexical.py`, `dense.py`: BM25 contribution tables and checked scratch encoder/cosine evidence.
- `prompts.py`: model-specific input assembly, source marker map and omissions.
- `native.py`, `ollama.py`: answer providers using native sampler or explicit local HTTP.
- `service.py`, `routes.py`: bounded single-worker state, receipts, public API.

Integrate `app.py`, `reset_data.py`, `tasks.py` and storage summaries following their existing contracts.
New client `web/src/features/knowledge/` owns typed API, route state, setup,
stage diagrams, source/chunk inspection, retrieval arithmetic, context and answer
views. Register `/knowledge/:comparisonId?` in `app/routes.tsx` and `app/nav.ts`.

Evidence schema v1 (all IDs server-generated, names are display-only):

- `Snapshot`: id, dataset identity/digests, chunk recipe, private flag, records and
  chunks; each chunk carries split-scoped source coordinates, text and digest.
- `SearchReceipt`: id, snapshot ID, question, lexical or encoder recipe/identity,
  full ranked candidates up to the stated bound, vectors/term contributions,
  truncation/unknown information, elapsed timings and digest.
- `PromptPreview`: search receipt ID, answer model identity, selected candidate
  IDs, instructions/question/source map, submitted payload, known token IDs/counts,
  retained/omitted evidence, output budget and canonical digest.
- `Comparison`: id, exact prompt previews and model identity, two terminal arms
  (`without_passages`, `with_passages`), original outputs/events, stop reasons,
  marker checks, resource observations with scope, timestamps and settings.
  Partial/failed arms have explicit status; never invent a missing output.
  Explicit model-only mode has no with-passages arm and is not labelled a RAG
  comparison. Preserve this distinction through storage, reload and UI.

Public route contract (typed schemas defined and reviewed in Task 1):

- `GET /api/knowledge`: saved snapshot/search/comparison summaries and limits;
  does not discover or contact Ollama. Paginated, no private text in summaries.
- `POST /api/knowledge/preview`: read selected dataset and return bounded source/
  chunk preview with expected snapshot digest; no persistent publication.
- `POST /api/knowledge/prepare`: `{dataset_id, recipe, expected_digest,
  confirm_private}` -> job; reread/revalidate before publishing snapshot.
- `POST /api/knowledge/search`: `{snapshot_id, question, retrieval, top_k,
  confirm_private}` -> job -> saved SearchReceipt.
- `POST /api/knowledge/prompt`: `{search_id, selected_chunk_ids, model,
  generation, window_policy, confirm_private}` -> exact PromptPreview.
- `POST /api/knowledge/compare`: same selection plus `expected_prompt_digest`
  and explicit mode `with_without` or `model_only` -> job -> immutable Comparison.
  Revalidate identity/preview before any generation. Default `with_without`
  requires nonempty retained evidence; offer `model_only` only after the person
  deliberately selects it.
- `GET /api/knowledge/work/{id}` and `DELETE /api/knowledge/work/{id}`:
  progress and Stop, respectively. One active job; unknown IDs fail cleanly.
- `GET /api/knowledge/{snapshots|searches|comparisons}/{id}`: bounded stored evidence.
- `POST /api/knowledge/ollama/connect`: explicit loopback connection/discovery;
  returns locally installed supported models, observed version and capabilities.
- Explicit selected-record export and deletion use the store's privacy and
  reference rules. Settings reset includes all lab-owned copies. Deleting a source
  dataset does not silently delete historical copied evidence.

Do not put private text in URLs or use a client-supplied chunk body as authoritative
evidence. Changing a recipe creates new receipts. Preserve old receipts.

### Task 1: Snapshot and job foundation

**Files:** knowledge types/limits/source/chunks/store/service/routes; app/reset/tasks/storage integration; `server/tests/test_knowledge_sources.py`, `test_knowledge_jobs.py`.

**Interfaces:** produces Snapshot, SearchReceipt/Comparison schemas and
`KnowledgeService(data_dir)` with catalogue, preview, prepare, status, cancel,
busy and shutdown. Later workers return typed evidence through the same
cancellation/publication gate. Worker names start `knowledge-` and reset knows
both busy service state and surviving writer threads.

- [ ] Write failing real fixture tests: Unicode chunk union covers every saved
  code point; spans reproduce exact text; split-local reused doc IDs stay separate;
  legacy flattened splits remain honestly labelled; portable ZIP provenance is
  display-only; damaged shard/provenance fails before publication.
- [ ] Test 512 KiB/512 chunk/128 record/8 MiB boundaries, malformed metadata,
  symlinks, dataset deletion/change between preview and build, atomic publication
  failures, private flags and no partial index.
- [ ] Implement bounded child reads using existing `read_split_in_child`,
  `record_groups` and descriptor safeguards; verify shard and logical digests.
  Publish canonical immutable snapshots with explicit settings/digests.
- [ ] Implement one cancellable work lease. Race Stop versus publication and
  prove reset/shutdown remain blocked until actual worker exit. No forked
  unregistered writer may outlive reset.
- [ ] Run focused tests, independently review foundation and commit explicit paths.

### Task 2: Inspectable real retrieval

**Files:** knowledge lexical/dense modules and search worker/routes;
`server/tests/test_knowledge_retrieval.py`.

**Interfaces:** consumes Snapshot; produces SearchReceipt. Retrieval selection is
`{kind:'bm25'}` or `{kind:'scratch_encoder',run_id,step,expected_revision}`.
Top-k defaults 3 (1–10). Every ranked row retains immutable chunk identity.

- [ ] Write failing hand-calculated BM25 fixtures proving per-term sum, corpus
  frequency/length correction, zero matches and deterministic ties. Pin k1=1.2,
  b=0.75 and record the actual normalisation version.
- [ ] Test real encoder vectors/cosines against existing native mathematics,
  checkpoint change, invalid/zero vectors, unknown characters, >64-character
  prefix omissions and empty query. Run in eval/no-grad and batches at most 32.
- [ ] Implement inference using `embedding_saved` capture/read/recheck and
  `model.encoder` mathematics. No training, generated relevance labels or download.
- [ ] Persist bounded SearchReceipt with real arithmetic and timing; ensure
  cancellation cannot publish a completed receipt.
- [ ] Run focused tests, review actual numerical agreement and commit.

### Task 3: Native model input and original answer evidence

**Files:** knowledge prompts/native modules, comparison worker/routes;
`server/tests/test_knowledge_native.py`.

**Interfaces:** consumes SearchReceipt and selected candidate IDs; produces
PromptPreview and Comparison. Native model `{kind:'native',run_id,step,
expected_revision}` uses the checked GPT reader and CPU admission.

- [ ] Test whole-passage selection, exact source marker mapping, question and
  instruction preservation, strict input-plus-output fit, tokeniser unknowns, refusal when no useful prompt
  fits, explicit truncation and generation window disclosure.
- [ ] Test stale prompt/model digests rejected before generation and private
  model confirmation. Never resolve 'latest' during a comparison.
- [ ] Implement short native prompt plus exact tokenisation; run two sequential
  arms on one checked saved state with identical non-evidence settings. Use
  existing sampler, not `/api/chat` or a duplicate transformer implementation.
- [ ] Actual 256-context small GPT test: a complete passage reaches every strict-mode
  decision, output IDs decode to stored answer, weights remain
  unchanged, stop/limit is accurate, newline does not stop generation, reload
  never regenerates. Interrupted and failed arms preserve truthful status.
- [ ] Persist original events and bounded candidate probabilities where available;
  attach microscope links to the exact model/input and label reconstructed work.
  The existing prompt inspector caps windows at 128 tokens and generation at eight
  steps. Gate links accordingly; never silently shorten original recorded input.
- [ ] Run focused tests and independent review; commit.

### Task 4: Installed local Ollama provider

**Files:** knowledge ollama module, provider dispatch and discovery route;
`server/tests/test_knowledge_ollama.py`, a disposable real-runtime acceptance script.

**Interfaces:** `{kind:'ollama',model,digest}`; server constructs fixed numeric
loopback routes from operator-set `MODELLAB_OLLAMA_URL` (default 127.0.0.1:11434).
No arbitrary URLs, headers, remote credentials or cloud provider.
`MODELLAB_OLLAMA_LOCAL_ONLY=1` is operator startup attestation of local control
and cloud-disabled operation. Without it generation is unavailable; a LAN
Connect click cannot set it. This is configuration evidence, not remote attestation.

- [ ] Test connect-only discovery, forbidden destinations/redirects/proxies,
  response/body limits, malformed/slow streams, remote/cloud tag refusal,
  missing completion capability, tag changes, payload/consumed-context distinction, and no text sent before validation.
- [ ] Implement `/api/tags`, `/api/show`, `/api/chat` and optional `/api/ps`
  bounded calls against operator-controlled cloud-disabled loopback service.
  Stream actual output; retain submitted messages, response counters, stop reason
  and version/digest. Preserve missing versus zero metrics.
- [ ] Test Stop closes client connection and prevents completed publication,
  while saving a terminal cancelled attempt under the same publication lock and
  accurately describing limits of cancelling a separate daemon.
- [ ] Real installed Qwen test using a separately launched `OLLAMA_NO_CLOUD=1`
  daemon and existing verified files. Verify local answers, digest identity and
  actual context-overflow handling; do not infer support for `truncate:false` /
  `shift:false` from unknown fields being accepted. Unsupported runtime behaviour
  must be labelled and gated, not silently trusted.
- [ ] Run unit/integration checks, independently review network boundary and commit.

### Task 5: Connected visual teaching interface

**Files:** `web/src/features/knowledge/{api,KnowledgeScreen,Preparation,Retrieval,Context,Answers,Teaching}.tsx` (API may be `.ts`), knowledge.css, focused test files; app navigation/routes.

**Interfaces:** typed public routes/evidence from Tasks 1–4. URL carries only
saved opaque IDs; form state retains selected question/model/search/source.

- [ ] Write interaction tests first for choose/import source, preview/save,
  choose answer/search models, ask, inspect and reopen saved comparison.
- [ ] Build the four-stage desktop layout from the spec with Beginner/Technical/
  Developer levels. Each operation has why/input/output/next/change explanation.
- [ ] Add source span/overlap diagram and table, BM25 contribution bars/table,
  actual encoder vector/cosine display, input-segment/capacity diagram, and
  original answer comparison with clickable markers and source evidence.
- [ ] Synchronise highlighted passage/token/coordinate and numerical rows.
  Never imply word-search vectors are learned semantic embeddings, or claim
  model internals where unavailable. Explicitly show the 64-character encoder limit.
- [ ] Test all loading/empty/error/stale/cancel/unsupported states, no implicit
  connection or generation on render, change-of-selection isolation and failed
  retry preserving original evidence. Include keyboard and non-colour labels.
- [ ] Typecheck/build and focused tests; independent rendered UI review before commit.

### Task 6: Experiments, deployment teaching and release

**Files:** knowledge saved-comparison UI, `docs/knowledge-base-lab.md`, real-world
RAG/search/serving guides, glossary, architecture/API guide, README screenshots;
`e2e/knowledge-base.spec.ts`, standalone local reproduction example/tests.

- [ ] Build a guided real authored Falcon fixture, missing/conflicting evidence
  questions, and manual changed-note snapshot comparison. Keep old results,
  label changed variables and never hardcode the model's successful answer.
- [ ] Add working local terminal reproduction with exact filenames, prerequisites,
  commands and outputs to inspect; show app/server/index/model deployment diagram.
  Explain actual lab access limits and what a business deployment must add.
- [ ] Browser acceptance with real tiny native model, imported dataset and
  saved/reloaded answers. Separate real Qwen acceptance proves Ollama compatibility.
  Validate source-to-output continuity and no hidden data/model mutations.
- [ ] Inspect 1440px desktop and 390px screenshots in both themes, keyboard,
  reduced motion and numerical fallbacks. Full server/web/browser gates and
  independent whole-change review; resolve substantive findings.
- [ ] Update tickets/ledger with measured capabilities and known limits. Commit,
  push and deploy only tested code after owner-idle check and catalogue inventory.

## Deferred scope stays explicit

Automatic Notion sync is cancelled, not deferred. Generic cloud APIs, LAN model
servers, production multi-user permissions, pretrained search downloads, hybrid
search/reranking, full adaptation comparisons and exact per-inference hardware
attribution remain separately tracked. Explain/link these without adding fake
controls or closing their tickets. The full educational programme is not done
when this coherent first release is done.
