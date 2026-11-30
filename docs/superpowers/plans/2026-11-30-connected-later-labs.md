# Connected embedding, retrieval, comparison and tuning implementation plan

Builder proposal for phases 4 and 5 of the connected learning programme. The
previous embedding design was independently reviewed as a proposal. This plan
uses it under the newer instruction to proceed through the connected sequence.
The RAG, comparison and tuning choices below are builder decisions for that
sequence. The phase starts after the connected Tokenisers, Chat and Train work.

Use the repository's existing plan execution and verification practices. Assign
independent reviews when delegated work is authorised. Record unfinished or
unreviewed work in the handoff before another increment builds on it.

**Goal**

Train, inspect and export a real encoder, measure how search affects grounded
answers, compare local models on repeatable Outpost tasks, then adapt a small
model and pass its verified exported form through the same evaluation.

**Architecture**

Use immutable local corpus and experiment manifests, the model-kind system and
the existing RunStore. Put optional Transformers, PEFT and export dependencies
in locked tools environments. Extend the verified isolated recorder for
comparison using its existing native capture and Outpost control paths.

**Scope sources**

[Embedding model lab design](../specs/2026-11-30-embedding-lab-design.md),
[recorder acceptance evidence](../handoff/2026-11-30-recorder/task-5-report.md),
[standard-tools guide](../../standard-tools.md),
[search guide](../../real-world/search.md),
[RAG guide](../../real-world/rag.md) and
[evaluation guide](../../real-world/evaluation.md).
The related Beads are `lab-lf3`, `lab-djc` (including .1 and .2),
`lab-5rj.5`, `lab-036` and `lab-036.1`.

## Shared contracts

- Keep **all** Outpost execution confined to disposable lab-owned roots and the
  recorder's two offline network namespaces. Share verified local model files
  read-only. Prepare and test candidate models in a separate lab-owned store.
  Use the existing Ollama-only connection for all actual Outpost chat.
- Keep corpus inclusion, model selection, and job or download start explicit.
  Reuse already staged and verified assets first. The approved Ollama runtime
  and `qwen3:0.6b` preparation cover that exact model and runtime. Treat other
  files, tool installs and downloads as distinct prerequisites.
- Default to CPU for the authored scratch and standard-tools lessons. Record
  device, precision, threads, package versions and actual timings. Establish
  any acceleration or resource claims with a measured run on that device.
- Use the existing queue, atomic checkpoint writer, event bus, access controls,
  Tasks, reset and archive paths where applicable. Store private texts, traces
  and metrics under lab-owned roots. Use IDs and validated roots at API
  boundaries. On restart retain partial evidence and state which operations
  completed. Failed or cancelled attempts cannot become scored successes.
- The guides and app identify authored fixtures, weak supervision, separate
  development results, measured values and reported backend values. Treat
  generated examples as teaching or development data. Leave sealed evaluation
  sets out of imports, mining, prompting and tuning.
- Every increment runs through the user-facing entry point and its terminal
  counterpart. Use existing design tokens, keyboard controls and loading,
  empty, error and cancelled states. Include 390 px checks and narrow tables
  contained in the relevant panel. Update Guides, the Learning path, glossary
  and source excerpts in the increment that introduces the teaching text.

## Phase 4A — Prepare the corpus and search by exact ID

**Work in** `server/modellab/embeddings/{corpus,store,routes}.py`,
`server/modellab/app.py`, `server/modellab/reset_data.py`,
`web/src/features/embeddings/`, `web/src/app/{routes.tsx,nav.ts}` and
`examples/embeddings/prepare.py`.

- [x] Add tests for canonical round trips, a changed chunk, two passages with
  identical text in opposing families, and an explicit no-answer with zero
  judgement rows. Require a grade from 0 to 3, an explicit judgement source, valid
  foreign keys, and an unchanged corpus snapshot identity on round trip.
- [x] Implement an immutable `PairBundle` resolved by `load_pair_bundle(data_dir,
  bundle_id)`. Record revision, licence, family IDs, source and text digests,
  extraction and chunk configuration, source offsets, split, query version,
  grading coverage and answer status. Group and split families before chunking
  and tokeniser fitting. Cross-check duplicate hashes and flagged near matches.
  Omit ambiguous negatives and reject training rows without both a positive and
  a usable negative. Preserve known multiple positives.
- [x] Add the original authored corpus, exhaustive grades and local Markdown
  and JSONL import/export. Implement exact ID lookup and a chunk preview that
  shows source excerpts, offsets and resulting version changes.
- [x] Add the explicit pinned Outpost docs path from the embedding spec.
  Resolve eligible paths before opening blobs, with an audited local allowlist.
  Use only those immutable docs from the staged source. Exclude the evaluation
  material and uncertain embedded content. Save exclusion counts and licence.
  Remove headings and repeated titles from positive bodies. Show counts after
  deduplication and the real train/validation/final split.
- [x] Run `server/tests/test_embedding_corpus.py` and the Prepare screen tests.
  Use an empty lab to import, inspect, export, reimport and perform an exact
  lookup in a browser and terminal. Verify a changed boundary retires the old
  passage-level grades. Commit the corpus slice after its gates.

## Phase 4B — Train and inspect a scratch encoder

**Work in** `server/modellab/model/encoder.py`,
`server/modellab/training/embedding.py`,
`server/modellab/kinds/{base,registry,embedding_kind}.py`,
`server/modellab/lab.py`, `server/modellab/training/worker.py`,
`web/src/features/{embeddings,train,runs,explore}/` and
`examples/embeddings/scratch.py`.

- [ ] Add tests for a real optimiser changing a finite encoder weight, padding
  being invariant in evaluation, a multiple-positive denominator, deterministic
  ID tie-breaking, empty/zero-vector handling, and direct Train navigation on
  an otherwise empty catalogue. Test the API rejection of unsupported
  generation, GPT-only inspection and perplexity for the encoder kind.
- [ ] Add the `embedding` kind with `embed` capability and optional
  `EmbeddingAdapter.embed(text, *, trace=False)`. Implement the bidirectional
  one-block, two-head, width-32, 64-token CPU preset with explicit pad mask,
  mean pooling and unit norm. Use the same weights for queries and passages.
  Resolve the immutable pair bundle through the kind and worker. Preserve the
  existing GPT contract and select the kind by ID on the Train form.
- [ ] Train with full allowed-candidate logsumexp minus positive logsumexp on
  temperature-scaled scores. Store the seed, sampler cursor, RNG and optimiser
  state, pair-bundle digests, tokeniser, weights and configuration together in
  each complete `RunStore.save_step` checkpoint. Publish progress following the
  saved step and respect pause/stop boundaries.
- [ ] Implement `Lab.train_embedding(pair_bundle_id, config) -> str` and
  `Lab.load_embedding(run_id, step=None) -> EmbeddingAdapter`. Reopen the actual
  checkpoint for token/head/layer inspection, pooling, full-space cosine
  ranking, the saved score/mask matrix and a real gradient and AdamW update.
  Display illustrative projections separately from full-space numerical rank.
- [ ] Run `server/tests/test_embedding_training.py`, the Train and embedding
  tests and the normal browser path. Use distinct fresh processes for train,
  load and resume. Compare next batch, loss and weights with an uninterrupted
  CPU run. Repeat after archive/restore and with named checkpoint storage.
  Include the NumPy exercises for masked pooling, cosine and contrastive loss
  with values from the same trace. Commit the working scratch slice.

## Phase 4C — Inspect and adapt actual MiniLM

**Work in** a locked `examples/embeddings/minilm/` Python 3.13 project, using
`server/modellab/embeddings/optional.py` for the subprocess adapter and the
existing embedding workspace, RunStore and queue for control and inspection.

- [ ] Add local-only import/inspect/adapt commands and tests for unexpected or
  missing files, tokeniser mismatch, unsupported configuration, overlength
  training pairs, subprocess cancellation and half-written replies. Test the
  command protocol with small generated weights and label that evidence as
  plumbing.
- [ ] Use an explicit local, safetensors FP32 bundle of
  `sentence-transformers/all-MiniLM-L6-v2` at
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Pin hashes and licence. Load
  locally with remote code disabled. Verify actual token-ID parity, record the
  model's real hidden states and attention and replay production-style
  pooling for short and multi-stretch inputs.
- [ ] Run a real full-weight CPU contrastive adaptation on the approved
  derived Outpost headings and bodies. Use at most 254 content tokens per
  training input in this recipe and count exclusions. Save a complete resumable
  lab checkpoint through RunStore and a separate tuned safetensors inference
  bundle. Reopen both in fresh processes and record base/tuned FP32 ranks on
  fixed headings and authored graded questions. Compare continuation from an
  archived/restored step and named storage with the uninterrupted control.
- [ ] Run the optional suite with networking disabled, observe one real
  minibatch change the real weights, and follow that result from Train to
  Inspect and Evaluate. Commit the CPU MiniLM slice after its real acceptance.

## Phase 4D — Export and verify the real Outpost worker contract

**Work in** `examples/embeddings/minilm/export.py`,
`runtime/embeddings/{worker-verify,worker-diagnostic}.mjs` and the embedding
export/evaluation panel.

- [ ] Add tests for partial or incorrectly identified bundles, graph shape
  contract, offline runtime refusal, and tolerance failure. Require int64
  `input_ids`, `attention_mask`, optional `token_type_ids` and float token-level
  `last_hidden_state` with width 384. Verify actual q8 operators and weights.
- [ ] Export single-file dynamic-length FP32 ONNX, then actual dynamic q8.
  Publish only complete bundles with candidate ID, parent, graph/tokeniser
  hashes, sizes, pooling rule, opset, quantisation and runtime identities.
  Stage the shipping Xenova baseline
  `751bff37182d3f1213fa05d7196b954e230abad9`, unchanged worker, Node runtime
  dependencies and WASM assets under lab-owned roots. Keep candidate ID distinct
  from the official built-in ID.
- [ ] Freeze tolerances on development controls. Run the real unchanged worker
  on both candidate and reference, including boundary lengths 253–255,
  multi-stretch, empty/whitespace, and Unicode around the 50,000 UTF-16 unit
  rule. Run a separately labelled diagnostic with the same graph, tokeniser,
  WASM, threads and policy. Report its measured short and long drift from the
  unchanged worker's returned final vectors. Show full-precision ranks and
  observed reversals for both precision changes.
- [ ] Verify the exported bundle from a clean local directory, using a fresh
  process with networking disabled. Use verified unchanged-worker vectors for
  subsequent q8 measures. Commit the export slice.

## Phase 4E — Measure retrieval in disposable Outpost fixtures

**Work in** `server/modellab/embeddings/evaluation.py`,
`runtime/embeddings/hybrid-eval.mjs`, `examples/embeddings/evaluate.py` and
the existing embedding evaluation panel.

- [ ] Test stable identities, zero eligible denominators, eligible empty
  ranking, ambiguous unknown-answer row, differing spelling follow-ups and
  an incomplete index. The metric records contain the denominator and coverage
  for each comparison arm. Treat an absent rank list for an otherwise eligible
  query as zero and missing judgement coverage as unknown.
- [ ] Compare random/trained scratch, base/tuned FP32, tuned FP32/export and
  shipped/tuned q8 over the same frozen passage inventory using exhaustive
  cosine. Store ranked IDs and grades. Report fixed-ideal nDCG@5, success@3
  for grade ≥2, explicit no-answer false-positive rate at a fixed operating
  point, and wins/ties/losses. Count only exhaustive judgements for corpus
  recall.
- [ ] Run the separate real hybrid experiment on two own-entity fixture
  roots at Outpost revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`.
  Use the pinned entity factory and pure metrics, actual worker-backed
  providers through `SemanticService.overrideProvider`, full indexing and
  the unchanged Fastify search route via injection. Start no listener. Exclude
  external collections, the listener-based search-quality suite and every
  sealed set. Use the 146 ordinary development queries for the fixed-ID
  measures and the 137 ordinary rows with patterns for the companion CLI
  metric. Confirm those source-derived counts when running. Record per-arm
  original/spelling follow-up queries, model-specific thresholds, scoring
  eligibility, filters, grouping, cold/warm latency and storage.
- [ ] Publish the measured development report and repeatable local commands.
  Use the browser for keyboard-driven score inspection and rerun. Complete
  product, optional and browser gates, then commit. A negative result is a valid
  measured finding. Record any difference caused by differing hybrid policies
  separately from the encoder-only comparison.

## Phase 4F — Measure which evidence changes answers

**Proposed scope for `lab-djc`. Work in**
`server/modellab/rag/{retrieve,context,score,routes}.py`,
`web/src/features/rag/`, `examples/embeddings/answer.py` and
`docs/real-world/rag.md`. Reuse corpus snapshots, encoder artifacts and recorder
evidence. Begin with the small local lesson, then select eligible pinned
documentation as a second corpus.

- [ ] Add a versioned `AnswerCase` with fixed question/history, expected
  claims, supporting passage IDs and explicitly graded no-answer cases. Use
  document and query families to keep training inputs apart from held-back
  cases. Test false citation IDs, citation presence without support, empty
  retrieval, retrieval failure, dropped passages, and an unsupported model
  count field. Keep evidence, relevance, answer correctness and accepted
  abstention separately scoreable.
- [ ] Expose real lexical/dense results, reciprocal-rank fusion, a deterministic
  local reranking exercise on the shortlist, and a follow-up rewrite that shows
  its input and output. Freeze one retriever at a time alongside a baseline so
  the affected change can be measured. Display exact selected chunks, source
  offsets, score stages, prompt assembly, the reason and position for each
  dropped segment, and the citation lookup. Use exact counts where an actual
  tokeniser and matching formatted input are available. Otherwise show
  backend-reported total or clearly marked estimates.
- [ ] Use real, already approved Qwen3/Ollama generation on a bounded authored
  case set. Hold prompt formatting, model identity, context/output budgets
  and sampling settings fixed for the comparisons. Measure question only,
  retrieval context, and a known-support passage control. Also measure a prompt
  change at fixed evidence and a no-evidence abstention control. Record answer
  and source support, retrieval metrics, failure counts, latency and local
  resources. Show unavailable values as unavailable.
- [ ] Link the real recorder turn with its actual Outpost messages and citation
  records. Where using the lab's alternate retrievers/context builders, label
  their evidence as lab experiments. Inspect one literal-ID case, one
  paraphrase, one follow-up and one unsupported answer in the browser. Run the
  same frozen cases in the terminal and verify the report before committing.

## Phase 5A — Compare real local chat models

**Proposed scope for `lab-5rj.5`. Work in**
`server/modellab/comparison/{fixtures,service,score,routes}.py`,
`web/src/features/comparison/`, `scripts/recorder_acceptance/` for shared
offline preflight and observation utilities, and
`examples/compare_outpost.py`. Use the recorder's existing control and saved
result path. Keep comparison orchestration and evaluation separate from native
capture.

- [ ] Implement a frozen `ComparisonManifest` with evaluator version, fixture
  and rubric hashes, runtime and artifact versions, per-arm configuration, case
  order, starting conversation state, source snapshots, context and generation
  settings when controlled, and repeat policy. Test changed models/passages,
  insufficient or one-sided results, unmatched captures, failure/cancelled
  turns, and scenario eligibility. Score successful wrong answers as wrong
  answers. Keep failed requests visible in their own operational denominator.
- [ ] First run the installed Qwen3 control using actual fresh Outpost
  conversations. Use an offline staged, hash-verified second local `name:tag`
  for the multi-model pass. Index equivalent document bytes and verify capture
  contents rather than assuming identical prompt text or context. Separate
  actual fresh Outpost trajectories from an Ollama-only comparison replaying the
  same captured request payload with only the model identity changed. Surface
  request context or tool-round differences when they occur in the real runs.
- [ ] Apply a versioned rubric to labelled grounded-answer, decline, exact
  lookup and follow-up cases from the eligible development fixture. Keep manual
  judgements for semantics that exact checks cannot establish. Report paired
  quality and failure counts, warmed and cold latency, backend-reported
  prompt/output tokens, throughput, and peak local memory with its measured
  scope and sampling method when available. Preserve raw evidence and digest
  links. Treat offered tools and executed tools as different observations.
- [ ] Verify both actual model results, matched replay, cancellation/restart
  and readable private evidence with the browser/CLI. Review the retrieval and
  prompt controls before starting tuning. Record what specific gap or learning
  question tuning will test. Commit the comparison slice. Keep integrations
  requiring other runtimes or remote connectors on their original follow-ups.

## Phase 5B — Make the model tree with real training

**Proposed scope for `lab-036` and `lab-036.1`. Work in**
`server/modellab/training/chat_adaptation.py`,
`examples/standard_tools/{train,adapt,inspect_saved}.py`, new shared
`examples/standard_tools/{variants,score_chat}.py`,
`server/modellab/tuning/{bundle,routes}.py`,
`web/src/features/tuning/` and `docs/standard-tools.md`.

- [ ] Add a matched, locally authored supervised chat lesson with explicit
  template, split and answer-only target mask. Reserve distinct source and
  question families for evaluation. Test that system/user/padding tokens do
  not contribute to the answer loss and that the first answer and EOS targets
  do. Test that no target survives truncation only to be counted as a trained
  example. Avoid external generation or a paid key for this development suite.
- [ ] Start with the lab's hand-written Tiny GPT. Copy an actual trained
  checkpoint and freeze that base. Build full-weight and explicit low-rank
  updates from the same base, then merge trained deltas into a separate
  weights copy. Keep optimiser steps, changed weights, rank and matrix shapes,
  and the held-back answer mask inspectable. Make a documented local
  signed-int8 weight artifact for the hand-written model that
  the lab can actually reload and dequantise to calculate a prediction. Show
  that path and its numeric and disk-size effects. Follow the model-kind and
  RunStore support from phases 3 and 4. The historical failed custom-tokeniser
  GGUF parity experiment applies to this family's Ollama compatibility.
- [ ] Extend the genuinely trained tiny GPT-2 standard-tools exercise in the
  already locked CPU env. Clone one real saved base into an untouched arm, a
  full-weight fine-tune, and a separate PEFT LoRA arm. Use the same tokeniser,
  training rows and order, label mask and held-back evaluation. Save/reopen the
  base and full weights, the adapter with the base identity, and merged weights
  via `merge_and_unload`. Record parameter counts, base immutability in the
  adapter branch, real training loss and resource use. A small CPU quantisation
  lesson may use a separately labelled runtime-supported quantised artifact
  with measured size/logit drift. The Ollama requirement belongs to Phase 5C.
- [ ] Save a catalogue that links each artifact digest to its exact parent,
  transformation, tokenizer, template and training/evaluation manifests. To
  keep a clear provenance chain, comparisons reopen verified local bundle IDs.
  Display per-case outputs, evidence checks, answer-only loss, same-input top
  candidates, inference timings and size. Test genuine weight changes,
  adapter/base identity rejection, and merged/unmerged parity at a fixed
  tolerance in fresh processes. Verify the browser and CLI lesson before
  committing.

## Phase 5C — Tune a small open chat model and verify Ollama export

**Proposed first candidate**

Use the original trainable Qwen3-0.6B safetensors/tokeniser/chat-template bundle
from a verified local, pinned revision if available. Use the standard-tools
offline runner, with the exact package/version set verified for this checkpoint.
The existing `qwen3:0.6b` Ollama blob supplies stock inference evidence. Establish
its upstream lineage before using it as the matched weight control. An Ollama
download alone supplies no original training-format weights or optimiser state.

**Work in** `examples/standard_tools/{variants,score_chat,export_ollama}.py`,
`runtime/recorder/` and `server/modellab/tuning/` only where a narrowly
scoped lab-owned import path is required. Update the tuning and comparison UI
and `docs/export-for-ollama.md` with the actual acceptance.

- [ ] Preflight artifact revision, licence, local runtime versions, disk space,
  CPU and memory. Run a measured bounded short-sequence LoRA pilot before
  committing to a run budget. For the full-weight open-model arm, measure a
  bounded CPU pilot with optimiser allocation and checkpoint cost before a
  realistic run. Use compatible MPS or CUDA only when measured and needed and
  under its own resource budget. Record an unrun full-weight arm as incomplete.
- [ ] Train the small open model on the frozen approved prompt/answer and
  citation or abstention cases, with matched weights and honest recorded
  progress. Compare base/full/adapter/merge before quantisation. Test that the
  merged and adapter forms agree on fixed token IDs/visible outputs within
  a declared tolerance, with a reproducible command in a fresh process.
- [ ] Use a pinned offline converter supporting the actual architecture to
  create matched base and merged float GGUFs, then quantise both with the same
  method. Verify tokenisation and the chat template (leading whitespace,
  Unicode, BOS/EOS, marker boundaries, and thinking mode when exposed) and
  compare output scores where the target exposes them. Record parameter,
  tensor/metadata, format, quantiser versions and artifact hashes. Test that
  identities and drift failures prevent a compatibility claim.
- [ ] Import the verified GGUF and explicit template into a separate empty
  lab-owned Ollama store, offline. Reopen it in a fresh runtime, run an
  actual model request with the exact new tag, then use the Phase 5A same-question
  evaluation through unchanged isolated Outpost. Compare equal precision and
  runtime first, then show the quantisation change separately. Reuse the
  Phase 4F rubric with base and tuned inference, each with question only and
  with the same frozen retrieval context, to separate tuning and retrieval
  effects on the shared lesson. Save adverse outcomes and record the
  development evidence for a later adoption decision.
- [ ] Run the complete comparison and tuning browser path, reproduce the
  experiment in the CLI, independently review isolation and report claims, and
  commit. Keep the real runtime identity, prompt IDs or available observations
  and the exact matched per-case verdicts in the evidence.

## Asset gates and completion evidence

| Point of use | Already possible locally | What must be demonstrated or supplied |
| --- | --- | --- |
| 4A–B | Authored corpus, explicit folder import, handwritten CPU training and all product tests. | Staged pinned Outpost docs and a reviewed eligibility list for the Outpost-docs result. |
| 4C | Optional command tests and shortlist experiments with the scratch encoder. | Exact trainable FP32 MiniLM files and locked CPU tool dependencies. The staged q8 graph cannot substitute for them. |
| 4D–E | New code and fixture contracts against checked-in authored data. | Exact source, Node/WASM assets, approved dependency versions, shipped q8 hash match, candidate export and completed actual worker/index runs. Verify before reporting metrics as measured. |
| 4F & 5A | The already approved Qwen3/Ollama artefacts can support grounded versus ungrounded controls and a real baseline if still staged. | A second verified local model for a multi-model Outpost comparison. Use an existing available artifact, a supplied local bundle, or separate fixed acquisition approval. |
| 5B | Real tiny CPU training and PEFT with the staged standard-tools project. | Measure the complete tree including quantisation and stage/reload identity. |
| 5C | Local rubric, matched data, preparation code and CPU pilot setup. | Pinned trainable open-model files, compatible converter/quantiser and exact runtime, verified storage/memory budget and real export and evaluation. A longer run or larger model may need a compatible accelerator. Evaluate the required 0.6B CPU pilots before making hardware an owner dependency. |

Where a prerequisite is absent, finish independent offline work first. Then
name the precise asset, revision, known file sizes, licence, and purpose
together in one request for local supply or bounded acquisition. Mark the
affected real-asset acceptance pending. Independent human judgements and
protected blind evaluation are optional for a future adoption study.

### Local inventory and acquisition facts

- The normal local model store showed only `qwen3:0.6b` in both its manifest
  layouts. The canonical manifest is 858 bytes and lists a 522,640,096-byte
  weight layer. Recorder acceptance already verified the exact native
  manifest, Q4_K_M inference, Apache 2.0 licence and official runtime image.
  The read-only inventory checked tags and metadata. Recheck actual hashes and
  readiness before a new run. [Recorder asset report](../handoff/2026-11-30-recorder/model-assets-report.md)
- A second model is a real Phase 5A dependency. Propose a small local
  instruction model such as `smollm2:360m` for a model-family comparison, or
  `qwen3:1.7b` for a same-family capacity comparison. The owner may supply an
  equivalent installed artifact. These are planning candidates. Resolve
  exact tag, digest, licence and transfer size before offering acquisition.
  Record output-template and model-family differences if the selected model
  adds both factors. A second configuration of the existing Qwen tag remains
  useful as a prompt or sampling control.
- The default Hugging Face cache showed no matching MiniLM or Qwen3 training
  bundle. For Phase 4C, require the pinned MiniLM model's
  `model.safetensors`, `config.json`, `tokenizer.json`,
  `tokenizer_config.json`, the original special/vocabulary files the local
  loader uses and the upstream licence notice. Verify the exact file list,
  hashes, licence and byte totals against that revision before acquisition.
  Avoid fetching alternate weights or frameworks outside the recipe.
- The Phase 4D release baseline is exactly
  `onnx/model_quantized.onnx` (22,972,370 bytes), `tokenizer.json`
  (711,661 bytes) and `tokenizer_config.json` (366 bytes), totalling
  **23,684,397 bytes**. The design records an earlier sighting of matching-size
  local files. A new run needs hash verification plus the licence, pinned
  worker source and its exact Node/WASM dependency set.
  [Embedding design](../specs/2026-11-30-embedding-lab-design.md#export-into-the-unchanged-worker)
- The staged standard-tools Python 3.13 environment has PyTorch 2.15.0,
  Tokenizers 0.22.2, Transformers 4.57.6, PEFT 0.18.1 and safetensors 0.8.0.
  Its package metadata did not show ONNX, ONNX Runtime, ONNX Script, GGUF or a
  llama.cpp Python binding. Node 26.13.1 and an Ollama executable are present.
  No converter or quantiser was found on the command path. Verify optional
  tools in their own locked environments and pin the specific supporting
  builds needed for export. An installed executable alone establishes neither
  readiness nor export compatibility.
- For Phase 5C, stage the original `Qwen/Qwen3-0.6B` safetensors shards,
  model and generation configs, tokeniser files, chat template and licence
  from an exact verified upstream revision. The Q4_K_M transfer size above is
  for Ollama inference. Determine the actual training-file sizes and
  revision before requesting them. The repository records a 32 GiB Mac and a
  successful Tiny model MPS run. Actual CPU/MPS memory and reliability for
  this recipe remain an experiment. [Native training note](../../../README.md#troubleshooting)

## Review focus and gates

The review should exercise family leakage across splits (4A), loss of a usable
step when a resume or archive is interrupted (4B–C), silent changes to
stretch/pooling or q8 identity (4D), incomplete indexes and differing score
eligibility (4E), plausible unsupported citations (4F), unmatched actual
Outpost prompts or model identities and failed settlement (5A), and a valid
weight export with mismatched original-text token IDs (5B–C).

For each increment run the named failing test first, then the targeted tests
and product entry point before committing explicit paths. Run server
`uv run pytest`, web `pnpm test && pnpm typecheck && pnpm build` and the built
app's `pnpm --dir e2e exec playwright test --trace off` journey for the
affected milestones. Run each genuinely used optional environment's locked
offline suite. Record exact commands, artifact versions, results,
limitations and review verdicts in the handoff. Keep the relevant parent
ticket open until all its required real-asset milestones have been verified.
