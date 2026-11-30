# Phase 4C MiniLM readiness and implementer handoff

Read-only assessment for the approved embedding design and connected plan.
Begin implementation after the scratch integration review. The intended
result is a real local FP32 adaptation and measured before/after retrieval.
No MiniLM weights were loaded, downloaded, trained or accepted in this audit.

## Local prerequisites

- **Trainable model.** The allowlist in
  `/private/tmp/modellab-later-assets-2026-11-30.md` is authoritative for file
  identities. It records `sentence-transformers/all-MiniLM-L6-v2` at
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0, 11 files and
  **91,578,415 bytes**. The 90,868,376-byte weights file has LFS SHA-256
  `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.
  No such fixed snapshot was found at its default Hugging Face cache path.
  A supplied verified local copy could satisfy the requirement. Metadata,
  model card and reference pooling settings are present. They cannot train a run.
- **Tools.** The existing standard-tools Python 3.13 environment contains
  PyTorch 2.15.0, Tokenizers 0.22.2, Transformers 4.57.6 and safetensors 0.8.0.
  Use its `pyproject.toml` / `uv.lock` as CPU platform precedent. 4C needs its
  own verified locked `examples/embeddings/minilm/` project or equivalent
  documented compatibility with those exact local packages. A new install or
  model fetch is a separate explicit preparation action. PEFT and ONNX are
  unnecessary for this full-encoder FP32 phase.
- **Parity reference.** The pinned Outpost built-in manifest identifies
  Xenova revision `751bff37182d3f1213fa05d7196b954e230abad9`. 4C only needs its
  two verified tokeniser files for parity. `tokenizer.json` is 711,661 bytes,
  SHA-256 `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0`.
  `tokenizer_config.json` is 366 bytes,
  `9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3`.
  Use any already staged verified copies first. A prior size sighting does
  not establish identity. The actual JS parity check needs the locked local
  `@huggingface/tokenizers` package used by the pinned worker. A Python-only
  comparison of the JSONs is a preliminary check. Full ONNX/worker/WASM
  execution, verification and quantisation belong to 4D.
- **Corpus.** 4A has verified a pinned-copy example with 48 passages, 34
  questions and 9 eligible train questions at 768 bytes. These counts precede
  tokenisation with MiniLM. Use immutable `PairBundle` IDs and actual reviewed
  negatives. After ID encoding collect the surviving counts. Keep validation
  and final families out of the optimiser; keep final out of model choice.

## Implementation boundaries and reusable code

- `examples/standard_tools/train.py:278–314` already shows local-only loading,
  explicit safetensors, FP32, fast tokeniser and missing-tensor checks;
  `staged_output` shows exclusive publication. The standard-tools tests
  provide a Python audit hook and empty offline cache. Reuse these patterns.
  Verify the selected root against `path_policy`. Copy and hash exact allowlisted
  regular files with `downloads.safefs.Folder`-style descriptor reads. Refuse
  partial, changed, unexpected or linked payloads and nonmatching architecture.
  Hash raw bytes and validate upstream Git blob/LFS hashes before loading.
  Publish a lab-owned immutable model ID and preserve original notices.
- Child runs in the operator-prepared locked interpreter. Use fixed argv,
  private working directory, explicit CPU/thread settings and scrubbed
  environment. Set offline and telemetry-off flags before imports; use
  `local_files_only=True`, `trust_remote_code=False`, `use_safetensors=True`.
  Reject remote/unsupported configuration and pickle fallbacks. Pin actual
  supported config/tensor shapes, check loading info and identify any allowed
  legacy buffers by name, dtype and shape. No default-cache auto-import,
  UI installer, shell execution or listener. Acceptance adds an independent
  network-denied process check.
- `recorder/runtime.py:_run` shows select-based bounded pipes, private stdin,
  deadlines, process groups and cleanup. Its one-shot signature and recorder
  errors are not a training protocol. Put the small model bridge in
  `embeddings/optional.py`. Use one child for an admitted training run,
  bounded one-shot inspect/evaluation elsewhere, a fixed-size versioned JSON
  message with operation/run/step/request IDs and bounded named files for
  tensors. Parent creates and verifies all paths; no arbitrary child paths,
  unbounded stderr, raw text in logs, callable pickles, unknown operations
  or partial results. On bad frames, timeout, exit or cancellation reap the
  process group. Guard heavyweight concurrent child loads; no second queue.
- `TrainingWorker` owns the one active run and invokes `kind.train(ctx)`.
  `TaskBoard` reads queue, `run.status`, `run.step` and `config.steps` already.
  Parent waits for pause, checks stop, and drives one update at a time; child
  stops between commands. The last completed step can be committed on Stop.
  Honour the existing shutdown and disk guard; a forcibly ended update
  leaves the last verified checkpoint openable. Keep private, versioned
  checkpoint evaluation distinct from GPT loss/perplexity/samples.
- Use the scratch resolver's shared corpus/split/label evidence and eligibility
  functions. Keep MiniLM selection separately identified from the scratch
  kind, with the same capability-driven encoder UI. Avoid a selector hardcoded
  to scratch kind, 32 dimensions, one layer, character tokeniser or its PAD ID.
  Keep an explicit 6-layer/384-width actual config receipt, check its heads
  against the verified model. Model construction, training and reconstruction
  stay in the optional environment, including any tokeniser methods supplied
  through the adapter. Never copy optional Python objects into a checkpoint.

## Numeric protocol and saved state

- Verify actual content IDs and added markers against the exact shipped
  tokeniser on punctuation, whitespace, accents, unknowns and Unicode. Do not
  infer parity from the family name or sentence config. Report concrete
  differences if present. Training takes one stretch per item. Use the
  original tokeniser and omit items over 254 content tokens and empty-content
  training items. Recheck that every retained query has all its remaining
  reviewed positives represented and at least one usable negative. Freeze
  the remaining exact IDs/masks and exclusions, no silent prefix truncation.
  Train the real encoder with the shared multi-positive objective and explicit
  candidate masks. Record actual trainable and gradient-bearing counts;
  a pooler that never contributes to `last_hidden_state` need not receive
  gradients. Explain retained unused parameters accurately.
- On inspect return true IDs, masks, markers, token/position/type embedding
  values, selected hidden coordinates and attention from the verified model.
  Verify that attention is available under the selected backend (for example
  eager attention) and record backend/precision. Outpost at the pin slices
  **50,000 JavaScript UTF-16 units** before tokenisation. Then it runs up to
  254 content IDs between the original opening/closing markers per stretch,
  with all valid attention entries and zero type IDs. Mean over all real
  positions including both markers, normalise each stretch, weight by its
  content count and normalise again. A single stretch uses its own vector.
  Empty/whitespace inputs still go through the special-token path; scratch's
  empty-vector convention cannot substitute. Establish the exact
  surrogate-boundary behaviour with the reference before claiming parity.
  Record FP32 arithmetic tolerance; the worker accumulates in Float32Array.
- Parent publishes complete checkpoints via `RunStore.save_step` and then
  emits the event/evaluation. Child writes only a complete private return
  file. Parent verifies identity/size and streams it to the store's target;
  named placement can hand the writer an already-open descriptor. A parent
  `/dev/fd/N` alias does not cross Popen by default; explicitly inherit its
  verified descriptor or copy it into a checked lab staging file. Never pass
  an unchecked archive path. On Continue verify/rebuild before rewind and
  recheck actual version under the worker lock. Close prepared children when
  a competing request wins or a queued start is abandoned.
- Save exact completed step, model, optimiser, schedule, CPU RNG/dropout and
  sampler state, prepared pairs/IDs and digests, original tokeniser assets,
  full configuration and base identity. Self-contained resume must work when
  the imported base folder is absent. Store exact-step matched evaluation
  before publication, preserve undefined denominators, and use immutable
  revisions. Write a separate complete tuned inference safetensors directory
  with parent lineage and unchanged tokeniser hashes. Budget about **273 MB**
  per mature checkpoint if all 22.7M stored FP32 weights have two AdamW
  moments, before overhead. Measure the actual file, staging peak and process
  memory. The scratch plan's 8 MiB read limit is unsuitable here.

## Acceptance sequence

1. Red/green synthetic plumbing for bad assets, mismatched IDs, oversized
   pairs, missing tensors, partial child replies, cancellation and archive
   descriptor use. Mark this as protocol evidence only.
2. In a network-denied process verify the actual pinned model/tokeniser,
   compare IDs to the verified shipped tokeniser, and trace real short and
   multi-stretch FP32 inputs. With one fixed CPU environment train on eligible
   pinned Outpost-doc pairs, observe a real encoder weight change, and record
   timing, memory and omitted candidates. Fresh process reloads the tuned
   inference directory and exact checkpoints. Compare stop/resume to
   uninterrupted batch, loss and weights, for restored archive and named disk.
3. Compare untouched/tuned FP32 on the same held-back headings and authored
   graded questions with fixed inventory, expose regressions and coverage.
   Follow the real Train → Runs → Inspect → Evaluate route and terminal
   counterpart. A negative result remains a valid measured outcome. Keep
   missing prerequisites visible and acceptance pending until these controls run.

Audit opened local code, the exact pinned worker/manifest source and asset
metadata only. No repository writes, downloads, network or Outpost execution.
