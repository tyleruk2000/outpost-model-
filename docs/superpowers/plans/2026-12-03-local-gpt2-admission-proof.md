# Local GPT-2 admission and restart proof

> **For agentic workers:** use repository subagent-driven-development or executing-plans, with test-driven-development. The owner approved both model sources and delegated implementation and review. This is the prerequisite proof for the downloaded GPT-2 product branch, not completion of that branch.

**Goal:** Establish a checked local GPT-2 base, exact original tokeniser and restartable prose adapter recipe before connecting it to app runs.

**Architecture:** Preserve the existing standalone scripts. Add a small optional-runtime module with explicit typed input and checkpoint records. Use disposable local GPT-2 models for proof; freeze measured compatibility and resource boundaries before planning app admission, queue integration and UI against those records.

**Tech stack:** the existing locked `examples/standard_tools` Python environment, PyTorch, Transformers, PEFT and safetensors. No new dependency or installation is required for development.

**Spec:** `docs/superpowers/specs/2026-12-03-own-model-fine-tuning-design.md`, approved staged design, downloaded GPT-2 branch. Bead `lab-036.9` remains open until subsequent app acceptance.

## Global constraints

- Original local source files remain byte-identical. All outputs are separate descendants; adapters need their exact base.
- Support only an unquantised GPT-2 bundle with one safetensors weights file and its original fast tokeniser. No arbitrary custom code, sharded models, GGUF, Ollama tags or remote acquisition.
- CPU first; full-weight native GPT and Qwen answer-only recipes remain separate.
- Continue the proven rank-4, alpha-8 `c_attn` LoRA recipe with `fan_in_fan_out=True`, bias none, original dictionary, block size at most 64 and batch size four. Record actual PEFT dropout and optimiser defaults explicitly rather than relying on an unrecorded library default.
- Prose next-token training scores actual document endings, masks artificial padding and shifts once. Hold out whole distinct documents before tokenisation. Unknown base-training overlap remains unknown.
- No private owner inputs, live services, surprise downloads or tools installed automatically. Use the already installed locked environment and authored disposable text/models.
- This proof does not advertise hardware readiness for arbitrary model sizes. Resource observations and configured refusal thresholds are different fields.

## Review focus

1. A source changes while being read: no successful identity or child may refer to mixed bytes.
2. A missing tensor is silently initialised by a loader: reject incomplete base/adapter state instead of accepting plausible output.
3. Padding and document-end IDs coincide: score real ending targets and exclude only padding positions.
4. A restart changes random sampling or dropout: reproduce the uninterrupted CPU continuation with actual nonzero state.
5. Recorded base-training provenance is incomplete or overlaps validation: retain unknown status or refuse demonstrated overlap; never infer unseen text from absent records.

## Task 1: Freeze checked local inputs

**Files:** create `examples/standard_tools/gpt2_tuning/{__init__,inputs}.py` and `examples/standard_tools/tests/test_gpt2_tuning_inputs.py`. Keep `train.py`, `adapt.py` and `inspect_saved.py` behavior unchanged; reuse their encoding and identity helpers where semantics match.

**Interfaces:** `inspect_base(directory: Path) -> BaseReceipt` and `prepare_texts(directory: Path, base: BaseReceipt) -> Preparation`. Immutable receipt fields include ordered file names/lengths/SHA-256, config and tokeniser identity, actual architecture and parameter inventory, runtime versions, and observed compatibility/refusal. Preparation binds receipt digest, ordered train/validation document fingerprints, actual window IDs/labels and target denominators. Paths are private worker inputs, not browser DTOs.

- [x] Write failing tests for non-GPT-2, quantised/sharded/adapter-only input, missing or extra weight keys, inconsistent dictionary, changed source, non-finite arrays and excessive header-declared shapes. Use tiny locally authored fixtures; never fetch a model.
- [x] Implement bounded structural admission before allocation. Freeze explicit checked file/header/shape limits in the module and report why those limits were chosen. Read only the allowlisted config, weights, original fast-tokeniser files and optional known provenance; reject links and unexpected code. Hash the exact handles used and verify the snapshot remains unchanged before returning a receipt. Loading uses local-only, remote-code disabled and safetensors only.
- [x] Write tests for deduplication before whole-document split, real EOS versus padding, variable-length batches, Unicode pieces, too-short input, exact base overlap and unknown provenance. Verify the target-weighted mean against independent per-position log-softmax, including final short windows.
- [x] Implement preparation using the frozen original dictionary and existing deterministic document split semantics. Return explicit source/document and window boundaries; do not hide truncation or merge validation into training.
- [x] Run `cd examples/standard_tools && uv run --locked --offline pytest tests/test_gpt2_tuning_inputs.py tests/test_workflow.py -q`. Return frozen source/receipt examples, test results and a patch for independent review. No app readiness claim yet.

## Task 2: Exact adapter updates and independently reopened state

**Files:** create `examples/standard_tools/gpt2_tuning/{recipe,checkpoint}.py` and `examples/standard_tools/tests/test_gpt2_tuning_checkpoint.py`.

**Interfaces:** `open_recipe(base: BaseReceipt, preparation: Preparation, seed: int, learning_rate: float) -> Recipe`; `Recipe.update() -> UpdateReceipt`; `Recipe.save(path: Path) -> CheckpointReceipt`; `restore_recipe(base, preparation, checkpoint) -> Recipe`. Freeze finite bounded controls and recipe version in Task 1's reviewed receipt before running this task. Save named adapter tensors, named optimiser moments/counters, CPU RNG, sampler state and completed-step cursor with exact base/preparation/recipe/runtime identities.

- [x] Write failing tests for changed base, changed prepared text, mismatched runtime/recipe, wrong named moments, missing/extra tensors, malformed dimensions and corrupted saved bytes. A failed restore must leave the old checkpoint unchanged.
- [x] Use one validated safetensors container and bounded metadata; no general Python object deserialisation. Publish exclusively after full validation and preserve the existing checkpoint on interrupted output. Save actual step zero with empty optimiser state.
- [x] Train a disposable tiny GPT-2 adapter, checking unchanged frozen base bytes and changed adapter arrays. Preserve tied weights. Independently compute one scored target's probability/loss and one actual adapter update using recorded optimiser operands. Capture actual values rather than synthetic expected improvements.
- [x] Compare a nonzero-dropout uninterrupted run against stop/reopen in a fresh process. All adapter parameters, named optimiser state, random states, cursor and next update must match exactly on the same CPU runtime. Move the original input directory after immutable admission and demonstrate that the descendant uses its owned checked copy.
- [x] Reopen zero and final in separate processes and measure the same held-back targets and fixed prompt IDs. Keep loss, next-token observations and any generated text distinct. Preserve a worse result as measured; do not tune the recipe against final outcomes.
- [x] Run `cd examples/standard_tools && uv run --locked --offline pytest tests/test_gpt2_tuning_checkpoint.py tests/test_gpt2_tuning_inputs.py tests/test_workflow.py -q`. Independent review gates the next task.

## Task 3: Measure supervised execution and freeze the product seam

**Files:** create `examples/standard_tools/gpt2_tuning/probe.py`, its focused tests, and a handoff under `docs/superpowers/handoff/2026-12-03-local-gpt2/`. Root owns app implementation planning after this proof.

- [ ] Run the reviewed recipe only on disposable locally created GPT-2 fixtures under the existing approved native guard and fixed optional interpreter. Reuse the Qwen guard only after its product implementation is reviewed; otherwise retain this task as a prerequisite rather than weakening isolation.
- [ ] Before advertising downloaded GPT-2 readiness, exercise a locally authored full-size architecture as well as the tiny plumbing fixture: GPT-2 dimensions 12 layers, 12 heads, width 768, 1,024 positions and 50,257 vocabulary IDs. Construct it locally with a matching original byte-level dictionary; random authored weights prove execution and resource scope, not pretrained quality. Do not acquire another model. The current 64 MiB/16M development policy must keep refusing it until a separately versioned bounded full-size policy has passed structural-limit tests and this supervised measurement. Freeze that policy's actual parameter/file limits from the checked fixture and keep broader sizes unavailable. Include complete original-byte preservation and fresh-process restart, not just a successful load.
- [ ] Record real CPU time, sampled child RSS, input/output bytes and peak simultaneous temporary writes separately. Exercise bounded cancellation, timeout and malformed protocol refusal. Freeze separate verification, preparation, load/restore, update and comparison limits and require the parent supervisor to enforce them. Unsupported runtime/guard combinations remain unavailable.
- [ ] Exercise final-output directory replacement and interrupted publication under the owned storage/supervisor boundary. Task 2's optional library does not establish hostile same-user directory-race or power-loss recovery guarantees. Define the supported recovery boundary and refuse uncertain previous output rather than overwriting it.
- [ ] Produce exact JSON examples for passive setup, local-source admission, explicit text preparation, new run, saved step and comparison. Browser choices use opaque admitted IDs, never paths. Define effective privacy, unavailable reasons, exact revision binding and bounded payload sizes from the proven records.
- [ ] Prepare the subsequent app plan against those reviewed interfaces: operator-configured local sources copied into immutable lab ownership; existing dataset/document split integration; shared training queue and ordinary Stop/Continue; dedicated model-kind capabilities; reset/delete ownership; explicit preparation/start UI; matched before/after; real keyboard/theme/narrow-browser acceptance; guides, full gates and owner-preserving deployment. Do not close `lab-036.9` for the optional-runtime proof alone.

## Self-review and execution order

This plan deliberately proves the new saved lifecycle before app wiring. It
covers the approved GPT-2 recipe and the five failure classes above. App-facing
privacy, worker lifecycle, source management and browser delivery are required
subsequent work, explicitly blocked on the frozen measured seam. Native GPT UI
and the fixed-Qwen contract can continue independently. No new owner design
question is required for these already approved boundaries.
