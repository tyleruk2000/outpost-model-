# Fine-tune a saved native model

> **For agentic workers:** use repository subagent-driven development or executing-plans. The owner approved the staged own-model design and delegated implementation/review. Do not ask again about the execution method.

**Goal:** Select an actual saved lab GPT and new text, create an independent trained descendant, and inspect a truthful before/after comparison.

**Architecture:** Keep the GPT kind and queue. A dedicated admission path freezes verified parent weights and the matching tokeniser into child-owned starting evidence. The child starts at update zero with a fresh optimiser and its own immutable input provenance. Ordinary Continue remains unchanged. Reuse native training, inspection and matched scoring rather than inventing another engine.

**Tech stack:** existing FastAPI/Pydantic, PyTorch, RunStore/worker and React.

**Spec:** `docs/superpowers/specs/2026-12-03-own-model-fine-tuning-design.md` (approved). This plan implements the native branch only. Local GPT-2 and custom Qwen preparation remain required subsequent plans; the fixed-Qwen plan remains independent.

## Global constraints

- Preserve original model, tokeniser, optimiser, datasets and history byte for byte.
- Use disposable fixtures only. No live Outpost changes, downloads or external calls.
- A child uses the parent's exact architecture and vocabulary/ID mapping. Never fit a replacement dictionary silently.
- New objective is continued prose next-token learning, not answer-only chat supervision. New optimiser and child step zero are labelled explicitly.
- Inherit privacy from parent and selected dataset. Keep acknowledgements scoped to the actual source and action.
- Source and child revisions, dataset split identity and initial-weight provenance must remain exact across queueing, cancellation, restart and comparison.
- Initial scope uses the existing bounded native exact reader (96 MiB source, 32 MiB unique FP32 parameter bytes). Oversized, unsupported or unverified sources remain unavailable.
- Preserve worker guard → storage transfer lock order and existing source protections. Do not acquire scheduler locks under transfer locks.
- Screens use existing tokens, loading/empty/error states, keyboard access and contained 390 px tables in both themes. Opening a page or changing a selection never trains or generates.

## Review focus

1. Parent changes between preview and admission; refuse stale revision before creating a ready child.
2. Queued child starting evidence changes; refuse before an update, never fall back to random weights or latest parent.
3. New data contains unknown pieces or too few usable tokens; show actual coverage and refuse unusable inputs.
4. Private parent with public new text; the descendant and comparison stay private.
5. Child is interrupted or parent later disappears; verified child Continue restores its own state, with no mutation of parent history.

## Task 1: Verified child admission and actual training

**Files:** new `server/modellab/fine_tuning/{__init__,native,native_routes}.py`, `server/tests/test_native_fine_tuning.py`; narrow shared seams in `training/{worker,loop}.py`, `app.py`, and only if needed the existing tokeniser reader. Root coordinates these seams with Qwen work; changes must be integrated serially.

**Interfaces:** strict `POST /api/fine-tuning/native/preview` accepts `run_id`, `step`, `format`, `expected_revision`, `dataset_id`, `confirm_private`. Strict `POST /api/fine-tuning/native/runs` adds bounded `steps`, `learning_rate`, `seed` and the exact preview/preparation identity. Returns ordinary `RunInfo`. IDs use existing validators, steps exclude bool/negative/out-of-range, numbers are finite. No arbitrary config, paths or tokeniser overrides. Both endpoints are explicit operations; preview has no weight update or generation.

The preview returns exact source identity/build, original tokeniser identity, new dataset split identity, real encoded counts and unknown-piece scope, permitted recipe limits, privacy and clear unavailable reasons. Reuse existing dataset encoding/input evidence. Initially require the matching ready catalogue tokeniser; if absent/changed, explain why rather than silently refitting. A later frozen-tokeniser import can widen this without weakening identity.

- [ ] Write failures for stale parent, private inheritance, changed/failed tokeniser, unusable new text, unsupported source and raw generic-run attempts to spoof fine-tuning metadata.
- [ ] Implement checked native admission using `inspect.checkpoint.observe` and its actual `Observation`. Copy only bounded verified weights into child-owned immutable starting evidence before making the run launchable. Bind content digest, parent run/step/format/revision, tokeniser identity, build and new input evidence. Keep source access protected for the copy and recheck before publication. Use existing checked descriptor/publication patterns; never load arbitrary uploaded pickle.
- [ ] Add an internal `NewRun` admission marker analogous to the existing Tiny ownership marker; generic HTTP config cannot manufacture it. Worker fresh launch loads only verified child-owned starting evidence, creates a fresh optimiser/batch generator, and saves a real full child zero. Subsequent Continue uses ordinary child full checkpoints. A selected snapshot may initialise weights because old optimiser state is deliberately not reused.
- [ ] Test actual parent→child training with authored data: child zero arrays exactly match parent, optimiser initially has no moments, later weights change, parent file inventory/hashes remain identical. Check actual target IDs use the original dictionary. Compare interrupted child with an uninterrupted same-seed CPU run including nonzero dropout; all applicable state must match.
- [ ] Test queued seed replacement, stop before first update, cancellation/publication failure, no orphan ready record, parent removal after committed child seed, and existing reset/delete guards. Recheck private admission before reading source bytes. Preserve source metadata without requiring original training text to remain available for weight inspection.
- [ ] Run focused native tests plus ordinary initial checkpoint, queue, provenance, Continue, Tiny and retention source gates. Produce a frozen patch and report for independent review before integration.

## Task 2: A learner can fine-tune and compare

**Files:** new `web/src/features/fineTuning/{NativeFineTuning.tsx,nativeApi.ts,NativeFineTuning.test.tsx,fineTuning.css}`; narrow Train/Run links; new `e2e/native-fine-tuning.spec.ts`. Reuse actual API DTOs from reviewed Task 1.

- [ ] Write behavioural tests for passive entry, explicit preview/start, source/dataset change invalidating preparation, private consent, unsupported/missing state and preserved selection. Use existing UI primitives and API query conventions.
- [ ] Add **Fine-tune a saved model** from an exact saved Run step and Train. Show parent → new data → fresh learning run → child saved steps. Display original dictionary, actual input/next-piece preview, unknown-piece coverage and where new weights are saved. Distinguish Continue from a new descendant and child zero from random initialisation.
- [ ] Keep existing generic advanced controls available elsewhere; this first flow exposes bounded steps/learning rate/seed. Provide explicit before/after entry using parent and child zero/final with the same written prompt. For matched held-back scoring on the new data, compare child zero against child final: zero contains the exact selected parent's weights and records the child's validation identity. The original parent may record different validation data, which the existing matched reader correctly refuses. Never claim all new-data validation was unseen by the original base when its provenance cannot prove that.
- [ ] Use disposable real native model/data through the browser. Verify parent hashes, displayed IDs and actual changed weights, stop/reopen, expired/missing preview, keyboard, 1440/390 and both themes. Capture real screenshots and label recorded versus recalculated evidence.
- [ ] Run scoped web tests/types/build and relevant native browser journeys; independent code and teaching review before integration.

## Task 3: Documentation, joined release and remaining scope

**Files:** `docs/fine-tune-your-model.md`, glossary, README, Guides catalogue/assets, screenshots and continuation handoff. Root owns shared documentation and Beads.

- [ ] Explain full-weight native adaptation, fixed vocabulary, new optimiser, source/child identity, selected data and held-back limitations. Provide exact terminal working directory, commands, prerequisites and expected actual outputs; run them with disposable data.
- [ ] Run server suite, web suite/typecheck/build and focused real browser checks after integration. Independently review final combined result and fix material findings.
- [ ] Make explicit-path small tested commits, push approved coherent release, back up owner data before any deployment and verify every preserved file after restart and read-only live browser checks.
- [ ] Mark only the native branch complete. Keep downloaded GPT-2 lifecycle and Qwen custom-example work visible until each has its own real end-to-end acceptance.
