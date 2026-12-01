# Contextual learning help implementation plan

> Use authorised delegated implementation with scoped independent review.

**Goal:** Explain every unfamiliar control and processing stage beside its use.

**Architecture:** One small accessible help disclosure, reused across existing
screens; visible local summaries and expanded stage-specific teaching detail.
An audit ledger tracks every route and conditional surface.

**Tech stack:** Existing React/TypeScript, Vitest and Playwright; no new packages.

**Spec:** `../specs/2026-12-01-contextual-learning-help-design.md`.

## Global constraints

British spelling, existing colour/type tokens, keyboard/click/touch, no page
overflow at390px. Help is local rendering only. Preserve existing controls,
state, private gates and request semantics. Teach what/why/how/real-world use,
with worked examples labelled as such and direct links for further depth.
Owner data may be inspected read-only for the requested deployed audit but
must not enter committed evidence; implementation tests use private fixtures.
No Outpost modifications or new model/data operations from help controls.

## Task 1. Deployed and source coverage audit

- [x] Inspect every navigation route and relevant available tab/detail on the
  deployed005d267 app, using localhost and read-only navigation.
- [x] Inventory unfamiliar terms/controls/metrics/stages and existing context.
- [x] Record gaps and exact source owners, marking unvisited conditional states.
- [x] Return a compact actionable coverage matrix. No implementation in audit.

## Task 2. Shared help and dataset reference implementation

- [x] Read actual dataset readers/cleaning/split evidence and existing UI labels.
- [x] Test an accessible small help control and ensure opening performs no request.
- [x] Implement it with short visible meaning plus expanded detail.
- [x] Explain Dataset split in View data and both tokeniser-source modes.
- [x] Add substantive Extract/Clean/Split/Save details tied to actual behaviour,
  including real-world leakage/cleaning/lineage examples and deeper guide links.
- [x] Check keyboard, retained selections, private fixtures and1440/390both themes.
- [x] Independent review before other groups use the shared pattern.

## Task 3. Data and training surfaces

- [ ] Apply audit entries to Tokenisers, Train, Runs, compare, experiments,
  one-step and timeline. Explain numbers with units, settings vs learned
  parameters, preparation vs training, and what changed vs what is fixed.
- [ ] Use reviewed shared help; preserve all conditional model-kind states.
- [ ] Focused tests, real browser checks and independent review.

## Task 4. Inference and retrieval surfaces

- [ ] Apply audit entries to Explore, Chat, N-gram, Embeddings and recorder.
  Explain scores vs probabilities, sampling, layers/heads, vocabulary and
  vectors, ranks/grades/coverage, captured vs reconstructed evidence.
- [ ] Preserve loading/empty/error/private and stopped-runtime states.
- [ ] Focused tests, real browser checks and independent review.

## Task 5. Supporting pages and coverage closeout

- [ ] Learning path/Guides/Downloads/Storage/Map/Resources/Settings receive
  meaningful context for their controls and technical status values.
- [ ] Verify every audit entry with either a correction or an exact existing
  adequate description; route success alone is not content coverage.
- [ ] Root integrates glossary/README/screenshots and cross-page guide links.
- [ ] Full required tests/typecheck/build, real browser flows and desktop review.
- [ ] Commit reviewed explicit paths and update the running Mac app while
  preserving owner data. Record deployed revision and the remaining broader
  embedding/RAG/manual programme separately.

## Task 6. Visual saved vocabulary

- [x] Add saved piece-size distribution (BPE bytes, character code points),
  initial vs learned pieces, clearly separate special/unknown entries.
- [x] Click a size group to filter existing bounded table, inspect actual
  selected operands using saved graph, retain existing origin/source navigation.
- [x] Test Unicode/partial bytes, stale/missing rule graph, loading/error/empty,
  keyboard filters and bounded rendering; real browser both themes and widths.

## Task 7. Memory and saved-model teaching

- [ ] Audit exact parameter/disk estimates, tensor precision/optimiser, actual
  inference/cache and input-memory policies; document genuine offload support.
- [ ] Implement transparent memory breakdown beside setup parameter count,
  live architecture illustration and training/runtime/disk distinctions.
- [ ] Add bounded saved parameter inventory/slice API and actual-value visual
  explorer with saved-step provenance and ties counted once.
- [ ] Link from run checkpoints; visual input→weights→activations→output lesson
  and prediction→error→gradient→update lesson connect to real observed values.
- [ ] Numerical/API bounds/private/stale tests, actual saved-fixture browser
  inspection, independent review and documentation.
- [ ] File genuine disk-offload integration separately if unsupported; preserve
  current memory-mapped data settings and explain what they do.

## Integration status, 1 December

Tasks1,2and6 are reviewed and checkpointed (dataset13e91df,vocabulary83f2ddf).
Memory estimates and actual GPT token mapping are reviewed at22e1f7c.
The remaining architecture/saved-weights work and expanded17-part microscope
are now broken down under lab-g3c and the model-microscope implementation plan.
The remaining all-page help coverage is still open under lab-3uy; completing
these initial slices does not close that audit's other control-level gaps.
