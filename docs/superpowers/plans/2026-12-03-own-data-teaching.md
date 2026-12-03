# Own data, RAG and training teaching implementation plan

> Use subagent-driven development with an independent review of each bounded
> patch and a joined verification before release.

**Goal:** Let a beginner follow their own documents through search, optional
embedding training, retrieved model input and real saved answers, and understand
what a training experiment actually changed.

**Architecture:** Reorganise and explain existing checked evidence. Keep current
snapshot, corpus, model, checkpoint, question and passage identities. Reuse the
existing JSONL importer, training forms and saved readers; do not create a
parallel data or model pipeline.

**Tech stack:** Existing React, TypeScript, TanStack Query, native diagrams and
tables; FastAPI/PyTorch evidence remains unchanged unless a demonstrated bug
requires a separately scoped fix.

**Specs:** Approved [learning-first design](../specs/2026-12-02-learning-first-design.md)
and [knowledge-base lab](../specs/2026-12-01-knowledge-base-lab-design.md).
Owner approved continuing deeper teaching and explicitly included training labs
and RAG. This plan implements that existing scope, not a new integration.

## Constraints and review focus

- Preserve all owner data and live Outpost; native tests use disposable authored
  documents. No downloads, provider changes or automatic execution from help.
- Explain what/why/how with actual values, diagrams and tables, not repeated
  generic definitions. Keep Beginner first with optional technical depth.
- Historical capture, reconstruction, newly calculated inference and hypothetical
  examples remain distinct. Unknown evidence is unavailable, not inferred.
- Private consent and final-question restrictions remain enforced across links.
- Desktop and 390 px, both themes, keyboard, loading/error/empty states.
- Review mixed saved identities, sparse or single-family training labels,
  context clipping, final questions and selection changed after opening a save.

## Task 1: Own-document embedding journey

Files: existing `web/src/features/embeddings/*`, narrowly
`web/src/features/train/EmbeddingTrainForm.tsx`, relevant component and
`e2e/embedding-corpus.spec.ts` / `scratch-encoder.spec.ts` tests.

- [x] Reproduce local Markdown preparation, label import, scratch training and
  exact saved inspection with a fixture containing distinct training families
  and held-back material. Record the observed gaps.
- [x] Write failing regressions for visible version-linked label import/readiness,
  learner corpus first, and exact Evaluate → Inspect selection without a request
  executing the model.
- [x] Explain documents versus training relationships. Show why an ungraded or
  one-family corpus cannot supply this training recipe's required positive and
  reviewed unrelated negative. Link the existing JSONL path and precise guide.
- [x] Put selected corpus/grade evidence first on Train; retain the field-station
  story as an optional example. Distinguish training a search model from using a
  ready pretrained model or training GPT on next-piece targets.
- [x] Preserve exact run/checkpoint/question/passage in inspection links. Keep
  its explicit Inspect action and private/final safeguards.
- [x] Run focused tests and actual browser journeys; freeze patch and numerical
  receipts; obtain independent review before integration.

## Task 2: RAG source-to-answer evidence

Files: existing `web/src/features/knowledge/*`, its component tests and relevant
`e2e/knowledge-base.spec.ts` / vector/comparison tests.

- [x] Reproduce a saved real notes → search → context → native GPT comparison.
  Keep output failures as observed outcomes; do not replace them with examples.
- [x] Write failing tests for preset units/limits, selected-result interpretation,
  exact rank/reference identity and per-arm exact input opening without a rerun.
- [x] Explain preparation copies text for search, including both saved dataset
  splits, and does not train the answer model. Label 48/8 as characters and
  explain the small encoder context and current bounded lab scope.
- [x] Place source/rank interpretation before optional projections. Display actual
  word matches or recorded encoder prefix/unknown limits where available.
- [x] Join matching saved search rank, selected passage, numbered RAG reference
  and first model-input fit using existing receipts. Unknown/mismatched evidence
  stays unknown. First-window evidence is not the whole generated conversation.
- [x] Each actual answer can open its own exact input. Explain search supplies
  passages to a reader; RAG adds an answer-writing step whose weights do not
  change and whose claims still need checking.
- [x] Verify actual receipts, privacy, clipped/absent data and keyboard journeys;
  independent review and patch freeze.

## Task 3: Training evidence and calculations

Files: `web/src/features/follow/*`, short-training view/evidence under
`features/train`, narrowly Tiny's existing learning readout if needed, and
their tests. Task 1 exclusively owns EmbeddingTrainForm.

- [x] Reproduce step 0, captured update and checkpoint-only Tiny; isolated Follow
  calculation leaving original unchanged; short training saves 0/12/24.
- [x] Failing tests: plain example/window selection, loaded evidence identity,
  recorded versus reproduced scopes, selected-position loss versus batch mean,
  actual before/after prediction summary.
- [x] Explain first-token offset, next reproducible batch and unavailable history
  using backend guarantees. Label temporary training-copy calculations and
  fixed-weight evaluation before their actions.
- [x] Lead loss with actual target probability, position loss, number of scored
  positions and actual reduction. Do not conflate it with held-back evaluation.
- [x] Short-training comparison shows actual top pieces before/after, fixed input
  and architecture, changed weights and the provenance of each measurement.
  Tiny can show captured batch mean when actually recorded.
- [x] Verify source math, unchanged original saves and session/consent lifetime;
  actual browser plus focused tests, then independent review.

## Task 4: Joined review and release

Root owns guides, README screenshots, glossary as needed, Beads and the durable
ledger. Integrate non-overlapping patches; each includes its own tests. Review
cross-lab terminology and actual supported paths. Run web tests, types, build,
docs and relevant native browser journeys; broaden server checks only if runtime
code changes. Commit explicit paths, push authorised main, back up current owner
data, deploy and verify exact inventory/hashes plus read-only live navigation.
Keep broader deep-state audit and fine-tuning implementation open rather than
claiming these three journeys cover every screen state.
