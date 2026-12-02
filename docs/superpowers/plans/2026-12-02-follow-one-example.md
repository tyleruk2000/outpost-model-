# Follow one example implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development. Record completed checks below.

**Goal:** Keep one verified training example visible through eighteen explained stages, using actual saved values and explicit isolated captures.

**Architecture:** Compose existing exact-revision target, prompt and capture readers in a tab-memory lesson. A small session store retains navigation and bounded evidence; a single action controller serialises work. Reuse numerical readouts rather than a second implementation of model arithmetic.

**Tech Stack:** React, TypeScript, existing SVG/tables, Python and PyTorch readers.

**Spec:** `docs/superpowers/specs/2026-12-02-connected-teaching-batch-design.md`, part 1.

## Global constraints

- Actual evidence only; distinguish recorded training from reconstructed evaluation.
- One lesson, one comparison, 15-minute expiry; no private values in URLs or browser storage.
- Navigation never trains or generates; explicit actions use exact revisions and current consent.
- Use existing colour/type tokens; desktop 1440px and narrow 390px, keyboard and both themes.
- Source/vocabulary fitting history unavailable means unavailable, never invented.
- Owner approved parallel implementation and main integration after checks. Other agents own Tiny, RAG and Coding.

## Review focus

- A changed checkpoint or private source invalidates all dependent evidence.
- Returning from an inspector must retain selected token/stage without another update.
- Actual saved IDs must not be silently re-tokenised from a decoded excerpt.
- A captured temporary update is not the saved checkpoint used for later generation.
- A terminal or unsupported save must still explain what is unavailable and why.

### Task 1: Bounded lesson lifetime and shared teaching vocabulary

**Files:** new `web/src/features/follow/session.ts`, `session.test.ts`, `stages.ts`.
**Interfaces:** `createLesson(observation, targets, now)` binds exact source and data; `readLesson(now)`, `changeLesson(patch)`, `clearLesson()`; subscriber for React. Stages each have what/why/how/input/output/change/interpretation.

- [x] Tests: expiry at 15 minutes; replacement clears old captures; subscribers notified; no browser persistence; identity mismatch refused; navigation changes do not execute APIs.
- [x] Run targeted Vitest and observe failure, then implement bounded store with immutable identity and mutable view selection.
- [x] Verify tests; retain progress report for independent review.

### Task 2: Connected lesson screen and real evidence

**Files:** new `FollowScreen.tsx`, `StageEvidence.tsx`, `follow.css`, `FollowScreen.test.tsx`; reuse `modelState.ts`, `targetsApi.ts`, `debuggerApi.ts`, `promptApi.ts`; expose existing capture stage readout.
**Interfaces:** one action controller performs manifest -> target read, exact prompt calculations, explicit capture start/status/cancel, explicit generation. No overlapping operations. `StageEvidence` accepts session and renders corresponding evidence without fetching.

- [x] Tests: initial loading/empty/failure/private states; choose real run/save; next-batch default; 18 accessible stations; retained same IDs and source while Next/Back/depth; explicit capture only once; stale response ignored; expiry and Clear remove values.
- [x] Implement beginner-first pipeline, one active stage, token position and numerical tables; progressive Technical and Developer detail with executable-guide links.
- [x] Add exact source links under Learning path and existing entry screens without text-bearing URLs.
- [x] Verify unit tests/typecheck and test actual saved fixture through route in desktop/narrow browser.

### Task 3: Missing trace and chosen-window capture

**Files:** `server/modellab/inspect/model_debugger_{frames,capture,host,job_types}.py`, new lesson capture variant and tests; corresponding debugger API types.
**Interfaces:** additive versioned chosen-window request verifies same saved train split, derives one-row IDs server-side; additional selected Q/K/V/MLP calculation evidence <=1MiB.

- [x] Tests: independent arithmetic for dot products/masks/weighted sum/MLP; chosen window IDs match verified stream; reject changed split/terminal/weight-only; preserve original next-batch validation and old capture readers.
- [x] Implement isolated selected trace and explicit recapture on changed probe. Do not query discarded tensors or substitute evaluation for training.
- [x] Verify backend numerical tests and frontend linked selection before integration with Tiny's durable update records.

### Task 4: Release evidence

- [x] Add learner guide/CLI, glossary and README with actual fixture screenshots.
- [x] Independent review, fix findings, full server/web gates and normal-entry browser tests.
- [ ] Explicit-path commits and merge/push authorised main; preserve owner data before safe deployment.

## Coverage note

Tiny durable operations, deeper retrieval and Chat are separate parallel plans. This plan must not close the broad all-page audit. Manual owner comprehension remains feedback, not a claim inferred from automated checks.
