# Tiny model laboratory · connected teaching batch, part 2

Implemented in the shared checkout on main. Independent technical review and the batch-wide gates remain with the coordinator. No changes were committed or published by this implementer.

## Worker and evidence

The new lesson admits an ordinary, lesson-owned GPT run with one layer/head, width 8, context 16, batch 1, tied embeddings, float32 CPU, zero dropout and AdamW. The immutable horizon is 1–128 updates, default 32. The authored character recipe uses two repeated short sentences. Selecting existing inputs checks an exact ready tokeniser/dataset pair, the 128-entry vocabulary limit and the native minimum of 17 tokens in each split.

Initialise publishes a native full step-zero checkpoint and the initial parameter arrays before any training or inference forward. The worker stops at the requested boundary. A capture draws the native window once and uses the production gradient and AdamW functions on its live model. Its before/after weights, both moments, raw and clipped gradients and forward arrays are recorded, with a separate inference forward on the same IDs after the actual update. Continuing saves each step and retains all prior saves. Stop is honoured between whole steps. Ordinary unbounded Continue is refused for this lesson.

Each accepted operation owns an immutable request journal and physically allocates room in advance. A step releases its reserved share immediately before execution. Checkpoints have a 256 KiB limit, traces 1 MiB and the complete run 64 MiB including temporary publication. Tiny runs do not accumulate hardware samples while paused. Step receipts bind the source and result checkpoint SHA-256 and trace SHA-256. The checkpoint embeds its operation identity. Recovery can finish an interrupted receipt, record a missing trace for a proven saved update, or block unverifiable progress. Reusing a request identity returns its recorded outcome across server restarts. Read-only metadata, capture replay and array selection do no training.

The UI supports starting/reopening a run, beginner/technical/developer views, selected-position stage navigation, full paginated numeric heatmaps, individual AdamW calculations, actual before/after predictions, explicit inference using a selected checkpoint, and inspection of trace-free checkpoints. It separates weight, optimiser, recorded activation and disk bytes and discloses unmeasured process overhead. Private evidence requires explicit confirmation; switching run, clearing, expiry or loss of access removes the view.

## Numerical acceptance

A disposable run on the authored corpus, seed 17, horizon 3, drew offset 505 for update 1. The worker performed zero forwards for initialisation, one training forward for the captured update and one evaluation forward for the same-input prediction after it. The first target was ID 7. Its probability changed from 0.06789840012788773 to 0.06964537501335144. Mean training-window loss changed from 2.7174434661865234 to 2.701725482940674 nats. The combined gradient norm was 1.3598461869156717 and the learning rate was 0.001. The first token-table cell changed from 0.009845847263932228 to 0.008844863623380661 with raw gradient 0.017250332981348038.

This machine recorded 4,544 weight bytes, 9,152 AdamW-state bytes, 15,488 bytes of recorded forward tensors and a 241,440-byte JSON trace. The full files on disk were 24,941 bytes at step 0 and 46,173 at step 1. File sizes can vary with metadata and runtime version.

## Verification

- Focused server run: all 35 tests in test_tiny_laboratory.py, test_gpt.py and test_training_lesson.py passed. The seven tiny tests include a real application restart, equality of every weight, optimiser tensor and batch-generator state at steps 0–3 against uninterrupted ordinary training, no duplicate update after an injected trace-publication failure, stale revision/over-budget refusal, matching/oversized/too-short/private inputs, native HTTP routes and trace-free checkpoint inspection.
- Two focused Vitest tests passed for admission and local paging/keyboard-selectable cells. Web TypeScript checking passed.
- Chromium, using the disposable end-to-end server, passed the dedicated path from initialisation through capture, position selection, technical paging, repeat inference, terminal continuation and reopening after reload. Checked 1440 px and 390 px with dark colour preference and reduced motion; no horizontal overflow or page errors. Browser plugin unavailable, so the repository Playwright runner was used. After that browser pass the checkpoint-only inspector and stage navigation were added; they still need the coordinator's final built-browser gate.
- The independent review should include interrupted admission before run creation, Stop/advance contention, post-checkpoint/pre-manifest interruptions, metadata headroom and privacy revocation in flight. Explicitly uncertain operations block subsequent updates. Data was temporary throughout these tests.

## Files

- server/modellab/tiny/__init__.py, capture.py, journal.py, routes.py, runner.py and service.py.
- server/modellab/kinds/base.py, server/modellab/model/gpt.py, server/modellab/training/loop.py and server/modellab/training/worker.py.
- web/src/features/tiny/TinyLaboratory.tsx, TinyEvidence.tsx, types.ts, tiny.css and TinyLaboratory.test.tsx.
- server/tests/test_tiny_laboratory.py and e2e/tiny-laboratory.spec.ts.
- docs/superpowers/plans/2026-12-02-tiny-laboratory.md and this report. The coordinator owns app router, navigation, glossary and programme ledger changes.

## Recovery fixes after independent review

An immutable initialisation admission now binds its request arguments to the actual dataset and tokeniser before allocating disk space. Retrying an interrupted admission reuses that pair and the same run ID. An unregistered native catalogue can be retried through an empty checkpoint directory; an existing checkpoint, operation evidence or a run already past the queue prevents registration. A registered duplicate follows the original operation journal.

An uncertain advance is visible in run details with its reason. The learner can reopen earlier settled receipts, and new updates are refused while the outcome is uncertain. The open intent permits later reconciliation if the missing evidence is restored. The byte subtotal is now labelled as the recorded training-forward arrays and excludes the separate post-update prediction.

Four server regression cases first failed against the previous implementation. Checks now cover restart after a reservation without an intent, before native registration, and after directory creation, plus stable retry and earlier replay after an uncertain advance. A further test checks that an existing native checkpoint survives attempted registration. All 40 tests across the Tiny, GPT and training-lesson files passed. All three Tiny component tests passed, including the blocked-advance/replay journey. Web type checking passed. The coordinator owns the independent review of these changes and the integrated browser and release gates.
