# Guided training experiment implementation plan

Builder proposal for [connected learning journey, phase 3](2026-11-30-connected-learning-journey.md).
Carry out after the guided Chat experiment is reviewed.

**Goal.** Let a newcomer observe what changes after a real Tiny GPT has
updated its weights on the same tokenised corpus 24 times.

**Approach.** Add a short lesson in Train and a guided panel in the resulting
Run view. Save the starting weights, then compare the same run's early and later
saved weights, exact-prompt predictions, matched loss measurements and samples.
Reuse the training queue, saved-step store, GPT inspection and browser fixture.

## Existing evidence

- `train_gpt` takes an optimiser step before the first scheduled save. Ordinary
  training has no step 0. One step can reconstruct fresh weights in memory to
  demonstrate an update. Those weights were never saved by the historical run.
- `evaluate` calls `estimate_loss` separately for each split. It constructs a
  fresh CPU generator seeded with run seed plus one on every call and samples
  20 batches with unchanged batch and context sizes. If the split readers
  are unchanged, the same windows are selected at each evaluation. The
  training-batch loss recorded on each update differs from this measured loss.
  The evaluator also generates a sample under fixed settings.
- RunView displays live metrics, recorded samples and saved steps. Timeline
  can show the nearest recorded sample to a selected saved frame. Explore
  Compare calculates real odds with two selectors and aligns retained tokens.
  One step demonstrates one optimiser update. Keep these for deeper work.
  The existing Guided Experiments endpoint makes two runs, whereas this
  lesson uses two measurements from one run.

## Task 1 — Start one run and save step 0

**Files** — `server/modellab/training/{routes,loop}.py`,
`server/modellab/kinds/gpt_kind.py` and `server/tests/test_training_lesson.py`.

- [x] Write failing tests for mismatched dataset/tokeniser, unready inputs,
  queue capacity, one real run saving steps 0, 12 and 24, and an ordinary run
  keeping its previous save schedule. Assert that step 0 has the live
  initial weights with empty AdamW history and that at least one weight
  genuinely changes by the final step.
- [x] Add `POST /api/training-lesson/runs`, taking only `dataset_id` and
  `tokeniser_id`. Require a ready tokeniser for the selected ready dataset.
  Apply the normal GPT defaults and Tiny preset, with CPU, batch size 4,
  context 64, 24 updates, warm-up 4, evaluation and checkpoint intervals
  12, no intermediate snapshots, and the existing seed and sample settings.
  Use the ordinary queue admission, immutable input evidence and `RunInfo`.
  Store a versioned lesson marker set by this admission path.
  The ordinary run body accepts an arbitrary config dictionary, so reserve this
  marker at public admission paths (including experiment overrides); an ordinary
  request must not acquire lesson semantics by supplying an unchecked marker.
- [x] For a new lesson run only, check pause/stop, invoke the existing evaluator
  before the first update, and publish a full step-0 checkpoint. Include
  initial weights, empty optimiser history and the batch generator state.
  Keep a small versioned lesson evaluation record in each lesson checkpoint
  alongside its weights, then publish the existing `run.eval` row. Record
  exact step, training and validation losses, continuation and sample settings.
  Record a shared evaluation recipe with the immutable encoded-split digests,
  evaluator version, window-selection rule, evaluation seed, batch count,
  batch size, context length and units. Under this recipe the same windows
  are selected within each split at each saved step. If testing a changed
  recipe or split, withhold the matched-comparison claim. Include the extra
  checkpoint in the disk estimate.
- [x] Use evaluation mode and separate generators for loss and sampling.
  Confirm that the actual initial measurement preserves training model state,
  CPU random state and training batch cursor. Resume from the committed step
  0 instead of recreating it. Republish a missing step-0 metrics row from
  the checkpoint if publication had been interrupted. Avoid a duplicate row.
  Failure before commit leaves no partial step. Audit step-0 truthiness in
  RunStore, worker/resume, public Lab/One step callers and Explore/Chat
  pickers. Preserve the explicit fresh reconstruction path.
- [x] Verify against an uninterrupted control from the same initial seed.
  Assert the same first batch, first update and final tensors, bit for bit,
  when stopped and resumed at 0. Include selected named storage, archive
  and restore, and a regression for ordinary run admission.

## Task 2 — Calculate a matched comparison

**Files** — `server/modellab/inspect/{routes,training_lesson}.py`, verified GPT
step reader in `server/modellab/kinds/gpt_kind.py` and
`server/tests/test_training_lesson_inspection.py`.

- [x] Write failing actual-checkpoint tests for a genuine same-run pair,
  checkpoint replacement or removal between the reads, differing tokeniser
  or evidence, mismatched evaluation settings, corrupt or missing observation,
  unsupported storage and private acknowledgement. Test a token in just one
  side's leading five and compare its actual probability in both.
- [x] Add `POST /api/runs/{run_id}/training-lesson`, taking strict
  `earlier_step < later_step` nonnegative integers, a prompt limited to 1 KiB
  UTF-8 and optional strict `confirm_private`. Only compare a settled lesson
  run. Do the stored privacy check before returning any private output.
  Use the existing settled-storage and verified frozen-input step reader,
  including its file-size limit and an inspection work bound for the lesson
  preset. Capture both expected selected-file versions before opening their
  tensors. Check the descriptors actually read and recheck both current
  versions before returning. Expose opaque revisions as in Chat. Hold one
  model at a time. Return a structured missing/changed/unreadable result
  with a recovery action.
- [x] Encode one prompt with the verified saved tokeniser and pass the same
  retained IDs to both models. Expose unknown pieces and left truncation.
  Measure the raw next-token scores at the final position in CPU evaluation
  mode. Reuse the existing prompt/odds arithmetic and candidate ordering.
  Join the union of each side's top five by token ID and return the true
  probability of each of those candidates from both distributions. Read
  column 0 of the final observed token's embedding row from both saved
  models, with the actual coordinates, values and signed difference.
- [x] Return run/input identities, the exact steps and revisions, retained
  tokens/position, both evaluation records, weight and candidate results.
  Deliver only exact-step measurements. Missing loss/sample evidence stays
  unavailable. Send `Cache-Control: no-store`. Independently recompute the
  odds, weight and matched evaluation windows in the focused tests from
  the real saved weights with the normal GPT code.

## Task 3 — Teach the experiment in Train and Runs

**Files** — `web/src/features/train/{TrainScreen,TrainingLesson}.tsx`,
`web/src/features/runs/{RunView,TrainingLessonResult}.tsx`,
`web/src/features/learn/LearningPath.tsx`, API types and focused web tests.

- [x] Start with a clear prediction prompt, the ready dataset/tokeniser
  selectors and the fixed run settings. The tiny tokeniser lesson is ephemeral;
  explain that training here needs a saved dataset and its saved tokeniser.
  Accept existing saved IDs from catalogue links, never invent IDs for the
  lesson’s in-memory example. An explicit action starts one run. Show unready,
  validation and queue states. Navigate to the admitted Run.
- [x] Put the guided panel above the full dashboard. Use the shared
  `LearningFlow` for saved initial weights, updates on training text, and
  evaluation on the same held-back windows. Compare selected saved step
  numbers explicitly. Default to 0 and the last settled evaluated lesson
  checkpoint, with 12 available as an alternative. Explain progress and
  missing frames. Keep ordinary Timeline/Compare available and label
  an older run's earliest saved point with its positive update count.
- [x] On deliberate Compare, show shared token pieces and IDs, two candidate
  bar series on one probability scale, actual before/after weight values,
  two train/held-back loss values and the samples. Under the numbers, explain
  that a weight is a learned number, lower loss means better next-token
  probabilities on measured text, and the sample is one drawn continuation.
  Recognise unchanged candidates and rising validation loss as possible
  outcomes. Link out to the existing deeper visualisations.
- [x] Test disabled duplicate launch, pending/empty/error states, removed
  run/step, offline archive and retry. Require existing run-scoped private
  consent before comparison. Keep prompt, IDs and answers in view memory.
  On selection or consent change abort the request and clear stale results.
  Suppress a late response from an earlier selection. On saved-step change,
  storage transfer or continuation that may replace a displayed revision,
  clear the affected pair and require an explicit fresh comparison. Never
  silently switch to a different saved step.

## Task 4 — Verify the full trip

- [x] Add `e2e/training-lesson.spec.ts`. Use authored local data, a freshly
  fitted tokeniser and the existing isolated built-app browser server.
  Reject off-origin page and socket requests. Start the real CPU run from
  Train with the keyboard. Await completion and compare 0 to 24. Cross-check
  exact run/tokeniser IDs, loss and sample text against the metrics response.
  Verify one real weight movement and finite odds on the same retained
  IDs. Avoid expecting lower loss or fluent text. Switch to 0/12, edit the
  prompt, and verify the old result is gone.
- [x] Check keyboard navigation, error/recovery, private consent and no page
  overflow at 390 px. Capture the actual lesson in both themes. Update the
  README and walkthrough with the connection from Tokenisers and Chat and
  the difference between a saved before-training model and a reconstructed
  one. Link the [standard-tools guide](../../standard-tools.md) and update
  teaching references and glossary where required.
- [x] Run the server suite, web tests/typecheck/build and the real browser
  journey. Record the independent review and observed results in the phase
  ledger before committing explicit paths.

## Implementation notes, task 1

The initial measurement record is versioned under checkpoint key
`lesson_evaluation`, with `version`, exact `step`, `train_loss`, `val_loss`,
`sample`, `sample_settings` and `recipe`. The recipe contains
`evaluator_version`, `window_selection`, `split_ids_sha256` (`train`/`val`),
`seed`, `batches`, `batch_size`, `block_size` and `units`. The version-1 run marker
is the exact integer `training_lesson: 1`. The shared recipe helper is in
`training/lesson.py`; Task 2 validates this evidence with the immutable inputs
stored in the checkpoints, without requiring the current dataset to be mounted.

The step-zero audit found that the public Python trainer and snippet filler used
truthiness to distinguish fresh from saved weights. Task 1 includes the minimal
correction: `None` explicitly requests fresh reconstruction, while lesson step 0
loads its real saved state. Preserve existing ordinary-run explicit 0-as-fresh
compatibility when that ordinary run has no saved step 0. Tests must distinguish
the two paths rather than merely checking that they return a model.

Task 1 review round 1: the bare config marker is insufficient because older
ordinary requests preserved arbitrary config keys. The recorded lesson must also
carry a version stamped into the worker-generated `trained_on` provenance, which
ordinary callers cannot preserve through admission. Backend classification and the
future Run UI must use this recorded marker, not just a loose setting. A regression
must preserve Continue and legacy fresh-step-zero behaviour for an ordinary saved
run with a coincidentally matching custom key. The recipe and initial checkpoint
logic otherwise passed scoped independent review; 355 targeted tests passed.

Task 1 complete and independently approved after one fix round. Final targeted
regressions: 357 passed in 43.44 seconds. Actual resumed-versus-uninterrupted
first batches, first updates and final tensors match bit for bit. New lesson
provenance is stamped by the worker; both the runtime classifier and downstream
UI must require the recorded marker. Public Python and generated snippets now
distinguish explicit saved zero from fresh reconstruction. Task 2 is in progress;
full phase integration gates follow the comparison/UI work.

Task 2 complete and independently approved without findings. The endpoint compares
actual full checkpoints, captures both file versions before reading either,
checks the opened descriptors and both final paths, and holds one model at a time.
It returns full-vocabulary odds for the union of leading candidates, the same
retained input IDs, one actual embedding weight and exact-step observations.
Missing measurements remain unavailable; unmatched recipes withhold the matched
loss claim. The targeted gate passed 192 tests, including 41 comparison cases.
Task 3/4 visual UI and real browser acceptance are now in progress.

Integration gate note: the first complete server run passed 2,496 tests with five
skips and found two outdated save-failure doubles in `test_hardware.py`. They
rejected the new optional checkpoint observation argument before raising their
intended errors. The minimal signature correction preserved both original error
assertions; the hardware/lesson regression then passed 80 tests with three skips.
The complete server gate is being rerun. Run it from `server/`: invoking pytest
from the repository root also collects independent exercise directories.

The complete server rerun passed **2,498 tests, five skips**, in 185.80 seconds.
The two corrected failure doubles now exercise their intended exceptions.
No production change was needed for those integration failures. The comparison
backend is ready; phase completion still requires the visual UI and browser gates.

### Task 3/4 independent review, round 1

The first UI gate passed 1,111 web tests, type checking/build and one real
Chromium journey in 7.3 seconds. That journey starts a real CPU run from a
saved private tokeniser, checks consent/recovery and independently verifies
matched input, odds, weight, losses and samples at steps 0/24 and 0/12.
Root inspected the actual light/dark desktop and narrow screenshots.

Review found recovery and edge-input cases beyond that character-token fixture:
the initial selection could latch step 12 before delayed step-24 measurements;
an ambiguous lost admission receipt could invite a duplicate start; a long
BPE piece could overflow the narrow strip; and an empty queued run showed a
contradictory missing-selection hint. These are assigned to the original
implementer with focused regressions and scoped re-review. The setup will also
show the brief's weight/update definitions at first use, above the disclosures.
The earlier chart-track geometry failure was already corrected and verified
with a browser measurement. No live deployment until these fixes pass.

### Phase 3 complete

Fix round 1 addressed all five findings and passed scoped independent re-review.
The exact long BPE case reproduced a 1,042 px page at a 390 px viewport before
the fix and fits afterwards. The final frozen candidate passed 1,117 web tests,
type checking, production build, 21 documentation checks and all 29 browser
journeys. A separate built-guide check rendered all four training diagrams in
both themes at 1,440 and 390 px, opened the new source listing and passed.
The unchanged backend passed 2,498 tests, five skips. README and learner guides
include the actual authored-fixture screenshots and links to standard tools.

Candidate: `/private/tmp/modellab-training-lesson-final-9jhpu2ne`. Browser log:
`/private/tmp/modellab-training-lesson-combined-browser.log`; guide check:
`/private/tmp/modellab-training-lesson-guide-browser.log`. Reviewed source and
all lesson evidence are complete; rollout uses this frozen build.
