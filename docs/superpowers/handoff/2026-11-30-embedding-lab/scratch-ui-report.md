# Phase 4B scratch encoder UI

Frozen for independent review against `aea19cc`. The accepted encoder backend
remains at `ac24df0`. No owner app, source repo, data, Beads, backend or
teaching documents were edited. No commit or deployment was made.

- Exact 44-path scope in `/private/tmp/modellab-embedding-scratch-ui-paths.json`.
- Working patch in `/private/tmp/modellab-embedding-scratch-ui.diff`.
  `git apply --check --reverse` verified that the frozen patch matches the
  working UI paths. `git diff --check` passed.
- Code and browser snapshot in `/private/tmp/modellab-scratch-ui-frozen.MKiFOV`.

## Learner flow

- **Prepare and Train.** An eligible saved corpus has a direct encoder action.
  Train's kind picker keeps GPT as the default and the guided forms explicitly
  select GPT. Encoder admission works without reading GPT datasets or
  tokenisers. It identifies the exact selected corpus, shows actual split
  counts and a saved grade prediction, and labels the preset, named placement,
  scheduled updates, fitted character table, storage estimate and queue
  status. The fitting view separates all Train passages plus eligible
  questions before the 64-piece cut from the passages that can enter
  updates. Malformed or lost admission receipts show an uncertain state.
  The user must check Runs before enabling another attempt.
- **Run results.** Both run-list layouts label Scratch encoder and its corpus.
  The run dashboard uses shared controls, hardware and deletion with a
  separate contrastive batch-loss chart and measured update summary. Opening
  a saved update keeps its exact step, including zero. Unsupported GPT
  actions are excluded. The evaluation publication event refreshes only that
  run's metrics. Displayed observations come from exact verified responses.
- **Inspect.** The same saved encoder reads the selected inputs. The token strip
  marks padding, unknown characters and the omitted suffix. Labelled measured
  cells complement a true 0–1 attention colour scale. The selected coordinate
  shows real contributing hidden rows, their remaining count, the excluded
  pads, and the measured sum, count, mean, length and normalised value.
  The 32-value strips label the source rows, show numeric alternatives, and
  expose the coordinate product and full cosine. The view provides source
  links, an explicit padding probe and signed-weight details.
- **Replay and Evaluate.** Replay exposes positive/allowed masks, row scores,
  allowed probability and total positive mass, plus one measured gradient
  and AdamW weight change. The optional second temperature uses a separate saved-state clone in
  the same request. Neither replay advances the run. Evaluate displays ranks on an identical
  inventory with actual coverage, ungraded rows, check-point observation
  counts, and seen-in-training labels. An explicit Final selection is
  available after stop or finish. Missing, unchanged and worse ranks have
  distinct wording. Result URLs contain only run, step or evidence IDs.
- **Privacy and recovery.** Consent is run-scoped in view memory, and does
  not fetch saved query text before confirmation on a private run. Requests
  abort on changed selections and view exit. Storage or relevant checkpoint
  events clear obsolete evidence. Receipts are checked against exact saved
  identities. A missing step has no fallback to another checkpoint.

## Guard review

The delegated Chat, Explore, direct One step/Timeline and Compare guards were
independently read against the brief by the UI implementer. Eight red
regressions and 137 green focused cases are recorded in
`/private/tmp/modellab-embedding-scratch-guards-report.md`. Chat verifies
generate capability and preserves the encoder link. Explore opens the shared
exact encoder route before mounting GPT requests. Compare resolves kind before
losses. Direct unsupported paths offer useful alternatives.

The broader suite found a GPT guided comparison briefly painting raw setting
keys while its catalogue was still loading. The fix reads the catalogue in
parallel and waits on named settings while retaining the GPT-only losses
gate. A separate guided calibration read is also gated to GPT. The two
affected suites then passed 31 tests. No other guard finding remains from
the scoped UI implementer review.

## Verification

- Three initial feature assertions failed on GPT-catalogue blocking, dropped
  measurement hints and overbroad invalidation. Three subsequent Inspect and
  Evaluate assertions failed before the screen existed.
  Logs `/private/tmp/modellab-scratch-ui-red.log` and
  `/private/tmp/modellab-scratch-study-red.log`.
- TypeScript passed in the exact candidate. The affected Embeddings, Train,
  Runs, Chat, Explore, live events and Learning path suite passed **647 tests
  in 40 files**. Logs `/private/tmp/modellab-scratch-ui-types-final.log`
  and `/private/tmp/modellab-scratch-ui-focused-final.log`.
- The production browser build and **7 Playwright Chromium checks passed**,
  on the three existing Prepare checks, both new scratch encoder journeys,
  and two existing GPT lesson checks. The renderer was examined at 1440 px
  and 390 px with keyboard controls and both themes. The run used a random
  loopback port and a disposable data folder. An inherited sentinel folder
  remained byte identical through the reset and stage copy. Browser plugin
  was unavailable, so the repository's Playwright suite was used with local
  port approval. No sibling service or external traffic was needed.
  Log `/private/tmp/modellab-scratch-ui-browser-final.log`.

```sh
pnpm --dir web typecheck
pnpm --dir web test src/features/embeddings src/features/train src/features/runs src/features/chat src/features/explore src/api/events.test.tsx src/features/learn/LearningPath.test.tsx
PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1 \
MODELLAB_LEARNING_SCREENSHOTS=1 MODELLAB_E2E_EMBEDDING_STAGE=<verified-lab-stage> \
pnpm --dir e2e exec playwright test embedding-corpus.spec.ts scratch-encoder.spec.ts training-lesson.spec.ts --trace off
```

## Recorded evidence

- Authored browser run `e5c8bd8d2fe4` with the field-station bundle and three
  eligible questions per update saved checkpoints 0, 12 and 24. At step 0,
  the priming question contributed 58 rows and six pads. The padding probe
  measured zero maximum absolute vector change at tolerance 0.000001. The
  full cosine with the priming passage was 0.8767315149307251, and the step's
  Train Success@3 was 2 of 3. A later real step measured a non-ASCII UNK and
  the omitted suffix at the 64-piece boundary, with the second head selected.
- Replay used all three training questions and found a row with two known
  positives. The actual tracked token-12 coordinate moved from
  0.5011001825332642 to 0.4980858862400055. The measured gradient
  0.00004173633351456374 was unchanged by clipping in that replay. The two
  temperatures gave different positive probability masses for that same
  row. The run’s saved steps stayed at 0, 12 and 24. A held-back authored answer
  stayed at rank 1 with all four passages judged. The separate chart-jam
  question retained its explicit no-answer declaration.
- Pinned browser run `b58fc32f3593` fitted 13 Train passages and 9 eligible
  Train questions. Its held-back question stayed at rank 2. One of three
  candidates was graded and ungraded rows remained visible. That run used
  only the verified stage copied into the disposable lab root.
- A separate-process authored CLI run using the same model settings matched
  both browser vectors and all traced tensors, padding, cosine, observation,
  replay masks/weight changes and held-back ranks. It measured 733,456 bytes
  of run storage and about 0.83 seconds elapsed on CPU. NumPy reproduced
  the recorded pooling and objective within tolerance. A separate worker
  stopped at checkpoint 1; a fresh CLI process continued that same run to
  checkpoints 0, 1, 2, 3 and 4. The backend's independently verified pinned
  CLI/API evidence also reports rank 2 with one of three graded.
  Logs `/private/tmp/modellab-scratch-ui-offline-final.log` and
  `/private/tmp/modellab-scratch-ui-browser-offline-parity.log`.
  Offline artifacts are under `/private/tmp/modellab-scratch-ui-offline.K3aFm2`.

## Visual evidence and boundaries

Under `/private/tmp/modellab-scratch-ui-frozen.MKiFOV/e2e/test-results`,
the authored journey includes `encoder-train-flow.png`,
`encoder-inspect-desktop.png`, `encoder-replay-desktop.png`,
`encoder-ranking-desktop.png`, light/dark `encoder-pooling-phone-*.png`,
and the captured authoritative response JSON. The pinned journey includes
`encoder-pinned-ranking-desktop.png` and its response JSON.

No wire changes were needed. The web seed field caps entry at JavaScript's
largest exactly representable integer. The terminal accepts the broader
server range. Replay displays the recorded pre-update distribution with
the actual gradient and after-weight value. A separate post-update mass
and the optional 2D projection are outside this slice. The private consent,
null measurements and checkpoint republishing are also tested in the focused
UI suite. A physical phone and non-Chromium browsers remain unverified.
The controller owns the full combined gate and release.

## Independent review correction 1

The three findings in `/private/tmp/modellab-embedding-scratch-ui-review.md`
are addressed. The 17-path delta from the original 44-path freeze is
`/private/tmp/modellab-embedding-scratch-ui-fix1.diff` with file list
`/private/tmp/modellab-embedding-scratch-ui-fix1-paths.json`. The combined
48-path manifest is `/private/tmp/modellab-embedding-scratch-ui-fix1-combined-paths.json`.
All 48 files match the corrected snapshot at
`/private/tmp/modellab-scratch-ui-fix1.VkIWtW`. Forward apply checking against
the original frozen tree, reverse checking against the corrected tree and
`git diff --check` all passed.

1. **Admission across form changes.** Train owns a pending or uncertain
   start above its corpus, model-kind and tab choices. Its notice stays
   visible when those selections change. It reads the current run IDs before
   posting, validates a receipt against the exact request, and locks further
   encoder starts until the attempt is resolved. After a lost receipt, an
   explicit fresh Runs read looks for newly listed runs with those settings.
   The user can open the reported run. If the check finds none, the warning
   remains and a separate acknowledgement is required to allow another start.
   A successful empty check only establishes what the catalogue listed at
   that moment. The API exposes no start idempotency key or definitive
   late-admission receipt. The guard covers selections within Train, and
   leaving Train still lets a committed server write finish.
2. **Encoder teaching on Runs.** The encoder now explains its single measured
   contrastive batch-loss series, constant learning rate and full saved
   checkpoints. Existing GPT teaching remains on GPT runs. The encoder keeps
   recorded hardware readings and its measured input-piece rate per update.
   Its hardware panel omits the fixed-batch aggregate, since encoder batches
   can contain different numbers of pieces. Its timing panel describes the
   unavailable phase breakdown without referring to GPT token windows.
3. **Exact selection in legacy destinations.** Chat and Explore carry an
   explicit step value to the shared validator, including malformed or unsaved
   values. One step's omitted selection opens update 0. Explicit values still
   open their own validation state. The Inspect stage link also keeps a
   malformed explicit selection visible.

The first targeted run reproduced three failures for Train corpus change,
Train kind change and the run explanation. The guard helper separately
recorded nine red direct-link cases. Corrected TypeScript and the exact
candidate's eight focused suites passed **205 tests**. Commands and logs:

```sh
pnpm --dir web typecheck
pnpm --dir web test src/features/train/Train.test.tsx src/features/runs/{Runs,Hardware,WhereTimeGoes}.test.tsx src/features/chat/Chat.test.tsx src/features/explore/Explore.test.tsx src/features/runs/OneStep.test.tsx src/features/embeddings/ScratchScreen.test.tsx
```

- `/private/tmp/modellab-scratch-ui-fix1-red.log` has the three first failures.
- `/private/tmp/modellab-embedding-scratch-guards-review-red.log` has the
  nine guard failures and the helper's green scope is documented in
  `/private/tmp/modellab-embedding-scratch-guards-report.md`.
- `/private/tmp/modellab-scratch-ui-fix1-types.log` confirms TypeScript.
- `/private/tmp/modellab-scratch-ui-fix1-focused.log` records 8 files and
  205 tests passing.

The new browser regression uses the reviewer's real delayed accepted POST
scenario. It holds one successfully accepted encoder reply, switches both
selectors, verifies that Start remains locked, and loses that reply. The
fresh Runs check recovers the exact accepted ID, excluding a real earlier
run with the same settings. Enter opens the recovered run and only one POST
was accepted during this attempt. The same test checks the actual encoder
teaching, preserves a negative explicit step through both legacy guards,
and opens update 0 through the omitted One step route.

From the corrected isolated snapshot, with explicit `PYTHONPATH="$PWD/server"`,
`UV_NO_SYNC=1`, `UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache`,
`MODELLAB_THREADS=1`, the approved temporary staged fixture and an inherited
disposable sentinel, this command passed **8 browser journeys in 20.7 s**:

```sh
pnpm --dir e2e exec playwright test embedding-corpus.spec.ts scratch-encoder.spec.ts training-lesson.spec.ts --trace off
```

`/private/tmp/modellab-scratch-ui-fix1-browser.log` records the eight passes
and unchanged inherited sentinel. The earlier rerun had a test locator
match both the chart heading and its newly added explanation. The final
test names the chart heading exactly. The snapshot's `e2e/test-results`
holds the recaptured screenshots and measurement JSON. The controller owns
the full combined gate and commit. There were no owner-data, backend, live
deployment or Outpost operations in this correction.
