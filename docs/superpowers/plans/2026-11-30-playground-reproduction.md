# Playground reproduction implementation plan

> **For agentic workers:** Use subagent-driven development when delegation
> is authorised, or execute this plan in the current session. Each batch
> has its own test cycle and independent scoped review. The controller
> coordinates ownership and checkpoints each reviewed increment.

**Goal** Help a beginner understand and repeat every available playground workflow through its real local code.

**Architecture** Extend the existing lazy snippet disclosure and source views first. Add specific exercises at the existing decision points, backed by the repository's checked-in examples or a disposable loopback lab. Reuse the route, panel and source coverage matrix as the release checklist.

**Tech stack** React, TypeScript, Vitest, Playwright, the existing FastAPI/PyTorch service, uv and the Python standard library.

**Spec** [Playground reproduction design](../specs/2026-11-30-playground-reproduction-design.md)

**Coverage and runtime reference** [Read-only audit](../handoff/2026-11-30-embedding-lab/playground-reproduction-audit.md) · [Connected learning journey](2026-11-30-connected-learning-journey.md)

## Global constraints

- Use British spelling, sentence case and plain words. Add new teaching terms to the glossary through its owner.
- Use existing colour/type tokens and accessible local visuals. Check keyboard operation, both themes and 390 px without page overflow.
- Show what was measured or what the code does. Distinguish recorded evidence, recomputation, worked arithmetic and unknown evidence.
- Use disposable authored data for all verification. Keep owner data and live Outpost out of every sample and check.
- Network transfers begin with an explicit learner action. Setup or assets can be offered explicitly. Opening a disclosure never starts training, changes settings or goes outside the lab.
- Preserve existing local access and private evidence controls, allowed source files and supported format boundaries.
- Batch 1 keeps the snippet wire contract and excludes currently owned embedding UI paths. Later integration coordinates directly with those owners. The controller owns shared README, glossary and Guides catalogue.
- Release each batch with an independent scoped review and relevant gates. A passing rendering check alone cannot establish that a command runs.

## Review focus

| Case | Contract and owner |
| --- | --- |
| A checkout, saved data or temporary programme path contains spaces and an apostrophe. | No absolute path interpolation in shell. Expanded variables are quoted, and the generated file uses the Python literal as received. Batch 1. |
| A learner has selected a different checkpoint while a snippet is loading, or only the server machine can read its data. | Old output vanishes while the new request is pending. The instructions explicitly name the lab machine, matching checkout and missing file recovery. Batch 1. |
| A dataset is incomplete or a run lacks one of the actual saved steps. | Bounded wait and useful HTTP/step diagnostic, never a synthetic result. Batch 2. |
| A Chat stream stops early, an initial input differs or a checkpoint revision changed. | Show remaining recorded evidence, refuse a matched comparison or internal reconstruction where the evidence fails. Batch 3. |
| A portable export opens but its original scoring inputs or optional assets are unavailable. | Explain the missing evidence and still allow a valid supported practice path. Batch 4. |

## Ownership and integration

The listed files are a work map. Use explicit paths and avoid incidental
refactors. Check the controller's current ownership map immediately before
touching shared files, even when they appear in a later batch here. The
held embedding interface includes changes across the API, routes, Chat,
Explore, Runs, Train, Learning path, Embeddings and guide link mapping.
The embedding UI owner handles its overlapping edits. The controller
integrates `README.md`, `docs/glossary.md` and the Guides catalogue.
Batch 1 can be implemented and reviewed alone. Batches 2–4 reuse reviewed
shared behaviour and each uses an independently reproducible fixture.
They can land independently once their file owners release their paths.

## Batch 1. Save and run a generated Python file

**Files**

- Modify `web/src/components/ReproduceBody.tsx`, `ReproduceThis.tsx` where needed, and `ReproduceThis.css`.
- Modify `web/src/components/CodeExcerpt.tsx` and `web/src/features/guides/Guides.tsx` for in-panel reading labels only.
- Modify `server/modellab/snippets/templates.py` for the preamble only.
- Test in `web/src/components/ReproduceThis.test.tsx`, `CodeExcerpt.test.tsx`, `web/src/features/guides/Guides.test.tsx` and `server/tests/test_snippets.py`.

**Interfaces**

- `ReproduceThis({ name, request, label, emptyReason })` and
  `POST /api/snippets/{name}` keep their existing signatures and labels,
  including the default button accessible name **Reproduce this in Python**.
  `ReproduceBody` displays **Run this yourself** when opened. Keep the
  **The program** region and clipboard exactness. A new cue in source views
  is sufficient. The source viewer does not infer how to execute a module.
- Use the existing trusted `SnippetName` for the filename stem, with the
  full filename repeated in the Terminal blocks and editor instructions.
  `api/types.ts`, the route, request and result JSON stay as they are.
  No new file or general recipe abstraction is needed.

- [x] **Start with failing tests.** In `ReproduceThis.test.tsx`, add
  `shows a saved-file workflow for the requested programme`. Assert the
  collapsed panel makes no request. Open with Enter, assert a
  **Run this yourself** heading, separate Terminal/editor/Python instructions,
  `uv sync --locked` in first-time setup, the exact setup and file-run texts
  from the design, and the host/data/cache explanation. Assert exact Python
  clipboard text, and that changing the requested position still hides the old
  listing and shows pending/empty/error states normally. If adding terminal
  copy, verify exact shell clipboard bytes for each block and its denial
  fallback separately. In `CodeExcerpt.test.tsx` and `Guides.test.tsx`,
  assert the source-reading cue, preserved selected line, existing filenames
  and missing-source behaviour. Adapt the existing preamble assertion in
  `test_snippets.py` to require the saved-file command, with `<filename>.py`
  as a deliberate comment placeholder, and the embedded lab folder explanation.
- [x] **Run red.** From `web/`, `pnpm exec vitest run src/components/ReproduceThis.test.tsx src/components/CodeExcerpt.test.tsx src/features/guides/Guides.test.tsx`.
  From `server/`, `uv run pytest tests/test_snippets.py -q`.
  Confirm the assertions fail for the former paste instructions and absent
  reading cues, rather than an unrelated build failure.
- [x] **Implement the saved-file presentation.** Put the working directory,
  one-time setup, two shell blocks and editor cue where the old REPL directions
  appeared. Use the exact quoted expansion in the design. Explain the optional
  absolute checkout path entry and tell the learner to keep the terminal open
  between blocks. Use a short host/data/output/recovery treatment inside the
  existing disclosure. `uv run --offline --no-sync` does not install missing
  dependencies. Link them back to explicit setup if imports fail. Use the
  existing expected-output line and error hint. Show the cache note at least
  for `loss_curve` and `one_step`. Explain that snapshots lack optimiser
  state, and direct the learner to reselect a still-available compatible step
  if access fails. Keep the shell and Python copying clearly labelled.
- [x] **Align the generated file and source readers.** Keep the comment a
  single line because template size tests cover complete listings. Use
  `# In Terminal, from the server folder of this Model lab checkout, run uv run --offline --no-sync python <filename>.py. This program opens the lab data folder named below.`
  Excerpt cue **This is part of Model lab’s source.** Place it with the
  source in the existing disclosure. Guide Source cue **Read this file from
  the Model lab checkout. Use the guide for instructions to run an example.**
  Keep all fetch, focus, highlighted line and exact-path allowlist behaviour.
- [x] **Save and execute one real programme.** Extend `test_snippets.py`
  with `test_generated_tokens_run_as_a_saved_file`. Start the existing
  `running_lab(data_dir)` test fixture under a fresh path containing a space
  and an apostrophe. Make a real small trained GPT or copy the existing real
  fixture's fully local inputs and checkpoint into that folder. Request the
  selected token programme and record the matching Tokens response using the
  existing oracle. Close the test app. Save the returned `code` unchanged
  into an independent practice folder also containing a space and apostrophe.
  Invoke that file via a fresh Python process from `server/` and verify the
  exact ID sequence and chosen position, ID and text. Run the literal
  documented `mktemp`, `printf` and `uv run --offline --no-sync python
  "$modellab_practice/tokens.py"` commands as an acceptance probe, with
  `TMPDIR` under such a folder. Exercise the quoted checkout command with
  a path containing those characters. Use the normal test fixture and
  installed server runtime. No public practice server infrastructure is
  needed in this batch.
- [x] **Run green and independently review.** Repeat focused commands.
  In the built app, open a real Tokens disclosure via keyboard from disposable
  data and verify order, the two distinguishable code kinds and 390 px layout.
  Check both themes and one desktop viewport. Re-run the shared gates below.
  The controller records the evidence, checks ownership and checkpoints
  only approved paths.

## Batch 2. Reproduce the data-to-training journey

**Files**

- Create `examples/lab_lifecycle.py` and `server/tests/test_lifecycle_example.py`.
- Modify `docs/data-pipeline.md`, `docs/concepts/tokens.md`,
  `docs/concepts/one-training-step.md`, `docs/experiments.md` and
  `examples/README.md`. The controller adds exact allowed guide links as needed.
- Surface the recipes in `web/src/features/datasets/{DatasetList,DatasetDetail,Pipeline,DatasetExport}.tsx`,
  `web/src/features/tokenisers/{TokeniserList,TokeniserDetail}.tsx` and
  `web/src/features/learn/TokeniserLesson.tsx`. Coordinate the remaining links
  with owners of `features/train/{TrainScreen,TrainingLesson,Experiments}.tsx`
  and `features/runs/{RunView,CompareRuns,ExperimentPage}.tsx`.
- Verify through `e2e/{dataset-viewer,tokeniser-lesson,saved-tokeniser-origin,training-lesson,learning-journey}.spec.ts`.

**Interfaces**

- From the checkout root, `python3 examples/lab_lifecycle.py --port 18321 --data-dir "$practice" --evidence "$practice/lesson.json"`.
  It uses standard library HTTP against numeric IPv4 loopback only. `--port`
  the selected practice `--data-dir` and a fresh `--evidence` file are
  required. The lesson teaches starting the private lab separately on that
  port and which process to stop. Before admission, compare `GET /api/system`
  with the canonical supplied data folder and require `network=false`. A
  complete successful evidence file contains
  `dataset_id`, `tokeniser_id`, `run_id`, `steps`, selected prompt,
  retained IDs, matched comparison response and optional artifact destinations.
  Compare uses steps 0 and 24, and verify step 12 is available.
- Reuse the audited normal API. The ordinary **Train** and paired experiment
  instructions use real checked-in filled JSON request examples or Guide
  literal JSON bodies and exact shell commands, with the learner replacing
  only the named IDs. The short 24-step run remains independently runnable.
  The basic lesson prints a compact interpretation with a Guide link to
  deeper output fields. No new server operation is required.

- [x] **Write failing lifecycle checks.** `test_lifecycle_reproduces_saved_comparison`
  asserts new sample dataset/char tokeniser IDs, ready statuses, genuine
  checkpoint steps `[0, 12, 24]`, selected prompt `Water`, same retained
  inputs and saved API results. Add `test_lifecycle_reports_missing_step_without_evidence_file`
  to assert a bounded unfinished/failed response reports its real status or
  missing step and never publishes complete evidence. Add
  `test_lifecycle_refuses_different_data_folder` to check no POST is sent on
  a path mismatch. Add a browser assertion
  that the trained result can be linked back to the fixed inputs and
  the terminal recipe from the correct screens.
- [x] **Run red.** From `server/`, `uv run pytest tests/test_lifecycle_example.py -q`.
  Check that the harness shows the missing main entry point and outputs.
- [x] **Implement the first complete terminal lifecycle.** Start a previously
  installed, already-built lab from checkout root in Terminal 1 with
  `practice="$(mktemp -d)"`, print its path, then use
  `MODELLAB_DATA="$practice" PORT=18321 uv run --project server --offline --no-sync python -m modellab`.
  Set `practice` in Terminal 2 using the printed path and verify it through
  the existing system endpoint in the client. Use `POST /api/datasets` for
  the sample. Wait for Ready.
  Read train and validation data/provenance, pipeline and export ZIP in the
  documented command path. Use `POST /api/tokenisers/lesson` for the exact
  editable example and `POST /api/tokenisers` for the distinct saved
  character tokeniser on the selected dataset. Use `POST /api/training-lesson/runs`
  with those two saved IDs, poll `/api/runs/{id}` with a 120-second deadline, and call
  `/api/runs/{id}/training-lesson` with `earlier_step=0`, `later_step=24`
  and `text="Water"`. Preserve literal stdout/output file format with no
  guessed measurements. Validate the destination before admission and never
  overwrite output. Label the local dataset/weights written in the private
  server's temporary folder. Link verified standalone examples to ordinary
  learning tasks and supply exact API entry points for estimate, normal
  training and the paired experiment from the audit.
- [x] **Connect visuals and instructions.** On Datasets follow source record,
  counts and splits. On Tokenisers re-use pair bars and exact source evidence.
  On Train/Runs highlight `0 → 12 → 24` and show what is fixed and measured.
  For paired runs show fixed inputs, one chosen change and the real two-arm
  result. Put exact terminal and practical-use text behind disclosures.
- [x] **Run green and independently review.** Use the red command, then run
  the exact published command against a private lab and inspect its output.
  Verify the matching browser journeys, common gates and affected guide links.
  Use the controller for the scoped checkpoint.

Batch 2 completed with independent CLI/UI review and the combined release
checks recorded in `../handoff/2026-11-30-embedding-lab/spark-manual-delta-release-qa.md`.
The published start command includes guarded temporary-folder creation,
canonical paths and explicit loopback mode; use the full learner guide rather
than the abbreviated prototype above. ZIP export is its own tested command
lesson linked from the workflow.

## Batch 3. Reproduce inference and numerical inspection

**Files**

- Create `examples/lab_chat.py` and `server/tests/test_chat_example.py`.
- Modify `docs/chat-and-generation.md`, `docs/walkthrough.md`, and
  the owning concept guides under `docs/concepts/`. Use the snippet matrix
  to identify the exact Explore, One step, Timeline and learner panels.
- Integrate with `web/src/features/chat/{ChatView,TemperatureExperiment}.tsx`,
  `features/settings/SettingsScreen.tsx`, `features/explore/` panel files
  in the matrix and `features/learn/CheckpointLesson.tsx`; use the UI
  owner for overlapping `features/runs/` edits. Scope tests to existing
  feature test paths and `e2e/{lab,learning-journey}.spec.ts`.

**Interfaces**

- From checkout root, `python3 examples/lab_chat.py --port 18321 --data-dir "$practice" --run "$run_id" --step 24 --message 'Hello' --temperature 1 --evidence "$practice/chat.json"`.
  Runs against a previously started private lab. The run ID and step are
  explicit. Check the same `/api/system` data directory before sending.
  Temperature accepts 0.5, 1 or 1.5 in the second arm. Save the
  two real event sequences, first raw and adjusted probabilities, revision,
  initial retained input and stop reason. Use ordinary loopback/debug input
  and show how to get it from the Batch 2 result or from the disposable app.
- Match `web/src/features/chat/temperatureExperimentModel.ts`'s request and
  evidence rules. `POST /api/chat/inspect-token` uses the recorded revision
  and input IDs for the selected decision. The local Settings example uses
  the separate `/v1` request and supports switching itself off afterwards.

- [ ] **Write failing inference tests.** `test_chat_example_same_input_two_temperatures`
  asserts identical run/step/message/seed/configuration except temperature,
  real stream events, same retained IDs and checkpoint revision, and one
  reconstructable token if supported. `test_chat_example_explains_missing_stream_or_revision`
  uses an early end/mismatched revision to assert clear missing/comparison
  status and absence of a successful internal trace. Assert model IDs and
  selected snippet inputs in affected React tests, with source/executable cues.
- [ ] **Run red.** From `server/`, `uv run pytest tests/test_chat_example.py -q`.
  Confirm the contract first fails for the new executable/evidence path.
- [ ] **Implement the matched examples.** POST to `/api/chat` with role
  `you`, seed 0, all candidates, 24-token budget, `inspect_reply=true`
  and `use_cache=true`, using temperature 0 and the chosen
  positive number. Stop on the documented event or stream failure. Compare
  what the server actually records. Reconstruct exactly the original decision
  window with the existing inspector; keep a clear result if files change.
  Teach how to enable, list, ask and disable the local Settings API using
  literal loopback shell commands and a returned model ID. Verify the
  practice data directory before changing the switch and turn it off again
  after the exercise. Exercise the
  selected-state matrix for all 20 generated categories, keeping the shared
  workflow and adding only panel-specific meaning/recovery.
- [ ] **Teach the relevant visuals.** Pair prompts and retained tokens with
  decision evidence, before/after probability bars, changed input after a
  draw and its explanation. Explain a source layer and a result's next use.
  In Explore carry displayed step, position and relevant settings to the
  listing. Name the output measure, saved versus interpolated, grade/score
  meaning and selection limits where each applies.
- [ ] **Run green and independently review.** Run the focused server and web
  tests, existing standalone example tests and browser journeys. Execute the
  literal guide commands and check chart/stream stdout fields against the same
  disposable inputs. Run common gates. The controller records the checkpoint.

## Batch 4. Reproduce retrieval and use the supporting pages

**Files**

- Modify `docs/concepts/ngram-baseline.md`, `docs/embedding-lab.md`,
  `docs/embedding-training.md`, `docs/outpost-recorder.md`,
  `docs/{the-stack,resources,downloads-and-tasks,storage-and-timing,learning-path}.md`
  and relevant runnable examples in `docs/real-world/`.
- Integrate the existing CLI scripts from `examples/ngram_baseline.py`,
  `examples/embeddings/{prepare,scratch,embedding_numpy}.py` and
  `examples/standard_tools/`. Preserve their installed environments.
- Surface workflows in `web/src/features/{ngram/NgramLab,recorder/RecorderScreen,recorder/CaptureDetail,downloads/DownloadsOverview,downloads/DownloadDetail,storage/StorageScreen,map/MapScreen,resources/Resources}.tsx`.
  The embedding UI owner coordinates `features/embeddings/` and Learning
  path changes. The controller supplies current exact guide-source entries in
  `guideAssets.ts` and handles any guide catalogue/README/glossary work.
- Test with `server/tests/{test_examples,test_embedding_corpus,test_embedding_math,test_embedding_training,test_downloads,test_storage_runs,test_docs}.py`
  and the corresponding feature/component/browser suites.

**Interfaces**

- N-gram reads its exported JSON without a lab service. Exact held-back
  evaluation also requires the original lab data and compatible tokeniser as
  identified by the reader.
- Embedding corpus preparation and scratch exploration follow
  `examples/embeddings/README.md` from the repository root, using the exact
  printed bundle/run/query IDs and new output file. For later models the
  owning reviewed milestones supply the supported commands.
- Recorder uses its current two named scripts in `docs/outpost-recorder.md`.
  An offline reading exercise uses a native saved request/response pair;
  capture creation calls only a separately prepared isolated runtime.
- Utilities can teach a read-only endpoint or a reproducible test fixture.
  The local HTTP download fixture only runs through existing test transport.
  `GET /api/settings/reset-preview` demonstrates reset scope safely.

- [ ] **Add failing coverage cases.** Assert the N-gram exercise describes
  separate export/re-evaluation prerequisites and the reader reports missing
  original data without inventing a score. Give Embeddings Prepare and the
  approved inspection/evaluation screens links to exact commands. Scope a
  Recorder test to correct extended path and independent capture/body
  output. For Downloads and Storage, assert a meaningful diagram, commands
  start from a disposable fixture and unsupported destructive actions are
  absent from the exercise. Test missing guide/source assets and a long
  filename/command on a narrow layout.
- [ ] **Run red.** Run changed Vitest feature tests and the exact re-evaluation
  or source checks that demonstrate the absent user-facing links/semantics.
  Where existing executable contracts already pass, pin new browser discoverability
  and status text with a red test.
- [ ] **Surface and verify the authored workflows.** Run N-gram worked fit,
  real export and matching data re-evaluation. Run corpus authored → lookup
  `BRINE-410` → export → import, then scratch training, step-0 trace, NumPy,
  step-12 update replay and step-0/24 validation ranking. Decode recorded
  native capture bodies using the named Python 3 script. For Downloads use
  `uv run pytest tests/test_downloads.py::test_a_download_resumes_after_the_connection_is_cut_and_the_file_is_whole`
  from `server/` with the existing test fixture as the local demonstration.
  For Storage teach read-only locations and the existing disposable archive
  proof via `uv run pytest tests/test_storage_runs.py::test_archive_and_restore_the_checkpoint_and_snapshot_opened_by_explore`.
  Where a real preview or status is available, connect its numbers to the
  course visual. Newly surfaced optional models require their reviewed local
  prerequisites and owner sign-off for any acquisition.
- [ ] **Finish Guides and route coverage.** Make each catalogue code fence
  identifiable as shell, runnable program, fragment, input or output in
  context. Check anchors and exact allowlist routes. Link Map and Resources
  to a concrete runnable entry and use existing visual material for
  reference/help routes. Update the audit with each measured ID/path/check
  and boundary. Refresh the relevant checked-in screenshots with actual
  disposable app output. The controller integrates shared reader artefacts.
- [ ] **Run green and independently review.** Verify the full route and
  snippet inventory, both themes, 390 px and keyboard. Use local tests for
  offline Recorder body reading. Run the isolated capture only where its
  existing authorised fixture and exact assets are available. Preserve the
  missing-prerequisite state otherwise. Run the common gates and record the
  independent review before the controller checkpoints approved paths.

## Shared verification gates

- From `server/`, `uv run pytest`.
- From `web/`, `pnpm test && pnpm typecheck && pnpm build`.
- From the checkout root, `pnpm --dir e2e exec playwright test --trace off`.
- If standard-tools changes, from `examples/standard_tools/`,
  `uv run --locked --offline pytest -q` after its explicit preparation.
- Before each checkpoint record command output, fresh process results,
  measurements or supported-source explanations, browser evidence and
  review disposition. Verify the tree contains only scoped changes in the
  checkpoint and commit with explicit paths. Existing branch and release
  authorisation govern any checkpoint or deployment.
