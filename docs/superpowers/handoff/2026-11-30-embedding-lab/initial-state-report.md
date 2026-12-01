# Ordinary GPT starting checkpoint

Task lab-g3c.2. Base at patch generation was 30f5429f261452dab13d23fcb40b99a30d8e55f7. The exact, uncommitted slice is in /private/tmp/modellab-initial-state.patch, SHA-256 73cc0ad811d85e137e18639104ceb5c972d11c83702cd10791a77e34cf657ba5. Independent review remains with root.

## Behaviour and decisions

- The ordinary Train form submits a real boolean `save_initial`, checked by default. A regular API or stored configuration without the setting keeps the old cadence. Guided pairs use an explicit false default with opt-in overrides. The strict lesson keeps its existing saved configuration and exactly one measured zero through the original lesson marker.
- A fresh opted-in GPT waits for checked inputs and a seeded model, then saves an atomic full checkpoint before drawing the first batch. It includes the weights, empty AdamW state with configured parameter groups, CPU and batch random states, the exact saved tokeniser and recorded input evidence. It emits the usual checkpoint row after installation. Ordinary zero deliberately has no evaluation, sample or step metrics. Pausing or stopping before it is installed can leave no checkpoint. A stop after installation keeps it, and a successful Continue uses that existing file. A failed write leaves no partial published frame. A restart can find an installed file even if logging its event was interrupted. If the previously saved weights are gone and history shows they existed, Continue refuses an invented starting checkpoint.
- The GPT estimate counts actual scheduled save types separately. The zero estimate allows for weights, RNG, evidence, frozen tokeniser and format overhead. Initial admission probes room for that first file on the chosen weights volume. The active sampler still budgets later mature full checkpoint sizes. The download callback retains its per-checkpoint allowance contract and rounds up by the pending initial file divided across the existing three-checkpoint reserve. Once the zero event is recorded it budgets just those later files. Local and named storage both exercised. Reservation still uses the existing common download allowance.
- Runs labels a published zero as starting weights. Its unmeasured loss cells stay empty. An empty opted-in run describes when starting weights appear. Existing fresh One step links now identify that path as a newly built copy. Train help links to the short experiment and the parameters guide.
- The resumption guarantee exercised here is the first CPU update from a saved zero, including CPU dropout. General positive-step RNG behaviour is unchanged. No CUDA/MPS numerical determinism, ordinary step-0 baseline evaluation or historical reconstruction was verified or asserted.

## Evidence

A browser run on an authored private river notebook used a 30-piece saved character tokeniser, seed 71, a 32-wide single-layer GPT, CPU dropout 0.35 and three updates. Train and Runs fit at 390 px. The test used the keyboard to toggle the new control, start training and open exact checkpoint 0 in Explore. Files listed 0, 2 and 3. Step rows were 1, 2 and 3, and the only evaluation was at 3.

The fixed prompt `The stones` retained IDs `15,20,19,2,26,27,24,23,19,26` at each saved checkpoint. The first coordinate of the final token's embedding row was -0.0054, -0.0022 and -0.0020 at 0, 2 and 3. The same top candidate `s` had raw probabilities 0.0497, 0.0458 and 0.0454. These are the existing Explore API's rounded values. The browser trace's losses at updates 1–3 were 3.415942668914795, 3.3718044757843018 and 3.3676235675811768.

A second disposable CPU fixture with the built-in sample and dropout 0.35 read actual tensors and file sizes. Token embedding coordinate [1,0] was 0.024786321446299553 at zero, 0.02389560267329216 at step 2, and 0.02303786762058735 at step 3. At zero, AdamW state held 0 parameter entries in an 80,685-byte file (80,350 estimated). At steps 2 and 3 it held 16 entries and each file was 208,800 bytes (208,896 estimated). Its first measured update loss was 4.0039143562316895. The regression uses the same fixture settings and independently compares the constructor's full tensor state, first batch IDs and targets, loss, gradient norm, resulting weights and CPU RNG across uninterrupted versus continued runs. It checks that the next positive and final state agree and that the step-0 file version and publication event are unchanged.

Artifact paths:
- /private/tmp/modellab-initial-checkpoint-observations.json
- /private/tmp/modellab-ordinary-gpt-checkpoints.png
- /private/tmp/modellab-saved-starting-weights-in-explore.png

## Verification

- Tests first: the missing settings control and strategy failed in the server and Train component tests. Admission, reservation, missing zero and labels also failed before their features existed. Strict lesson and guided pairs tests exposed the shared defaults issue before its correction.
- Focused backend with explicit checkout PYTHONPATH: `uv run --offline --no-sync python -m pytest -q` for initial checkpoint, snapshots, training lesson, lesson inspection, experiments, locations, storage runs, run API, hardware and the two download reservation cases yielded **264 passed, 3 skipped**.
- Full web gate `pnpm test && pnpm typecheck && pnpm build` yielded **1,230 tests passed**, successful typecheck and build. The final browser command rebuilt the later minimal help and checkpoint-state copy successfully.
- Chromium with explicit checkout PYTHONPATH: `pnpm --dir e2e exec playwright test initial-checkpoint.spec.ts training-lesson.spec.ts --reporter=line,json --output /private/tmp/modellab-initial-playwright --trace off` yielded **3 passed**. Browser plugin absent, used the repository's Chromium harness on an isolated loopback port and its private temporary data directory. No owner data, live service or external Outpost touched.
- The shared editable Python environment points at a pre-existing reviewed candidate, so commands set PYTHONPATH explicitly. The initial attempt to run the wider downloads suite without socket permission was blocked from opening loopback fixture servers. The focused download reservation cases ran without them. The disposable browser harness ran with approved local bind. Full server integration and independent review are root's gates.
- `git diff --check` clean.

## Owned paths

- Server: `server/modellab/kinds/gpt_kind.py`, `server/modellab/kinds/routes.py`, `server/modellab/training/experiments.py`, `server/modellab/training/loop.py`, `server/modellab/training/routes.py`, `server/modellab/training/worker.py`, `server/tests/test_initial_checkpoint.py`, `server/tests/test_snapshots.py`.
- Web: `web/src/content/explain/training.ts`, `web/src/features/runs/CheckpointList.tsx`, `web/src/features/runs/OneStep.test.tsx`, `web/src/features/runs/RunView.tsx`, `web/src/features/train/Train.test.tsx`, `web/src/features/train/TrainForm.tsx`, `web/src/features/train/fixtures/kinds.json`.
- Browser: `e2e/initial-checkpoint.spec.ts`.

## Independent review corrections

Reviewed against /private/tmp/modellab-initial-state-review.md. The separate fix-only patch is /private/tmp/modellab-initial-state-fix1.patch, SHA-256 3630dc91f4f3106a238f57d821839b4f2d5c2ee8e35c3bac640213dbcc87ca57. Its reverse check passed against the working files. The original patch and its SHA-256 are intact.

- The public Python trainer now uses the same starting-save policy as training. Explicit step 0 in an opted-in or strict lesson run requires the saved full checkpoint, returning `checkpoint_not_found` if absent. `None` still explicitly creates the fresh copy. The legacy zero alias remains available on runs with the policy disabled or missing. A listed full zero takes precedence for every policy. Tests open a real checkpoint whose weight is intentionally different from its seeded copy, then remove only that zero while retaining 2 and 3. The shared One step snippet path returns the same missing-checkpoint error.
- Runs distinguishes an active opted-in or lesson run waiting for its initial save from a run that ended without a saved starting checkpoint. Queued and running render the waiting text, while stopped and failed render the past-tense status. The saved checkpoint case continues to use the actual published files.
- Fix paths: `server/modellab/lab.py`, `server/tests/test_initial_checkpoint.py`, `web/src/features/runs/CheckpointList.tsx`, `web/src/features/runs/RunView.tsx`, `web/src/features/runs/OneStep.test.tsx`, `web/src/features/runs/Runs.test.tsx`.

Verification:

- Red, in server: `UV_CACHE_DIR=/private/tmp/modellab-initial-uv PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server uv run --offline --no-sync python -m pytest -q tests/test_initial_checkpoint.py -k python_trainer --tb=short` reproduced one failure and two passing compatibility cases. The failure was a missing exception for explicit zero after removal.
- Red, in web: `pnpm exec vitest run src/features/runs/Runs.test.tsx -t 'starting checkpoint'` reproduced two failures and two passing waiting cases. The stopped and failed pages still promised a future save.
- Green, in server: `UV_CACHE_DIR=/private/tmp/modellab-initial-uv PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server uv run --offline --no-sync python -m pytest -q tests/test_initial_checkpoint.py tests/test_lab.py tests/test_training_lesson.py tests/test_snippets.py --tb=short` passed all **202** tests.
- Green, in web: `pnpm exec vitest run src/features/runs/Runs.test.tsx src/features/runs/OneStep.test.tsx && pnpm typecheck` passed all **67** tests and typechecked.
- `git apply --reverse --check /private/tmp/modellab-initial-state-fix1.patch` and `git diff --check` passed.
