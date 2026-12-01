# Memory teaching and GPT token readers

Status **implemented and verified, pending independent review**. No commit. Base HEAD `a0fafcf`. The screenshot fixture used disposable data, a private build and a spare loopback port. Owner data, services and files outside the task were not changed.

## Outcome

- `POST /api/kinds/{id}/estimate` now returns an optional-to-clients `memory` object for a resolved GPT or scratch encoder and null for an unresolved or unsupported kind. GPT /estimate constructs one shape-only GPT for both parameter and disk estimates. Both calculators use the existing unique parameter counts, at four bytes per scalar for the actual FP32 training paths. Training separately accounts for gradients, the two AdamW moment arrays after an update, and one GPT input/target int64 batch. The CPU runtime side reports weights and, for causal GPT only, the nominal retained key-value arrays for one sequence at full context. Scratch reports neither GPT batch nor GPT cache, and explicitly identifies rollback working copies. The existing disk response, device heuristics and estimate refusal behavior are preserved.
- Train renders same-scale training/runtime stacked bars with a numeric legend, a distinct saved-file amount, and an expandable explanation of exclusions and why the processor still needs working memory. Old responses show memory unavailable and keep disk. A stale estimate is explicitly labelled previous, with the preceding count and disk only. The CPU runtime label is independent of the training device. The scope covers estimates for a proposed run, not measured or saved-parameter inspection.
- GPT's Training data loading choice defaults to Automatic, including when missing in legacy configs. Read token windows from disk forces the pre-existing read-only memory map when each nonempty split is opened by the training worker. Auto continues to load a split eagerly at or below 16 MiB and map larger ones. New and cached, local and registered-location readers use the same files and cache/evidence identity. The worker checks an invalid choice before starting encoding. No global threshold change, state tensor offload, input acquisition, or automatic job was added. One step and other general readers keep their automatic policy.
- The interface explains the rule for each mode. It does not attempt to forecast total memory, cache residency, operating-system page usage or the sizes of files that have not yet been encoded.

## TDD and gates

- First server red, `.venv/bin/python -m pytest -n 0 --basetemp=/private/tmp/modellab-memory-red-pytest tests/test_memory_estimates.py tests/test_token_read_mode.py tests/test_snapshots.py -k 'resources or mode or continuation or knows_no_sizes or cannot_estimate'`. 14 expected failures, two passing matched cases. The API had no memory field, readers remained eager for mapped configs, and invalid values were accepted.
- A later boundary red added explicit coverage that the general One step reader stays automatic. `tests/test_token_read_mode.py -k each_reader` failed on local and registered paths before moving the mode to GPT training input preparation.
- Web red, `pnpm exec vitest run src/features/train/MemoryEstimate.test.tsx src/features/train/Train.test.tsx -t 'memory estimate|mapped training data loading'`. Four expected failures for missing memory UI and missing user-facing labels.
- Final server slice, `.venv/bin/python -m pytest --basetemp=/private/tmp/modellab-memory-final-server tests/test_memory_estimates.py tests/test_token_read_mode.py tests/test_data_locations.py tests/test_snapshots.py tests/test_shards.py tests/test_encoded.py tests/test_training_lesson.py tests/test_embedding_training.py tests/test_runs_api.py tests/test_queue.py tests/test_one_step.py tests/test_training_lesson_inspection.py`. 351 passed, one platform skip, 52.53 s. It includes real GPT and scratch AdamW tensors, FP32 dtype, tied and untied weights, causal cache shapes and noncausal absence, local and registered-location readers and disconnect, no fresh encode on invalid settings, exact sampled batch parity, and real stop/resume loss and evidence parity with actual readers observed. The existing deletion-race test's wrapper was updated to forward the new optional argument. The installed binding was used because uv's default cache lock is outside the writable paths.
- Full `pnpm test` in web had 1,226 tests passing across 98 files. An earlier targeted run encountered a transient existing TrainingLesson queue text assertion. The subsequent Train/Runs slice passed all 353 and the full web gate passed. `pnpm typecheck` passed. `pnpm exec vite build --outDir /private/tmp/modellab-memory-browser/dist` passed, keeping build output separate from any live app.
- `git diff --check` passed. Raw logs are /private/tmp/modellab-memory-red.log, /private/tmp/modellab-memory-reader-red.log, /private/tmp/modellab-memory-web-red.log, /private/tmp/modellab-memory-server-final.log, /private/tmp/modellab-memory-web-final.log, /private/tmp/modellab-memory-types-final.log and /private/tmp/modellab-memory-build-final.log.

## Browser

Browser plugin unavailable, so used the project's installed Chromium via Playwright. `node /private/tmp/modellab-memory-browser/check.cjs` exercised the final production build at 1440 × 900 and 390 × 844, both themes. Checked the Train route and title, genuine memory values, no framework overlay or console warnings, keyboard Enter and Space opening and closing the explanation, no horizontal page overflow, and the mapping choice. A narrow dark run submitted that choice, saved it and completed. The narrow dark scratch encoder showed rollback copies, no GPT cache row and update-zero disk evidence. No browser requests left loopback. The app shut down cleanly and its disposable data was removed. Final logs are in /private/tmp/modellab-memory-browser/check.log and /private/tmp/modellab-memory-browser/server.log. Cropped screenshots `memory-1440-light.png`, `memory-1440-dark.png`, `memory-390-light.png`, `memory-390-dark.png` and `memory-encoder-390-dark.png` are in the same folder. This verifies Chromium and a CPU training run. Actual MPS/CUDA allocations and hardware profiling are outside this estimate work.

## Review files and exact hashes

Full scoped patch at /private/tmp/modellab-memory-teaching.patch. SHA-256 of the patch and each file follows.
ff816abc88ea5d8875be98bd16fe93dd896f323781fa13a5226a7d9f45d802ca  /private/tmp/modellab-memory-teaching.patch
b2f8f13c0bdd3f7f67f102717b2dafaffaf8a799f75fdb81f2f6a0caa2d97083  server/modellab/datasets/encoded.py
782e55d9981d3e3abf05fb1a56f6978063cd000f58d79276e632d7ca9cab1e35  server/modellab/kinds/gpt_kind.py
505a817bf8d2ba57c0b88401463786178fb3b377663263e4fafa910562e7d195  server/modellab/kinds/routes.py
dc1b3435ee109b7f476651286efef93628fa6547dc61f0c8ea2e87d6567a4e1c  server/modellab/training/worker.py
73e6e35c546c1b8f0c2418d7c5a5a6e8309fff7ac82231ca61e5ee7be647b70f  server/tests/test_shards.py
231f97f3320b05b741a81811316a057bcc318cb588f55a1c646b916c06d6da6e  server/tests/test_snapshots.py
ffaae3114812a4a4b250aecbdcc1cc53afa1c006b3accb514248798be0ce9fde  web/src/api/types.ts
3242553b03baabcb7589474b813742ce9a18be31992277c969eea0162c6a039c  web/src/features/train/EmbeddingTrainForm.tsx
6cd1a5a146faa49b038142c30a1e9a305290c29e79a3d9de885b249a7c6d003b  web/src/features/train/Estimate.tsx
22f2789ce5631f984cc24b408a4b91cc0c992c571004764e9add0672dee3de1a  web/src/features/train/Train.test.tsx
fbca86edc278ab43f3ece7247a2e555d2cc625e7f859ef8c783ae64ae341c28a  web/src/features/train/TrainForm.tsx
dae8d2258fb66ecd3b6d0612a02b6d5e774adf7c0b2a9a461e1781c985c066d7  server/modellab/kinds/memory.py
9913b30eba397439a8e9f8b341a53c514f34077bee0e5a5e8313a271b5ebdc3b  server/tests/test_memory_estimates.py
77482f95dcc381ee93fe7114a687b0bd22a92164126bdaf81d0f49cd350c644b  server/tests/test_token_read_mode.py
3640aacea89273e056d7a6e186e1d6da54e6bec88fcb48d1c67f1a09c7c671f3  web/src/features/train/MemoryEstimate.css
e79ed15bee315d6c393897680a2518a1a0cf1a7e87deae1dd50ea900ecf992dc  web/src/features/train/MemoryEstimate.test.tsx
48d89c505358a58794175627164cb49f443f176c42aef78bd226388440111f67  web/src/features/train/MemoryEstimate.tsx

## Scoped copy fix after independent review

The expanded explanation now shows the exact unique FP32 parameter count times four and the resulting weight bytes in both GPT and scratch Train. The existing chart keeps rounded units. The GPT cache row identifies the nominal array payload for one sequence at full context and gives the per-token amount. Expanded detail explains the shared backing allocation, excluded temporary arrays and whole-window recomputation on each subsequent token after crossing the context limit. The training figure remains an accounted subtotal.

- Red, `pnpm exec vitest run src/features/train/MemoryEstimate.test.tsx` in web. Two expected failures for the missing cache scope and exact scratch weight arithmetic.
- Green, `pnpm exec vitest run src/features/train/MemoryEstimate.test.tsx src/features/train/Train.test.tsx` in web. 46 passed in 4.64 s. `pnpm typecheck` and `git diff --check` passed.
- Scoped patch reverse-applies cleanly with `git apply --reverse --check /private/tmp/modellab-memory-teaching-copy-fix.patch`. No fresh browser run for the copy-only correction. The earlier browser evidence above predates this correction.

SHA-256 of the scoped fix and amended files follows.
1ba56528075ae7b08252befddb0d8d63548fa4b30c899969bf78fd8940b1fbb1  /private/tmp/modellab-memory-teaching-copy-fix.patch
d23342f839a3f90e985c231640c762cc56925544b6a24802fa209436ff266d94  web/src/features/train/MemoryEstimate.tsx
13efd7b6be2058a9aa6555915cca6b08334f06f40ef98a092d2a01c40b4fc86a  web/src/features/train/MemoryEstimate.test.tsx

## Frozen release candidate settings contract

Only `server/tests/test_kinds.py` changed. Its exact expected settings set now includes the optional `token_read_mode`, and the test checks the `auto` default and `["auto", "mapped"]` choices.

- Red from `/private/tmp/modellab-teaching-release-wmy9y2b7/server`, `.venv/bin/python -m pytest -n 0 --basetemp=/private/tmp/modellab-memory-release-red-pytest tests/test_kinds.py::test_settings_describe_every_config_field_and_the_presets` reproduced the sole release gate failure. The assertion named `token_read_mode` as the extra field. Log /private/tmp/modellab-memory-release-red.log.
- Green used a separate copy at `/private/tmp/modellab-memory-settings-green.gYn3gu/server` with only the test replaced. The frozen GPT implementation matched byte-for-byte and the Python import resolved into that copy. The same test passed in 0.02 s. `.venv/bin/python -m pytest -n 0 --basetemp=/private/tmp/modellab-memory-release-green-pytest tests/test_kinds.py tests/test_token_read_mode.py` passed all 37 tests in 16.45 s. Logs /private/tmp/modellab-memory-release-single-green.log and /private/tmp/modellab-memory-release-green.log.
- `git diff --check -- server/tests/test_kinds.py` passed. The frozen release candidate is untouched. Exact one-file patch is /private/tmp/modellab-memory-settings-fix.patch.

```text
c187d62ebddce7a97133113ca369ab6efe5d9473693bfa9122602afdffd02f90  /private/tmp/modellab-memory-settings-fix.patch
da5e9d63a87ffe137a275e5f45b6e170a4904f4df1c2d81c59783a59f6596a1c  server/tests/test_kinds.py
```
