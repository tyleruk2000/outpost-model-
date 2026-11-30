# Task 35 — Storage locations and where training time goes

Implemented and independently reviewed on `claude/friendly-edison-ja2seg`. All review findings are resolved. Final gates: server 1,740 passed/four skipped in 120.60 s; web 863 passed, typecheck and build passed; Chromium 12 passed in 33.9 s. See the verification history below. Physical NAS and CUDA measurements remain unverified.

## Using the feature

On **Storage**, add the name and absolute path of an existing folder mounted on the server. Registration reads the folder’s filesystem identity and saves it locally. It does not write a marker to the source folder or require write access just to read its documents. The first operation that asks to store output creates a private `.modellab-<location id>` directory with an ownership marker. The archive connection and its separate marker keep their Task 26 behaviour.

A speed test is started explicitly. The worker exclusively creates one temporary file, sequentially writes 256,000,000 bytes, includes flushing the writes in the write measurement, reads the whole file, reads 128 random positions of 4,096 bytes each, and removes its own temporary file. The server retains the last successful result and its UTC timestamp. Read and write speeds are decimal MB/s; random reads are milliseconds per read. Fresh input bytes are generated outside the measured writes. Results include filesystem and OS caching. Files may still be cached on the NAS itself.

The original documents, derived token files and saved weights have separate destinations. The Storage diagram follows all three. On Train, choose where to keep a tokeniser’s token files and where this run should write checkpoints and snapshots. The registered location can be used for downloads as well. Run history and manifests remain local. **Where the time goes** and **Compare runs** use recorded run measurements. A two-run experiment changes the token-file location while keeping the model, dataset, seed, sampling settings and checkpoint destination fixed.

## Integrity and scope rulings

- A registered external folder is reopened through directory descriptors, with its device and inode checked. A removed or replaced folder stays registered and is shown as disconnected. Forgetting removes its local association only. Sources referenced in place, saved weights, token placement records and downloads in use keep their locations registered. The operating system must present the original directory identity when the location reconnects.
- Placement opens only the lab’s marked output directory. Each run has its own additional marker. Writes go directly to an exclusive temporary file on the selected filesystem. A local inventory records filenames and versions. A journal allows interrupted publication or deletion to finish and a recorded unfinished write to be cleaned up without sweeping unrelated files. Explore, Chat, One step, resume and the Python interface use the same pinned saved weights. The archive operation is available for local run weights; directly placed weights are already stored on the selected location.
- Settings reset removes the location registry and the local catalogue, and keeps all external contents, including the lab’s downloaded files, token files, weights and archives. The reset preview, interface and documentation explain this. A running benchmark or a run placing weights blocks reset. The benchmark closes on server shutdown.
- The current lab remains loopback-only. `create_app(..., allowed_storage_folders=[...])` supplies an optional operator-only path restriction to named storage. It checks registration and storage opens for existing records, including worker access. This provides a seam for Task 30; it does not implement network access, authentication or confinement of other routes.
- Recorded phase intervals include preparation of the training batch, device transfer, forward pass, backward pass, optimiser, evaluation, checkpoint, snapshot and remaining active time. Evaluation and saving are amortised across the interval. Existing tokens/s still has its original denominator. A small training split is loaded into memory before the loop. A large split can use a memory map and the operating-system cache. The sum of input and target requests can count overlapping windows twice. Logical bytes per second includes batch assembly; neither metric measures physical disk or network traffic.
- Tests use disposable server data and local folders. Two folders on one Mac drive verify real placement and measurement. They cannot establish the performance of an actual NAS. GPU synchronisation in phase timing changes the workload being timed. Real NAS, removable media and CUDA hardware remain unverified here.

## Observations and focused checks

- TDD RED: importing the missing location registry stopped collection. After implementation, four tests passed for registration, true small-file measurement and removal, untouched files, replaced mounts, path confinement and reset during a benchmark.
- TDD RED: both external-weight tests initially saved locally. The real CPU loop now writes only external weights, saves snapshots, resumes through a full checkpoint, opens a pinned saved step, lists the saved steps offline, refuses destructive operations while disconnected and retains those external files on reset. The full location set then passed (`tests/test_locations.py`, 10 tests, 2.17 s), including an actual run blocked in a placement operation, the previously registered restricted-folder case and crash cleanup.
- Resume compatibility found during parallel checks: a run object can predate a checkpoint made by that same training loop. Restore now explicitly asks for a full checkpoint instead of guessing the folder from that earlier list. The original epoch-continuation regression, loop and external placement tests passed together (20 tests, 19.10 s).
- TDD RED: the new Storage panel did not exist. The two new interactive tests and the earlier storage tests passed together (17 tests, 0.875 s). They exercise explicit actions, keyboard activation, read/write charts, missing results and disconnected states.
- Actual Chromium run, 29 November 2026 at 23:56 UTC, on temporary folders on the same Mac drive. In one 256 MB test the lab folder displayed 14,400 MB/s sequential read, 3,910 MB/s sequential write, 0.00139 ms average random read. A second folder displayed 13,500 MB/s read, 1,240 MB/s write and 0.00111 ms average random read. These are rounded measurements from that run, not figures embedded in the interface. Both folders used the same filesystem. The browser also exposed a 656 px grid track at a 390 px viewport. Constraining the content column and reflowing comparison labels at phone width is covered by the two-theme browser journeys.

## Implementation files

The registry, server routes and benchmark are in `server/modellab/locations.py`, using the existing `storage.py` lock, ownership markers and `downloads/safefs.py` directory operations. App wiring, settings persistence, reset messaging and archive actions are in `app.py`, `settings.py`, `reset_data.py` and `storage_routes.py`. Direct weight placement is in `training/placed_weights.py`, `training/runs.py`, `training/worker.py` and the save/restore calls in `training/loop.py`, `training/one_step.py` and `lab.py`. Neuron analysis and the Python text helper open token files from the run’s recorded location.

The Storage form, measured chart and shared location query are in `web/src/features/storage/{LocationsPanel.tsx,locations.ts,storage.css}`. Storage, Train, Runs, Checkpoint list and Settings include the placement or offline state relevant to each operation. The server excerpt and teaching topics link the measurements to the code. The API types describe the new optional fields for old and new runs. Browser journeys are in `e2e/lab.spec.ts`; server location regressions in `server/tests/test_locations.py`; component checks in `web/src/features/storage/LocationsPanel.test.tsx`.

### Integration evidence received on 30 November

- `cd server && .venv/bin/python -m pytest -q -n0 tests/test_locations.py tests/test_storage_runs.py tests/test_storage.py tests/test_docs.py tests/test_reset_data.py --basetemp=/private/tmp/modellab-task35-ready` — 99 passed in 7.43 s. The private test data was separate from the running lab. Independent test selections below overlap; counts are reported per command.
- Timing implementer reported 145 focused server tests passed and 3 hardware skips, including documentation, experiments, model kind, switches, hardware and timing. Its 92 web checks and 29 run screen checks passed. A missing fake for the actual code excerpt in the pause/refusal test was supplied.
- The coordinated fresh production build and four Chromium journeys passed in 13.9 s. Two keyboard journeys exercised real 256 MB speed tests on each of two local folders in both themes at 390 px. The other journeys covered the two-placement timing experiment and the linked-dataset/download controls. The disposable server was stopped. The checks waited until location registration completed before pressing Enter on the speed-test button. No actual NAS was used.
- Read-only registration, active placement refusal during reset and external reset retention were verified using actual server routes. Local catalogue files are removed on reset, so retained external weights alone do not restore a run.

### Changed paths for the storage and weight subtask

```
docs/data-reset.md
docs/downloads-and-tasks.md
docs/glossary.md (NAS and sequential-access entries; timing implementer now owns the file)
docs/superpowers/handoff/2026-11-29-deeper-look/task-35-report.md
e2e/lab.spec.ts (two benchmark journeys; timing implementer ran integrated browser checks)
server/modellab/app.py
server/modellab/downloads/safefs.py
server/modellab/inspect/neurons.py
server/modellab/lab.py
server/modellab/locations.py
server/modellab/reset_data.py
server/modellab/settings.py
server/modellab/source/excerpts.py
server/modellab/storage_routes.py
server/modellab/training/loop.py (weight saves and explicit full-checkpoint restore)
server/modellab/training/one_step.py
server/modellab/training/placed_weights.py
server/modellab/training/runs.py (placed weight handling and reachability)
server/modellab/training/worker.py
server/tests/test_locations.py
web/src/api/types.ts (storage/source/download/placement data and excerpt name)
web/src/content/explain.ts (storage_speed topic)
web/src/content/explain/start.ts
web/src/features/runs/CheckpointList.tsx
web/src/features/runs/RunHeader.tsx
web/src/features/runs/RunView.tsx (disconnected saved steps)
web/src/features/settings/ResetData.tsx
web/src/features/storage/ArchiveNotice.tsx
web/src/features/storage/ArchiveSetting.tsx
web/src/features/storage/LocationsPanel.test.tsx
web/src/features/storage/LocationsPanel.tsx
web/src/features/storage/StorageItemRow.tsx
web/src/features/storage/StorageScreen.tsx
web/src/features/storage/locations.ts
web/src/features/storage/storage.css
web/src/features/train/TrainForm.tsx (location choices)
```

The controller will append final dataset/download and timing details, independent review and full-gate evidence. No commit, push or ticket closure was made by this implementer.
### Training phases and the controlled storage comparison

The GPT training loop measures batch preparation (choosing and assembling windows), device transfer, forward, backward, optimiser, evaluation, checkpoint and snapshot saves, plus remaining active wall time. The switch defaults off, including for old configs. Optional marks synchronise MPS/CUDA only when on; tests check calls using doubles, not real GPUs. The original tokens/s denominator excludes evaluation and saving. Pauses, startup/encoding and checkpoint restore are outside the phase chart; stop-induced final saves count.

Each logging interval covers at most ten completed steps and ends at every checkpoint, allowing resume rewind without partial aggregates. The worker writes and publishes a separate run.phases record with session, first/last step, step count, seconds per phase and active elapsed seconds, read mode, token location label, logical requested bytes and logical MB/s. Both the original machine readings and new intervals live in hardware.jsonl. GET /api/runs/{id}/hardware retains the machine-only contract; /phases serves the intervals. GPU waits and ordinary bookkeeping may contribute overhead.

Runs displays a stacked time-per-step chart using a shared scale across groups, a keyboard-operable group selector, an accessible text table with the operation each phase performs, concrete follow-up experiments and a measured bottleneck sentence. Compare loads each run's phase data independently of its losses. The aggregate divides total seconds by completed steps rather than averaging interval averages, and shares divide by measured active time. Logical bytes count both overlapping slices at the stored token width; none of these readings measures physical disk or network bytes. Small splits are loaded before timing and read from memory; a memory map may serve a cached page. External saved weights also get accurate disk/capacity labelling on Hardware.

The catalogue offers 'Local disk against the NAS' when a second location is registered. A connected second location is required to launch. Baseline and variant use the same model, seed, dataset, tokeniser, checkpoint location and timing option; only the token-file location changes. Inputs are prepared independently. New runs can select timing and storage on the ordinary Train form. Enabling timing no longer marks a model as having parts removed.

**Red.** All four initial runtime tests failed (no phase rows; no timing module; phase endpoint 404). The optional settings and experiment tests failed on absent config and catalogue entry. New web tests failed on a missing chart module and missing second-location control. A regression test demonstrated 'Measure training phases' being misreported as a removed model part before fixing the existing switch reader. The first real-phone browser run found overflows in Storage and Downloads, corrected by their owners. The benchmark test now waits for completed registration before using its keyboard controls.

**Green.** From server, .venv/bin/python -m pytest -n0 -q tests/test_phase_timing.py tests/test_docs.py tests/test_experiments.py tests/test_switches.py tests/test_kinds.py tests/test_hardware.py: 145 passed, 3 skipped in 19.09s. Slowed reader, phase sums, logical-byte denominator, stop/checkpoint intervals, no additional off-path clocks/synchronisation, identical weights/batch RNG, mocked MPS/CUDA marks, persisted worker row, optional and legacy config, and the paired real API are covered. From web, selected form, Train, Experiments, WhereTimeGoes, Hardware and CompareRuns Vitest files passed all 92 tests in 6.17s; Runs.test.tsx passed all 29 in 2.27s. pnpm typecheck passed. The e2e harness built the current UI and passed all four new Chromium tests in 13.9s, including two real 256 MB speed tests in each theme, actual paired CPU training using different token locations, active keyboard inspection and 390px/1280px layouts, plus linked input and download settings. No page errors or unrequested off-machine browser connections. Final temporary server (PID 91427) shut down; process check also confirmed its two failed predecessors had exited. Temporary screenshots: /private/tmp/modellab-task35-rendered-checked/lab-reads-measured-trainin-67e7c-at-desktop-and-phone-widths-chromium/measured-phases-{light,dark}.png. Two folders on local storage were used, not physical NAS equipment.

**Timing-owned changed files (some shared by other Task 35 builders).**

- server/modellab/kinds/base.py, server/modellab/kinds/gpt_kind.py
- server/modellab/training/{experiments,loop,routes,runs,timing}.py
- server/tests/{test_experiments,test_kinds,test_phase_timing,test_switches}.py
- web/src/api/{events,types}.ts; web/src/content/explain.ts; web/src/content/explain/training.ts
- web/src/features/runs/{CompareRuns,Hardware,RunView,Runs.test,WhereTimeGoes,WhereTimeGoes.test}.tsx; web/src/features/runs/phaseTimings.{ts,css}
- web/src/features/train/{Experiments,Experiments.test,TrainForm}.tsx; web/src/features/train/form{,.test}.ts
- docs/glossary.md; e2e/lab.spec.ts

The storage agent owns the worker callbacks, registry and placement paths. The data agent owns TokenSource.itemsize and real token-placement readers. Both integrations were exercised. No commit or staging by the timing implementer. Full gates and independent review belong to the parent.
## Dataset and download placement

A registered folder source records the location ID, relative folder and selected mode. In-place preparation opens pinned source files, checks their identity and version before and after reading, and records the resulting split hashes. An uncleaned dataset consisting entirely of linked plain text can stream the split directly from the original documents during tokenisation. Mixed inputs, cleaning and structured extraction use the prepared Parquet passages. Both choices keep derived passages and local metadata in the dataset. Copy mode also retains the raw selected files in the dataset and works after disconnecting the drive. Linked originals that change or disappear block use and appear as unavailable in the dataset catalogue and detail view. An exported dataset imports standalone passages. Machine-specific source references from its previous lab do not become active links.

The selected token location is part of the shared encode job key. For external placements, local identity, inventory and resumable progress records live in `datasets/<dataset_id>/token-locations/<location_id>/<tokeniser_id>/`. Actual token data lives under the registered location's private `tokens/<dataset_id>/<tokeniser_id>/` directory. Character encoding and the byte-pair child both use this placement. A reader checks directory and file identities before loading or mapping shards. Partial shard receipts support restarting an interrupted encode. Publication records resolve an interruption between a completed shard and its progress update. Dataset deletion checks the original external destination and removes the recorded shard versions. An unrelated file remains where it was. Deleting a tokeniser leaves the dataset’s cached tokens available for inspection, preserving the existing behaviour. Pipeline shows location, saved counts and reachability. Train preflight reads the selected location’s existing split count, reports a disconnected drive and never makes a new cache while estimating. TokenSource exposes stored bytes per ID for phase accounting.

The download location selected on Downloads applies to new transfers. Each source retains its chosen location across a dataset retry. Local records, history and queue state continue to work when a drive is disconnected. File operations use the registered directory identity, private location marker and a pinned per-download directory. A record's display path cannot authorise filesystem access. Available space and competing queued writes are checked for the relevant destination. External URL and Hub files stay on that drive after successful preparation. The local prepared dataset remains usable. The manager preserves range resumption, verification and the completed-file handoff. Records for an offline transfer retain their byte count. Reset’s existing local scope and active writer guards were retained.

The folder picker explains which files remain on the drive and which the lab prepares locally. Dataset detail and Pipeline show source placement and token placement separately. Downloads settings, lists and detail show the chosen destination and availability. Bounded widths accommodate long location names on a phone.

### Verification

Commands below were run from the repository root with disposable data. Commands listing test modules cover those modules only. The numbers from repeated subsets must not be added to their superseding runs.

| Command | Result |
|---|---|
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py --tb=short` (first red test run) | Three expected failures. The byte width property, folder placement request fields and token location argument did not exist. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k external_download --tb=short` (before implementation) | Expected 422. The Downloads settings route rejected the location field. After implementation all four placement tests then present passed. |
| `pnpm --dir web exec vitest run src/features/datasets/Sources.test.tsx src/features/downloads/DownloadsOverview.test.tsx -t 'selected registered\|chosen location' --reporter=dot` (before implementation) | Both new control tests failed. The folder location picker and offline download status were absent. The complete final web group below includes both. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k missing_token --tb=short` (before fixing missing inventory) | Expected failure. Encoding incorrectly proceeded after the inventory name disappeared. The completed regression also checks offline deletion refusal, reconnection and retaining an unrelated external file. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k writer_recovers --tb=short` (before recording the partial shard identity) | Expected failure. Restart left the interrupted temporary file. The finished regression covers an interruption before completion and a second interruption immediately after the atomic rename. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_downloads.py -k small_url_can --tb=short` (before routing small external files through Downloads) | Expected failure. The dataset finished but its small URL had no download record on the selected drive. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k preflight --tb=short` (before the preflight fix) | Expected failure. Preflight returned an unknown count for a real byte-pair encode with 16,660 training tokens. The regression now checks the recorded count, an unused second location, the local selection, a disconnected drive and an unchanged encode counter. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py server/tests/test_{encoded,shards,kinds}.py --tb=short` | **75 passed, 1 skipped in 14.26 s.** This supersedes the earlier 46 passed, 1 skipped in the placement/encoded/shards subset. Includes an actual two-step CPU run from a linked source and actual byte-pair child encoding into externally mapped shards. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_downloads.py --tb=short` | **99 passed in 18.71 s.** Local HTTP fixture. Includes a deliberately interrupted transfer resuming at its recorded byte offset, verifying its actual digest and keeping the complete file at the chosen destination. Supersedes an earlier 98-pass run before adding the small-file case. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_dataset_download_placement.py server/tests/test_dataset_builds.py server/tests/test_dataset_exports.py server/tests/test_hub.py server/tests/test_sources.py server/tests/test_large_datasets.py -m 'not slow' --tb=short` | **244 passed in 37.14 s.** Existing affected-area regressions. Separate modules from both previous rows. |
| `pnpm --dir web exec vitest run src/features/datasets/{Pipeline,Sources}.test.tsx src/features/downloads/{DownloadControls,DownloadsOverview,DownloadDetail}.test.tsx --reporter=dot` | **44 passed in 1.97 s.** Supersedes 36 passing tests from the subset without Pipeline. |
| `git diff --check` scoped to the data, download, web feature and documentation paths | Passed. |
| Shared real Chromium case in `e2e/lab.spec.ts`, “reads a folder in place and chooses a download drive at phone width” | Passed with the timing agent’s shared disposable harness. Used 390 px, real source selection and dataset creation, keyboard save, source contents check and no horizontal page overflow. An initial 461 px overflow from a long select option led to the Downloads form and grid width fix. The timing agent owns the shared browser command and combined browser count. |

The three final disjoint server invocations above cover 418 passing tests and one skip. The same tests in earlier red and green subsets are not counted again. Full branch gates and independent review belong to the parent. A physical NAS was not available. The external locations here were real temporary filesystem directories, including disconnect and path replacement tests. Nothing was staged, committed or pushed by the dataset/download implementer.

### Files

- New server logic in `server/modellab/datasets/linked.py` and `server/modellab/datasets/token_location.py`.
- Existing server logic in `server/modellab/datasets/{build_process,builds,encoded,extract,hub,pipeline,routes,shards,sources,store}.py`, `server/modellab/downloads/{records,routes,service}.py`, `server/modellab/tokenisers/encode_process.py` and `server/modellab/kinds/routes.py`.
- Server tests in `server/tests/test_data_locations.py` and `server/tests/test_downloads.py`.
- Web in `web/src/features/datasets/{DatasetDetail,DatasetList,DatasetOrigins,PipelineShards,Sources,Sources.test}.tsx`, `web/src/features/datasets/pipelineTypes.ts`, `web/src/features/downloads/{DownloadDetail,DownloadLists,DownloadPlan,DownloadSettings,DownloadsOverview.test}.tsx` and `web/src/features/downloads/downloads.css`.
- Revised user documentation in `docs/downloads-and-tasks.md`. Shared API types and browser case were integrated by the storage and timing implementers respectively.


### Fresh review and corrections

- Dataset deletion reconciles both sides of an interrupted shard publication and removes only temporary or final files matched by writer receipts. It compares the full canonical set of published shard names against its inventory, checks each recorded version and byte size, and retains the catalogue when a receipt is missing or ambiguous. A saved deletion receipt permits retry if an earlier deletion removed only some files. Dataset deletion and registration of an encode job share the dataset build lock. A tokeniser trained on a different dataset therefore cannot keep writing while its input dataset is removed. First use of an offline drive creates no empty placement record.
- External cache, estimates, Pipeline and resumable progress validate ordered split-specific names, consecutive indices, positive whole token counts, increasing text offsets, valid SHA-256 fields, exact split totals for completed data, and actual shard sizes and versions. Progress is tied to its original token width. Reopening or estimating uses the selected location. The lab leaves an incomplete or changed cache in place.
- Space checks group queued transfers by the verified filesystem holding their files, including local downloads mounted separately from metadata. Distinct registered folders on the same drive compete for the same space. Enqueue reserves the registration through the durable local record save. The static filesystem guard accepts only the scoped folder returned by the imported location registry's checked helper. Its negative regression rejects a raw path operation and a similarly named helper from another module.
- Collection queries check linked source folder identities without reopening individual documents. Opening or using a dataset still checks each linked document. Accordingly, a moved drive is visible from the list, while an individual file changed on a connected drive is identified on opening or using its dataset. Train, Experiments and new Tokeniser controls exclude datasets reported as disconnected and offer reconnection guidance. Their saved detail views, counts and previews remain readable. The dataset deletion confirmation explains removal of the dataset’s owned token and download files, including those on other drives, and retention of original source files.

| Command (repository root) | Result |
|---|---|
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k 'settles_known or inconsistent_split or reserve_room or checks_drive_once' --tb=short` | Before fixes, **10 failed**, showing lost journals/catalogues, accepted invalid shard order/count, shared-disk overbooking and deep scans during listing. All ten are in the passing final server group below. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k reserves_location_until --tb=short` | Before the lease, registration deletion returned 200 inside the download's local record save. The corrected case got 409 `location_in_use`. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k 'active_external_encode or first_token_request_offline' --tb=short` | **2 failed** before the correction (deletion returned 200 and first offline use left a local placement). **2 passed** afterwards. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k inconsistent_external_progress --tb=short` | The extended case initially accepted a mismatched byte count on deletion and an invalid dtype on resume. All six cases are in the final server group. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_downloads.py -k 'lookalike_folder_helpers or nothing_in_the_download_manager' --tb=short` | The new negative regression initially recognised another module’s helper. After restricting its namespace and receiver scope, **2 passed**. |
| `pnpm --dir web exec vitest run src/features/datasets/DatasetLifecycle.test.tsx src/features/train/Train.test.tsx --reporter=dot -t 'disconnected\|only offers ready\|requires confirmation'` | **5 failed** before correcting the controls and confirmation. Both full affected modules then passed all **44 tests**. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py server/tests/test_encoded.py server/tests/test_shards.py server/tests/test_kinds.py --tb=short` | **95 passed, 1 skipped in 15.30 s.** Supersedes earlier passing groups in these same modules. |
| `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_downloads.py server/tests/test_dataset_download_placement.py -m 'not slow' --tb=short` | **112 passed in 19.95 s.** Used the disposable HTTP fixture. These are separate modules from the 95-pass invocation. Includes the queue service and its no-follow gate. |
| `pnpm --dir web exec vitest run src/features/datasets/{DatasetLifecycle,Pipeline,Sources}.test.tsx src/features/downloads/{DownloadControls,DownloadsOverview,DownloadDetail}.test.tsx src/features/train/{Train,Experiments}.test.tsx --reporter=dot` | **104 passed in 3.28 s.** Includes both 44-test web groups already reported; do not add them again. |
| `git diff --check` scoped to server dataset/download/tokeniser files, related tests, changed web features and docs | Passed. |

The two final disjoint server invocations in this review pass cover **207 passing tests and one skip**. Earlier totals overlap. All test drives were disposable directories on the same machine. The shared-volume tests use real filesystem identities and deliberately bounded available-space readings. The focused browser case already reported was run before the further review fixes, which were checked in the component tests above. Additional modified UI files for this pass are `web/src/features/datasets/{DatasetBuild,DatasetPickerOptions,DatasetLifecycle.test}.tsx`, `web/src/features/datasets/queries.ts`, `web/src/features/train/{TrainScreen,Train.test}.tsx` and `web/src/features/tokenisers/NewTokeniserForm.tsx`. Experiments receives the same usable list from TrainScreen.


### Storage and timing review corrections

Storage recovery regressions passed 212 server tests with three hardware skips; the focused deletion, Storage and location UI checks passed 31 tests. These cover malformed catalogues, interrupted provisioning, disconnected policy roots, checkpoint verification before immediate and queued rewind, token-location-aware One step, destination-specific free-space guidance and reserved names.

The timing and data/storage UI re-review accepted the corrections. One further live timing issue was corrected: active Runs and Compare now show the latest published timed step, rather than presenting the potentially stale run-detail count as the total completed. The regression emits step 15 between intervals ending at 10 and 20 in both views. The final timing subset passed 34 tests and TypeScript checking.

The server re-review identified an additional empty placement left after first use of a read-only destination; correction is in progress. Full combined gates are still pending.

### Combined checks during the final recovery round

- `cd server && uv run pytest --basetemp /private/tmp/outpost-task35-full-pytest`: **1,730 passed, four skipped in 127.22 s**, run alone before the final three recovery corrections. These results are a baseline, not the final corrected-tree gate.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: **863 tests in 77 files passed**, TypeScript and production build passed.
- `pnpm --dir e2e test`: **12 passed in 32.1 s**. Actual local Chromium journeys covered keyboard timing-section links and focus, both storage benchmarks, the measured two-location experiment, 390 px layouts, existing sample-to-chat and reset journeys. The disposable server reported complete shutdown.
- Inspected the generated dark phone-width phase screenshot: chart, selected interval, recorded CPU device, table, explanations and next experiment are legible; no horizontal clipping. The two locations remain folders on this Mac, not a physical NAS.


### Round 2 review corrections (.19 and .20)

A first failed token placement leaves no new local catalogue entry when the external namespace or the final token directory refuses creation. The error names the unavailable output operation. A previously recorded placement whose identity receipt disappeared remains unavailable. Even if the old external directory was also moved, a new request leaves the old shards and their catalogue evidence alone.

Local queue reservations retain the device identity measured from the payload directory. When an operator links `downloads/files` to another drive, the lab records the canonical target and the measured directory identity in `downloads/.local-payload`. The configured link supplies the path; the receipt is used for comparison and capacity accounting. The reopen path never creates a missing linked target. Offline and replaced targets keep the local download record, previously received bytes and space reservations. Registered destinations on reachable drives remain available, including across a full app restart. The queue plan and individual download views show unknown local free space while that target is offline. Reset removes the local receipt and link and leaves the linked drive alone.

- `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k 'refused_first_token_placement or lost_placement_receipt or external_queue_stays' --tb=short` — five initial failures, confirming a wedged Pipeline, raw write refusal, creation of a replacement directory, and external queue failures with zero and one local transfer. Five passed after repair.
- `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py -k offline_local_payload_during_restart --tb=short` — initially returned 503. The repaired test restarts the app while the linked drive is away, starts a transfer on a healthy registered location, rejects an empty replacement and verifies the original four-byte partial after reconnecting. All six focused regressions passed in 0.42 s.
- `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_data_locations.py server/tests/test_downloads.py server/tests/test_dataset_download_placement.py --tb=short` — **147 passed in 21.64 s** using the disposable HTTP fixture. Supersedes the earlier 146/146 run before adding restart recovery.
- `server/.venv/bin/python -m pytest -q -o addopts='' server/tests/test_reset_data.py server/tests/test_data_locations.py -k reset --tb=short` — **30 passed in 0.95 s**. Includes the newly added receipt-specific reset test, which confirms the preview and reset succeeded, the receipt was removed and the original drive’s file was preserved.
- Round-2 files: `server/modellab/datasets/token_location.py`, `server/modellab/downloads/{records,safefs,service}.py`, `server/tests/test_data_locations.py` and `docs/downloads-and-tasks.md`. The guide documents the new receipt location and its role. No changes were needed in reset code. The parent owns the central report and final gates.


The ownership durability correction passed three new order/failure regressions and 77 focused server tests in 8.96 s. The independent reviewer accepted this delta: each settings write carrying the registry flushes its temporary file before replacement and its parent directory afterwards; retries reconfirm visible ownership state before external writes.

### Final corrected-tree verification

`cd server && uv run pytest --basetemp /private/tmp/outpost-task35-final-pytest`
passed **1,740 tests, with four skips, in 120.60 seconds**, running alone. Both
independent reviews are approved, including all 21 tracked review findings. The
web source has not changed since the passing 863-test/typecheck/build gate. The
final browser rerun after the download recovery changes is recorded below.

The first final browser rerun had 11 passes and one failure: the dark benchmark
case accepted the local measurement retained from the light case, then pressed
the next button during the prior mutation. This was test synchronisation, not
a failed benchmark. The fixture now waits for a fresh server-issued timestamp
on the specific folder and for the button to be enabled immediately before Enter.
The controller reviewed this narrow test-only change. Six repeated benchmark
journeys passed in 40.1 seconds (twelve real measurements); their temporary server
reported complete shutdown. The full browser suite is rerunning with this fix.

Final full Chromium rerun: **12 passed in 33.9 seconds**. Temporary server PID 97583 reported complete shutdown. No app source changed after the passing final server and web gates.
