# Task 28 lifecycle follow-up

This implements lab-hny.28.40–43 and the subsequently assigned saved-step issue .66. It is ready for independent review.

## Dataset deletion and publication (.40)

`using_dataset` in `datasets/store.py` counts readers by resolved data-folder path and dataset ID. Under the existing build/deletion lock it checks that the catalogue entry exists and increments the count. It then releases the lock, checks readiness and any linked originals, and lets the caller proceed. A `finally` block decrements the count, including when readiness checks, input reads, validation or publication fail. The last release removes the count.

Deletion checks live readers and active encoders under the same lock. A temporary user produces HTTP 409 `dataset_in_use` with a hint to wait. A durable tokeniser or run produces the existing named-reference refusal. If deletion wins first, acquisition returns `dataset_not_found` before a tokeniser or run can be published.

- Character and byte-pair tokeniser creation hold a reservation through reading and publication. A large character tokeniser publishes its training record before the new thread reads the split. Its durable reference then protects the dataset, and the tokeniser deletion route refuses a training tokeniser. Byte-pair training receives text already read by the parent. Reset already excludes active API requests and background tokeniser/encode/queue writers.
- Single and paired run creation reserve each distinct referenced dataset before provenance and publication. All reservations exist before the first run is written. Either run may use a tokeniser trained on a different dataset. When deletion wins before this point, the paired route removes its provisional experiment record and neither run is created.
- The build lock is released before text scanning, hashing, shard opening, worker locking, storage reservations and run-status writes. Run creation leaves the worker lock before releasing dataset reservations. Existing deletion and encode registration use build lock then job lock. Waiter cancellation releases the job lock before dropping its reservation. No new lock or reversed lock order is needed.
- Durable run references come from published local `config.json` files. Dataset and tokeniser deletion share this check. A checkpoint that cannot be measured cannot hide a readable run config. A malformed or unreadable published config gives HTTP 409 `run_references_unknown` and identifies what to inspect. A run folder without its config has no published reference. Reference lookup opens the config without blocking and checks its descriptor before parsing it.

Event-gated route tests exercise character and byte-pair publication, single and paired run creation with a foreign tokeniser, and deletion winning before run publication. A failed tokeniser read leaves the dataset deletable. Tests also cover a valid config with an inaccessible step, damaged configs at both deletion endpoints, and unpublished run folders.

## Opening encoded shards (.41)

Each `token_source` caller keeps its own dataset reservation until its own source is open or it exits. The active-job entry still protects a writer finishing after its last waiter cancels. Each caller keeps its own arrays or memory maps. External files still use the existing location, receipt and identity checks.

The regression gates one real encode with two waiters, lets the first finish, then attempts deletion while the second is opening the completed shards. Deletion returns 409 promptly. Once both receive their sources, closing the first leaves the second readable. Deletion succeeds after they finish.

## Retrying saved cleaning (.42)

Retry checks the whole ordered list before publishing a new build. A missing cleaning field means an older request predating cleaning. An explicit null, another non-list value, a non-object entry, a missing, unhashable or unknown name, an unknown option, or invalid active options cannot silently change the pipeline. The route returns HTTP 409 `dataset_not_retryable` with a cleaning-specific message. The previous failed record stays in place.

Earlier requests recorded every supported option on every step. Retry retains the options each step uses and their exact recorded step order. Tests use locally pasted text, check the new build never starts on invalid input, and replay three ordered legacy steps with an active non-default option.

## Shutdown and launch (.43)

A queued handover that fails to prepare its inputs releases its claim and checks shutdown or another active run before recording a failure. The shutdown test lets the app close with preparation paused, releases it with an error, then checks the persisted queue and starts the same run successfully on the next app startup.

A separate direct `POST /api/runs` test makes training-thread startup fail. The route returns HTTP 200 with the persisted failed run and its error, and the next valid run starts. Invalid settings are rejected before any run record exists. This direct response contract already passed before the fix.

## Regular saved-step files (.66)

Both local inventory paths omit non-regular steps and continue to list ordinary files and links to regular files. The measured inventory still counts a link's own size. Local step selection checks the target type. The built-in reader additionally opens with nonblocking flags, checks the open descriptor, and gives that same stream to Torch. A pipe in place of a selected step cannot stall the reader. All descriptors opened by this path close on failure.

Missing files, permission failures, memory exhaustion, storage I/O failures and undecodable/non-regular files retain distinct errors. Tests use real local FIFOs, a regular target replaced during open, a link to a regular checkpoint and injected operational errors. The replacement test checks the nonblocking flag before opening, verifies Torch never receives the pipe, and checks descriptor closure. Named-location and archive readers retain their existing pinned-file handling. Third-party kinds still receive their supported local path and control any later reopen of that path.

## Verification

Commands ran from `server/` with the existing Python 3.15 environment. Each command used its own private temporary data. The test groups overlap.

```sh
.venv/bin/python -m pytest -n 0 -q --tb=no --basetemp=/private/tmp/model-lifecycle-red tests/test_dataset_builds.py tests/test_shards.py tests/test_cleaning.py tests/test_queue.py -k 'deletion_during or deletion_while_the_last or invalid_saved_cleaning or reads_a_request_kept or failed_input_preparation_after_shutdown or direct_post_returns'
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-green tests/test_dataset_builds.py tests/test_shards.py tests/test_cleaning.py tests/test_queue.py -k 'deletion_during or deletion_while_the_last or invalid_saved_cleaning or reads_a_request_kept or failed_input_preparation_after_shutdown or direct_post_returns'
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-66-before tests/test_snapshots.py -k 'regular_saved or nonregular_entry or open_descriptor'
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-66-green tests/test_snapshots.py tests/test_errors.py tests/test_timeline.py
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-refs-red tests/test_dataset_builds.py -k 'cannot_be_measured or unreadable_saved_run_config'
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-refs-green tests/test_dataset_builds.py -k 'cannot_be_measured or unreadable_saved_run_config'
```

- Lifecycle regressions first yielded **13 failed, 4 passed** in 1.72 s. After the fixes **17 passed** in 2.88 s.
- All **3** initial .66 regressions failed. The saved-step, errors and Timeline modules then passed **81** in 10.31 s.
- All **3** additional durable-reference regressions originally allowed deletion. After the reference-lookup fix **3 passed** in 0.23 s.

```sh
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-fixtures tests/test_dataset_builds.py tests/test_shards.py tests/test_cleaning.py tests/test_queue.py tests/test_encoded.py tests/test_large_datasets.py tests/test_experiments.py tests/test_tokenisers_char.py tests/test_tokenisers_bpe.py
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-weights tests/test_snapshots.py tests/test_errors.py tests/test_timeline.py tests/test_storage_runs.py tests/test_archive_engine.py tests/test_locations.py tests/test_data_locations.py tests/test_reset_data.py
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/model-lifecycle-final tests/test_dataset_builds.py tests/test_storage_runs.py tests/test_snapshots.py tests/test_errors.py tests/test_locations.py tests/test_queue.py tests/test_shards.py tests/test_cleaning.py
```

These runs yielded **191 passed, 1 skipped** in 44.33 s, **208 passed** in 22.49 s, and **189 passed, 1 skipped** in 30.62 s respectively. The final run includes all subsequent reference-lookup changes. The skipped test reads Linux `/proc/self/maps`. These Mac results use local files and fixture locations. Windows file mapping and physical NAS failure behaviour were outside the check.

## Files for scoped review

- `server/modellab/datasets/{store,encoded,cleaning,builds}.py`
- `server/modellab/tokenisers/store.py`
- `server/modellab/training/{worker,runs,loop}.py`
- `server/modellab/storage.py`
- `server/tests/{test_dataset_builds,test_shards,test_cleaning,test_queue,test_snapshots}.py`
- This report. The earlier runtime report remains the boundary for prior independently reviewed work on the same files.

## Independent review, fix round 1

- **.76, malformed run references.** Before deleting either a dataset or a tokeniser, both reference fields in each published run config are checked when present. Each must be a twelve-digit hexadecimal lab ID. A malformed reference blocks deletion with `run_references_unknown`. A kind that supplies its own data can still omit both fields. The two route regressions use valid outer records with the correct run ID and put the real target ID inside an invalid list.
- **.78, failed tokeniser startup.** After publication, failure to start a character trainer, a byte-pair child, or its watcher returns the persisted failed tokeniser with `tokeniser_start_failed` and a recovery hint. A successful thread start and its registration occur under the same children lock. An unsuccessful handoff closes its queue and terminates and joins only its own started process. The tests check both sides of process startup and real watcher failure, inspect the closed queue and exited child, and delete the failed tokeniser and its dataset.
- **.79, failed encoder startup.** The encoder registers the job under the job lock once its thread starts. A failure returns HTTP error status 503 through `encoding_failed` and releases the dataset reservation. A subsequent caller starts a fresh job. The regression retries against real shards using a tokeniser from another dataset, verifies the resulting IDs, and then deletes the dataset.
- **.80, exercise composition.** The CPU dropout guard applies to a training GPT with dropout. `compute_gradients` accepts the forward callable supplied by the exercise, which computes scores and invokes the learner's loss. The existing lab exercise suite and twenty-step assembly now pass; the One step suite checks reproducibility with real concurrent GPT dropout.

The pre-edit lifecycle files, loop and tests are in `/private/tmp/modellab-task28-lifecycle-round1-0nx0i2/before.tar`. The additional byte-pair process module's pre-edit version matched HEAD and is in `bpe-process-before.tar` beside it.

From `server/`, the focused reproductions and verification used:

```sh
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/modellab-lifecycle-round1-red tests/test_dataset_builds.py tests/test_encoded.py tests/test_tokenisers_bpe.py tests/test_exercises.py -k 'malformed_reference_in or encoder_thread_launch or tokeniser_start_failure or assembly_trains or exercise_suite'
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/modellab-lifecycle-round1-green-2 tests/test_dataset_builds.py tests/test_encoded.py tests/test_tokenisers_bpe.py tests/test_exercises.py -k 'malformed_reference_in or encoder_thread_launch or tokeniser_start_failure or assembly_trains or exercise_suite'
.venv/bin/python -m pytest -n 0 -q --tb=line --basetemp=/private/tmp/modellab-lifecycle-round1-validation tests/test_one_step.py tests/test_exercises.py tests/test_dataset_builds.py tests/test_encoded.py tests/test_tokenisers_bpe.py tests/test_tokenisers_char.py tests/test_large_datasets.py tests/test_storage_runs.py tests/test_shards.py
```

Eight initial cases failed and the learner starter case passed in 4.72 s. An intermediate run caught a shadowed type name in the new tokeniser error message. After correction and an additional partial-start case, all ten focused checks passed in 4.61 s. The nine covering modules passed **188 tests with one Linux-only skip in 45.23 s**, including the existing GPT concurrency and complete exercise checks.

Round 1 changes `server/modellab/datasets/encoded.py`, `server/modellab/training/{runs,loop}.py`, `server/modellab/tokenisers/{store,bpe_process}.py`, `server/tests/{test_dataset_builds,test_encoded,test_tokenisers_bpe}.py` and this report.
