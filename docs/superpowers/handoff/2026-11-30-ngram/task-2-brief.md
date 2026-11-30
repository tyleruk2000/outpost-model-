# Task requirements

### Task 2. Bind GPT runs and saved steps to their actual inputs

- [ ] Add `server/tests/test_input_evidence.py` and focused direct/queue/resume tests beside `test_queue.py` and `test_snapshots.py`. Prove canonical IDs `[1,256]` hash the bytes `01 00 00 00 00 01 00 00` on any source dtype/shard layout. Change same-length text, same-size shard contents or raw tokeniser bytes after queue admission. Require rejection on the appropriate check before an update, rewind, metric removal or snapshot deletion. Test unchanged inputs, interrupted restart, a changed checkpoint payload, legacy runs, and the following queue item still starting.
- [ ] Run `uv run pytest tests/test_input_evidence.py tests/test_queue.py tests/test_snapshots.py` and confirm the new cases fail. In `tokenisers/store.py`, share ready-tokeniser reading/deserialisation with `load_tokeniser` so the frozen bytes build the exact tokeniser used. In `datasets/input_evidence.py` add `token_id_sha256(chunks) -> str` and `capture_evidence(data_dir, config, tokeniser_bytes, train_ids, val_ids, *, should_stop=None) -> dict`. Use `{version:1,dataset_id,dataset_fingerprint,tokeniser_id,tokeniser_sha256,splits:{train:{text_sha256,ids_sha256,tokens},val:{text_sha256,ids_sha256,tokens}}}`. Raw tokeniser bytes have their own SHA-256. Use unsigned little-endian 32-bit ID bytes, no separators/header, with range checks; lengths are separate fields. Hash split UTF-8 from `store.iter_source(store.split_source(...))` against declared `split_text_sha256` under `using_dataset`. Hash the actual opened `TokenSource.read(start,stop)` or tensor slices in bounded chunks; validate tokeniser/reader identity across preparation. Respect linked-source checks, chosen token placement, cancellation and closing readers on failure. GPT evidence scans stream without applying the lesson's small input ceilings.
- [ ] In `training/worker.py` carry raw bytes/evidence with prepared lab inputs for GPT, record v1 evidence at admission, check fresh evidence against that record on dequeue and immediate/queued continuation. Work outside the queue lock for large scans. Under the existing claim/launch discipline verify the chosen full checkpoint's evidence before `_rewind_verified`. In `kinds/base.py` and `training/loop.py` carry frozen bytes through `TrainContext` and save them alongside evidence, run ID and selected step in both full and snapshot payloads. Recheck what is actually restored. Keep run API summaries small. An old chain with missing evidence remains legacy across a resume; do not backfill it from today's input files. Preserve non-GPT/plugin training and existing programmatic callers.
- [ ] In `kinds/gpt_kind.py` reuse GPT reconstruction from a single already-read payload for strict comparison. New verified steps rebuild the tokeniser from the saved bytes and check its digest. Legacy loading retains its current path. Provide `load_verified_gpt(store, run, step, *, expected_evidence, max_checkpoint_bytes) -> GPTAdapter` using `RunStore.open_step`, `SavedStep.for_kind()` and weights-only `training.loop.read_checkpoint`. Check file size before loading, run/step identity, equality of catalogue, payload and expected evidence, and causality from the saved config. Use the same payload for the weights and evidence; retain archive/placed-weight support and CPU evaluation. Exercise a real saved full step and snapshot, the legacy Explore loader and a cross-run swapped payload. Run focused suites plus `uv run pytest tests/test_runs_api.py tests/test_storage_runs.py` to green.


## Global constraints

- Use branch `claude/friendly-edison-ja2seg`, local tools, temporary test data and the installed environments. Preserve the owner's running lab. The controller runs repository gates, makes small explicit-path commits after green checks and records independent reviews.
- The shipped surface is the N-gram lab. Existing GPT algorithms, training charts, Explore, scripted Chat, model-kind discovery and Outpost keep their current contracts. No new packages or remote calls.
- All measured results come from the chosen artefact and inputs. Label worked arithmetic, use British spelling and sentence case, register new teaching terms, match both themes and support keyboard use at 390 px.
- Navigation and selection may read metadata. Training, continuation, evaluation, export and deletion require an explicit action. Validation IDs never enter a fitted count table.


## Controller integration notes

The run catalogue implementation is `server/modellab/training/runs.py`.
`training/worker.py` currently centralises `prepare_inputs`, `_recorded`,
`TrainInputs`, direct start and queued launch. `TrainContext` has optional fields
at the end; preserve compatibility with existing programmatic constructors.
Use the existing config/provenance conventions where possible rather than a
second run catalogue. Frozen raw tokeniser bytes belong in saved payloads and
prepared in-memory inputs, not large run-summary responses. No lesson-specific
input cap may apply to ordinary GPT training. Authorised ownership includes
minimal changes to the run catalogue if needed by the agreed evidence contract.
