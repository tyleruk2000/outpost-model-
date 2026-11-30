# Task 2 report

## What a new GPT run records

Admission writes a small `run.config["input_evidence"]` object. Its version is the integer 1. Its other fields are `dataset_id`, `dataset_fingerprint`, `tokeniser_id`, `tokeniser_sha256` and `splits`. Both `splits.train` and `splits.val` contain `text_sha256`, `ids_sha256` and the integer `tokens`. Each digest is a lowercase SHA-256 hex string.

The text digest covers the logical UTF-8 text of the split, including separators. It must match the dataset's declared split text digest. Older plain-text datasets use the existing fingerprint rule with the measured split hashes. The tokeniser digest covers the exact bytes of its JSON file. The IDs are concatenated unsigned 32-bit little-endian integers, in order, with no header or separators. For example, 1 then 256 hashes eight bytes, `01 00 00 00 00 01 00 00`. The token count is stored separately. Run API responses include the fixed-size evidence fields. Only the prepared inputs and saved weight files hold the tokeniser bytes.

## Interfaces for the baseline and comparison

- `datasets.input_evidence.token_id_sha256(chunks) -> str` accepts one-dimensional integer chunks, including NumPy arrays, CPU or device tensors and sequences. It also accepts individual integer IDs. Negative, non-integer and greater-than-uint32 values are refused. The digest is independent of the source integer width, byte order and chunk boundaries.
- `datasets.input_evidence.capture_evidence(data_dir, config, tokeniser_bytes, train_ids, val_ids, *, should_stop=None) -> dict` measures the dataset's training and validation splits through `using_dataset`, `split_source`, `iter_source` and `split_text_sha256`. It reads at most 262,144 IDs per slice from each actual reader or tensor and checks Stop between slices and text pieces. Stop raises `datasets.encoded.EncodeStopped`. The caller owns its readers. The current tokeniser file must still match the supplied bytes when the scan finishes. The ordinary GPT path has no N-gram lesson cap.
- `tokenisers.store.read_ready_tokeniser(data_dir, tokeniser_id) -> ReadyTokeniser` gives `.id`, `.raw`, `.sha256` and the `.tokeniser` constructed from `.raw`. `tokeniser_from_bytes(raw)` decodes frozen bytes without a catalogue lookup. The ordinary `load_tokeniser` uses the same ready loader.
- Pass the returned `ReadyTokeniser` as `frozen=ready` to both calls to `datasets.encoded.token_source(..., location_id=..., frozen=...)`. Cache selection and encoding use that identity and tokeniser. Concurrent opens that need incompatible inputs for the same split are refused. Each returned `TokenSource.identity` records the selected dataset ID, tokeniser ID and digest, split, logical text digest and token location. Evidence capture verifies these fields before hashing the open IDs. Hand-built readers and tensors can still represent programmatically supplied IDs.
- `kinds.gpt_kind.load_verified_gpt(store, run, step, *, expected_evidence, max_checkpoint_bytes) -> GPTAdapter` takes a `RunStore`, its `RunInfo`, and an available integer step. It uses `open_step` and `SavedStep.for_kind()` for local, placed and archived weights. The regular-file descriptor is size-checked before weights-only CPU decoding. One payload supplies the run/step identity, evidence, frozen tokeniser, saved causal setting and model weights. It checks the evidence schema, agreement with the caller and catalogue, and the saved tokeniser digest and vocabulary size. It returns a CPU adapter in evaluation mode. The ordinary GPT loader also uses saved tokeniser bytes when a run has evidence. A legacy Explore step still uses its catalogue tokeniser.

## Queue, continuation and restart

Direct and queued admissions hash the prepared inputs outside the worker lock. A queued launch measures fresh readers against its original admission, including after app restart. On a continuation the worker also loads the chosen full checkpoint outside the lock and verifies its evidence, saved settings and required optimiser and batch state. At launch it checks the current catalogue and the identity of the selected file before rewinding metrics or removing later snapshots. The loop restores that same loaded payload and rechecks its evidence. A failed queue claim permits the following run to start. Rejected or abandoned preparation releases its shard readers.

The worker passes raw tokeniser bytes and the measured evidence through optional `TrainContext` fields. Both checkpoints and snapshots save `run_id`, `step`, `input_evidence`, `tokeniser_bytes`, `config` and `model`. Full saves also contain the existing optimiser and batch-generator state. Existing programmatic constructors still work. A direct context carrying an evidenced run without prepared evidence must demonstrate that its own tokeniser and IDs match before it can train.

An interrupted or stopped run whose catalogue lacks evidence stays legacy. Today's files cannot establish which IDs its previous updates saw. Another full save or snapshot in that chain keeps the old payload format. Strict pairing with a legacy chain gives an actionable error. Other registered model kinds continue through their ordinary worker and loader paths.

## Files

- `server/modellab/datasets/input_evidence.py`
- `server/modellab/datasets/encoded.py`
- `server/modellab/datasets/shards.py`
- `server/modellab/tokenisers/store.py`
- `server/modellab/kinds/base.py`
- `server/modellab/kinds/gpt_kind.py`
- `server/modellab/training/worker.py`
- `server/modellab/training/loop.py`
- `server/tests/test_input_evidence.py`
- `server/tests/test_queue.py`
- `server/tests/test_snapshots.py`
- `docs/superpowers/handoff/2026-11-30-ngram/task-2-report.md`

The controller approved the additional changes to `encoded.py` and `shards.py` to bind each actual reader to its encoder and placement. The existing run catalogue stores evidence in its normal config.

## Verification

All commands ran in `server/` with the installed environment, an offline uv cache, temporary fixture data and one PyTorch thread. The request tests used the in-process test client.

- Initial red command, `uv run --offline pytest -n 0 -q tests/test_input_evidence.py tests/test_queue.py tests/test_snapshots.py`. 13 failed, 65 passed. It exposed the absent digest and strict loader and the continued training/rewind with changed inputs. The text case initially tried to edit Parquet bytes as plain text. The test was corrected to change the logical text of the first row without changing its length. The initial green result was 78 passed.
- Focused red checks also caught unverified reader identities (three failures), a full checkpoint replaced after its scan (one), a scalar ID stream (one), incomplete evidence that agreed in all three records (one), a programmatic context using different inputs for an evidenced run (one), and a Boolean promoted in a mixed integer list (one).
- The final combined command and result are recorded below. Coverage includes real full and snapshot weights, unchanged verified and legacy restarts, same-size shard edits, same-length logical text edits, raw JSON changes, tokeniser replacement and restoration during encoding, cancellation, a different split/tokeniser/location, queue handover on failure, a swapped run file, saved causality, pre-decode byte limits, archived and placed weights, and existing queue/Explore/storage callers.

From `server/`, the wider run used:

```sh
uv run --offline pytest -n 0 -q tests/test_input_evidence.py tests/test_queue.py tests/test_snapshots.py tests/test_runs_api.py tests/test_storage_runs.py tests/test_encoded.py tests/test_shards.py tests/test_experiments.py tests/test_locations.py tests/test_dataset_builds.py
```

It passed 246 tests in 57.56 seconds. One test reads Linux's process memory map and was skipped on macOS. The final frozen-tree focused run also covered the mixed Boolean case and the documentation checks:

```sh
uv run --offline pytest -n 0 -q tests/test_input_evidence.py tests/test_queue.py tests/test_snapshots.py tests/test_runs_api.py tests/test_storage_runs.py tests/test_docs.py
```

All 153 tests passed in 40.99 seconds. The documentation suite separately passed all 21 tests after adding the public method's missing docstring. The tracked product and test diff passed `git diff --check`.

## Scope of the evidence

This records which logical text, tokeniser and open ID sequences the lab used. Existing shard publication uses replacement files, so an already opened reader retains its version. Direct manual in-place writes to a mapped shard during an active run fall outside that publication contract. The evidence is a consistency check. It cannot authenticate someone else's edited weights and matching metadata. Full repository gates, independent review and the commit are owned by the controller.

## Independent review follow-up, round 1

The review reproduced three failures in the first implementation. The five focused regression cases failed before the fixes and passed afterwards.

1. Continue now performs the full restore before it may rewind a GPT run. On the selected device, `training.loop.prepare_gpt_state` builds the actual model and AdamW optimiser, loads their state dictionaries and restores the CPU batch generator. Preparation isolates the CPU random draws made while constructing the model. The launch installs the same training seed and post-initialisation CPU generator state as before. Under the worker lock, the worker checks the restored step, the selected config and the selected file version before dropping history. The thread receives the restored objects and uses them for training. The decoded checkpoint dictionary can be released after preparation. Both verified and legacy continuations use this sequence. Tests damaged model weights, AdamW parameter groups and the batch RNG in three independently readable files. All three refusals preserved the interrupted status, later metrics and the later snapshot. The restart test observes exactly one restore before rewind and compares the final weights and batch RNG byte for byte with uninterrupted training.
2. A direct call to `train_gpt(ctx)` now reloads and checks the tokeniser and measures the supplied training and validation IDs every time an evidenced run is trained, including when `ctx.input_evidence` was populated by a previous call. The worker creates a new context for each launch and marks its already measured inputs for that invocation alone. Training consumes the marker on entry. The regression calls `GPTKind.train` twice on the same context, changes the training tensor between calls and verifies the refusal leaves the first checkpoint and metrics intact.
3. The GPT loader distinguishes a file whose identity or evidence is wrong from a problem with the run's shared catalogue. Timeline lists the affected step in `missing` and `unreadable` and returns the other readable frames. Strict comparison still refuses the same file. Synthetic Timeline fixtures now stamp each frame with the test run ID and intended step. A separate frame deliberately substitutes a genuine snapshot from another run and verifies both outcomes.

Round 1 changed `server/modellab/training/loop.py`, `server/modellab/training/worker.py`, `server/modellab/kinds/base.py`, `server/tests/test_snapshots.py`, `server/modellab/inspect/timeline.py`, `server/tests/test_timeline.py` and this report. This follow-up supersedes the initial report's description of restoring the decoded payload inside the training thread.

Focused red and green command, in `server/`:

```sh
uv run --offline pytest -n 0 -q tests/test_snapshots.py tests/test_timeline.py -k 'unrestorable_full_step or reused_programmatic or substituted_snapshot'
```

Before: five failed, 85 deselected. After: five passed, 85 deselected.

Final round 1 command, with one PyTorch thread and temporary test data:

```sh
uv run --offline pytest -n 0 -q tests/test_input_evidence.py tests/test_loop.py tests/test_queue.py tests/test_snapshots.py tests/test_timeline.py tests/test_runs_api.py tests/test_storage_runs.py tests/test_locations.py tests/test_one_step.py tests/test_phase_timing.py tests/test_docs.py
```

All 261 tests passed in 60.33 seconds. This includes the six Timeline regressions seen in the controller's previous full gate. The round 1 tracked changes passed `git diff --check`. The controller owns independent re-review and full gates.
