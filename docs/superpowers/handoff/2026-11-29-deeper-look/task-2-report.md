# Task 2 report: Snapshots, disk use and deleting runs

Status: DONE_WITH_CONCERNS (concerns at the end). Commit: `e6e1c2c Snapshots, disk use and deleting runs` (base 68689f5).

## What I implemented

- **Setting** `snapshot_interval` in `GPTKind` `FIELDS` (int, default 0, min 0, max 100 000), placed right after `checkpoint_interval`. Its help says a snapshot is the weights alone, about a third of a checkpoint's size, opened by Explore/Chat/timeline, and not something a run carries on from. `validate` treats a missing `snapshot_interval` as 0, the same way a missing switch is treated, so configs from before this change still validate. Glossary entry "Snapshot every (`snapshot_interval`)" added, because `test_docs` requires one for every setting.
- **Loop** (`training/loop.py`): `save_snapshot(ctx, model, step)` writes `snapshots/step_<N>.pt` holding `{"model", "step", "config"}`. `config` is the run's config plus `vocab_size`, so the switches are kept. The file is written atomically through a `.tmp` file and the loop reports `run.snapshot`. The loop saves one with a plain `elif` after the checkpoint check, so a step that saves a checkpoint (including the final step) saves no snapshot. `save_checkpoint` also unlinks a snapshot at the same step. That case happens when a run is stopped right after a snapshot step and the stop saves a checkpoint there.
- **Store** (`training/runs.py`):
  - `RunInfo` gains `snapshots`, `steps_available` (sorted union) and `disk_bytes`. All three come from one `os.scandir` walk (`_scan`) each time a run is read, and are never stored. Links inside the folder are counted as links and not followed.
  - New `snapshot_path`, `delete` and `delete_snapshots`. `_remove` unlinks a symlink and otherwise calls `shutil.rmtree`.
  - `rewind` now also unlinks snapshots after the step.
  - `clear_temporary_files` also sweeps `snapshots/*.tmp`.
  - New module function `require_full_checkpoint(run, step)` raises `needs_full_checkpoint` (409) for a snapshot step and `checkpoint_not_found` (404) for a step with neither. The worker uses it, and Task 6 (One step) can reuse it.
- **Registry** (`kinds/registry.py`): `load_adapter` accepts any step in `steps_available` and opens the checkpoint file if there is one, otherwise the snapshot. `None` means the latest of either. New `forget_adapters(run_id)` drops that run's entries from the two-entry memory. `GPTKind.load` needed no code change: it reads only `model` and `config`, which snapshots also hold (the docstring now says so). Inspect, encode, vocab, vocab-map, neighbours and chat all go through `load_adapter`, so they all accept snapshot steps.
- **Worker** (`training/worker.py`):
  - `check_can_delete(run_id)` is the one place deletion is refused (`run_in_progress`, 409, for the active run). Task 3 can extend it to queued runs there.
  - `delete` and `delete_snapshots` take the worker lock, check, forget the run's adapters, then delete.
  - `start(..., step=None)`: `_startable` now returns the resume step. A given step must be the latest full checkpoint. A snapshot step is refused with `needs_full_checkpoint`, an earlier full checkpoint with `not_latest_checkpoint` (409), and anything else with `checkpoint_not_found`. The check runs before the inputs load and again under the lock. On resume the worker also calls `forget_adapters`, because snapshots after the resume step are deleted and later saved again.
- **Routes**:
  - `POST /api/runs/{id}/continue` takes an optional body `{"step"}`. Without a body it works as before.
  - `DELETE /api/runs/{id}` returns `{"id", "deleted": true}`.
  - `DELETE /api/runs/{id}/snapshots` returns the run as it now is.
  - `POST /api/kinds/{id}/estimate {config}` returns `{"parameters", "device", "disk"}`. The config is checked with the kind's own `validate`, called with `sys.maxsize` split sizes so that only the settings are checked and no dataset is read. `vocab_size` comes from the named lab tokeniser, and is None when none is named or it is missing or not ready. `device` comes from `resolve_device(config, parameters)`. A kind without `parameter_count` or `disk_estimate` gets nulls.
- **Estimate** (`GPTKind.disk_estimate(config, vocab_size)`):
  - Per snapshot: 4·P + 340 bytes for each state-dict entry. Per full checkpoint: 12·P + 1 150 bytes per entry + 5 056 bytes (the batch generator state).
  - P is the parameter count with tied weights counted once; P and the entry count come from a model built on the "meta" device.
  - I measured the per-entry overheads once with `torch.save` on the tiny, small and medium presets, with vocabularies of 65 and 2000 tokens, tied and untied. The estimate was within 0.2% for every shape; the measurements are noted in a comment.
  - File counts come from `checkpoint_count` (ceil(steps/ci), which includes the final checkpoint) and `snapshot_count` (multiples of si, minus multiples of lcm(si, ci), minus the last step when it is a snapshot multiple but not a checkpoint multiple).
  - It returns `checkpoint_bytes` and `snapshot_bytes` (each the total for all files of that kind), `total_bytes` (their sum), and the counts `checkpoints` and `snapshots`.
- **Docs**: `docs/architecture.md` has the new folder, routes and `RunInfo` fields. The full documentation pass is Task 28's.

## Tests

New `server/tests/test_snapshots.py` (27 tests):
- Snapshots are saved at their interval and never at a checkpoint step. A snapshot is under 40% of a checkpoint (measured ratio 0.333). A snapshot holds exactly `{model, step, config}`, and its config carries `snapshot_interval` and `vocab_size`.
- A run without the setting saves none, and no folder.
- The settings field and its validation.
- Snapshot `.tmp` files are swept at start.
- `load_adapter` from a snapshot step, with the weights equal to the file's. `step=None` gives the latest of either.
- The inspect and vocab-map routes accept a snapshot step.
- Continue from a snapshot step is refused (409 `needs_full_checkpoint`). An earlier checkpoint gets `not_latest_checkpoint`, an unknown step gets 404, and the run stays stopped.
- `rewind` drops snapshots after the resume step.
- `disk_bytes` equals an independent `os.walk` sum of the folder.
- The file counts match a brute-force simulation of the loop (6 cases).
- The estimate is within 10% of a tiny run's real checkpoint and snapshot files.
- The `POST` estimate: its values, `bad_config`, `kind_not_found`, nulls without a tokeniser, and nulls for a kind that cannot estimate.
- Delete removes the folder and the adapter memory, a later `GET` is 404, other runs are untouched, and deleting again is 404.
- Ids that are unknown or malformed (including an encoded `..`) are 404.
- A run folder that is a symlink is unlinked, and its target and the target's files survive.
- Deleting snapshots keeps the checkpoints, lowers `disk_bytes` and clears the adapters. Deleting them again is fine.

In `test_runs_api.py`: `test_the_active_run_and_its_snapshots_cannot_be_deleted` checks that both DELETEs get 409 `run_in_progress` while a run is paused mid-training. After the stop, only the checkpoint is kept at the stop step, and the run can then be deleted. I ran it three times and it passed each time.

`conftest.TINY_RUN_CONFIG` gains `"snapshot_interval": 0`, because the settings test requires the config keys to match the fields.

## TDD evidence

RED: `cd server && uv run pytest tests/test_snapshots.py tests/test_runs_api.py::test_the_active_run_and_its_snapshots_cannot_be_deleted -q`
→ `28 failed in 7.20s`. The causes were as expected for features that did not exist yet:
- `AttributeError: 'RunStore' object has no attribute 'snapshot_path'` and `'RunInfo' object has no attribute 'snapshots'`
- `KeyError: 'snapshot_interval'`, `KeyError: 'disk_bytes'`
- `ImportError: cannot import name 'checkpoint_count'`
- The DELETE and estimate routes answered `404 not_found` (no such route).
- `continue` with a snapshot step answered 200 instead of 409.

The run also showed one bug in a test (`make() got multiple values for keyword argument 'steps'`), which I fixed.

GREEN: the same command gave `27 passed` plus 1 more. The one remaining failure was a test-side issue: the HTTP client normalised `..` in the URL, so I switched that case to `%2e%2e`. Then:
`cd server && uv run pytest -q` → `381 passed in 69.64s (0:01:09)`, no warnings.

Lint: `ruff check` on the changed files shows only findings that were there before (RUF012 on `GPTKind` class lists; import order in `test_runs_api.py`). I fixed the import order in the new test with `ruff --fix`.

## Files changed

- `server/modellab/training/{loop,runs,worker,routes}.py`
- `server/modellab/kinds/{registry,gpt_kind,routes}.py` (`kinds/routes.py` holds the new estimate route; the brief's file list did not name it, but it is where kind routes live)
- `server/tests/{test_snapshots.py (new), test_runs_api.py, conftest.py}`
- `docs/glossary.md`, `docs/architecture.md`

## Self-review findings (fixed before committing)

- A stop just after a snapshot step left a snapshot and a checkpoint at the same step. `save_checkpoint` now removes the duplicate snapshot, and the API test covers it.
- `worker.delete` first called `store.get`, which would refuse a damaged run (`run_unreadable`). That error's own hint says to delete the folder, so delete now validates the id and `config.json` the way `_run_dir` does, without parsing the files.
- On resume, models loaded from snapshots that are then deleted and saved again could have been served from memory. `forget_adapters` is now called on resume.

## Concerns

1. **Continue with a step.** The brief says continuing from a snapshot step is refused, but continue took no step before. I added an optional `{"step"}` body. To avoid deleting later full checkpoints without a confirmation, an earlier full checkpoint is refused with a new code, `not_latest_checkpoint` (409), instead of rewinding to it. If the plan wants "carry on from any full checkpoint", `rewind` would also have to delete the later checkpoints.
2. **Estimate shape.** I read `checkpoint_bytes` and `snapshot_bytes` as the totals for each kind of file (so total = checkpoint + snapshot), and I added two extra keys, `checkpoints` and `snapshots` (file counts), so the web can say "2 checkpoints, 20 snapshots". The total covers the model files only; metrics are not counted (about 420 kB for a 600-step Small run).
3. **Estimate validation.** The estimate calls the kind's `validate` with `sys.maxsize` split sizes, so it never reports `dataset_too_small`; that is still found when the run starts. A missing or not-ready tokeniser gives nulls rather than an error.
4. **Not updated here, left to the web tasks (14/15):** the web `GROUPS` list in `web/src/features/train/TrainForm.tsx` does not name `snapshot_interval` yet, so the form shows it under "Other settings". The web `RunInfo` type does not have the new fields yet.
