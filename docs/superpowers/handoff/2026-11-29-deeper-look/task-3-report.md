# Task 3 report: run queue and experiments

## What I implemented

**Queue (`training/worker.py`, `runs.py`, `routes.py`, `app.py`)**
- `POST /api/runs` while a run is active, or while others wait, stores the run as `queued`
  and publishes `run.status` `queued`. `QUEUE_LIMIT = 10` queued runs; one more is
  `queue_full` (409). I read "the eleventh is queue_full" as the eleventh *queued* run, so
  one active plus ten queued is allowed and the next is refused. A run that starts at once
  takes no place in the queue.
- The queue is the stored runs with status `queued`, ordered by `created_at` then id
  (`RunStore.queue()`). `created_at` is now written to the microsecond and always rises
  within a process, so two runs made in the same second (an experiment's pair) keep their
  order. Seconds-only times from older runs still sort correctly.
- `TrainingWorker.create_runs([NewRun…])` replaces `create_and_start`. Under `_changed` it
  checks for room for all the runs, creates them in order, starts the first if nothing is
  active and nothing waits, and queues the rest. Two POSTs at the same moment make one
  running run and one queued run, never two running and never a stray failed one.
  `check_idle` is gone and `check_queue_room(joining)` replaces it.
- `_start_next()` (with the lock held) runs when any run ends (finished, stopped or failed,
  in `_train`'s end block), when a run is queued while nothing is active, and at start-up
  (`start_queued`, called from the lifespan). For each queued run in order it loads the
  inputs, validates and picks the device. A run that fails any of these is marked `failed`
  with its error, and the worker moves to the next. Before starting a run it rewinds it to
  its latest checkpoint, or to 0 if it has none, and forgets its adapters, as `start` with
  `resume` does. So a run carried on while another trained resumes from its checkpoint, and
  a fresh run is unaffected. Its inputs load with the lock held. That is simple and
  race-free, but a pause or stop request waits for the load (noted below).
- Continue on a stopped, failed or interrupted run while another is active queues it; it
  is checked as before (resumable status, latest checkpoint). Pausing starts nothing.
  `stop` on a queued run sets it to `stopped` at once and announces it. Shutdown sets
  `_closing`, so the run it stops does not start the next one, and queued runs stay queued.
- `mark_interrupted_runs` no longer touches queued runs. At start-up the first queued run
  starts once the app is up.
- `check_can_delete` also refuses a queued run with `run_queued`: "…waiting in the queue to
  train; take it out of the queue before deleting it." The hint is "Stop it to take it out
  of the queue, then delete it." A run whose files cannot be read can still be deleted.
- `RunInfo` gained `experiment` (from config.json) and `queue_position` (1-based, `None`
  unless queued). `GET /api/runs` numbers positions from the listing itself.
  `GET /api/runs/{id}` works its position out from `queue()`.

**Experiments (`training/experiments.py`, routes in `training/routes.py`)**
- `CATALOGUE`: 15 entries. Eight cover the switches (`no_position`, `no_causal_mask`,
  `no_residual`, `no_layer_norm`, `no_mlp`, `no_weight_tying`, `no_warmup` →
  `warmup_steps: 0`, `no_grad_clip` → `grad_clip: 0.0`). Seven are classics:
  `learning_rate_too_high` (0.05), `learning_rate_too_low` (1e-4), `one_head_or_four`,
  `wide_or_deep` (1×128 against 8×48, similar sizes), `tiny_context` (block 8),
  `characters_or_byte_pairs` (`needs: ["variant_tokeniser"]`) and `overfitting` (1500
  steps, dropout 0 against 0.2; asks for a small dataset in its text).
  - No-residual uses `n_layer: 6` in both runs, and the entry says why.
  - No-layer-norm and no-warm-up use twice Tiny's learning rate in both runs, and say so.
  - The character-against-byte-pair entry says to compare samples, not the loss numbers.
  - Every entry has `look_for`, `why`, `where` and `needs`, with `measured: None`. The
    wording is provisional and modest, for Task 13 to rewrite.
- `build_configs`: the kind's defaults → the Tiny preset (with its learning rate) → the
  entry's `base` or `variant` → the request's `overrides`, then the request's
  `dataset_id`/`tokeniser_id`. The variant uses `variant_tokeniser_id` when the entry needs
  it. An override naming an unknown setting, `dataset_id` or `tokeniser_id` is
  `bad_config`.
- `ExperimentStore`: `data/experiments/<id>.json` holds `id`, `catalogue_id`, `title`,
  `created_at`, `run_ids` and copies of `question`, `look_for`, `why` and `where`.
- The routes:
  - `GET /api/experiments/catalogue`.
  - `POST /api/experiments`: checks the queue has room for 2, builds and validates both
    configs (`check_can_train` each) before creating either, then `create_runs` with tags
    `{"id","name": title,"role": "baseline"|"variant"}`. It returns the record plus `runs`.
    Errors: `experiment_not_in_catalogue` (404), `variant_tokeniser_needed` (400),
    `queue_full`.
  - `GET /api/experiments` (newest first).
  - `GET /api/experiments/{id}`: the record plus the runs that still exist; unknown ids
    give `experiment_not_found`.
- `GET /api/runs/{id}/losses` reads metrics once and returns `steps` `{step, loss}` and
  `evals` `{step, train_loss, val_loss, sample}`. `tokens_per_step` is batch_size ×
  block_size, or `None` for a kind without them.

**Task 2 review fixes**
- `load_adapter`: a `FileNotFoundError` from `kind.load` becomes `checkpoint_not_found`
  (404).
- `RunStore.get(run_id, measure=False)` lists only `checkpoints/` and `snapshots/`, with no
  walk and no stat, and sets `disk_bytes` to `None`. It is used by `load_adapter`, the
  worker's internal reads, `rewind` and `check_can_delete`. The routes still measure.
- Deleting a run renames the folder to `runs/.deleting-<id>-<rand>` first, then removes it.
  Any `OSError` becomes `delete_failed` (500), naming the file and the run. Snapshot
  deletes map `OSError` to `delete_failed` too, but do not use the staging rename
  (corrected in fix round 1). `clear_temporary_files` at start-up removes staging folders left
  behind.
- Found while testing: `_scan` (the disk measure) raised `run_unreadable` (500) when a
  training run renamed a `.tmp` checkpoint between the folder listing and the `stat`. This
  made `GET /api/runs/{id}` flaky during training. A file or folder that disappears
  mid-walk is now skipped. There is a test for it, and it failed before the fix.

**Docs:** `docs/architecture.md` now covers the routes table, the run fields, the data
layout, the `run.status` row and the "one run at a time, and a queue" rationale.

## Tests
- New `tests/test_queue.py`, 14 tests, using a gated dummy kind (no GPT, fast):
  - A second run is queued and starts when the first finishes; the `run.status` event
    order is checked.
  - Stopping the active run with three queued starts the next in order, and the positions
    renumber.
  - A failed run also starts the next.
  - A queued run can be removed by stop, never trains, and the event is published.
  - Pausing starts nothing.
  - A queued run cannot be deleted.
  - The queue fills at 10 and the next is `queue_full`.
  - A queued run made invalid by validation fails and the next starts.
  - A queued GPT run whose dataset folder was removed fails with `dataset_not_found`.
  - Continue while another run is active queues the run and later resumes it from its
    checkpoint (resume_step 1).
  - Two simultaneous POSTs give one running and one queued run.
  - There is never more than one active run.
  - The queue survives a restart: shutdown leaves the queued runs queued, and the next
    `create_app` starts the first.
  - A queued run of an unknown kind fails at start-up.
- New `tests/test_experiments.py`, 13 tests:
  - The catalogue covers every switch, warm-up, clipping and the 7 classics, and every
    entry has non-empty wording.
  - Every entry builds two configs the GPT validates on the sample.
  - The config layering order is right.
  - An experiment creates two tagged runs (baseline running, variant queued at position 1)
    that both finish, and the record file, list and get are correct.
  - An invalid variant creates nothing.
  - Unknown entries, settings and experiment ids are refused.
  - The character-against-byte-pair experiment needs a second tokeniser.
  - An experiment needs room in the queue for both runs.
  - `/losses` is light (no `layers`), its `tokens_per_step` is right, and an unknown run
    is a 404.
  - A plain run has no tag.
  - Requests without their ids are refused.
- Added to `tests/test_snapshots.py`:
  - A failed delete leaves nothing listed, says what it could not remove, and the next
    start clears the staging folder.
  - `measure=False` skips the walk (`_scan` patched to fail) and `load_adapter` still
    works.
  - A file that disappears mid-measure is not counted.
  - A checkpoint removed during `kind.load` (`kind.load` monkeypatched) gives
    `checkpoint_not_found`.
  - Continuing a run (after a rewind) clears its adapters from memory.
- Updated tests:
  - `test_runs_api`: the second-POST test now expects a queued run, and continue while
    another is active also queues. The race test expects 200/200 (one running, one
    queued). The other-run controls test marks its store-made run finished. The start-up
    sweep test now says queued stays queued and running/paused become interrupted.
  - Helpers that make runs with `RunStore.create` and train them by hand now set a status,
    because a new run is `queued` and would otherwise sit in the queue: `test_kinds.
    trained_run` → finished, and one each in `test_runs` and `test_snapshots`.

## TDD evidence
- RED: `uv run pytest tests/test_queue.py tests/test_experiments.py -x -q` failed at
  collection: `ImportError: cannot import name 'QUEUE_LIMIT'`. Neither the queue nor
  `training/experiments.py` existed. With only `QUEUE_LIMIT` added, `uv run pytest
  tests/test_queue.py -q` gave `14 failed in 30.87s`: timeouts waiting for `running`
  (nothing started queued runs), and `KeyError: 'id'`/`'status'` because a second POST got
  `run_in_progress` 409s. That is the failure expected before the queue existed.
- RED (mid-measure race): with the old `_scan` restored, the new test failed with
  `LabError: Run …'s files cannot be read (FileNotFoundError)`.
- GREEN: `uv run pytest tests/test_queue.py tests/test_experiments.py -q` gave `27 passed`.
  The full suite, `cd server && uv run pytest -q`, gave `421 passed in 83.72s`.

## Files changed
- `server/modellab/training/{worker,runs,routes}.py`, `server/modellab/training/
  experiments.py` (new), `server/modellab/app.py`, `server/modellab/kinds/registry.py`
- `server/tests/test_queue.py` (new), `server/tests/test_experiments.py` (new),
  `server/tests/{test_runs_api,test_snapshots,test_kinds,test_runs}.py`
- `docs/architecture.md`

## Self-review and concerns
- A queued run's inputs load under the worker lock when its turn comes, so pause, stop or
  POST requests wait for that load (a moment for the sample; longer for a very large
  dataset). This was chosen for race safety, and the docstring says so.
- The web still knows `run_in_progress` (TrainForm invalidates runs on it). It is now only
  raised for deleting the active run; the web's Start flow should learn `queued` and
  `queue_full` (Tasks 14/15).
- `RunInfo.disk_bytes` is now `int | None`. Routes always measure, so the web never sees
  `None`.
- Queue order is by `created_at`. A stopped run that is carried on keeps its original
  creation time, so it goes ahead of newer queued runs. This follows the given ordering
  rule.
- The catalogue's settings are educated guesses, not calibrated (Task 13).
- Ruff is not a project gate. My new files pass the import-sort check. Two blind
  `except Exception` blocks in `_start_next` are deliberate: one bad queued run must not
  stop the queue.


## Fix round 1 (commit 2dedf7b)

### What changed

**Important 1: the hand-over loads inputs without the lock** (`training/worker.py`, `app.py`)
- New `_starting` run id. `_busy()` counts it, so nothing else can start in that window.
- `_claim_next()` takes the first queued run under the lock. `_hand_over()` then releases
  the lock, loads inputs, validates and picks the device. It takes the lock again and
  checks that `_closing` is still unset and the run is still `queued` before
  rewind → forget adapters → `_launch`.
  - A run stopped meanwhile is skipped, and the next queued run is tried.
  - A run whose inputs fail is marked failed only if it is still queued.
- `stop` on the run being prepared marks it `stopped` at once. Delete of that run is
  refused as `run_queued`.
- How the hand-over runs:
  - `_hand_over_safely()` logs anything raised outside the per-run handling and tries
    once more.
  - The training thread calls it after `_train` releases the lock.
  - Requests (`start` that queues, `create_runs`) and start-up (`start_queued`, now
    called without awaiting in the lifespan) run it on a background thread through
    `_hand_over_in_background()`.
  - So no request and no lab start waits for an encoding.
- `create_runs` no longer raises when the first run fails to launch. It logs, returns
  that run marked failed, and hands over, so the second run is not stranded.
  `start()` still raises, as before, but hands over first.

**Important 2: test races** (`tests/test_queue.py`)
- `GateKind.gates` was a defaultdict and could race. It is now `gate(run_id)`, which
  creates and fetches under the kind's lock, plus `open` and `open_all`. `started()`
  reads under the lock.
- Reads that ran too early now wait for the condition itself:
  - the event order waits until the final `run.status` event is present;
  - `wait_for(lambda: gate.started() == …)` for the next run's thread;
  - `wait_for(lambda: gate.starts[-1:] == …)` for the resume step.

**Rulings applied**
- First-in-first-out queue: `status.json` gains `queued_at`, stamped by `create` and by
  every `set_status(..., "queued")`.
  - `queue()` orders by (`queued_at` or, for old runs, `created_at`, then id).
  - `list()` takes its positions from `queue()`.
  - `created_at` is unchanged.
- Overrides on `POST /api/experiments` may not set a key that the entry's `base` or
  `variant` sets. Such a request gets `bad_config`: "The experiment … sets X itself: it is
  part of what the experiment compares." This also covers keys both runs share (for
  example `n_layer` 6 in no-residual), as the ruling says.

**Also in this round**
- Test that every `base`/`variant` key is a settings field name.
- `RunStore.get`: a `FileNotFoundError` with the folder gone (a delete's move-aside
  mid-read) is now `run_not_found` 404. `_list_steps` treats a `snapshots/` folder that
  vanishes during `iterdir()` as none.
- The experiment record is written first, naming run ids picked beforehand
  (`RunStore.new_id`; `create` and `NewRun` take `run_id`). It is removed if
  `create_runs` refuses (for example `queue_full`). No run ever carries an unknown tag,
  and a launch failure leaves the record and both runs; there is a test.
- An experiment whose two runs use the same tokeniser encodes the text once:
  `check_can_train(..., inputs=)` reuses it. Inputs for queued runs are not kept; only the
  run launched at once uses its inputs.
- Stopping a queued run keeps its error: a continued failed run keeps its error while
  queued and when stopped.
- Report corrected about snapshot deletes (see above).

### New tests
- `test_queue.py`:
  - `test_requests_carry_on_while_the_next_runs_inputs_load`: while the slow run's inputs
    are held, `GET /api/runs`, a new POST (queued) and a pause each answer within 2 s.
    Stopping the run being prepared answers within 2 s too, then the next queued run
    starts and the stopped one never trained.
  - `test_stopping_the_active_run_is_prompt_while_a_hand_over_waits`
  - `test_start_up_does_not_wait_for_a_queued_runs_inputs`
  - `test_the_queue_is_first_in_first_out_by_when_a_run_joined_it`
  - `test_stopping_a_continued_failed_run_in_the_queue_keeps_its_error`
  - "Never more than one active" is still asserted (`most_at_once == 1`) in these tests
    and in the existing ones.
- `test_experiments.py`:
  - `test_every_change_an_entry_makes_is_a_real_setting`
  - `test_the_request_cannot_change_what_the_experiment_sets`
  - `test_both_runs_on_one_tokeniser_encode_the_text_once`
  - `test_an_experiment_whose_first_run_cannot_launch_is_still_recorded`
- `test_snapshots.py`:
  - `test_a_run_deleted_while_it_is_read_is_not_found`
  - `test_snapshots_removed_while_they_are_listed_are_none`

### Evidence
- RED for Important 1: with the previous `worker.py` and `app.py` restored, `uv run
  pytest tests/test_queue.py -k "carry_on_while or prompt_while or does_not_wait"` failed
  all three tests. Each request waited for the 30 s hold: `AssertionError: the request
  waited for the inputs to load` (two of them), and start-up took over 30 s
  (`assert (…94.63 - …64.62) < 5`).
- Flake check: `for i in $(seq 1 20); do uv run pytest tests/test_queue.py
  tests/test_experiments.py tests/test_runs_api.py tests/test_snapshots.py -q -p
  no:randomly; done`. Result: 20 of 20 runs gave `96 passed` in 32–35 s each; `fails=0`.
- Full suite: `cd server && uv run pytest -q` gave `475 passed in 89.48s`. The suite has
  grown since round 0, partly from the other commit (f5b4058).

### Concerns
- The hand-over thread is a daemon and is not joined at shutdown. If the lab closes
  while it is loading, it notices `_closing` after the load and starts nothing. Shutdown
  still joins only the training thread, up to its limit.
- Refusing overrides of every key an entry sets means the overfitting experiment (which
  sets `steps` 1500) cannot have its length changed from the request. This follows the
  ruling as written.
