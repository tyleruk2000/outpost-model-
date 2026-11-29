# Task 9 report: Neurons

Commit: `81903a1` "Neurons: what one MLP neuron responds to" (BASE 9f73620), branch
`claude/friendly-edison-ja2seg`, not pushed.

## What I implemented

**`server/modellab/inspect/neurons.py`** (new)
- `sample_windows(ids, block_size, cap, seed)`: the training split cut into windows that do
  not overlap, `cap` of them drawn with a fixed seed (`SEED = 0`), put back in reading
  order; all of them if fewer; a text shorter than the context is one window.
- `scan(adapter, windows, top=12, batch=8, on_batch, should_stop)`: a streaming top-k. Per
  batch: activations (B, L, T, M); each window offers one candidate per neuron (its peak),
  so there is at most one example per window per neuron; a `topk` over kept plus offered.
  Rows (each neuron's activation across the window, float16) live in a fixed pool of K
  places per neuron, and only rows that come in are written (my first version re-gathered
  the whole (K, L, M, T) block each batch, and that took longer than the forward pass).
  `fires` counts activation > 0. Stops between batches (`BuildStopped`).
- Build machinery: one build at a time for the whole process (`_current` under a lock),
  on a daemon thread; `neurons.progress` events after every batch (`{run_id, step, done,
  total}`), then `neurons.ready` or `neurons.failed` (with `error`); a pause of 5 ms
  between batches. Before each batch it checks the step still exists, so deleting the run,
  its snapshots or carrying it on stops the build (`checkpoint_not_found`, kept for the
  status to show). Written to `runs/<id>/neurons/step_<N>.pt` via `.step_<N>.pt.tmp` and
  `os.replace`; the folder is made without `parents`, so a deleted run is never made again.
  Header: `{step, windows, tokens, seed, built_at, version, block_size, top}`. File body:
  `window_ids` (W, T) once, and per neuron `values`, `window`, `position` (L, M, 12),
  `rows` (L, M, 12, T) float16, `fires` (L, M). Read with `mmap=True`. An index with
  another `INDEX_VERSION` (or unreadable) counts as not built.
- `status`: `{"state": "none"|"building"|"ready", "done", "total", "windows", "error"}`
  (`windows` says how many the index reads; `error` is the last failure of that step).
- `build`: idempotent (ready: returned without building; the build in progress: its
  status); another build running: `LabError("neurons_building", …, 409)` naming the run and
  step. Checks before loading the model: `training_text_missing` (409) when the run's
  dataset or tokeniser is gone (or it trained on no lab dataset); then
  `require_ability(…, "neurons")` (`ability_unavailable` for `use_mlp` off).
- `neuron`: `{layer, neuron, step, firing_rate, windows, examples: [{tokens, position,
  activation, activations}], raises, lowers, effect_note}`. `raises`/`lowers`: 10 each,
  `{"id", "text", "logit"}`, `logit` = the change in that token's score per unit of
  activation: column n of `proj.weight`, mean taken away (the final norm does that, and it
  is linear), times the final norm's weight, through the unembedding; the norm's division
  by the spread held at 1 (said in the docstring and in `effect_note`).
- `active`: the 20 most active neurons of a layer at a position, each with its activation
  and the firing rate from the index (None and `built: false` without one).
- Refusals: `bad_neuron` for a layer or neuron out of range (negative too);
  `neurons_not_built` (404) with a hint to build it; `checkpoint_not_found` for a step the
  run does not have; `empty_prompt`/`bad_position`/`bad_token` via `resolve_prompt`.
- Docstring explains "> 0": GELU(x) = x·Φ(x) is positive exactly when its input is, and
  slightly negative (≥ −0.17) for every negative input, so "> 0" is "its input is positive"
  with no threshold of our own; a neuron not firing still adds a small negative multiple of
  its output weights.

**Routes** (`inspect/routes.py`): `POST /api/runs/{id}/neurons/build {step}`,
`GET /api/runs/{id}/neurons/status?step=`, `GET /api/runs/{id}/neurons?step=&layer=&neuron=`,
`POST /api/runs/{id}/neurons/active {step, text | ids, position, layer}`.

**`app.py`**: shutdown calls `neurons.stop_building(data_dir)` (sets the stop flag, joins
up to 2 s). At start-up nothing is building (state is in memory) and leftover temporary
files are removed by `RunStore.clear_temporary_files`, which now also globs `neurons/*.tmp`.

**Adapter** (`kinds/base.py`, `kinds/gpt_kind.py`): `ComponentAdapter.neuron_readout(layer)`
→ `{output_weights (C, 4C), norm_weight (C,), mean_removed, unembedding (V, C)}`, now in
`_ABILITY_NEEDS["neurons"]`; optional `mlp_activations_batch(batch (B, T)) → (B, L, T, 4C)`
(documented on `BatchingAdapter`; `mlp_activations` now calls it with a batch of one;
`scan` falls back to one window at a time without it). The protocol needed one method
for the output weights: nothing in it exposed them.

**Runs** (`training/runs.py`): `neurons_path`, `drop_stale_neuron_indexes(run_id)` (deletes
the index of every step no longer in `steps_available`), called at the end of `rewind`
and `delete_snapshots` (where snapshots are dropped; the registry's forget hook runs before
the snapshots are deleted, so it could not see which steps went). A deleted run takes its
index with its folder. `disk_bytes` counts it already (`_scan` walks the whole folder).

**Task 7 notes**
- `ArchInfo.has_mlp` (GPT: `config.use_mlp`); `service.switch_off` and
  `attribution._parts_at` read it.
- `switch_off`'s docstring and echo: new `note` per mode (`MODE_NOTES`); the mean one says a
  block switched off keeps its attention bias (its average is itself), so it adds the
  block's average output, not nothing.
- `/api/generate`: an ablation that switches nothing off is no ablation (`ablated: false`,
  and it writes with the cache as usual).
- Tests: generation with an ablation plus `forced`, by `ids` and by `text`; `head: -1`
  refused (inspect and generate); the empty ablation; the notes; `has_mlp`.
- Docs: `adding-a-model-kind.md` (has_mlp, neuron_readout, mlp_activations_batch),
  `architecture.md` (the data folder's `neurons/`, the index paragraph).

## Decisions beyond the brief (please check)

1. **Window length capped at 256 tokens** (`PASSAGE_TOKENS`), and a **window cap for big
   models**: `window_cap = clamp(WORK_BUDGET // (window_length × parameters), 100, 2000)`,
   `WORK_BUDGET = 2,000 × 256 × 9,000,000` parameter-tokens (a little more than Medium with
   the largest vocabulary, 8.4 M). Every preset and Medium with any vocabulary gets 2,000.
   The settings allow up to 12 layers × 1,024 wide × context 1,024 (~160 M parameters),
   which gets ~110 windows. The length cap keeps the index bounded (it grows with
   L × M × 12 × T: for that model still ~300 MB, against a ~1.9 GB checkpoint). This
   departs from "windows of block_size tokens" only for contexts over 256.
2. Each window's token ids are stored once (`window_ids`); examples refer to their window.
   Same information as storing them per example, about 12× smaller.
3. Rows are stored float16 (Medium index 46 MB; float32 would be ~90 MB). The peak
   `activation` is float32; `activations` agree with a fresh forward pass to ~1e-3.
4. Status has two extra fields, `windows` and `error`; `raises`/`lowers` use `logit` as the
   field name (Candidate-like), with `effect_note`. Extra events `neurons.ready` /
   `neurons.failed`.
5. "Building twice is idempotent": a ready index is not rebuilt (there is no `force`); a
   stale version reads as `none` and is rebuilt by the next build request.

## Measurements (this container: 4 CPUs, 2 PyTorch threads)

Medium shape (6 × 1,152 neurons, context 256), random weights, 2,000 windows, batch 8:
- vocabulary 65: **60.1 s**; vocabulary 4,096: **66.7 s**. Index **46.2 MB**.
- Per batch: forward with hooks 0.21 s; merge 0.08 s (was 0.28 s before the slot pool and
  an int32 count along T; summing a bool over two dims was ~0.1 s on its own).
- Responsiveness: a 256-token Medium forward with attention and residuals took 25–34 ms
  alone and 47–68 ms while a Medium build ran.
Under two minutes, so Medium keeps 2,000; the rule above only lowers bigger models.

## Tests

`server/tests/test_neurons.py` (25 tests, ~10 s alone; builds capped at 120 windows on Tiny
runs): streaming top-k and firing counts against a brute-force count; fewer windows than
examples; seeded disjoint sampling; stopping between batches; ready with progress events;
each example equals a fresh forward pass; sorted, distinct, from the training text;
`raises[0]`/`lowers[0]` against the weights computed independently; build twice (file not
rewritten); disk_bytes counts the index and the header has its fields; bad layer/neuron;
not built (status and 404); one build at a time (409 naming run and step; same request
returns its status); shutdown stops a build in under 2 s and writes nothing; temp files
cleared at start; another version reads as not built; deleting the run; deleting snapshots
and rewinding drop stale indexes; no MLP; dataset gone; unknown step; active neurons with
and without an index; the window-cap rule. Plus 5 new tests in `test_attribution.py` and
`has_mlp` in `test_kinds.py`'s describe check.

### TDD evidence

RED (`uv run pytest tests/test_neurons.py tests/test_attribution.py tests/test_kinds.py -q`
before implementing):
```
ERROR tests/test_neurons.py
E   ImportError: cannot import name 'neurons' from 'modellab.inspect'
FAILED tests/test_attribution.py::test_generation_with_nothing_switched_off_is_not_ablated
FAILED tests/test_attribution.py::test_the_echo_says_a_mean_mode_block_keeps_its_average_output
FAILED tests/test_attribution.py::test_a_model_says_whether_it_has_mlps - Key...
FAILED tests/test_kinds.py::test_describe_embedding_table_and_generate - Asse...
4 failed, 55 passed
```
Expected: the module did not exist, the echo had no note, `ablated` was true for an empty
ablation, and describe had no `has_mlp`. The two other new attribution tests (ablation +
forced + ids; `head: -1`) passed at once: they cover behaviour that already worked, as the
Task 7 review asked for tests, not fixes. The window-cap test was written after the
measurement, red first (`assert 120 == 100` exposed my wrong docstring figure, corrected).

GREEN:
```
cd server && uv run pytest tests/test_neurons.py -q          → 25 passed in 12.36s (including the rule test)
cd server && uv run pytest -q                                → 651 passed in 95.19s
```
(Full suite was 98.6 s before; 106 s and 95 s on two runs here.)

## Files changed

- new: `server/modellab/inspect/neurons.py`, `server/tests/test_neurons.py`
- `server/modellab/inspect/routes.py`, `server/modellab/app.py`
- `server/modellab/kinds/base.py`, `server/modellab/kinds/gpt_kind.py`
- `server/modellab/training/runs.py`
- `server/modellab/inspect/service.py`, `server/modellab/inspect/attribution.py`,
  `server/modellab/chat/routes.py`
- `server/tests/test_attribution.py`, `server/tests/test_kinds.py`
- `docs/adding-a-model-kind.md`, `docs/architecture.md`

## Self-review findings (fixed)

- Placeholder lines left in a first draft of the slot-pool rewrite: replaced before tests.
- `slot.new_full` instead of `torch.full` (which made a float tensor).
- `mlp_activations` repeated the batch method's checks: now delegates.
- `neuron_readout(-1)` would have quietly read the last layer: refuses.
- Docstring numbers for the budget corrected to what was measured.

## Concerns

- `ruff check` already reports 45 findings on the base commit and the code is not
  `ruff format`-ed, so I kept to the files' existing style; my new files are clean of
  `ruff check` findings.
- Encoding the training split happens inside the build thread before the first batch
  (as training's `prepare_inputs` does), so a very large dataset shows `building` with
  `total` 0 for a while, and the stop flag is not seen during encoding.
- `_failures` (last error per step) lives in memory and is never pruned; tiny, lost at
  restart.
- For the web task: `ArchInfo` in `web/src/api/types.ts` lacks `has_mlp`; the ablation
  echo has a new `note`; neuron routes and events are as listed above.

---

# Fix round 1

Commit: `9c35f68` "Task 9 fixes: encoded splits kept and made in a child process; neuron
builds that notice a changed step" (on top of c80a278). I did not touch the files changed in
7b14d2e (`timeline.py`, `inspect/routes.py`, `inspect/service.py`).

## What changed

**Important 1: one shared, cached, encoded split, made in a child process**
- New `server/modellab/datasets/encoded.py`: `encoded_split(data_dir, dataset_id,
  tokeniser_id, split, should_stop=None, on_progress=None) -> Tensor` (1-D long).
  - It reads `datasets/<id>/encoded/<tokeniser_id>.<split>.pt` when the file's header
    matches: version, tokeniser id, vocabulary size, source bytes and source mtime_ns, plus
    the token count against the ids. Otherwise it makes the file.
  - Files are written via `.tmp` then `os.replace`, and stored as int32.
  - One `_Job` per key (data dir, dataset, tokeniser, split), made by one daemon thread.
    Every caller waits on the job; a caller that stops waiting (`should_stop`) cancels the
    job only when no one else is waiting. A caller that joins a job just being cancelled
    starts again.
  - Progress is published as `encoding.progress` `{dataset_id, tokeniser_id, split, done,
    total}` (characters) on the bus the app registers (`publish_to`).
  - `clear_temporary_files` runs at start-up.
- New `server/modellab/tokenisers/encode_process.py`: the child process.
  - Started with spawn, as `bpe_process.py` does. It imports only `tokenisers/bpe.py` (and,
    through it, `errors.py`, as the training child does), not torch or the app.
  - It reads the text from its file and encodes it chunk by chunk with the same
    `CHUNK_PATTERN` and `_encode_chunk` that `encode` uses, so the result is identical.
  - It reports `("progress", 0, total)` once loaded, then every 200,000 characters.
  - It writes the ids to a temporary file as `array('i')`; the parent reads them with
    `torch.frombuffer`. Cancelling terminates the child.
- A character tokeniser is encoded in the parent in 1,000,000-character slices, with a stop
  check between slices. It is still cached.
- `training/worker.py` `prepare_inputs` now uses `encoded_split`, so run start, hand-over,
  `check_can_train` and One step's `_inputs` all share the cache.
- The neurons build no longer encodes at all. Its "preparing" phase waits on
  `encoded_split(…, should_stop=job.stop.is_set)`; `EncodeStopped` becomes `BuildStopped`.
  Status and progress events now carry a `phase` ("preparing" with done/total in
  characters, then "scanning" with done/total in windows).
- Invalidation: the lab has no dataset or tokeniser delete. Deleting a dataset folder takes
  its `encoded/` folder with it, and the header catches an edited text. Nothing reports
  dataset disk use yet, so there was nowhere to count the cache.

**Also in this round**
- **Stale weights:** `_Build.identity` holds the checkpoint or snapshot file's (path, st_ino,
  st_mtime_ns), recorded before the model is loaded. Every existence check (before each
  batch, before the save, after the save) compares it.
- **`_save`:** `run_not_found` and `FileNotFoundError` (the run folder moved aside for
  deletion) are now "gone" (`checkpoint_not_found`), not `neurons_failed`.
- **Race:** the check for an existing index is repeated inside the locked branch of `build`.
- **Never fired:** a neuron with `fires == 0` gets `never_fired: true` and no examples.
  Examples whose peak is ≤ 0 are left out too: they are windows where the neuron did not
  fire.
- **Non-finite models:** `_check_finite` runs at build time, before any thread starts. It
  checks every layer's readout weights and one token's MLP activations, and refuses with
  `model_not_finite` (409). `scan` also refuses non-finite activations.
- **Exact peak:** the float32 peak is written into its float16 row on read, so
  `activations[position] == activation`. The response also says `"precision": "half"`.
- **Short passages:** status (when ready) and the neuron response now carry
  `window_tokens`, `context` and `window_note`. The note is a sentence that positions
  beyond the window were not read, and it is None when the window covers the context.
  The header gained `context`, so `INDEX_VERSION` is now 2.
- `docs/architecture.md`: the data folder lists `datasets/<id>/encoded/`.

## Torch-loop timing (300 × `a @ b + a` on 32 × 32, the main thread; BPE 300 tokens, 1.07 M characters)

| While another thread… | Loop time |
| --- | --- |
| nothing | 0.69 ms |
| encodes in-thread (`tokeniser.encode`, the old way) | 487.7 ms (about 710× slower) |
| waits on `encoded_split` (child process) | 0.71 ms |

The test `test_a_byte_pair_encode_in_a_child_leaves_other_threads_their_speed` (a 700 kB
text) asserts `during < 5 × alone + 0.05 s`. It times the loop only once the child has
started encoding, and fails if the encode finished first. It takes about 1.05 s.

## Tests

New in `tests/test_encoded.py` (7 tests, 3.3 s):
- a split is encoded once and kept, with progress events;
- two simultaneous callers share one encode;
- a changed text is encoded again;
- a waiter that stops ends an encode nobody else wants (no file is written);
- the cache is shared by a run start, a one-step request and a neuron build (encode count
  stays at 2);
- temporary files are cleared at start;
- the BPE child test above.

New in `tests/test_neurons.py` (8 more; 33 in all):
- passages shorter than the context are flagged;
- a neuron that never fired has no examples;
- a model with non-finite weights is refused;
- a build can be stopped while its text is prepared (in under 1 s, and the encode is
  cancelled);
- deleting the run during a build ends it as `checkpoint_not_found`;
- a run deleted just as the index is saved ends as `checkpoint_not_found` (`_step_exists`
  is patched so that only `_save` can notice);
- deleting the snapshot during its build ends it as gone;
- a step saved again during its build is not indexed (snapshot replaced with a new file).

The existing example test now also checks `activations[position] == activation > 0`,
`precision` and the window fields. The status test includes the new fields.

Commands and output:
```
cd server && uv run pytest tests/test_neurons.py tests/test_encoded.py tests/test_runs_api.py tests/test_queue.py tests/test_one_step.py tests/test_datasets.py -q
146 passed in 33.49s
cd server && uv run pytest -q
694 passed in 112.23s (0:01:52)
```
The full suite went from about 101 s to 112 s, under the 180 s budget. The added time is
mostly the new tests (neurons about +3.5 s, encoded about 3.3 s) and the BPE runs' encodes,
which now pay one spawn each. `ruff check` is clean on the new and changed files (two
deliberate catch-alls carry `noqa: BLE001`, as in `bpe_process.py`).

## Concerns

- A request that starts the first run on a BPE tokeniser (`check_can_train` in
  `POST /api/runs`) still waits for the encode, as it did before. The wait now happens in a
  child process, so other threads are unaffected, but the request is not faster.
- At shutdown, encodes are not cancelled. The child is a daemon and dies with the server,
  and its temporary files are cleared at the next start. Cancelling would have marked a
  queued run, whose inputs were loading at shutdown, as failed.
- The inode and mtime identity is not proof against a filesystem that reuses an inode
  within one mtime tick. The test of a re-saved step passes here.
- `_failures` is still never pruned (small, and lost at restart).

---

# Follow-up (after re-review)

Commit: `031014d` "Encoded splits: an empty split under byte pairs is empty, not a 500". It
touches only `server/modellab/datasets/encoded.py` and `server/tests/test_encoded.py`.

1. **Empty split:** when the child writes no ids, the result is now `torch.zeros(0,
   dtype=int32)` instead of `frombuffer` of an empty buffer, which raised a ValueError.
   The cache round-trips an empty split (header `tokens` 0). The new test
   `test_an_empty_split_under_byte_pairs_is_empty_not_an_error` uses a 9-character
   dataset, so val.txt is empty, with a BPE tokeniser. It checks that val is a `(0,)` long
   tensor, both from the encode and read back from the cache, and that
   `POST /api/runs` answers 400 `dataset_too_small`. On the previous code it failed with
   `ValueError: both buffer length (0) and count (-1) must not be 0`.
2. **Text held in the parent:** for a byte-pair encode the parent no longer reads or
   decodes the text; the child reports the total (its first progress message). The
   character path reads the text, encodes it and drops it.
3. **Test lock:** the BPE timing test reads `encoded._jobs` under `_jobs_lock`.
4. **Second waiter:** the new test `test_an_encode_keeps_going_for_its_other_waiter_when_one_stops`
   has two waiters on one held encode. One stops (`EncodeStopped`); the job is not
   cancelled; the other gets the correct ids; there is one encode in all.

```
cd server && uv run pytest tests/test_encoded.py tests/test_runs_api.py -q
35 passed in 16.73s
```
