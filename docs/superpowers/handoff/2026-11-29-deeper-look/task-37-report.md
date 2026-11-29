# Task 37 report: the data pipeline, as real training does it

Status: DONE_WITH_CONCERNS (the concerns are at the end; none is about correctness)

Commits (branch `claude/friendly-edison-ja2seg`):
- `89af1f8` Data pipeline: Parquet records with a manifest, cleaning steps, token shards and a loader
- `9e5dc49` Runs record the data they trained on
- `89a150f` Docs: the data pipeline; calibration trains from mapped shards

Every commit was made with explicit paths. `worker.py` was staged from a file built as HEAD plus only my hunks (`git hash-object` / `update-index`), so the other agent's Task 32 work is never in my commits and never reverted (I checked `git diff 58291ca 89af1f8 -- worker.py`: only my lines). I did not touch `gpt_kind.py`, `experiments.py`, `hardware.py`, `runs.py`, `training/routes.py` or `web/`.

## What was built

**Records** (`datasets/records.py`, new). A built dataset is Parquet under `datasets/<id>/data/`, using the Hub's names (`train-00000-of-00001.parquet`, `validation-…`). There is one row per passage, with the columns `text, source, doc, doc_index, position, chars`. A passage ends after a blank line, keeps that line, and is at most 100,000 characters. A new file starts after about 64 MB of text (`PIECE_BYTES`). The files are written with `pyarrow` by `build_process.read_files`: in the build child for background builds, and in the request for small ones, as before. Each document's rows, put end to end, give its split part back exactly. An empty part is one empty row, so the joins between documents also come back. `read_split_text` rebuilds the split's text from the rows. `doc_index` is an extra column beyond the brief; it is what makes that rebuild unambiguous.

**Manifest** (`info.json`, which is `DatasetInfo`). New fields:
- `format_version`: 2 for records. A missing field means 1, an old dataset.
- `data_files`: `[{path, split, rows, bytes, sha256}]`.
- `splits`: `{train|validation: {rows, chars, text_sha256}}`.
- `split_rule`: `{rule, validation_fraction: 0.1, unit: "document", seed: null}`. The rule takes nothing at random.
- `cleaning`: the funnel, `{steps: [{name, label, options, passages_in, passages_out, chars_in, chars_out, changed, dropped, examples}], passages_in, passages_out}`.
- `fingerprint`: SHA-256 over the sorted lines `"path sha256"`.
- `converted`: `{at, old_files, old_files_kept}`.

Sources and their provenance stay in `sources`, as before.

**Cleaning** (`datasets/pipeline.py`). Seven named pure functions or steps: `nfc`, `control_characters` (Cc removed, tab and line breaks kept), `whitespace`, `exact_duplicates`, `min_length` (`min_chars`), `near_duplicates` (5-word shingles, 64 CRC-32 based MinHash functions in NumPy, 16 LSH bands, `threshold`) and `language` (`script` latin/cyrillic/greek and `min_share`; documented as crude). They are chosen with `cleaning: [{name, …options}]` on `POST /api/datasets`, kept in `request.json` so a retry reuses them, and refused if a step is named twice (`cleaning_step_twice`). A document that cleaning empties is listed as skipped, with the reason.

**Which steps are on by default: none.** Every step can change some text. For example, NFC changes decomposed accents and `whitespace` changes CRLF, so none can be on by default "where it cannot change today's output". With no steps, `Cleaner.clean` returns the same string object, so the text is identical by construction. One test checks that the built-in sample's train and val text equal `split_texts([sample])`, and that the train hash is the pre-task value `71b47e5c…`. Another covers several files with an empty val part, CRLF and long passages.

**Token shards** (`datasets/shards.py`, new; the writer `ShardWriter` is in `tokenisers/encode_process.py` so the child process stays free of torch). The layout is `encoded/<tokeniser>/train-00000.bin, validation-00000.bin, manifest.json`. The ids are flat little-endian `uint16` when the vocabulary is at most 65,536, else `uint32`, about 64 MB per shard. `manifest.json` holds:
- `version`, `dataset_id`;
- `tokeniser: {id, vocab_size, sha256 of tokeniser.json, dtype}`;
- `splits: {name: {tokens, shards: [{file, tokens, end_char, sha256}], made_from: {dataset_fingerprint, files: [[name, size, mtime_ns]]}}}`.

A byte-pair encode runs in the encode child. A character tokeniser is encoded on the thread, as before. In both cases the shards are written one at a time, each to a temporary name and then renamed. After each shard a `.<split>.progress.json` is written, so an encode that is stopped resumes after its last finished shard. For byte pairs this is safe because `CHUNK_PATTERN` has no lookbehind: `finditer(text, pos)` gives the same chunks as a full scan. The job, waiters, `should_stop` and progress-event behaviour of `encoded.py` is unchanged. `encoded_split` still returns an int64 tensor, read whole; the new `token_source` returns a `TokenSource`. The document-boundary index the brief calls optional was not made: each split is encoded as one text, so token boundaries need not fall on document boundaries.

**Loader**:
- `TokenSource` holds one split as one sequence. A split under 16 MB is read into memory (`numpy.fromfile`); a larger one is memory-mapped. Slicing it returns int64 tensors and accepts 0-d tensor bounds, so the existing `get_batch` lines work unchanged on it.
- `get_batch` gained only an optional `starts` argument. The loop has one call site: `inputs, targets = get_batch(ctx.train_ids, …, generator, starts)`.
- `EpochOrder` is the `"sampling": "epochs"` mode. Every start comes once per pass. Each pass is shuffled by `randperm(int32)` seeded from (seed, pass), so a step's starts depend only on the step and a resumed run continues the same order. Step rows carry `epoch` only in this mode. One step also follows the run's epoch order.
- `check_sampling` refuses unknown modes (`bad_sampling`) in `prepare_inputs`.

**Callers**:
- `worker.prepare_inputs` uses `token_source` (a minimal edit).
- `inspect/neurons.py` uses `token_source`. `sample_windows` stacks per-window slices; the values are equal to the old fancy indexing, and its tests are unchanged and pass.
- `one_step.py` takes the `TokenSource` from the inputs, plus the epochs order.
- The `TrainContext` docstring in `kinds/base.py` names both forms.

**Run provenance** (commit 2). Each new run's config gets `trained_on = {dataset_id, dataset_name, format_version, dataset_fingerprint, text_sha256: {train, validation}, cleaning: [{name, options}], tokeniser_id, tokeniser_sha256, sampling, recorded_at}`, added in `TrainingWorker.create_runs` through `_recorded`. Experiments get it the same way. For an old-form dataset the fingerprint is computed over its two text files. `GET /api/runs/{id}/trained-on` returns one of five states: `same`, `same_text` (another form, same text), `changed`, `gone` or `not_recorded`.

**Routes** (in `datasets/routes.py`):
- `GET /api/datasets/{id}/pipeline` returns the stages: sources, cleaning funnel, records (a Parquet row of each split), shards (per tokeniser the dtype and counts, plus the first 16 ids with their bytes in hex and their token text), and loader.
- `POST /api/datasets/{id}/convert`.
- `DELETE /api/datasets/{id}/old-files`.
- `GET /api/runs/{id}/trained-on`.

**Docs**: `docs/data-pipeline.md` is new. For each stage it gives what the lab does and what is used at scale. I checked each external link when adding it:
- Parquet docs, HF datasets' Arrow page, the DVC docs and HF chat templating returned 200.
- nanoGPT `prepare.py`, DataTrove, WebDataset and MosaicML Streaming were read through raw.githubusercontent.com, because github.com answers 403 through this proxy. Their content matches what the doc says: uint16 memmap `.bin`; MinHash dedup; numbered tar shards and object stores; streaming from cloud storage.

`docs/architecture.md` has the new layout and routes. `scripts/calibrate_experiments.py` now trains each run from mapped shards of 4,096 ids, so windows cross shard boundaries and the slow suite exercises the real loader.

## On-disk layout, before and after

Before:
```
datasets/<id>/info.json, train.txt, val.txt, sources/, request.json
datasets/<id>/encoded/<tokeniser>.<split>.pt
```
After:
```
datasets/<id>/info.json (manifest), data/{train,validation}-0000N-of-0000M.parquet, sources/, request.json
datasets/<id>/encoded/<tokeniser>/{manifest.json, train-00000.bin, validation-00000.bin, .<split>.progress.json while unfinished}
```

## Compatibility rules

- An old dataset has no `format_version` and is read as format 1, from `train.txt` and `val.txt`, exactly as before: `load_split`, tokeniser training, encoding and runs all work. Nothing converts it silently. A test checks that reading it and training on it create no `data/` folder.
- `POST …/convert` rebuilds the documents from the lengths in `files`, or falls back to one document per split if those lengths do not add up. It writes the records in a staging folder and checks each rebuilt split's SHA-256 against the old file. Only then, under `_builds_lock`, does it rename the folder in and rewrite `info.json`. The text files are kept. `DELETE …/old-files` removes them only after `check_files` matches the manifest; otherwise it refuses with `records_damaged`. A conversion cut short leaves `.data-converting-*`, which is cleared at start-up.
- An old `.pt` cache is ignored. The split is encoded again into shards on next use, and the `.pt` is then deleted, because it is a cache. Nothing else is removed. After a conversion, a dataset's shards are made again once, because their `made_from` names the files they were read from. The ids are identical.
- Old runs have no `trained_on`; the endpoint reports `not_recorded`.
- Deleting while reading: shards are never rewritten in place (new file, then `os.replace`). On Linux and macOS, a reader holding a map keeps reading after the dataset folder is deleted; this is tested. On Windows the delete would fail with `delete_failed`. This is documented but not tested here. Run-folder deletes are unrelated, because runs hold no maps. `TokenSource` is immutable, and 8 threads reading at once are tested.

## Batch-equality evidence

- `test_the_first_50_batches_from_shards_are_those_from_the_ids_in_memory`: the sample is char-encoded and written as shards of 37-id pieces in shards of 1,000, then mapped. 50 `get_batch` calls (B=32, T=64, seed 1337) are `torch.equal` to those from the in-memory tensor, both int64, and the generator states are equal afterwards.
- `test_a_run_on_shards_has_the_same_losses_as_on_the_ids_in_memory`: a 20-step `train_gpt` from mapped shards (300 and 100 ids per shard) gives exactly the same 20 step losses and the same evaluation losses as the tensor run.
- Calibrated experiments: `uv run pytest -m slow tests/test_experiment_effects.py`, with calibration now training from mapped shards, gave **15 passed in 541.75 s**. `docs/experiments-results.json` was not changed or regenerated.

## Tests

- New: `tests/test_records.py` (12), `tests/test_cleaning.py` (17), `tests/test_shards.py` (19).
- Updated: three tests in `test_encoded.py` that named the `.pt` path, and `test_hub.text_of`, which now reads through `load_split`.
- Full suite: `cd server && uv run pytest --basetemp=…/pytest-37` gave **1033 passed, 15 deselected in 150.43 s**. The baseline before the task was 981 passed in 140.87 s, so this is within the 180 s budget. The slowest new tests are the 20-step loss comparison (about 1.2 s), one step in epochs (1.5 s), encode resume (0.6 s) and the trained-on test (0.5 s). The commit-1 tree, exported from the index and run on its own, also passed (1026), at 233 s because it ran alongside the slow suite.
- Not TDD in the strict sense: I wrote the code and its tests together and checked both. I have no RED transcript to show.

## Measurements

- `pyarrow.parquet` import: about 70 ms, once per process. It is still kept out of server start-up; `test_the_server_does_not_import_pyarrow…` passes. It is now imported in request threads that read or write records: a small in-request build, `load_split` (tokeniser training) and the pipeline view.
- For a 49 MB folder:
  - build: 5.2 s, in the background, on the thread as tests run it;
  - `load_split` (rebuilding the split's text from Parquet): 0.09 s;
  - pipeline view: 0.65 s;
  - converting the old form: 1.19 s, in the request, under the 3 s rule.
- `get_batch` (B=32, T=256): 0.27 ms from a tensor, 0.35 ms from shards held in memory, 0.44 ms from mapped shards.

## Concerns / not done

1. **No run setting for `sampling` yet.** `gpt_kind.FIELDS` was off limits, so the Train form has no field for it. It works through the API (`"sampling": "epochs"` in the config, validated by `check_sampling`), but needs a `FIELDS` entry and a glossary line later.
2. **No exported run card.** None exists in the code (I searched for "card"), so the provenance is in the run's config and the trained-on endpoint only.
3. **Hub rows are not their own documents.** `hub.py` is unchanged. A Hub split is still taken as one text file and split as one document, because splitting per row would change the train/val text and the results. Its `doc` is that file's label, not "Hub row N".
4. **Web side not done.** Explain topics `data_pipeline`, `shards` and `data_versioning`, and the Pipeline tab, are web work for Task 21. `DatasetInfo` gains `format_version`, `data_files`, `splits`, `split_rule`, `cleaning`, `fingerprint` and `converted`, and the server gains the routes above. `web/src/api/types.ts` has not been updated.
5. **`EpochOrder` memory.** It holds one int32 per window start per pass (about 200 MB for a 50 M-token split). It is opt-in and documented.
6. **`pipeline.py` holds three concerns.** It has cleaning, the trained-on record and the pipeline view, about 430 lines. It is coherent, but a reviewer may prefer the view split out.
7. **Not pushed.** The CLAUDE.md session workflow asks for a push; the controller's instructions are to commit only.

---

# Fix round 1

Commits:
- `15397b9` Data pipeline: split cleaning and provenance out of pipeline.py (pure move)
- `693b9a5` Data pipeline review fixes: epochs as pretraining reads data, safe conversion

Both commits were made with explicit paths. They contain no `web/` files and none of the other agents' work.

## Step 0: the pure move (`15397b9`)

`pipeline.py` is now three modules:
- `datasets/cleaning.py`: the cleaning steps and `Cleaner`.
- `datasets/provenance.py`: `trained_on` and `check_trained_on`. `worker.py` imports this, and no longer imports the cleaning module.
- `datasets/pipeline.py`: the stage view only.

`GET /api/runs/{id}/trained-on` moved to `training/routes.py`. `store._dataset_dir` is now public as `store.dataset_dir`, and `encoded.py`, `provenance.py` and `pipeline.py` use it. In the tests only the import names changed.

## Important 1: epochs now mean what pretraining means

**`shards.EpochOrder(tokens, block_size, batch_size, seed)`**
- The token stream is cut into sequences that do not overlap. Each is `block_size` inputs plus one target token, and sequences start `block_size` apart, so each token is an input once per pass. There are `(tokens - block_size) // block_size` sequences in every pass, whatever its offset.
- Each pass uses every sequence once, in a `randperm` order.
- Each pass first moves the cut by an offset in `[0, block_size)`. The offset and the order both come from a generator seeded with the run's seed and the pass number.
- The `sequences % batch_size` left after the last whole batch are **dropped** from that pass. Because the order is reshuffled, different sequences are dropped each pass, and every step is a full batch.
- A step's starts follow from the seed, the pass and the step alone. A run that is stopped and carried on therefore continues the same pass at the same place.

**Reporting**
- Step rows carry `epoch` (the current pass, counted from 1) and `epochs_done` (a fraction, e.g. 1.5).
- `trained_on.sampling_plan` records the mode, training tokens, tokens and steps per epoch, the number of epochs, and a summary. `/trained-on` also reports `epochs_done` for the run's latest step.
- `POST /api/kinds/gpt/estimate` returns a new `data` field from `shards.sampling_plan`, for both modes:
  - **Epochs:** tokens and steps per pass, and how many passes the chosen steps make.
  - **Random:** "About N times the training text, with repeats."
  - The training-token count comes from the shards' manifest. For a character tokeniser it is the split's character count. A byte-pair split that has not been encoded yet gives None.

**Reachable from the form**
- `gpt_kind.FIELDS` gains `sampling`, a choice of `random` (the default) or `epochs`, placed after `seed`, with help, `look_for` and `why` text.
- A config without the field still validates, as old runs need.
- In epochs, a training split too short for one batch is refused with `dataset_too_small`.
- `check_sampling` stays as the guard for configs that bypass the form.
- It is allowed as an experiment override (tested).
- The glossary has new entries for *Sampling* and *Epoch*.
- `TINY_RUN_CONFIG` in conftest gains `"sampling": "random"`, because the settings test requires every field.

**Wording.** Corrected in the `shards.py` docstring, the `loop.py` comment and `docs/data-pipeline.md`. Each now says:
- what random windows do: some text seen many times and some never in a short run;
- what an epoch is;
- why large-model pretraining is about one pass over far more text;
- that fine-tuning usually runs a few epochs.

The default stays `random`, and the batch-equality tests are unchanged and pass.

**Tests**
- `test_an_epoch_uses_every_non_overlapping_sequence_once_with_a_new_cut_and_order_each_pass`
- `test_a_run_sampling_in_epochs_counts_its_passes_and_one_by_default_does_not`
- `test_a_run_in_epochs_stopped_and_carried_on_continues_the_same_pass`: a real stop after step 4, then a carry-on from its checkpoint. Its step losses and epochs equal those of the uninterrupted run, and the carried-on run resumes in the middle of pass 2.
- `test_epochs_on_a_split_too_short_for_one_batch_are_refused`
- `test_the_estimate_says_what_the_steps_come_to_in_epochs`
- `test_one_step_of_a_run_sampling_in_epochs…` (updated)
- `test_sampling_is_a_setting_an_experiment_may_change`

## Important 2: a conversion cut short can always be converted again

- **Write order.** The records are written and checked in `.data-converting-*`. Then, under `builds._builds_lock`, the folder is renamed to `data/` and `info.json` is written.
- **Recovery.** A format-1 dataset never has a `data/` folder, so one found there can only be the lab's own half-done conversion. `store.clear_half_converted` removes it, together with any staging folders. It runs at start-up (`builds.fail_interrupted_builds`) and at the start of every conversion; the final step also removes a stray `data/`.
- **Errors.** A failed rename now raises `LabError("conversion_failed")`, and nothing is changed.
- **Large datasets in the background.** A dataset over `CONVERT_IN_REQUEST_BYTES` (5 MB) converts on a background thread. The reply says `converting: true`. Progress comes as `dataset.progress` events with `stage: "convert"` (in documents), and the end as `dataset.converted` or `dataset.conversion_failed` with the error.
  - During conversion, a second conversion or a delete gets 409 `dataset_converting`.
  - The pipeline view shows `conversion: {"state": "converting" | "failed", ...}`.
  - The dataset stays usable as it was throughout.
- **Tests**
  - `test_a_conversion_cut_short_after_its_records_moved_in_can_be_made_again`: the manifest write fails after the rename, as if the lab stopped. The dataset is left format 1 with `data/` and is still usable. A restart clears it, a stray `data/` is also cleared by the next conversion, and the conversion then succeeds.
  - `test_records_that_cannot_be_moved_into_place_are_a_lab_error_and_change_nothing`
  - `test_a_large_old_dataset_converts_in_the_background_with_progress`

## Minors

- **`pipeline.describe` reads only what it shows.** It uses `open().read(n)` for the start of a text file and of a shard. A malformed shard manifest now gives `LabError("shards_unreadable", 500)`.
- **`trained_on` is computed only when a run is created**, in `worker._recorded`, called from `create_runs` before its lock. `prepare_inputs` no longer computes it, and `TrainInputs.trained_on` is removed. An old-form dataset's text-file hash is cached by path, size and mtime (`store.text_file_sha256`).
- **The fingerprint is now of the content:** a SHA-256 over each split's `text_sha256`, the cleaning steps and the split rule (`records.fingerprint`). Per-file SHA-256 stays in `data_files` for checking the files. As a result:
  - An old-form dataset, and the same dataset after conversion, have the same fingerprint, so `/trained-on` says `same`.
  - `same_text` now means "every split's text is the same, but the record of how the dataset was made differs".
  - Shards' `made_from` is `{text_sha256, files}`. When the files differ but the recorded text hash equals the manifest's, the text is read and hashed now. If it matches, the shards are kept and the record updated; so converting forces no re-encode (tested), while a text edited by hand is still encoded again (tested).
- **Shard housekeeping.** Higher-numbered shard files are removed when a split is encoded again into fewer shards (tested). On resume, each finished shard's SHA-256 is checked as well as its size (tested).
- **Cleaning**
  - New opt-in step `invisible_characters`: removes U+FEFF, U+200B and U+2060, and keeps the zero-width joiner and non-joiner.
  - The `control_characters` docstring now says it keeps format characters (Cf) and removes Cc, including U+0085.
  - The `whitespace` label and the docs say it flattens indentation and tabs.
  - `CleaningStep` refuses options the named step does not use (422 through the API). Internally, steps are stored as `{name, **their options}`.
  - `exact_duplicates` ignores white-space-only passages; `min_length` drops them. Each of these is tested.
- **Docs.** `docs/data-pipeline.md` says plainly that a Hub split is kept as one document (its validation part is the last tenth; per-row provenance is not kept) and why. It also documents the file-handle figure: one per shard, about 80 for a 5 GB split.
- **File handles and maps.** `TokenSource.close()` lets go of the maps. The worker closes a run's sources when the run ends. `test_a_finished_run_holds_no_map_of_its_shards` checks `/proc/self/maps` (Linux only).
- **`kinds/base.py`.** The `TrainContext.train_ids` and `val_ids` annotations are now `Tensor | TokenSource | None`.
- **Test comment.** You did not say which comment was misleading. I rewrote the one I could identify: the old-form encode test that said "its text files are another source" (they no longer force an encode). It is now `test_shards_are_kept_when_the_same_text_is_kept_in_another_form_and_remade_when_it_changes`. If you meant a different one, it is still there.

## Test evidence

- **Focused files while working** (records, cleaning, shards, encoded, datasets, dataset builds, sources, hub, docs, kinds, snapshots, experiments, one step, neurons, runs API, loop): `uv run pytest --basetemp=…/pytest-37 tests/test_records.py … tests/test_loop.py` gave **487 passed in 127.4 s**.
- **Slow experiment suite:** `uv run pytest -m slow tests/test_experiment_effects.py` gave **15 passed in 440.4 s**. The default `random` path reproduces the calibrated effects; the calibration trains from mapped shards.
- **Full suite:** `cd server && uv run pytest --basetemp=…/pytest-37` gave **1046 passed, 15 deselected in 159.95 s**, inside the 180 s budget. The machine was shared with another agent's work, and `test_loop.py::test_tiny_model_overfits_small_text` took 19.0 s against 11.2 s in the first baseline. That test does not touch shards, so I put the difference down to machine load. The new tests are all under about 1.5 s each.
- I moved the `trained_on` computation outside the lock after the focused run, so only the full suite covers that last edit. The full suite ran after it and passed, and so did the slow suite.

## Still open

- `web/` (`types.ts`, Pipeline tab, explain topics) remains with Task 21. The estimate's new `data` field and the `sampling` form field are new to the web.
- A background conversion runs on a thread, not in a child process. It is about 1.2 s for 49 MB, mostly C (`pyarrow`), with the Python part being the passage cutting.
- A background conversion's failure is kept in memory (pipeline view and event) and not written to `info.json`; the dataset is unchanged and still usable.

---

# Fix round 2

Commit: `3f20cf2` Data pipeline review fixes 2: own token sources, sampling group, conversion edges. It was committed by explicit path, with no `web/` files.

## Important

1. **The `sampling` field now has `group="Training"`.** This is the same spelling as the "Training" entry in `GROUPS` in `web/src/features/train/TrainForm.tsx`. Test: `test_the_sampling_setting_sits_in_the_training_group`.

2. **Every caller gets its own `TokenSource`.** A finished encode job now holds only the list of shards (`job.result`). Each waiter opens its own source from the shard files after the job finishes. A source found already kept was already a fresh one per call. So `close()` only ever releases the caller's own maps; I reworded its docstring and the module's sharing note to say so.
   - `test_two_waiters_on_one_encode_get_sources_of_their_own`: one encode, two waiters, two different objects. After one closes, the other still reads the right ids.
   - `test_one_step_still_works_after_a_run_on_the_same_dataset_has_ended`: One step on run A, then run B on the same dataset ends and closes its sources, then One step on A (which kept its inputs) still answers 200. This is a regression check only: the shared object arose solely from concurrent waiters on one encode, which the previous test covers.

## Minors

- **Wording.** The `EpochOrder` docstring and `docs/data-pipeline.md` now say a token is an input "at most once per pass". They also say which tokens a pass leaves out: those before the offset, at most one more sequence at the tail that would fit for a small offset, and the dropped part batch.
- **The one extra sequence is left out, as you allowed.** Using it is not a one-line fix. Passes would differ in length, so mapping a step to its place in a pass would need a running count instead of `divmod`. The docstring says this too.
- **Manifest write failure.** When writing `info.json` in a conversion raises `OSError`, the conversion now removes `data/` and raises `LabError("conversion_failed")`. Test: `test_a_manifest_that_cannot_be_written_is_a_lab_error_and_leaves_no_records`. The earlier test for a conversion cut short now simulates the process dying with a `BaseException`, which is not caught, so it still proves start-up and the next conversion recover.
- **`epochs_done` for random windows** in `/trained-on` is now steps × batch × block ÷ training tokens. Epochs mode still uses its exact steps per epoch. The trained-on test was updated to match.
- **Conversion progress** is reported after each split as half of the total, so it reaches `total` even when each split is one document. Test: `test_conversion_progress_reaches_its_total_when_each_split_is_one_document`.
- **Lenient retry.** A retried build reads its kept cleaning steps through `cleaning.stored_steps`, which keeps only each step's own options. A request kept in the older form (every option on every step) therefore retries instead of being refused. Test: `test_a_retry_reads_a_request_kept_with_every_option_on_every_step`.

## Tests

- **Focused:** `uv run pytest --basetemp=…/pytest-37` on `tests/test_shards.py`, `test_encoded.py`, `test_one_step.py`, `test_neurons.py`, `test_runs_api.py` and `test_kinds.py` gave **164 passed in 46.6 s**. `tests/test_records.py` with `test_cleaning.py` gave **38 passed in 3.5 s**.
- **Full suite:** `cd server && uv run pytest --basetemp=…/pytest-37` gave **1052 passed, 15 deselected in 155.6 s** (budget 180 s).
- **Slow experiment suite:** not run again this round. Nothing on the default `random` path changed in this round; the last run was 15 passed.
