# Task 32 report: Hardware metrics, recorded and shown

Commit: `8d72fe7` Hardware metrics, recorded and shown (on `claude/friendly-edison-ja2seg`; HEAD was 143cf41 when committed. Other agents' plan commits landed after fd1b4a6.)

## What was built

### Server
- **`server/modellab/hardware.py`** (new):
  - `sample(device, disk_path)` and `Machine.sample` return exactly the brief's keys. Every probe goes through `_probe`, so one that is unsupported or raises gives `null`.
  - **Process and machine figures:** from psutil. `cpu_percent` is a share of the whole machine (0–100). A share measured over less than 0.1 s is `null`, not psutil's meaningless 0. `system_free_bytes` is the memory available to programs.
  - **Free disk:** from `shutil.disk_usage`, on the filesystem holding the run folder.
  - **`mps`:** `current_allocated_memory`, `driver_allocated_memory` (as `reserved_bytes`) and `recommended_max_memory` (as `total_bytes`). Utilisation and temperature are `null`, with a `note` saying why.
  - **`cuda`:** memory from `torch.cuda`, plus utilisation and temperature from `nvidia-smi`:
    - The program is found once, by an absolute path only (`functools.cache`; a relative PATH entry is refused).
    - It is asked at most every 2 s, with a 1 s timeout; the answer is reused in between.
    - The card is named by its UUID (`GPU-…`), because CUDA and nvidia-smi can number cards differently.
  - `HardwareSampler` is a daemon thread named `hardware-<run id>`. Its `stop()` is idempotent and joins the thread.
  - Rows look like `{"type":"run.hardware","run_id","step",…sample}`. The first row, and then one every 30 s, also carries `run_bytes`. That size comes from a folder walk that tolerates files appearing and vanishing.
  - Rows are plain dicts, so Task 35 can add fields to them.
  - Also in this module: `LowDiskGuard`, `thin` (even spacing, with the `run_bytes` rows thinned separately so the folder chart never empties), and `summarise`.
- **`training/worker.py`:**
  - `_launch` starts the sampler. If the sampler fails to start, the run trains unwatched rather than failing.
  - The sampler reads only `_step_now`, which `_report` sets from `run.step` rows.
  - `_train` stops the sampler with the lock released (the guard takes the lock), then writes the summary, then the status.
  - `shutdown` also stops the sampler, even if the run does not stop within the time limit.
  - Also added: `live_hardware()` and `checkpoint_estimate()`. **`training/loop.py` is unchanged.**
- **`training/runs.py`:**
  - `RunInfo` gains `hardware_summary` and `warning`, both kept in `status.json`.
  - New store methods: `append_hardware`, `read_hardware` (tolerates a final row cut short), `update_status`, `folder_bytes`, `latest_checkpoint_bytes` and `remove_partial_saves`.
  - `rewind` now also drops hardware rows after the step.
- **`training/routes.py`:** `GET /api/runs/{id}/hardware` returns the rows thinned to 2,000. `GET /api/hardware` returns the active run's latest sample with `run_id`, `device` and `step`. With no run active it takes a fresh CPU-only reading, so a request never starts a GPU driver.
- `psutil>=6` added (7.2.2, BSD-3-Clause) in `pyproject.toml`, `uv.lock` and `THIRD-PARTY.md`.
- New excerpt `hardware_sample` added to `TITLES`. The glossary gains **Activations**: the docs test requires every italicised term in the teaching text to be in the glossary.

### The low-disk guard and the queue (decisions)
- **Checkpoint size:** taken from the kind's `disk_estimate` (`checkpoint_bytes / checkpoints`). A kind without an estimate uses the size of its latest checkpoint file; with neither, there is no guard.
- **Below two checkpoints' worth free:** `run.warning` is published once with `code: "disk_low"`. It is also stored as `RunInfo.warning`, so a page opened later still shows it. It is cleared when the run next starts.
- **Below one checkpoint's worth free:** the run is stopped as Stop would, so the loop saves its final checkpoint. It ends `stopped` with a `disk_low` error and hint.
  - That final save may not fit (it needs one checkpoint's worth). If it fails, the run is still recorded as `stopped` with the `disk_low` error, the partial `.tmp` file it left is deleted, and the earlier checkpoints are kept.
  - I chose "stopped" over "failed" because the brief says "stopped cleanly". The original exception is logged.
- **Queue (decided, stated and tested):** a run that ends after a low-disk stop does not hand over. Queued runs stay queued until the person starts or carries on a run (which already hands over), or the lab next starts.
  - If the disk is still low then, that run's first sample (taken at once) stops it, and nothing cascades.
  - The hint tells the person the queue waits.
- `"stopped"` with an error is a new combination for the web. The run header now shows it as "The lab stopped the run after step N".

### Web
- **Types:** `types.ts` gains `HardwareSample`, `GpuSample`, `RunHardwareRow`, `LiveHardware`, `HardwareSummary` and `RunWarningEvent`, plus the `disk_low` error code and the `hardware_sample` excerpt name. `RunInfo.hardware_summary` and `warning` are optional, so the many existing fixtures still compile; the server always sends them.
- **Events:** `run.hardware` joins `PROGRESS_EVENTS`, so it never invalidates queries.
- **`features/runs/hardware.ts`:** loads the rows once, then appends live readings for the run.
  - Readings are merged by time and deduplicated.
  - A reading at a lower step drops the readings after it, matching a carry-on.
  - Rows heard while a fetch is on its way are merged into its answer, as the metrics do.
  - `summariseSoFar` works out the figures for a run that is still training.
- **`features/runs/Hardware.tsx`:** the Hardware section on the run page, with loading, empty, old-run and error states.
  - Figures: device, time training, mean speed, peak process and GPU memory, threads, and GPU temperature where present.
  - Charts over steps, using the existing `LineChart` (see concerns):
    - speed;
    - processor %;
    - memory, with this process and the whole machine in use against a dashed line at the machine's total;
    - GPU memory, held and set aside, against the card's total (Metal's recommended maximum on a Mac), or a line saying the run trained on the CPU;
    - how busy the GPU was (NVIDIA only), or a `role="note"` explanation when the figure is `null` (the mps note, or "nvidia-smi … not found or did not answer");
    - run folder size (dots mark the 30 s readings);
    - free disk.
  - Units are GB or MB (decimal), % and tokens/s.
- **`app/HardwareMeter.tsx`:** a compact header meter (CPU %, RAM, GPU memory where present, each with a small bar) shown only while a run is running or paused.
  - It fetches `/api/hardware` once, then follows `run.hardware` events.
  - It has a screen-reader sentence ("The lab is using 42% of the processor, …").
  - Values have a fixed minimum width, so the header does not shift.
- **`RunHeader`:** shows the low-disk warning (`role="status"`) and the stopped-for-disk error.
- **Explain topic `hardware`** (with the `hardware_sample` excerpt). It covers:
  - what each number means;
  - 16 bytes per parameter for weight, gradient and AdamW's two averages, against activations `(B, T, C)` and `(B, H, T, T)` (checked: `gpt.py` builds explicit attention patterns);
  - why a small model is not faster on a GPU, citing the "auto" rule of under 1M parameters on the CPU;
  - why utilisation can be low while training is slow;
  - the disk rules;
  - TensorBoard and Weights & Biases named in text.

  It makes no speed-up claims about hardware not measured here.
- **Routes:** `routes.tsx` now lazy-loads the Runs screen, as Explore and Chat already are. This task's additions had pushed the main chunk to 509,976 bytes, over Vite's 500 kB warning; it is now 468,270 bytes and the build is clean.

## Tests

### TDD evidence
- **Server RED:** `cd server && uv run pytest tests/test_hardware.py -x -q` failed with `ImportError: cannot import name 'hardware' from 'modellab'`, as expected before the module existed. After the module existed but before the worker and routes were wired, 28 unit tests passed and 10 errored (the excerpt was not registered, and the routes and store methods did not exist).
- **Server GREEN:** `uv run pytest tests/test_hardware.py -q` → `41 passed`.
- **Web:** the tests were written right after the components, not before (not strict TDD). To show they bite, I broke three behaviours on purpose: removed the meter from the layout, stopped the live append, and dropped the GPU note. With those breaks, `pnpm exec vitest run src/app/HardwareMeter.test.tsx src/features/runs/Hardware.test.tsx` gave `6 failed | 10 passed`; restored, it gave `16 passed`.

### What `test_hardware.py` covers (41 tests)
- **The sample:** a CPU sample has every key and `gpu: null`; each probe that raises gives `null` for its own fields only; a share over a moment is not reported as 0.
- **mps doubles:** memory, the note, and broken probes.
- **cuda doubles, with a fake `nvidia-smi` shell script:**
  - UUID naming;
  - asked once per 2 s;
  - unreadable answers (`[N/A]`, a non-zero exit, garbage, empty);
  - program absent;
  - a hung program given up within its time limit;
  - absolute-path lookup only;
  - a CUDA that cannot be read at all.
- **The sampler:** rows with non-decreasing steps; `run_bytes` on the first row and then less often; a walk that tolerates a file deleted mid-walk and a missing folder; writes that fail do not stop it; stopping twice or before start is harmless.
- **Cost:** under 1% of the 2 s interval, asserted on the sampler's own time per sample. Measured on the real run's folder: about 0.07 ms per sample.
- **Guard, thinning and summary:** the guard warns once and stops once; it does nothing without a size or reading; it handles a jump straight below one checkpoint. `thin` keeps at most 2,000 rows, both ends, and the folder rows. The summary takes the peaks and the harmonic mean speed.
- **A real GPT run:** writes `hardware.jsonl` rows apart from `metrics.jsonl`, publishes `run.hardware` events, keeps a summary, and the route serves the rows.
- **No thread left behind:** after a finish, a stop, a failure, a queue hand-over (only one sampler at a time), app shutdown, and shutdown with a run that will not stop.
- **Routes and store:** `/api/hardware` idle and live; thinning 4,500 rows to ≤2,000; 404 for an unknown run; an old run has no rows and no summary; a rewind drops later hardware rows.
- **Low disk on a real GPT run** (free space faked through the probe): one warning only; then stopped with `disk_low`, earlier checkpoints kept, the stop's own checkpoint saved, and the queued run still queued.
- **A stop whose last save fails:** still `stopped` with `disk_low`, checkpoint 1 kept, no `.tmp` left behind.
- **Warning cleared** when the run is carried on.

### Full gates
- **Server:** `cd server && uv run pytest` → `976 passed, 15 deselected in 135.62s`.
  - An earlier full run gave 3 failures. One was mine (the glossary term) and is fixed.
  - The other two, `test_dataset_builds::test_a_failed_dataset_can_be_retried_from_what_was_asked` and `test_hub::test_a_build_records_provenance_and_licence`, passed alone and in the final full run. They are probably sensitive to load or to another agent's work in progress (`datasets/fetch.py` was modified in the tree at the time; I did not touch it).
- **Web:** `cd web && pnpm test` → `338 passed`. `pnpm typecheck` is clean, and `pnpm build` is clean with no chunk warning.

### Browser check (real run)
- **Setup:** the lab on port 8455 with a temporary data folder. Dataset and tokeniser made from the sample text, then a 4-layer, width-128 run on the CPU. Driven with Playwright Chromium at deviceScaleFactor 2, in light and dark.
- **Carry-on exercised:** the server was restarted mid-run, which stopped the run cleanly; I then carried it on, so the rewind of hardware rows was exercised for real.
- **No errors:** no console errors, and no request to any host other than localhost.
- **Meter:** reads, for example, "The lab is using 49% of the processor and 636 MB of memory of 16.9 GB."
- **Fixes from the screenshots:**
  - the free-disk axis ticks all read "59.6" (now three decimals);
  - a false 0% first processor reading (now `null`);
  - the folder's sparse readings got dots;
  - "Peak so far process memory" became "Process memory, peak so far".
- **Screenshots:** `task-32-hardware.png` (the Hardware section, light) and `task-32-header.png` (the header meter, light). I checked the dark-theme versions by eye; they were not saved.
- The server I started was stopped.

## Not verified on real hardware
This container has no GPU. I could not run:
- **`mps`:** that `torch.mps.current_allocated_memory`, `driver_allocated_memory` and `recommended_max_memory` return sensible values on an Apple-silicon Mac, and that calling them from the sampler thread while training runs on another thread is safe.
- **`cuda`:**
  - `torch.cuda.memory_allocated`, `memory_reserved` and `get_device_properties` when called from the sampler thread;
  - the format of `str(props.uuid)`: I assumed it lacks the `GPU-` prefix and add one when missing;
  - that real `nvidia-smi` accepts `--id=GPU-<uuid>` and prints `"37, 64"` for the query used;
  - MIG devices.
- How busy the GPU is and its temperature never come from a real card here. All of the above is tested only against doubles and a fake `nvidia-smi` script. The Mac check should be added to the owner-check-on-Mac bead.

## Concerns
1. **Charts use the existing hand-made `LineChart`, not Observable Plot.** Nothing chart-related is installed in `web/`. These are line charts over steps, which `LineChart` already does with reference lines, a keyboard readout and a text legend, and web-context.md says to reuse it where it fits. Adding Plot only for this would add a second charting style. If the controller wants Plot for new charts by default, the change is confined to `HardwareCharts`.
2. **Compare runs and `SeeElsewhere` do not exist yet** (Tasks 15 and 25 build them). The speed and peak-memory columns, the optional speed chart and the `SeeElsewhere` links were therefore not built. The data they need is in place (`RunInfo.hardware_summary`, `GET /api/runs/{id}/hardware`). TensorBoard and Weights & Biases are mentioned in the explain text only. Tasks 15 and 25 should pick these up.
3. **Lazy Runs route:** making the Runs route load lazily is a small change beyond the brief, made to keep the build warning-free.
4. **The speed chart appears twice:** in "Speed and gradient norm" and in Hardware, so that a slowdown can be read beside its cause, as spec S asks. I did not remove the existing one.
5. **Header meter's device:** the meter takes its device from the first `/api/hardware` answer; events do not carry the device. Only `device` is affected, and it is not displayed.
6. **Peaks are sampled every 2 s:** brief peaks can be missed. The summary docstring and the explain text both say so.

## Files changed
New: `server/modellab/hardware.py`, `server/tests/test_hardware.py`, `web/src/app/HardwareMeter.tsx`, `web/src/app/HardwareMeter.test.tsx`, `web/src/features/runs/Hardware.tsx`, `web/src/features/runs/hardware.ts`, `web/src/features/runs/Hardware.test.tsx`.
Modified: `server/modellab/training/{worker,runs,routes}.py`, `server/modellab/source/excerpts.py`, `server/pyproject.toml`, `server/uv.lock`, `THIRD-PARTY.md`, `docs/glossary.md`, `web/src/api/{types,events}.ts`, `web/src/app/{Layout.tsx,Layout.css,routes.tsx}`, `web/src/components/format.ts`, `web/src/content/explain.ts`, `web/src/features/runs/{RunView,RunHeader}.tsx`, `runs.css`, `Runs.test.tsx`.
Not touched: `server/modellab/datasets/`, `training/loop.py`, `model/`.

---

## Fix round 1

Commit: `c39f95c` Hardware: review fixes (disk guard thresholds, live training time, peaks).

**Commit hygiene:** the other agent (Task 37) had uncommitted hunks in `training/worker.py`, at the import, `TrainInputs`, `prepare_inputs` and `create_runs` hunks. I split `git diff` into hunks, kept only mine, staged them with `git apply --cached --recount`, checked that the staged file parses and contains none of their lines (`token_source`, `TokenSource`, `_recorded`), and committed from the index. Their changes are still uncommitted in the tree. Every pytest run used a private `--basetemp` under my scratchpad.

### Important 1: live "Training for" on carried-on runs
- Each row now carries `elapsed_s`: seconds since this sampler (this session) started, on `time.monotonic()`.
- `trainingSeconds(rows, earlierSeconds)` in `web/src/features/runs/hardware.ts` gives the earlier sessions' stored duration (the `hardware_summary` the server wrote when the run last ended) plus the latest row's `elapsed_s`. This matches how the server's summary is built.
- Rows without `elapsed_s` (from before this fix) fall back to summing the gaps between readings, each capped at 6 s.
- **Test** (`counts training time over sessions…`): two sessions a day apart give 14 s; old rows a day apart give 10 s, not a day. `summariseSoFar` with 60 s from earlier sessions gives 63 s.

### Important 2: low-disk thresholds and outcomes (controller's ruling)
- **Thresholds:** `hardware.WARN_CHECKPOINTS = 3` and `STOP_CHECKPOINTS = 2`, so the stop's own save fits with one to spare. Updated with them: the warning text ("less than three more checkpoints"), the stop message ("less than two checkpoints"), the chart note, the explain text, the module docstring, and the brief wording in `docs/superpowers/plans/2026-11-28-deeper-look.md`. The copy in `.superpowers/…/task-32-brief.md` is also updated; that folder is git-ignored.
- **What counts as the low-disk outcome:** only an error whose chain (`__cause__` and `__context__`) holds an `OSError` with `ENOSPC` or `EDQUOT` (`worker.is_disk_full`). That outcome, or a clean stop after the guard asked for one, ends `stopped` with `disk_low` and removes the partial save. Any other exception after the guard fires stays `failed` with its real error.
- **Queue:** it is held only when the run's recorded end is that `stopped`/`disk_low` outcome. A run that finishes before hearing the guard, or fails otherwise, hands over as usual.
- **Tests:**
  - guard thresholds: warns at 299 of 100 per checkpoint, stops at 199;
  - the real GPT run warns at 2.5 checkpoints and stops at 1.5, with the stop's checkpoint saved;
  - `FullDiskKind` now raises `OSError(ENOSPC)` and ends stopped/`disk_low` with no `.tmp` left;
  - new: an unrelated `RuntimeError` after the guard fires ends `failed`/`training_failed`;
  - new: `is_disk_full` on ENOSPC, EDQUOT, chained, EACCES and a plain RuntimeError;
  - new: a run that never asks to stop (`DeafKind`) finishes, and the queued run then starts.

### Minors
- **Thinning keeps peaks.** Rows other than the folder-measuring ones are thinned by buckets, keeping each bucket's highest and lowest `rss_bytes` and `gpu.allocated_bytes`. The run's overall peaks are always kept too, even when one falls in a folder-measuring row. The live "peak so far" therefore equals the stored peak. Test: 9,000 rows with a spike, a GPU spike, a dip, and the peak in a folder row; all are kept within 2,000.
- **Guard before the append:** `record` runs `guard.check` before writing or publishing the row. Each kind of failure to record a row is logged once, by exception type (test: alternating `OSError` and `ValueError` logs exactly one of each).
- **Hint depends on a checkpoint existing.** It is built when the run ends, in `_low_disk_error`: "carry the run on from its checkpoint at step N", or "start the run again (it has no checkpoint to carry on from)". The GPT test checks the step named.
- **Processor share:**
  - The sample records `torch_threads` (`torch.get_num_threads()`), `logical_cores` and `physical_cores`.
  - The page says "100% is all N of this machine's hardware threads busy all the time (C cores, each running K threads). PyTorch computes with T threads, so a run that keeps them all busy shows about P%."
  - Figures are now labelled "PyTorch compute threads" and "Process threads, all told".
  - **Correction to the review's premise:** this lab does not use PyTorch's default thread count. `config.torch_threads()` gives PyTorch half of `os.cpu_count()` (half the hardware threads) unless `MODELLAB_THREADS` is set. So the ~50% comes from that setting, on any processor, with or without two hardware threads per core. The text says so, and also explains hardware threads against cores.
  - Glossary entry added: "Hardware threads (logical cores)".
- **Explain text:**
  - The overhead is stated as measured on a CPU machine without `nvidia-smi` (well under a millisecond per reading).
  - On NVIDIA, each reading may start `nvidia-smi`, at most every two seconds, at a cost not measured here.
  - Mac: PyTorch has no way to ask how busy Apple's GPU is; Activity Monitor → Window → GPU History shows it. The server's `MPS_NOTE` and the web fallback say the same.
- **Time base:** the client deduplicates on (step, t) together, so a reading whose wall-clock time stepped back is kept. Test: the clock is set back between readings.
- **Screenshot retaken from a fresh run** (lab started from a clean worktree at `c39f95c`). The first row's `cpu_percent` is `null`, absent rather than zero; the second is 49.75. The chart starts at about 50% with no zero point. `task-32-hardware.png` and `task-32-header.png` were replaced. No console errors and no outside requests, in either theme.
- **e2e** (`pnpm --dir e2e exec playwright test --trace off`):
  - In the main working tree: 3 failed, all at the shared dataset/tokeniser step, before any run page. Making a tokeniser hit a 500 with `FileNotFoundError`, in the code the other agent is changing (uncommitted `datasets/encoded.py`, `tokenisers/encode_process.py` and others).
  - In a clean worktree at `c39f95c` (fresh `uv sync`, offline `pnpm install`): **3 passed (23.3 s)**.
  - "A reload in the middle of a run carries on with the live view" reloads `/runs/<id>`, so direct navigation with the lazy Runs route works.
  - The worktree was removed afterwards.

### Test runs
- `uv run pytest tests/test_hardware.py -q --basetemp=…` → `46 passed in 6.95s`.
- `uv run pytest tests/test_runs_api.py tests/test_queue.py tests/test_runs.py tests/test_source.py tests/test_docs.py -q --basetemp=…` → `108 passed in 15.70s`.
- Full suite at `c39f95c` in the clean worktree: `uv run pytest -q --basetemp=…` → **`981 passed, 15 deselected in 141.04s`**.
- Web: `pnpm test` → `341 passed`. `pnpm typecheck` is clean, and `pnpm build` is clean with no chunk warning.

### Still unverified on real hardware
Unchanged from the first report: no `mps` or `cuda` here. Also unverified: the cost of `nvidia-smi` per reading, and whether `torch.get_num_threads()` from the sampler thread reports the same as in the training thread. It should, since the setting is process-wide.

---

## Fix round 2

Commit: `58291ca` Hardware: a save that runs out of disk is a low-disk stop, judged by the disk.

**Commit hygiene:** during this round the shared index held the other agent's staged work (19 files under datasets/, tokenisers/, training/{loop,one_step,worker}.py and inspect/; their unstaged hunks were also in `worker.py`).
- I briefly applied my `worker.py` hunks into that shared index. I took them back out exactly (`git apply --cached -R` of the same patch, and `git restore --staged` for my own whole files), and checked their 19 files were staged as before.
- I committed through a private index (`GIT_INDEX_FILE`, built with `git read-tree HEAD`): my whole files, plus only my `worker.py` hunks from `git diff HEAD`. The staged `worker.py` has none of their lines (checked for `trained_on`, `_recorded`, `TokenSource`, `token_source` and `pipeline`).
- Afterwards I set the shared index for my paths to the new HEAD, and re-applied my hunks on top of their staged `worker.py`. As a result their `git diff --cached` shows only their own changes, never a reversal of mine.
- All pytest runs used private `--basetemp` folders.

### Important: a save that runs out of disk (controller's ruling)
- **Reproduced:** `torch.save(obj, "/dev/full")` raises `RuntimeError('[enforce fail at inline_container.cc:671] . unexpected pos 704 vs 598')`. Its `__context__` is `RuntimeError('basic_ios::clear: iostream error')`, and there is no errno or `OSError` anywhere in the chain.
- **The worker now asks the disk when a run fails** (`TrainingWorker._ran_out_of_disk`). The outcome is the low-disk one when:
  - the exception is an `OSError` with ENOSPC or EDQUOT, or
  - at that moment the free space on the run folder's filesystem (`hardware._disk_free`) is below one checkpoint's worth. The space is measured before the partial save is removed.
- **That outcome:** `stopped` with `disk_low` (the guard's message if it fired, otherwise "…ran out of space while it was saving"). `detail` holds the real exception text plus the free space and the size of a checkpoint. The queue is held. The exception is also in the log via `logger.exception`.
- **Anything else** is `failed` with its real error.
- **Partial saves** (`.tmp` in `checkpoints/` and `snapshots/`) are removed whenever a run ends with an error of any kind.
- **Size of one checkpoint:** the same estimate the guard uses (`self._checkpoint_bytes`: the kind's estimate, otherwise the latest checkpoint file), reset at each launch.
- `training/loop.py` is unchanged.
- **Web:** `ErrorInfo.detail?` is added. The run header's stopped box shows "What failed: …".
- **Tests** (`test_hardware.py`, the last three skipped when `/dev/full` is absent):
  - `test_torch_save_on_a_full_disk_raises_a_plain_runtime_error` pins the real exception type: a `RuntimeError`, not an `OSError`, which `is_disk_full` does not match.
  - `RealSaveKind` leaves a part-written `.tmp`, then calls the real `torch.save` onto `/dev/full`. The sampler runs at its default interval, so the guard never fires and the classification is tested on its own:
    - with free space faked at half a checkpoint: `stopped`/`disk_low`, `detail` contains "unexpected pos", the hint names step 1, checkpoint 1 is kept, no `.tmp` is left, and the queued run stays queued;
    - with plenty of free space: `failed`/`training_failed` with the real message, no `.tmp` is left, and the queued run starts and finishes.
  - The round-1 test "another failure after the guard fired" now sets free space to 1.5 checkpoints: under two, so the guard stops the run, but over one, so the disk had room. The `RuntimeError` ends `failed`, and its `.tmp` is removed.

### Minors
- **Thinning:**
  - The memory extremes now take half the budget, from buckets of each one's lowest and highest process and GPU memory. The rest of the limit is filled with evenly spaced rows, and the overall peaks are still always kept.
  - New parametrised test: with memory unread or flat, 9,000 rows thin to between 1,000 and 2,000, with no gap wider than twice the average spacing.
  - The existing peak test still keeps the spike, the GPU spike, the dip and the peak in a folder-measuring row.
- **Training time across a carry-on:**
  - Every row carries `session`: the sampler's id, 12 hexadecimal characters.
  - The summary records the `session` whose time it last took in. The worker writes it; the server test checks it equals the run's rows' session.
  - `trainingSeconds(rows, earlier, countedSession)` adds the latest row's `elapsed_s` only when that row is from a session the summary has not counted. Right after a carry-on, before the new session's first reading, only the stored time is shown.
  - The web test covers that window and the full two-session sum.
- **Stale text fixed:**
  - `hardware.py` module docstring: "PyTorch has no way to ask how busy Apple's GPU is … (macOS shows how busy in Activity Monitor)";
  - `types.ts` `GpuSample.note` comment;
  - the comment in the GPT low-disk test ("still under three checkpoints").

### Test runs
- Hardware tests during the work: `51 passed in 6.97s`.
- `test_runs_api.py`, `test_queue.py`, `test_runs.py`: `70 passed in 14.76s`.
- Clean worktree at `58291ca`:
  - full server suite → **`986 passed, 15 deselected in 222.18s`**;
  - `test_hardware.py` alone → `51 passed in 7.09s` (slowest test 2.26 s);
  - web: `pnpm test` → `341 passed`; typecheck clean; build clean with no chunk warning.
- **The suite took 222 s, over the 180 s budget.** It had 981 tests in 141 s at the round-1 commit; this commit adds 5 tests that take under a second together. The load average was 4.1 on this 4-core machine, with the other agent's work running, so I put the rise down to load. Worth re-timing when the machine is quiet.
- The worktree was removed afterwards. e2e was not re-run this round: no route or screen changed, only the stopped box's extra line.
