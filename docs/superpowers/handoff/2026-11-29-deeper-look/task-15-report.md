# Task 15 report: Runs — compare, experiment page, delete, disk, queue

Commits on `claude/friendly-edison-ja2seg` (BASE 431b7f0):

- `319e0e4` Runs: compare, experiment page, delete, disk and queue; phone-width layout
- `a4b1d54` Runs, datasets, tokenisers: list tables scroll inside themselves at phone width
- `6780ee6` Runs: name a long run of snapshot steps without implying the checkpoints among them

Another agent's commit, `693b9a5` (data pipeline review fixes), landed between my first and second commits. I touched no server files.

## What was built

### Runs list (`RunList.tsx`)
- Each row has a checkbox ("Compare run <id>"). "Compare selected" is enabled once two or more runs are ticked, and opens `/runs/compare?ids=a,b,…`.
- A queued run says "next in the queue" or "second in the queue". The wording reuses `ordinal` from `train/queue.ts`.
- Each run shows its experiment as a link to `/experiments/:id`, with its role (baseline or variant).
- A new Disk column shows `disk_bytes`, or "not measured" when the server sent none.
- The "Parts removed" marker from Task 14 is kept.
- The table now sits in `.table-scroll`.

### Compare runs (`CompareRuns.tsx`, `compare.ts`; route `runs/compare`)
`CompareView({ids})` is the comparison on its own; the experiment page reuses it. It reads each run and its `/losses`, never `/metrics`. Live `run.step` and `run.eval` rows for the compared runs are appended to `["runs", id, "losses"]`; a change of status refetches through the `["runs"]` prefix.

- **Loss chart.** One `LineChart`, with a training series and a validation series per run, by step or by tokens seen (`step × tokens_per_step`). "Tokens seen" is disabled when a run's `tokens_per_step` is null.
  - Runs are told apart by colour and by a dash pattern. Training is the faint line; validation is drawn with a dot at each evaluation.
  - The legend names every series with its last value, and serves as the chart's text alternative.
- **Final losses.** A table of the last evaluation's training and validation loss, the lowest validation loss with its step, and from `hardware_summary`:
  - mean tokens/s, peak process memory and peak GPU memory;
  - "not recorded" for older runs, "when it ends" for an active run, "no GPU used" on the CPU.
- **Settings that differ.** `settingsDiff(runs, defaults)` is pure. Labels come from the kind's fields, and switches are shown as on/off in the form's sense. A setting a run leaves out takes the field's default, so an old run does not look different from a new one.
- **What the runs trained on.** `trainedOnDiff` adds rows for the dataset fingerprint, cleaning steps, tokeniser file and sampling where they differ. A "Before you compare" note (role note) appears when:
  - the data differs: the losses are not directly comparable;
  - the tokenisers differ: a loss per token is not on the same scale. There is no per-character figure from the server, so only the warning is shown;
  - a run did not record what it trained on.
- **Samples.** A slider moves over the union of the runs' evaluation steps. Each run shows its sample from the evaluation nearest the chosen step, labelled with that evaluation's own step.
- **States.** Fewer than two ids shows an empty state with a "Choose runs" link. There are loading states for the runs and for the losses, an error state with retry (a 404 is shown with its hint), and a "No evaluations yet" state. The `compare_runs` ExplainPanel is new.

### Experiment page (`ExperimentPage.tsx`; route `experiments/:id`, lazy)
- **Top of the page.** The question, "What to look for", and a link to the panel named in `where`: `#compare-loss` or `#compare-samples` on the comparison below.
- **The two runs.** A table of both runs' live status: role, link, status, queue place, and step N of M. The step comes from the run list, which the layout keeps live.
- **Your result beside the measured one.** Shown only when both runs have finished. It is a table of every measured number:
  - the measured baseline and variant, each as mean (lowest to highest);
  - your baseline and your variant, worked out from `/losses` exactly as `scripts/calibrate_experiments.py` does for `val_loss`, `train_loss`, `first_val_loss`, `best_val_loss`, `val_rise_from_best`, `largest_rise` and `early_rise`;
  - "not worked out here" for word shares, gradients, seconds and per-character figures.

  Under the table come "When this was measured: <summary> (<settings>)" and "Your runs: <dataset>, tokeniser, seed". Each measured check is written as "In every seed, … In your two runs it holds / does not hold / cannot be checked here: <numbers>". It declares nothing beyond what the numbers say.
- **Runs that did not finish** get a note (role note):
  - stopped or interrupted: the losses end early and are not comparable with the measured result;
  - failed: the error, and for `loss_not_finite` that a run which broke down counted as an infinitely high loss when this was measured;
  - deleted: there is nothing to compare the other run with.
- **Rest of the page.** "Why it happens", the `CompareView` of both runs, and the `experiments` and `compare_runs` explain panels.
- **States.** Loading, an error with its hint (`experiment_not_found`), and "Both runs have been deleted".
- **Sources.** The page's wording comes from the experiment record; `measured` comes from the catalogue entry (`catalogueQuery`). The query key is `["runs","experiments",id]`, so a run's status change refreshes it.

### Delete (`DeleteRun.tsx`, in a new "Delete" section of the run page)
- **Delete this run.** Opens a confirmation (group "Delete this run?") naming:
  - the folder `runs/<id>/`;
  - its N checkpoints, M snapshots, metrics and samples;
  - the disk it frees (`disk_bytes`);
  - that it cannot be undone;
  - the run's place in its experiment, if any.

  The page is left only when the server has confirmed. The list then refetches (`["runs"]` exact) and so do the experiment pages; nothing is optimistic.
- **Delete the snapshots.** Shown only when the run has some. The confirmation lists the steps, says the checkpoints are kept, and gives "about X" freed: the kind's own disk estimate for one snapshot (`POST /api/kinds/{kind}/estimate` with the run's config) times the number of snapshots. Afterwards it says "Deleted N snapshots, freeing X", from the server's before and after `disk_bytes`.
- **Refusals.** `run_in_progress` and `run_queued` (409) are shown inside the confirmation with their hint.

### Shared changes
- **`formatBytes`.** GB to one decimal; whole MB from 10 MB; one decimal under 10 MB; kB under 1 MB (one decimal under 10 kB); bytes under 1 kB. The unit is chosen by the rounded value, so 999,999 bytes reads "1.0 MB". It has its own tests (`components/format.test.ts`).
- **`LineChart`.** Gains an optional `dash` on a series. It is drawn on the line and on the legend swatch, which becomes a short dashed SVG stroke. This is an addition, not a rewrite, and has a test.
- **`api.delete`** is added, with tests. **Types** added: `RunLosses`, `RunLossEval`, `TrainedOn` and `RunDeleted`.
- **Header.** `activeRun` now prefers the running or paused run over a newer queued one; before this, the header could name a queued run while another trained. A queued run's label reads "Queued", not "Starting", in the header and on run statuses. Both have Layout tests.
- **Phone width (`Layout.css`).** Below 48rem the shell becomes one column:
  - the header wraps (brand and theme, then the status line) and does not stick, so `--header-height` is 0 there;
  - the navigation is a wrapping row of links, with the data folder under it.

  The Datasets and Tokenisers lists and the checkpoint list are wrapped in `.table-scroll`.

## Tests

`cd web && pnpm test && pnpm typecheck && pnpm build`: **41 files, 424 tests passed**. Typecheck and build are clean, and the test output has no warnings or stderr.

New test files:
- `compare.test.ts`: `settingsDiff` (only differing keys, empty for identical configs, defaults, `trained_on` excluded); `lossSeries` (one training and one validation series per run, colour and dash, x by tokens = step × `tokens_per_step`); `nearestEval`; `trainedOnDiff`; `measureOf`; `checkHolds`; `runLabel`.
- `CompareRuns.test.tsx`: the list (queue, experiment link, disk, checkboxes, Compare selected); loading, empty, error; `/losses` and never `/metrics`; four series and the token axis; the final-losses table with "not recorded"; only the differing settings; different-data warning; samples at the nearest evaluations; a live evaluation appended.
- `ExperimentPage.test.tsx`: loading, 404, both runs deleted; question, look-for, why and both runs' status; the where link; result beside the measured one, with the check; stopped and failed notes.
- `DeleteRun.test.tsx`: asks first and names what goes and the disk; DELETE, then leaving the page; Keep it; a 409 shown with its hint; snapshot delete with the estimate and what it freed; a queued refusal; no button without snapshots; step wording.

Changed test files: `format.test.ts`, `LineChart.test.tsx`, `client.test.ts`, `Layout.test.tsx`, and `Train.test.tsx` (two expected figures, "3 MB" → "2.6 MB" and "4 MB" → "3.5 MB", which follow from the formatter change).

### TDD evidence
- **RED**: `pnpm exec vitest run src/components src/features/runs`, after writing the tests and before any implementation.
  - Result: 6 files failed, 15 tests failed.
  - `compare.test.ts`, `ExperimentPage.test.tsx` and `DeleteRun.test.tsx` could not resolve `./compare`, `./ExperimentPage` and `./DeleteRun`.
  - `formatBytes` gave "3 MB" where "2.6 MB" was expected, and "0.4 MB" where "431 kB" was expected.
  - The LineChart path had no `stroke-dasharray`.
  - All 11 CompareRuns tests failed: no "Loading the runs…", no region "Loss", and so on.
  - These failures were expected: none of it existed.
- **GREEN**: the same command passed, then the full suite (424).
- **Caveats**:
  - The `activeRun`/"Queued" tests and the `api.delete` tests were written alongside the change, not strictly before it.
  - The phone-width fix is checked in the browser (below), not in jsdom, which has no layout.

## Browser check (real server)

**Setup.**
- Server run from a clean `git worktree` of my commit, under the scratchpad, with its own `MODELLAB_DATA` and `PORT=8461`; the web app was built in the worktree.
- The built-in sample dataset and a character tokeniser.
- Driven with the pre-installed Playwright Chromium.
- Afterwards I stopped my server, removed the worktree and deleted the data folder.

**Experiment end to end.**
- I ran "Attention only (no MLP)" from the Train → Experiments tab with "Run both". It went to `/experiments/d1e7d19651a5`, with the baseline Running and the variant "next in the queue".
- Both runs finished (500 steps each).
- Result: your baseline **1.885** against the measured 1.893 (1.885 to 1.902); your variant **2.354** against 2.338 (2.265 to 2.395). The check "In your two runs it holds: 2.354 against 1.885."
- Mean speed 101,062 and 189,126 tokens/s; peak memory 480 and 487 MB; "no GPU used".
- I looked at it in light and dark: series, dashes, tables and samples read well in both.

**Compare.** I ticked both runs in the list and used Compare selected, then switched to Tokens seen. The chart reached 1,024,000 tokens, and "Settings that differ" showed only "No MLP".

**Delete.**
- The run page's confirmation read: "runs/64c3113fa825/ … 2 checkpoints, no snapshots, its metrics and samples. That frees 1.2 MB." Deleting went to `/runs`. The experiment page then said "The variant (run 64c311) has been deleted…".
- On a second, 100-step run with 8 snapshots: "It frees about 3.5 MB, from the model's size (441 kB a snapshot)", then "Deleted 8 snapshots, freeing 3.5 MB". The estimate matched what was measured.
- Deleting that run left the list with one row once the server confirmed. (The first script counted rows before the refetch landed; the second waited for the row to go.)

**390 px.** Before the fix, `/runs` had scrollWidth 401, `/train` 439, `/datasets` 402 (the header and the 200 px nav overlapping). After it, scrollWidth is **390** on:
- /runs, /runs/<id>, /runs/compare, /experiments/<id>;
- /train, /train/experiments;
- /datasets, /datasets/<id>;
- /tokenisers, /tokenisers/<id>;
- /explore, /chat.

Every page I opened had no console errors and no failed requests.

**Screenshots** (deviceScaleFactor 2), in this directory: `task-15-experiment.png`, `task-15-compare.png` and `task-15-runs-390.png`.

## Files changed
- **web/src/api:** `client.ts`, `client.test.ts`, `queries.ts` (`activeRun`), `types.ts`.
- **web/src/app:** `Layout.tsx`, `Layout.css`, `Layout.test.tsx`, `routes.tsx`.
- **web/src/components:** `LineChart.tsx`, `LineChart.test.tsx`, `Chart.css`, `format.ts`, `format.test.ts` (new).
- **web/src/content:** `explain.ts` (new topic `compare_runs`).
- **web/src/features/runs:**
  - new: `CompareRuns.tsx`, `ExperimentPage.tsx`, `DeleteRun.tsx`, `compare.ts`, `compareFixtures.ts`, plus `compare.test.ts`, `CompareRuns.test.tsx`, `ExperimentPage.test.tsx`, `DeleteRun.test.tsx`;
  - modified: `RunList.tsx`, `RunView.tsx`, `RunsScreen.tsx`, `queries.ts`, `runs.css`, `CheckpointList.tsx`.
- **Outside the runs folder:**
  - `features/train/Experiments.tsx`: `export` added to `measureName`, `capitalised`, `formatMeasure` and `spread`, nothing else;
  - `features/train/Train.test.tsx`: two byte figures;
  - `features/datasets/DatasetList.tsx` and `features/tokenisers/TokeniserList.tsx`: the table wrapped in `.table-scroll`.

## Concerns and server gaps
1. **The train folder was edited** (Task 14's fix round may touch it): four `export` keywords in `Experiments.tsx` and two expected figures in `Train.test.tsx`. Both are small and mechanical. A merge conflict is possible only if the same lines change.
2. **No loss per character from the server.** When tokenisers differ, Compare only warns. The experiment page shows "not worked out here" for `val_loss_per_char` and `best_val_loss_per_char`. A server figure (tokens per character of the validation split, per run) would let both pages show it.
3. **The optional speed chart was not built.** `/hardware` rows have no tokens/s, and per-step speed is only in `/metrics`, which the brief rules out for comparison. Mean speed is in the final-losses table. A per-run speed series would need `tokens_per_s` in `/losses`, or a field in the hardware rows.
4. **Where the trained-on data comes from.** Compare reads `config.trained_on`, which is what `GET /api/runs/{id}/trained-on` returns as `recorded`, rather than making N extra requests. The route did change under me in the working tree (another agent added `epochs_done` and `sampling_plan`). That changes nothing the comparison reads.
5. **The snapshot "frees about" figure is the kind's estimate.** It was exact in the real check, but it is not a measurement. For a kind without `disk_estimate`, or when the tokeniser is gone, the page says the amount is not known beforehand and gives the run's total.
6. **The phone layout is shared.** Below 48rem the header no longer sticks, and `--header-height` is set to 0 there, so Explore's and Chat's sticky parts stick to the top. I measured those screens at 390 (no sideways scroll) but did not review their narrow design in depth. Other wide tables (the vocabulary, the lens table, layer stats) were not over 390 on the data I had; a much larger vocabulary might still be.
7. **Run order on Compare.** "Compare selected" keeps the list's order (newest first), so an experiment's variant appears before its baseline there. The experiment page orders the runs baseline first.

---

## Fix round 1

Commits:
- `7977d4c` Runs: review fixes for compare, experiment page, delete and phone width
- `ddf6e7d` Layout: the phone header height is set in tokens.css, which loads after the layout's styles

Two other agents' commits sit between and around mine: `3f20cf2` and `059bc3d`. In the shared checkout, `types.ts` also held the other agent's uncommitted trace types. I staged only my two hunks: I built the file from HEAD plus my edits and wrote it to the index. I did not touch their Explore, CodeExcerpt or package files.

### Important findings

1. **Lists no longer scroll inside a 28rem box.** The new `components/TableScroll.tsx` uses `.table-scroll--sideways`: no height cap, `overflow-x: auto`, and `overflow-y: hidden`. Short cells (`__num`, `__mono`, `__meta`) keep to one line. It is used for:
   - RunList, DatasetList, TokeniserList and CheckpointList;
   - FinalLosses and SettingsThatDiffer;
   - the experiment page's StatusTable and YourResult.

   `.table-scroll` keeps its old meaning wherever else it is used.

2. **Scroll regions are reachable and labelled.** TableScroll is `role="region"` with `aria-label` set to the table's caption, and has a visible focus ring. It is a tab stop (`tabIndex=0`) only while it overflows:
   - the overflow is measured on mount and by a ResizeObserver on the box and the table;
   - where nothing can be measured, it is not a tab stop.

   In the browser at 390 px, "Final losses and speed" overflowed and was a tab stop: Tab reached it, and six ArrowRight presses scrolled it 240 of 688 px. "Settings that differ" fitted and was not a tab stop. Tests: region and label; focusable while overflowing; not a tab stop while it fits.

3. **The runs list is readable at 390 px.** Below 48rem (`useNarrowScreen`, using `matchMedia`, the same breakpoint as the shell), each run is a stacked list item:
   - checkbox, id on one line (mono), and status with queue place;
   - the experiment link and its role;
   - a two-column `dl`: Steps (with bar), Last validation loss, Model (and parts removed), Disk, Started.

   The table is kept on wider screens. I retook `task-15-runs-390.png` with three runs (one running, the experiment's two) and looked at it: every id and name is on one line and each figure is named. scrollWidth is 390. Test: "Runs list on a phone" (stacked items, named figures, no table).

4. **Delete confirmation focus.**
   - Opening moves focus to the question's heading (an `h3` with `tabIndex=-1`; the group is labelled by it).
   - Escape (when not busy) or Keep closes it and returns focus to the button that opened it.
   - After a snapshot delete, focus moves to the status line saying what was deleted (`role=status`, `tabIndex=-1`).

   Tests for each move. In the browser at 390 px: focus was on the `H3` on open, and on the `BUTTON` "Delete this run" after Escape, with the question closed.

### Checks the reviewer asked about (both real)

- **(a) Skip link.** It was visible at 390 px: `inset-block-start: calc(-1 * var(--header-height))` became `0` once the token was 0. It now sits at `top: 0` with `transform: translateY(-120%)` until focused. Recorded at 390 and 1440: top -35, bottom -6 before focus; top 4, bottom 34 when Tab focuses it.
- **(b) Sticky parts.** My `--header-height: 0rem` override in `Layout.css` never applied: `tokens.css` is imported after `App` in `main.tsx` and won. So Explore's `.pipeline` stuck 44 px down under a header that had already scrolled away. The override now lives in `tokens.css`.
  - Recorded at 390 after scrolling 1500 px: Explore's bar sits at top 0 (114 px tall) and the page is 390 wide.
  - Chat's `.chat-side` is not stuck to anything in one column: it follows the conversation, its top stayed at 675 and it overlaps nothing.

### Minor findings

- **Runs made before the record** are compared by the `dataset_id` and `tokeniser_id` they name, with the specific warnings ("trained on different datasets…", "different tokenisers…"). When the ids match, the warning says whether the text was exactly the same cannot be told. Test added.
- **Types.** `TrainedOn.sampling_plan` and `KindEstimate.data` are typed as `SamplingPlan`, as `shards.sampling_plan` returns it at HEAD (mode, train_tokens, tokens_per_step, tokens_per_epoch, steps_per_epoch, epochs, summary). The Train estimate panel shows "Against the training text: <summary>" (`train/Estimate.tsx`), with a test.
- **Four decimals.** `measureOf` rounds to four decimals, as the calibration keeps its numbers, before any check. Test added.
- **A run that broke down (`loss_not_finite`).** The reviewer's premise was not quite right, and neither was my earlier note. `calibrate_experiments.py` (`train` → `summarise` → `metric`) does not treat a run that broke down as infinite outright. It keeps the losses of the evaluations made before the break, and only a number the run never reached (`None`) counts as infinite.
  - New `brokenMeasureOf` does the same.
  - The note now says so, and when the other run finished, "Your result beside the measured one" is shown and judged that way: "The variant broke down at step N…", and "infinite (none before it broke down)" for numbers it never reached.
  - Tests for both cases.
- **Compare selected** now orders the runs oldest first (`oldestFirst`, by `created_at` then id), whatever order they were ticked in. Test added; confirmed in the browser (baseline first).
- **Active runs.** For a running, paused or queued run, both delete buttons are disabled, with a visible reason linked by `aria-describedby`: "stop it first" or "waiting in the queue". The server-refusal handling is kept; its tests now use a run that started between the click and the request.
- **Fixtures.** `compare.test.ts` imports `trainedOn` from `compareFixtures`, and the fixture's `hardware_summary` has `session`.
- **RunList.tsx** is rewritten cleanly formatted. The repository has no formatter installed (no Biome or Prettier in `web/`), so this was by hand. The parts removed are worked out once per run.
- **Runs.test.tsx**: the doubled blank line is removed.
- **Screenshots** (deviceScaleFactor 2): `task-15-compare.png` (light), `task-15-compare-dark.png`, `task-15-experiment.png` and `task-15-runs-390.png`, all retaken.

### Tests

The shared checkout fails on the other agent's unfinished files: `explore/Walkthrough.test.tsx` imports `./flow` and `./Walkthrough`, which do not exist yet. So I ran the gates in a clean `git worktree` of `7977d4c`:

```
cd web && pnpm install --frozen-lockfile && pnpm test && pnpm typecheck && pnpm build
Test Files  42 passed (42)
     Tests  437 passed (437)
(no warnings or stderr; tsc clean; ✓ built)
```

`ddf6e7d` changes only `Layout.css` and `tokens.css`. Its build (`tsc --noEmit && vite build`) passed in the worktree, and that build was the one checked in the browser.

### Browser check

All of this was done on a real server from a clean worktree of the commits above, with its own `MODELLAB_DATA`, then stopped and removed. I also stopped the server left over from my first check, which my earlier `pkill` pattern had missed.

- Ran "Attention only (no MLP)" from the UI. Both runs finished: 1.885 against 2.354, the same as before.
- Compared the two runs, oldest first, in both themes.
- Checked at 390 px: the stacked runs list, the skip link, Explore's and Chat's sticky parts, the TableScroll tab stop and arrow-key scroll, and the delete question's focus and Escape.
- No console errors and no failed requests.
