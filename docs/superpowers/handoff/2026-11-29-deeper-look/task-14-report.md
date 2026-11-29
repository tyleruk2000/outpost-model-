# Task 14 report: Train — switches, snapshots, disk, experiments, queue

Commit: `431b7f0` Train: break-it switches, server estimate with disk, snapshots, queue, guided experiments

## What was built

- **Types (`web/src/api/types.ts`)** now match the server. `SettingField` gains `removes`, `group`, `look_for` and `why`, and `too_low`/`too_high` become optional because switches have none. `KindInfo` gains `abilities`. New types: `KindEstimate`, `DiskEstimate`, `EstimateRequest`. `GPTConfig` gains `snapshot_interval` and the six `use_*`/`tie_weights` switches. `RunInfo` gains `snapshots`, `steps_available`, `disk_bytes`, `experiment` (`RunExperimentTag`) and `queue_position`; `hardware_summary`/`warning` were already there. Guided-experiment types: `CatalogueEntry`, `Measured`, `MeasuredCheck`, `NewExperiment`, `ExperimentRecord`. `DatasetInfo` gains `status`/`error`; these are optional because older fixtures leave them out. `ArchInfo` gains `abilities`, `unavailable` and `has_mlp`. `RunSnapshotEvent` is added. New error codes: `queue_full`, `run_queued`, `needs_full_checkpoint`, `ability_unavailable`, `variant_tokeniser_needed`, `experiment_not_found`, `experiment_unreadable` and `dataset_not_ready`.
- **Form logic (`form.ts`)**:
  - `"switch"` is now editable and is held as "true"/"false" (the URL prefill and `retryAddress` carry it too).
  - `switchIsOn` and `switchValue` handle `removes: true`: ticking "No MLP" sends `use_mlp: false`.
  - `switchesOn(fields, config)` lists the switches that are on and is used for the run marker.
  - `twentySnapshots(steps) = max(1, steps // 20)`.
- **`BreakIt.tsx`** draws a "Break it" fieldset with one checkbox per switch. Each has its help, "What to look for" (`look_for`), "Why it happens" in a `<details>` (`why`), and a "removed" word beside a ticked switch, so the state is never shown by colour alone. A status line names the parts removed and says the run will be marked.
- **Estimate**: `POST /api/kinds/{id}/estimate` is called from TanStack Query with a 250 ms debounce. The key is `["train","estimate",kind,config]` and the previous answer stays up while the next loads (`keepPreviousData`). It is asked only when every setting is valid, and its refusal is shown in the panel. It gives the parameters, the device Auto will use (also used in the Auto option's label) and the disk ("2 checkpoints, 1 MB; 18 snapshots, 3 MB. 4 MB in all").
  - The client-side `parameterCount` and `autoDevice` were removed because they did not know about the switches. `estimateTrainingSeconds` now takes the server's parameter count.
- **Snapshots**: "Snapshot every" moves into the "Evaluations, checkpoints and snapshots" group, with an "About 20 across the run" button.
- **Queue (`queue.ts`)**: when a run is training or waiting, the form says "This will queue behind run X, which is training now…" (or "…behind run Y, third in line…" when others are waiting) and links to the run. The button reads "Add to the queue". `queue_full` and any other refusal are shown plainly by Start; a 409 refreshes the runs.
- **Guided experiments (`Experiments.tsx`)** is a second tab at `/train/experiments`, under a `nav` named "Train" with NavLinks. It has:
  - shared dataset and tokeniser pickers (ready only) and a line saying whether the runs will queue;
  - one list entry per catalogue item: the question, both runs' changes in the form's own labels, "What to look for", "Why it happens", and where to compare them;
  - separately, a "What happened when this was run" region with the summary and a table of every measured number (mean, then lowest to highest over three seeds, with shares as percentages). Under the table is the check that held in all three seeds, written as a sentence (`describeCheck`), and the settings it was measured on;
  - a variant-tokeniser picker for `characters_or_byte_pairs`, with byte-pair first; with no second tokeniser, Run both is disabled and there is a "Make a second tokeniser" link;
  - "Run both", which posts `{catalogue_id, dataset_id, tokeniser_id[, variant_tokeniser_id]}` and goes to `/experiments/:id`;
  - states: loading, error with retry, an empty catalogue, and no ready tokeniser. A refusal is shown inside the entry it is about.
- **Ready datasets only**: both tabs offer only `status === "ready"` datasets and say "N more datasets are not ready (still being built, or failed to build), so not listed". When none is ready, the screen says "No dataset is ready yet".
- **Run marker**: the runs list shows "Parts removed: No MLP" under the model column, and the run page shows "Built with parts removed: …". Both use `kindsQuery`, so a run made before switches shows nothing.
- **Explain topics**:
  - `break_it`, with the `block` excerpt: what each `if` leaves out, with shapes and the `8C² + 5C` of `12C² + 13C` MLP share. It says the look-for text is measured, and that layer norm and weight tying did not show the textbook effect at this size.
  - `snapshots`: how a snapshot differs from a checkpoint; that it cannot be carried on from or used for One step; the counting rule, including the checkpoint exception; the "about 20" arithmetic; the disk arithmetic (4 and 12 bytes a parameter, tied weights saved once, within 0.2%).
  - `experiments`: baseline and variant, same seed, queue order, look-for kept apart from the measured result, three seeds, and the effects that did not hold. It points to `docs/experiments.md`.
  - Every claim was checked against `gpt_kind.py`, `experiments.py`, `loop.py`, `routes.py` and `docs/experiments.md`.
- **Fixtures**: `fixtures/kinds.json` was regenerated from the real registry at HEAD (it was stale: no switches, no snapshot field, old wording). `fixtures/catalogue.json` is the real `CATALOGUE`.

## Tests

`cd web && pnpm test && pnpm typecheck && pnpm build`: **36 files, 360 tests passed**. Typecheck is clean, the build is clean, and the test output has no warnings.

New and changed tests:

- **`Train.test.tsx`**:
  - the switches render in the Break it group with help, look_for and why;
  - a switch sends `use_mlp: false` and the "Removed" line shows;
  - the estimate request carries the current config, including `snapshot_interval: 50` and `use_causal_mask: false`, and the disk figures show;
  - an estimate refusal is shown;
  - "About 20" gives 25, and 1 for 19 steps;
  - only ready datasets are listed, with the note;
  - the "No dataset is ready yet" state;
  - the queue notice and the post;
  - queuing behind the last waiting run ("third in line");
  - `queue_full` shown plainly.
  - The device test now gets its answer from the faked server estimate.
- **`Experiments.test.tsx`**:
  - the tab and `aria-current`;
  - loading, error and empty states;
  - each entry has its question, look-for and why, and a separate measured region with the table rows ("1.893 (1.885 to 1.902)", "46% (37% to 54%)") and the check sentence;
  - Run both posts exactly `{catalogue_id, dataset_id, tokeniser_id}` and navigates;
  - the queue notice;
  - a per-entry refusal;
  - the variant tokeniser is offered and posted;
  - Run both is disabled without a second tokeniser, and without any tokeniser;
  - `describeCheck` wording.
- **`form.test.ts`**: switches parse and build, `removes` semantics, `switchesOn`, and `twentySnapshots`.
- **`Runs.test.tsx`**: the list marker and the run-page marker.
- **`estimate.test.ts`**: the `parameterCount` tests were removed with the function; the timing tests pass parameters in.

### TDD evidence
- **RED**: `pnpm exec vitest run src/features/train src/features/runs/Runs.test.tsx`, after writing the screen tests and before the components existed. Result: 12 failed (10 in Train, 2 in Runs: "shows the break-it switches…", "asks the server for the estimate…", "says the run will queue behind…", "shows plainly that the queue is full", "marks a run built with parts removed", and so on). `Experiments.test.tsx` failed to load because it imports `describeCheck` from `./Experiments`, which did not exist yet. These failures were expected: none of the behaviour existed.
- **GREEN**: the same command gave 86/86 passing, then the full suite gave 360/360.
- **Caveat**: I wrote the `form.ts` switch helpers just before their unit tests, so those had no separate RED.

## Browser check (real server)

I ran the server from a clean `git worktree` of HEAD in the scratchpad (`PORT=8417`, its own `MODELLAB_DATA`), serving this branch's built web app. I made the built-in sample dataset and a character tokeniser, then drove it with Playwright Chromium in light and dark at 1440×1000 and 390 wide. Afterwards I stopped that server (only my own task) and removed the worktree and data folder.

- Tick "No MLP" and click "About 20": the real estimate reads 41,664 parameters, cpu, "2 checkpoints, 1 MB; 18 snapshots, 3 MB. 4 MB in all". The parameter count matches `docs/experiments.md`. The snapshot field shows 25, and a keyboard Space toggles a switch.
- "Start training" opened the run page with "Built with parts removed: No MLP". The runs list row reads "Parts removed: No MLP". Back on /train the notice and button read "Add to the queue".
- On the Experiments tab, "Both runs will queue behind run 7ce227". Run both went to `/experiments/851242b3328f`, and the server listed baseline queued q1 and variant queued q2 behind the running run.
- No console errors and no failed requests in either theme. Screenshots: `task-14-train.png` and `task-14-experiments.png` in the task directory.
- At 390 px wide the page scrolls sideways a little (scrollWidth 401). This also happens on `/datasets` (937) and `/runs` (401) and comes from the header items. The measured table sits inside `.table-scroll`. Not changed here.

## Concerns

1. **`/experiments/:id` does not exist yet** (Task 15 builds the experiment page). Until then, "Run both" correctly creates and queues both runs but lands on the app's Not found page. The path is one function, `experimentPath()` in `train/queries.ts`.
2. **`removes` is a boolean on the server, not a list of fields.** `gpt_kind._switch` sends `"removes": True`, meaning "the switch is on when the part is removed". I implemented that. No switch makes any other field stop applying, so there was nothing to disable. If a list form is planned, the server needs to send it first.
3. **Files outside the brief's list**: `runs/RunHeader.tsx`, `RunList.tsx`, `runs.css` and `Runs.test.tsx` (the brief asks for the marker "on the run page and list"; `retryAddress` now also carries booleans so a retry keeps its switches). I also added `abilities: []` to two Explore test fixtures because `KindInfo.abilities` is now required.
4. `formatBytes` (shared) rounds to whole MB above 1 MB, so small runs' disk reads "1 MB" or "3 MB". I left the shared helper alone.
5. The other agent is editing `server/modellab/kinds/gpt_kind.py` (it adds a `look_for` to a non-switch field). The form shows `look_for` only for switches. `fixtures/kinds.json` was taken from HEAD before that change.
6. Switching between the two tabs unmounts the form, so values typed on "A run of your own" are lost when you come back.

---

## Fix round 1

Commit: `5c217be` Train: review fixes (tokeniser roles, measured precision, estimate updating). It was made with `git commit -- <paths>`: only my 10 files, and no hunks from the other agents.

### What changed
- **Important 1 (tokeniser roles):**
  - The shared tokeniser picker on the Experiments tab now starts on a character tokeniser, and a line beside it says why (every result was measured with one).
  - For an entry with `needs: ["variant_tokeniser"]` there are two pickers: "The baseline's tokeniser (characters)", which offers character tokenisers only, and "The variant's tokeniser (byte pairs)", which offers byte-pair ones only. The baseline is the shared choice if that is a character tokeniser, otherwise the first character one.
  - When either kind is missing, the entry says what that run needs and links to "Make a character tokeniser" or "Make a byte-pair tokeniser", and Run both is disabled.
- **Important 2:** the `experiments` topic now says a context of 8, with as many tokens a step, "ended about the same as a context of 64, slightly lower (1.86 against 1.89)".
- **Break it intro:** both the component and the topic now add "unless the switch says otherwise". The topic names the two exceptions: six layers for no residual connections, and twice Tiny's learning rate for no layer norm.
- **Measured table:** each kind of number keeps one precision.
  - Losses have three decimals ("2.260").
  - Gradient norms have three significant figures ("0.0491"). A stored 0 shows as "<0.00001", because the catalogue keeps five decimals.
  - Shares are whole percentages, and seconds have one decimal.
  - The caption says losses are in nats per token, or per character where the measure says so, and that gradients are a block's gradient norm. The per-character rows' labels already say "per character".
- **Estimate while updating:**
  - While the panel shows the previous answer and the new one is being fetched (`isPlaceholderData && isFetching`), a live `role="status"` beside the title reads "Updating…". The section gets `aria-busy`, and the old figures are faded.
  - `sample_prompt`, `seed`, `learning_rate`, `warmup_steps`, `weight_decay`, `grad_clip`, `dropout` and `eval_interval` are left out of the query key. None of them can change the parameter count, the device or the disk. They are still sent, because the server checks every setting.
- **About 20 button:** when it is disabled, the reason shows as text under the field and is the button's accessible description. The `title` was removed.
- **Generic choice field (`sampling`):** confirmed that choice fields render generically. One small generic change: a field the form's groups do not list goes into the group its `group` names, if that is a known group, otherwise under "Other settings". Nothing specific to `sampling` was added.
- **`fixtures/kinds.json`:** now ends with a newline.

### Not changed, and why
- **Runs nits:** the doubled blank line in `Runs.test.tsx` (line 173) and `removed(run)` being computed twice per row in `RunList.tsx` are still there. The other agent is working in `web/src/features/runs/` now (new `compare*`, `ExperimentPage` and `CompareRuns` files), so per instructions I left `runs/` alone. Both are one-line fixes for whoever holds those files.

### New tests
- **Experiments:**
  - tokenisers in server order (byte-pair newest first) post `tokeniser_id` = the character one and `variant_tokeniser_id` = the byte-pair one;
  - choosing byte pairs in the shared picker still keeps characters as that experiment's baseline;
  - the correct "Make a …" link shows when either kind is missing;
  - gradients keep significant figures and show "<0.00001" (the no residual connections row);
  - the caption states units; loss precision is "2.260 (2.254 to 2.268)".
- **Train:**
  - the "Updating…" status and `aria-busy` show while the previous answer is up, then clear;
  - changing the learning rate and the seed sends no new estimate request;
  - a never-seen `choice` field with `group: "Training"` renders in the Training group with its options, and its value is sent;
  - the disabled "About 20" button has its reason as an accessible description;
  - the queue notice changes when a `run.status` event arrives. This test renders inside the real `Layout`, which refreshes the runs on the event; the notice and "Add to the queue" turn into "Start training".

### Gates
The shared checkout now holds the other agent's untracked Task 15 RED tests (`runs/compare*.ts`, `CompareRuns.test.tsx`, `ExperimentPage.test.tsx`, `components/format.test.ts`). They fail there, and so does typecheck, for reasons unrelated to this task. So I ran the gates on a clean worktree of HEAD (`431b7f0`) with only my 10 changed files copied in, then removed it:

```
cd web && pnpm test && pnpm typecheck && pnpm build
Test Files  36 passed (36)
     Tests  367 passed (367)
tsc --noEmit: clean
✓ built in 325ms
```

In the shared checkout, with the other agent's files excluded (`vitest run --exclude …compare* …CompareRuns… …format.test.ts`), all 367 tests pass. The only failing file there is their `ExperimentPage.test.tsx`, whose module does not exist yet.

I did not repeat the browser check for this round. Every change is covered by the tests above.
