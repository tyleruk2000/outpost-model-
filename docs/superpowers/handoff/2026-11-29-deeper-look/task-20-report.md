# Task 20 report: Runs — Timeline

Commits: `85ff793` (the timeline), `6a6b4e7` (count a step as read once any view has it; "passes over it" for one step).

## What was built

`/runs/<id>/timeline`, linked from the run page's Checkpoints section when the kind offers `timeline`.

- **Incremental reading (`timeline.ts`)**: one TanStack query per view (keys `["runs", id, "timeline", view, …]`). Its queryFn asks for `steps: null`, then keeps asking for the next 12 steps it hasn't read, using the latest answer's `all_steps` so a growing timeline is followed. After each answer it writes progress with `setQueryData`, so frames show as they arrive. Later requests send the first answer's token ids, and the attention requests also send its resolved position. The map sends `reference_step` from its first answer. A later chunk refused with `checkpoint_not_found` (nothing in it could be opened) counts those steps as missing and keeps the server's message. Other errors are thrown.
  - The queries use `staleTime: "static"`, so the `run.snapshot` invalidations during training never re-read a whole timeline.
  - A timeline left part-way, or stopped by an error, carries on from the cache (on remount, on "Try again", and on the app's own retry).
  - "Read the new steps" (shown when the run has saved past the last covered step) reads the last step again to learn the new `all_steps`, then fetches the rest. "Read the timeline again" (shown when steps are missing) starts over, including the map's reference.
- **Scrubber (`Scrubber.tsx`)**: a slider over the steps read so far, Back / Play / Pause / Next, and speeds 0.5–4×.
  - Keys: ←/→, Home and End anywhere except boxes, menus, listboxes, focusable charts and maps, or anything that already prevented the key. Space works the same way and also stays out of buttons and links.
  - While steps are still loading it shows "Read N of M steps", and Play waits at the last step read.
  - The chosen step (not its index) stays put while more arrive.
  - The scrubber sticks under the app header and stays at the top on a phone.
- **Map (`TimelineMap.tsx`)**: Explore's `VocabMap` is split into a query wrapper and a `VocabScatter` that takes points, fixed `bounds` and a `moving` flag. Its CSS moved to `explore/vocabMap.css` unchanged.
  - All frames are drawn within one range, so a change in spread shows.
  - While playing, the points glide between frames. During a glide, hovering reads nothing and the readout says the positions are drawn part-way, not read. With reduced motion or when paused, the map jumps straight to the real frame.
  - The panel says what the reference step is and that frames are never scaled. It shows the frame's fit and spread shown, with a note when the fit is above 0.5, and charts both over the steps. It says how many tokens are drawn (shown/of). The prompt's tokens are labelled, and the token chosen in the attention view is labelled most strongly.
- **Attention**: prompt box with Follow, layer and head pickers, and the prompt as a `TokenStrip` listbox (choosing a token re-requests with the ids and position) shaded by the step's row.
  - A readout gives where the token looks most and the entropy against the even spread `ln(n)`.
  - A `Heatmap` shows one row per step read; click a row to go to that step.
  - A `LineChart` shows entropy with a "spread evenly" reference line and a marker at the current step.
- **Surprise**: a passage form (the dataset preview, else the prompt) and a `TokenStrip` shaded on one scale across every step. The scale runs from 0 to max(ln V, the highest loss read), with a legend. The mean is charted with an `ln V` reference line.
- **Sample**: the sample from the evaluation nearest the step (from `/losses`).
- **Every step in figures**: a `TableScroll` table with step, mean surprise, entropy, fit and spread shown. The current row is marked; each step is a button that goes to it.
- **States**: run loading and error (with a link back to the run list if the run has gone), kinds loading and error, a kind without `timeline` (says so), no steps, fewer than three steps, each view's loading and error, a partial view with its error above it, notes for refused chunks, and a missing-steps note.
- **Fewer than three steps**: explains what Save every and Snapshot every do, links to the `snapshots` explanation, and gives a Train link filled with this run's settings and `snapshot_interval = floor(steps/20)`.
- **Teaching text**: new topics `timeline` (excerpt `attention`) and `timeline_map` (excerpt `embeddings`). The page also shows `attention` and `surprise`. Every claim was checked against `inspect/timeline.py` and `service.pca_points`.
- **Glossary**: new entries Entropy, Fit and Timeline, and "Snapshot every" now also mentions the timeline.
- **Shared-file changes** (additive, my hunks only): `api/types.ts` (timeline types and the `bad_steps` / `bad_reference_step` codes), `RunsScreen.tsx` (the route), `RunView.tsx` (the link), `content/explain.ts`, `explain/training.ts`, `explore/VocabMap.tsx`, `explore/explore.css` (the vocab-map rules moved out).

## Tests

- `timeline.test.ts` (7 tests): chunking order and progress writes; following a growing timeline; missing steps and refused chunks; resuming from the cache and re-checking a complete timeline; other errors passed on; helpers.
- `Timeline.test.tsx` (11 tests): request sequence (null, then the remaining steps with ids, position and reference_step); the progress count while later chunks are held; scrubbing while loading; each view showing the frame for the scrubbed step, plus the table row; keyboard (arrows ignored in the prompt box), and play / speed / pause / restart / stop at the end on fake timers; a head or token change re-requests attention only; a missing step listed and skipped; a timeline that grows; fewer than three steps (explanation, Train link, snapshots link); a kind without the ability; loading and error with Try again.

**TDD**: not followed in order. I wrote the implementation before the tests. As a substitute, I mutation-checked the tests:
- Making Play not advance fails the play test: `Tests 1 failed | 9 passed`.
- Dropping the ids / reference_step on later requests fails two tests: `Tests 2 failed | 8 passed`.

The files were restored afterwards.

**Gates** (run before the first commit):
- `cd web && pnpm test` → 55 files, 609 passed. Output had no warnings.
- `pnpm typecheck` → clean.
- `pnpm build` → no warnings. The main chunk is 444.6 kB (unchanged). A shared `VocabMap` chunk is 19.7 kB. No D3 is used.

After the fix commit I re-ran `vitest run src/features/runs/` → 170 passed, and `Timeline.test.tsx` → 11 passed.

`cd server && uv run pytest tests/test_docs.py --basetemp=<scratchpad>/pytest-task20` → 20 passed in 0.19 s.

## Browser check

I made a clean worktree of HEAD under the scratchpad and built its web app. The server ran on PORT 8391 with its own `MODELLAB_DATA`. I trained a Tiny run (500 steps, snapshot every 25), which saved 20 steps: 18 snapshots and checkpoints at 250 and 500. Playwright (Chromium, deviceScaleFactor 2):

- **Scrubbing while chunks arrive**: I held back every later-chunk request.
  - The page showed "Read 12 of 18 steps…" and two ArrowRight presses gave "Step 75, 3 of 12".
  - While the chunks were held I deleted `step_425.pt`, then let them through. The page ended at "Step 75, 3 of 17" with the note "step 425 could not be opened: its file was removed after the timeline listed it. The scrubber passes over it."
  - The first run showed "Read 0 of 19", which was wrong. That is fixed in `6a6b4e7` and covered by a test.
- **Playing the map**: during a glide the readout said "Between two saved steps: the points are drawn part-way, not read from either." Once paused it was empty and showed a real frame.
- **Changing the head** re-read attention: "Step 100: token 5 "e" looks most at itself (token 5) 30.3%… Entropy 1.44 nats".
- **The map's fit** falls from 0.62 (step 25) to 0 (step 500), and the spread shown is 0.42–0.66. This shows the early-frame caveat on real data.
- **No console errors or warnings.**
- **390 px**: scrollWidth 390 = clientWidth, so no page scroll.
- **Reduced motion**: no in-between frames ever appeared.
- **Dark theme**: the map and surprise views looked right.

Screenshots are in this directory: `task-20-timeline-map.png`, `task-20-timeline-attention.png`, `task-20-timeline-surprise.png`, `task-20-timeline-390.png`.

My server stopped cleanly on SIGTERM, and the worktree and data were removed. Three stale `python -m modellab` servers from an earlier Task 17 agent are still running (ports 8417–8419, their worktrees already deleted). I left them alone because they are not mine.

## Choices and concerns

- **The brief asked for four views; the controller described three**: I built all four. The sample uses `/losses`, not a timeline route.
- **Several files instead of the two the brief names** (`Timeline.tsx` and `Scrubber.tsx`): I also added `TimelineMap.tsx`, `TimelineViews.tsx`, `timeline.ts` and `timeline.css` so each file has one job. Timeline.tsx is about 430 lines.
- **Deviation from the plan — TDD**: tests were written after the implementation (see the mutation evidence above).
- **The scrubber covers steps any view has read**: a view that has not read the scrubbed step yet says "not read yet" or "could not be opened" rather than showing another step's frame.
- **A step deleted before the timeline is listed** never shows as missing. The server lists only files that exist, so that step simply isn't in `all_steps`. "Missing" only happens mid-load, as the controller described.
- **If the very first request of a view finds none of its 12 steps** (`checkpoint_not_found`), that view shows the error and has no `all_steps` to continue from. This is rare. Choosing explicit steps would mean thinning on the client.
- **The map's range covers the frames read so far.** It can widen as later chunks arrive, so the picture rescales once while loading.
- **Server gaps**:
  - There is no excerpt for the map's turning (`timeline.align`), so `timeline_map` shows the `embeddings` excerpt instead. Adding `align` to `source/excerpts.py` would let it show its own code.
  - The Train form has no stable anchor for a field, so "link to the field" is a pre-filled field plus naming its group.

## Fix round 1 (commit `c01a656`)

### Important findings

1. **Step keys did nothing in the real app.** Fixed. The check now looks only at the focused element, not the elements it sits inside (`Scrubber.tsx` `ownsKey`). Arrow keys stand aside for:
   - inputs, selects, text areas and contenteditable;
   - elements with role `listbox`, `option`, `slider` or `application`, or with `[data-own-arrows]`;
   - anything made focusable on purpose (a `tabindex` of 0 or more) that is not a button or link: the map, a heatmap, a chart, a table that scrolls sideways.

   Space also stands aside for buttons, links and `summary`. Main's `tabindex=-1` no longer swallows the keys.
2. **The fit was described as a pure measure of alignment.** Fixed. Teaching text (`timeline_map`), the glossary "Fit" entry and the note on a far-off frame now say:
   - the fit counts a difference in size as well as in shape and turn;
   - the reference's own shape at half its size scores 0.25;
   - a tight cloud scores near 1 whatever its shape;
   - a large fit says how far a frame is, not why.

   The note hedges the cause: usually still near random, smaller, and in a different plane. The phrase "shares nothing" is gone.
3. **A run with more than 60 saved steps might never finish loading.** Fixed. A timeline keeps its first answer's `all_steps` (`covered`) and keeps each answer's list aside as `latest`.
   - "Read the new steps" (`adoptLatest`) takes the newer list on. The note says how many steps were saved since and how many of the timeline's steps the newer list would change.
   - Frames already read are kept.
   - The test fixture's thinned list moves on with every answer; loading finishes after exactly 5 requests.

### Minors

- **Reference step removed:** now told apart from removed steps. `bad_reference_step` on a later map request shows "The step every frame of the map is turned to match (step N) is no longer saved…", keeps the frames read, and offers "Read the map again against the latest step" in place of a Try again that cannot work. The removed-files note no longer appears for it.
- **The re-check of a finished timeline:** it no longer runs on every refetch. Taking on a newer list asks for the last step read; if that file has gone it falls back to the first steps afresh. Both are inside the error handling.
- **Axes:** the timeline's map draws both axes to one scale (`VocabScatter` `equalScale`, centred). Explore keeps its stretched axes. The text says distances keep their proportions on screen.
- **While gliding:** the figures read "Arriving at step N".
- **While loading:** the map says "the picture may rescale as wider frames arrive"; the teaching text says the same.
- **Reference fallback:** if the reference is not the last step at first reading (`MapMeta.final`), the map says the last step could not be read and which step is used instead.
- **Map topic:** it now says the excerpt shows the table being drawn, and names `pca_points` in `inspect/service.py` and `align` in `inspect/timeline.py`.
- **First request opens none of its steps:** reading carries on. The list is thinned on the client exactly as the server does (`thin`, checked against the server's own test values). Those steps are marked missing and the server's message is kept as a note.
- **Tests:**
  - New `TimelineMap.test.tsx` (7 tests): the glide and its readout, snapping when paused part-way, no glide when paused, none with reduced motion, the far-off and rescale notes, the reference fallback note.
  - Keys tested inside a focusable `<main tabIndex={-1}>` with Play focused.
  - The test that swallowed a `waitFor` timeout is fixed.
- **Dark screenshot:** `task-20-timeline-dark.png`.

### Tests run

The shared checkout's typecheck fails on the Chat agent's unfinished `features/chat/context*` files, so I ran the gates in a clean worktree of `c01a656`:
- `pnpm test` → 56 files, 624 passed.
- `pnpm typecheck` → clean.
- `pnpm build` → no warnings. Main chunk 444.6 kB; RunsScreen 110.2 kB; VocabMap 19.8 kB.
- `python -m pytest tests/test_docs.py --basetemp=<scratchpad>/pytest-task20` → 20 passed.

During the fixes: `vitest run src/features/runs/ src/features/explore/` → 347 passed, no warnings. The unit tests went from 7 to 13, and the screen tests from 11 to 13 (plus the 7 map tests).

### Browser check, keyboard only

Same clean worktree, PORT 8391, its own data folder, a new Tiny run with 20 saved steps:
- Tab reached "Skip to the screen"; Enter focused `main#main`.
- With main focused, two ArrowRight presses gave "Step 75, 3 of 20"; End gave 500; Home gave 25.
- Tabbing to Play and pressing ArrowRight gave "Step 50".
- Enter played, reaching step 100 after 2 s. Space with the Pause button focused paused it, and it stayed at step 100.
- ArrowLeft in the prompt box left the step unchanged.
- No console errors or warnings.

The server stopped on SIGTERM; the worktree and data were removed.
