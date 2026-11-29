# Task 17 report: Runs — One step

## Commits
- 32b7eda Explain: teaching text loads per part of the lab when a panel first asks for it
- b9689d2 Runs: one step in slow motion, a real training step taken apart stage by stage
- b4d1665 One step: tensor names readable in full, no page scroll at 390 px, wording

## What I built
**`/runs/:id/one-step?step=N&seed=S&steps=K&weight=NAME&index=I,J`** (`OneStep.tsx`, logic in `oneStep.ts`). The address holds the whole state. If `step` is left out the step starts from fresh weights. If `seed` is left out it uses the run's own next batch, which from a checkpoint is the very step the run took next. If `weight` is left out it shows the weight with the largest gradient. The page has five stages down the page. Each one has its numbers, its code beside them in `CodeExcerpt` with the line that does the work marked (found by its text, so it survives code moving), and its own `ExplainPanel`:
1. **Batch**: up to 4 windows, inputs above targets (`TokenStrip`), from `get_batch` with the `targets =` line marked.
2. **Forward**: the step's loss, which is B×T positions averaged (shown as e.g. 32 × 64 = 2,048). It also shows the shown windows' own average and says it differs, and ln V. Each target is shaded by its per-position loss through a new optional `shades` prop on `TokenStrip`, with a legend. The loss and probability are in each token's description and tooltip, so they are reachable by keyboard. Choosing a token reads it out. Code: the `loss` excerpt with `F.cross_entropy` marked.
3. **Backward**: `backward.layers` as bars from output to embeddings, with the tied-table note and the chosen weight's tensor marked. It shows the total against `grad_clip` and says whether clipping acted this step, giving the factor `limit/(total+1e-6)` or "not clipped" / "switched off". It also checks the total against √Σnorm². Code: `training_step` with `loss.backward()` marked.
4. **Update**: a weight picker (largest gradient, or a parameter plus a bounded index per dimension), facts (shape, w, g, g after clip, t, lr, λ with the reason it is or is not decayed), and **`UpdateArithmetic`**. That component shows the learning-rate sum (`lr_at`'s warm-up or cosine branch, rebuilt from the run's config) and then eight lines: clip, m, v, m̂, v̂, step, decay, new value. Each number is labelled under it. Code: `optimiser.step()` in `training_step`, the decayed or not-decayed group line in the `optimiser` excerpt, and the warm-up or decay `return` in `lr_schedule`.
5. **After**: loss before and after, and the fall. With dropout it notes the before loss was re-measured with dropout off. There is a history `LineChart` plus a table as its text alternative. Code: the `evaluate` excerpt with `model.eval()` marked.

**Controls**:
- *Start from* lists fresh weights and the full checkpoints only.
- A batch seed field, *New batch* (seed+1) and *The run's own batch*.
- *Step again* (steps+1, at most 20) and *Back to the first step*.
- While a later step or another weight loads, the last answer stays on screen with "Taking step N…".

**Stage navigation**: links to each stage, Previous/Next buttons, and ←/→ keys. The keys are ignored inside inputs, selects, code, token strips, charts and tables (`data-own-arrows`). Focus moves to the stage heading, and scrolling is smooth unless `prefers-reduced-motion` is set.

**States**:
- Run loading, error, or gone (`run_not_found`) with a link back to the runs list.
- A kind without `one_step` gets a line saying why, and nothing is requested.
- A snapshot step is explained (no AdamW state) with links to fresh weights and full checkpoints, and nothing is requested.
- A step with no checkpoint gets the same treatment.
- A running run gets a note; a queued run gets a note that fresh weights work now.
- `too_many_steps` offers "Start again with one step"; `bad_weight` offers the largest-gradient weight; `checkpoint_not_found` offers start links. Other server errors show its message.
- `deterministic: false` shows the server's note.
- While waiting, the page listens for `encoding.progress` events for the run's dataset and tokeniser and shows "Cutting the training text into this tokeniser's ids first: X of Y characters" with a `<progress>` bar.

**About the server's session** (`one_step.py`): the server keeps one session in memory, keyed by (data dir, run, from step, seed). It is forgotten when that run's files change (deleted, carried on, rewound) or when the lab shuts down. Asking again recomputes the same answer, so an expired session is invisible to the page except through timing or `too_many_steps`, and both are handled. The query key is `["runs", id, "one-step", request]` with `staleTime: Infinity`, so a run status event re-asks (cheap, because the session is kept) and notices a deleted run.

**Links**: the checkpoint list (when the kind offers `one_step`, from `/api/kinds`) has "Open one step from step N" per full checkpoint and "Open one step from fresh weights", including when there is no checkpoint yet.

**Types**: `OneStep*`, `EncodingProgressEvent` (added to `LabEvent`), and the error codes `bad_weight` and `too_many_steps`, all named and typed as the server sends them (`backward.layers`, `update.arithmetic`, `m_before`, `deterministic`, `parameters` …).

## The arithmetic, checkable with a calculator
Every number is rounded to 6 significant figures. **Each line's result is worked out from the rounded numbers written on it**, and later lines use the earlier lines' rounded results, so a calculator reproduces every line by construction. The server's own 4-figure `arithmetic.expression` strings do not do this: for example `0.05311 − 6.462e−06 − 0.0002853` does not give the new value at the precision shown. The page uses the numeric fields, and compares its lines with the server's line `value`s.

Tests on four real server responses (clipped from a checkpoint; fresh weights with t=1 and warm-up, not decayed; three steps; dropout run, not clipped, negative step, lr past the last step) check that:
- each line, recomputed from its written numbers, gives the written result;
- each line agrees with the server's value to within 2e-5 relative;
- the final line equals the model's own `new_value` rounded to 6 figures, on all four;
- the learning-rate sum equals `update.lr` (warm-up, decay, and past-the-end cases).

Hand check in the browser: run 2e7489, step 201 from checkpoint 200, the run's own batch, `tok_emb.weight[2,7]`:
- 0.9 × 0.00245619 + 0.1 × 0.373957 = 0.0396063 ✓
- √0.0280436 = 0.167462, and 0.00121673 × 0.0396063 / 0.167462 = 0.000287767 ✓
- 0.0531096 − 0.000006462 − 0.000287767 = 0.0528154 ✓, the same as the model's value
- learning rate: 0.0003 + 0.0027 × ½(1 + cos(π × 0.604)) = 0.00121673 ✓

## Teaching text (checked against `loop.py`, `schedule.py`, `gpt.py`, `one_step.py`)
There are five topics in `content/explain/training.ts`: `one_step_batch`, `one_step_forward`, `one_step_backward`, `one_step_update` and `one_step_after`. The brief named three. I added forward and after so that every stage has its own panel. They have no `excerpt` field because each stage shows its own marked code. Points stated:
- **Loss**: mean over B×T, as `F.cross_entropy` does by default.
- **Backward**: reverse registration order, tied table first, the residual stream as a short path back, norms taken before clipping.
- **Clipping**: by global norm, the scale is `grad_clip/(total+1e-6)`, 0 switches it off, and the page says whether it acted.
- **AdamW**: PyTorch's own code, not the lab's, with its defaults β1 0.9, β2 0.999, ε 1e-8. The text gives m, v, the bias correction (m̂ = g at t=1; 1−0.999^1000 ≈ 0.63), and the step.
- **Decoupled decay**: w·lr·λ, applied before the step and not passed through m and v. The text notes that PyTorch multiplies λ by the whole learning rate while the AdamW paper uses the schedule factor only.
- **Which parameters decay**: those with 2 or more dimensions, including both embedding tables. Biases and layer-norm parameters get λ=0. The text says that many recipes spare embeddings and this code does not.
- **Learning rate**: `lr_at` as implemented: `s < warmup` is linear, then a cosine down to 0.1×, and progress is capped at 1 after the last step.
- **t**: t = N+1 from checkpoint N.
- **After**: measured in eval mode, with the before loss re-measured when dropout is on.

There was no external resource to link, so `SeeElsewhere` is not used.

## Explain loading, and chunk sizes
- `content/explain.ts` now holds the types, the topic lists per group, and `loadExplain`/`explainQuery`.
- The text lives in `content/explain/{start,training,explore,chat}.ts`. Each is typed `Record<GroupTopic, ExplainEntry>`, so TypeScript refuses a missing entry.
- `ExplainPanel` loads its topic through TanStack Query, with "Loading the explanation…" and error-with-retry states. `useExplainTitle` serves RunView's "How to read this" links.
- An entry-by-entry check against HEAD (including 304d01f's Walkthrough corrections) found all 35 entries identical.

| Chunk | Size |
|---|---|
| Main chunk before (8b38270) | 502.83 kB (gzip 157.25), with the Vite >500 kB warning |
| Main chunk after | 444.18 kB (gzip 135.83), no warning |
| start | 9.7 kB |
| training | 33.1 kB |
| explore | 24.9 kB |
| chat | 3.4 kB |

## Tests
- `cd web && pnpm test`: **47 files, 512 tests, all passing, no stray output**. `pnpm typecheck` is clean and `pnpm build` is clean (above).
- New tests:
  - `oneStep.test.ts` (21): address round-trip, written numbers read back, the arithmetic checks above, lr schedule, total from layers, shown average, history numbering.
  - `OneStep.test.tsx` (16): the request carries step, seed, steps and weight; defaults; Step again requests steps+1 and the history table gains a row; choosing a weight re-requests `{parameter, index}`; the arithmetic shows the reported numbers labelled; bar order and clipped text with the marked code line; loss shading readout; stage navigation by button and arrow key, not from a select; snapshot explained with no request; kind without the ability; encoding progress; `too_many_steps` recovery; run gone; run training; checkpoint list links present or absent.
  - `ExplainPanel.test.tsx` rewritten for lazy loading, plus a test that every topic loads.
- **TDD**: the arithmetic module was written test-first. Its first run failed on a bug (a local `after` shadowing the bracket helper) and on an over-strict assertion of mine, then went green. The component tests were written after the component and passed on first run. I checked they can fail by changing Step again to `steps + 2`: the history test failed, and I reverted. The Step 1 RED evidence for the component is therefore weaker than strict TDD would give.

## Browser check
Done against a clean worktree of HEAD in the scratchpad: own `MODELLAB_DATA`, port 8417, server serving that worktree's build. I made a sample dataset and a char tokeniser, and trained two runs:
- Tiny, 300 steps, checkpoints 100/200/300, snapshots 50/150/250;
- Tiny with dropout 0.1, grad_clip 5, 100 steps.

In Chromium I opened the run, followed "Open one step from step 200", walked all five stages with Next (reaching "5. After the step"), stepped again twice (history rows 201–203; step 203's loss rose by 0.002 and the page says so), and chose `ln_f.weight[5]` (the address updated and the answer was re-requested). I also checked the snapshot URL (explained), fresh weights (step 1), and the hand check above. There were no console errors.

At 390 px, `scrollWidth` was 444 at first: two long inline code spans in my teaching text, because explain code is `nowrap`. I reworded them; it is now 390 = 390. The gradient bars cut tensor names short, so they now wrap. Dark theme looked right for the forward and update stages. The real responses used as test fixtures were taken from this server. The server was stopped and the worktree and data removed.

Screenshots (deviceScaleFactor 2) are in this directory:
- `task-17-one-step.png` (update arithmetic)
- `task-17-gradients.png` (backward)
- `task-17-one-step-390.png` (arithmetic at 390 px)

For the element shots I made the app's sticky header static, so it does not overlap.

## Files
- **New**: `web/src/content/explain/{start,training,explore,chat}.ts`; `web/src/features/runs/{OneStep.tsx, UpdateArithmetic.tsx, oneStep.ts, oneStep.test.ts, OneStep.test.tsx, oneStepFixtures.ts}`.
- **Modified**: `web/src/content/explain.ts`, `web/src/components/{ExplainPanel.tsx, ExplainPanel.test.tsx, TokenStrip.tsx, TokenStrip.css}`, `web/src/api/types.ts` (my hunks only), `web/src/features/runs/{RunView.tsx, RunsScreen.tsx, CheckpointList.tsx, runs.css}`.

## Concerns
- `OneStep.tsx` is about 750 lines (the five stages, controls and states). The brief named only `OneStep` and `UpdateArithmetic`, so I did not split it further. Splitting the stages into their own file would be natural.
- `oneStepFixtures.ts` is about 100 kB of real server JSON (six responses and runs). It could be trimmed if size matters.
- Teaching claims I could not test directly:
  - "the AdamW paper multiplies λ by the schedule factor only" is from the paper (Loshchilov & Hutter), not from the code;
  - "many recipes also spare the embeddings" is general practice, stated as such.
- `ExplainPanel` now shows a brief "Loading the explanation…" on first use of each group (a local chunk, so milliseconds). RunView's "How to read this" links show without the title until it loads.
- I kept the 4-figure server `expression` strings out of the UI, because they cannot be reproduced at their own precision. The server could drop or widen them; that is a server-side follow-up, not something I touched.
- `TokenStrip` gained an optional `shades` prop, a small change to a shared component.

---

# Fix round 1

## Commits
- 2a84317 One step: the five stages and the weight picker move to `OneStepStages.tsx`. A pure move with no change of behaviour, done first in its own commit. `OneStep.tsx` is now 362 lines and `OneStepStages.tsx` 406.
- 221bae3 One step, review fixes: every sum shown checks out with a calculator, and honest wording.

## Important 1: every displayed sum reproduces from its figures
- All written-out sums now go through `SumLine` (`oneStep.ts`) and one view, `SumLineView` (exported from `UpdateArithmetic.tsx`). Each operand is rounded to six figures and written with `written()`, and each result is worked out from those rounded operands.
- The backward stage's clipping factor is `clipFactorLine`. In the browser it reads 1 / (2.64127 + 0.000001) = 0.378606; a calculator gives 0.3786057 → 0.378606 ✓.
- The total is `totalNormLine`: √(n1² + … + n28²) over the norms as the list writes them. It sits in a `<details>` element, because it has 28 labelled numbers. The page then says the loop's own total: "2.64127, the same to the figures shown", or how far apart the two are.
- Bars and texts now write norms with `written()` (six figures), so the same total reads 2.64127 everywhere.
- The read-back test now also recomputes `clip_factor` and `total` from their written numbers, on all four real fixtures. Another test checks the factor's operands are the rounded `clip_at` and `total_norm`, and that the total from the written norms is within one last figure of the loop's.

## Important 2: "the very step" only when it is
- `sameAsTheRun(result, run)` gives one of three sentences:
  - "It is the very step the run took next/first" when there is no dropout and the run trained on the CPU.
  - With dropout: "the run's very next batch. With dropout on, the numbers dropped here are not the ones the run dropped, so the step differs a little".
  - With a `hardware_summary.device` other than cpu: the run trained on that device, which rounds differently, so the numbers may differ in their last figures.
- The `one_step_batch` explain text is qualified the same way. Unit tests cover all three cases.

## Minors
- The mismatch wording uses `agreement()`, which answers same, last figure (within one unit of the sixth figure) or more ("differ slightly, by X"). There is a unit test with a doctored `new_value`.
- Backward teaching text:
  - "usually larger at the start";
  - gradient sizes vary by tensor and need not shrink towards the input (in the fixture run block 0's were larger than block 1's);
  - the guided experiment *No residual connections* (Train, Experiments), with its measured numbers (first block below 0.00001, last near 0.05). The Markdown has no links, so the experiment is named.
- `BarList` does not handle arrow keys (its rows are plain divs without `onSelect`), so the total-against-limit list needs no `data-own-arrows`. Left as is.
- Each number's accessible name starts with its label: a visually hidden "β1, " comes before the value, and the visible label under it is `aria-hidden`. Results read e.g. "New value, 0.0528178". The test checks this.
- New tests: `bad_weight` recovery, `checkpoint_not_found` start links, the queued note, `deterministic: false` showing the server's note, the seed check, and the explain reload hint.
- Seed: checked on the client with `seedProblemOf`, which accepts whole numbers up to `Number.MAX_SAFE_INTEGER`. That limit is below the server's 2^62, because the browser counts exactly only that far. Anything else gets "A seed is a whole number from 0 to 9,007,199,254,740,991" and no request is sent. "New batch" wraps to 1 at the limit.
- Explain loader: after a second failed load the panel says "It failed again: reload the page to fetch the text afresh." The test is `ExplainPanel.retry.test.tsx`, which mocks the loader to reject.
- Split check: one-off script `/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/check_split.py`. It compares each entry block of `git show 304d01f:web/src/content/explain.ts` with the split files at a given commit. Output:
  ```
  at 32b7eda: 35 entries at 304d01f; identical: 35; differing: []; missing: []; added: ['one_step_batch', 'one_step_forward', 'one_step_backward', 'one_step_update', 'one_step_after']
  at HEAD: 35 entries at 304d01f; identical: 35; differing: []; missing: []; added: [same five]
  ```

## Gates
I ran them in a clean worktree of 221bae3. The shared checkout's typecheck fails on another agent's unfinished `features/explore/Attribution.test.tsx`, and it also holds their uncommitted `BarList` changes.
- `vitest run`: 48 files, 524 tests passed, output pristine.
- `tsc --noEmit`: clean.
- `vite build`: clean; main chunk 444.33 kB, no warning.

## Browser check
- Same worktree: server on port 8418 with its own data folder, a new Tiny run of 300 steps, one step from checkpoint 200.
- The backward sums are as quoted above, and the summary says "It is the very step the run took next" (dropout 0, CPU).
- At 390 px, with the total's details open, scrollWidth is 390 = 390. No console errors.
- `task-17-gradients.png` retaken.
- Server stopped, worktree and data removed.

---

# Fix round 2

## Commit
- ccc98a4 One step: the run's own step claimed only when known; labels wrap at dots

## Important: the exact-step claim
**Per-session devices are not available on the run.** `RunInfo.hardware_summary` holds only the last session's `device`, and is null until a session ends. The `/hardware` rows carry a `session` id but no device. So the page cannot tell whether an "auto" run used a GPU in some session.

The page now decides as follows (`sameAsTheRun` in `OneStep.tsx`):

| Run | What the page says |
|---|---|
| Dropout > 0 | the run's very next (or first) batch; the dropped numbers differ, so the run's own step differs a little |
| `config.device` is "cuda" or "mps", or the summary names a non-CPU device | the run trained on that device, so the numbers may differ in their last figures |
| `config.device` is "cpu" (the same for every session) and the summary is null or "cpu", with no dropout | "It is the very step the run took next, number for number"; from fresh weights, "It is the run's own first step, number for number" |
| Anything else, including "auto" with or without a summary | "It is the run's very next batch; if the run trained on a GPU, its own step differs a little, in the last figures." |

The `one_step_batch` explain text says the same: unless the run's settings name the CPU, the page says it cannot be sure.

As a result, default ("auto") runs now get the hedge. Keeping the exact claim for them would need per-session devices recorded on the run, which is a server follow-up.

Tests:
- CPU known: exact, both from a checkpoint and from fresh weights.
- "auto" with `hardware_summary: null`: hedged, with the exact sentence checked.
- `config.device` "cuda" with `hardware_summary: null`.
- "auto" with a summary naming mps.
- Dropout.

## Minors
- Fresh weights: "the run's own first step", never "the very step the run took first", so nothing is claimed for a run that has not stepped.
- Sum labels break after each "." (`<wbr>`), and `.sum__label` uses `overflow-wrap: break-word`. The 28 labels under the total now wrap as "blocks.1.ln_2. / bias" (seen in the retaken screenshot).
- The total's comparison now says "…away, most likely from rounding each norm to the figures shown".

## Gates
Clean worktree of ccc98a4: `vitest run` 48 files, 524 tests passed, output pristine; `tsc --noEmit` clean; `vite build` clean, main chunk 444.33 kB.

## Browser check
- Clean worktree server (port 8419, own data folder), a Tiny run with `device: "cpu"`, one step from checkpoint 200.
- The summary reads "It is the very step the run took next, number for number."
- 390 px: 390 = 390, no console errors.
- `task-17-gradients.png` retaken.
- Server stopped, worktree and data removed.
