# Task 22 — Reproduce this in Python

The historical second pass covered the changes recorded below. A subsequent audit reopened Task 22 with 21 findings. The current fix and verification record follows the historical entries. The server implementation is in `9a61da3` and the initial web work is in `14eb0b2`.

At that revision, Explore sent the inspected token IDs. Compare provided an odds disclosure on each checkpoint. The programs omitted the alternate Attribution measure and the selected and compared Surprise results. Step through retains the draw settings for the selected generated token, including across a branch or undo. The loss program then used the latest recorded evaluation with saved weights, including when the chart cursor indicated another step. One step uses the displayed batch and weight, and explains when shared dropout randomness prevents exact reproduction. Timeline can reproduce the selected attention or surprise frame.

The disclosure fetches on opening. A changed selection clears the old program while its replacement loads. The learner can retry a failed request, copy the exact source, or select it manually when clipboard access fails. The run instructions start a fresh interpreter. The revised inspection programs scope their gradient settings to the calculation.

## Historical checks

- Before completion of the WIP, the new tests detected stale displayed code, a reused draw taking the newly selected seed, missing Compare controls and missing One step and Timeline controls. The focused Explore, component and loss tests passed (94), as did the two Runs suites (37).
- On the branch baseline, all 647 web tests, type checking and the build passed. Under the filesystem sandbox, the server had 1,270 passes and one failure: the dataset peak-memory test could not reset its child process's peak via Linux procfs and calculated a negative memory delta. The same test passed with normal access to the counter. No assertions, limits or test selections were changed.
- Real Chromium at 390 px in both themes: the page stayed within the viewport with a snippet open. Verified keyboard disclosure and exact clipboard contents. Copied attention, generation, odds, One step and loss programs ran against the temporary trained run. The copied Timeline attention, Timeline surprise and One step programs matched the API within 0.001.

## Limits and questions

The original review identified missing Timeline aligned vocabulary map and saved-sample templates. The second pass below closes both gaps. The terminal and browser checks used Linux and Chromium with a CPU model.

## Historical full commit gates

- `cd server && uv run pytest` (private temporary directory, normal procfs access): 1,271 passed, 15 slow tests deselected, 254.12 seconds. This exceeded the handoff's 240-second target during concurrent validation.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 658 tests passed in 58 files (90.42 seconds), type check and production build passed.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 26.5 seconds.

## Second-pass fixes, 2026-11-29

Timeline now reproduces a selected vocabulary frame against the reference step returned by the map. Its snippet projects the two saved embedding tables with the lab's PCA, aligns all points, and prints the fit, spread and coordinates at the saved target step. Points displayed between saved frames during playback are interpolated. Timeline and the run's Samples section both request the evaluation that supplied the displayed text. The sample snippet reads that evaluation directly, including when the weights have gone. New evaluations save the actual prompt, generation settings and training device. With a readable GPT at the same step and the recorded settings, the snippet also regenerates the continuation on CPU. Earlier evaluations still show their saved text. CPU and accelerator rounding can give different draws.

Step through records cache use from the first streamed token of each request and uses the server's confirmation of whether it applied the ablation. Requested switches are also confirmed on individual tokens so an interrupted stream can still be reproduced. Branches and Undo retain the sampled request's seed and settings. The earlier ablated Odds panel deliberately compared both models' raw probabilities. This pass adds a combined view that retains the original comparison and also shows the edited model's adjusted probabilities at the selected temperature and top-k. Ties at zero probability use the original logits, as in inspection.

Inspection programs leave the calling Python session's gradient mode alone. One step explicitly enables gradients for training even when the caller disabled them. Long ID sequences occupy one data line. The neuron snippet limits each list to the available entries. The embeddings introduction now describes a token row for both architectures. The shared disclosure provides keyboard activation, loading, empty and retry states, and clipboard status.

### Verification

- Before implementation, the focused Timeline test failed to find a reproduction button on its map. The snippet-list test failed because two templates were missing.
- `cd server && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MODELLAB_THREADS=1 .venv/bin/python -m pytest -n0 -q tests/test_snippets.py tests/test_generate_api.py` with a private pytest temporary directory passed 141 tests in 15.71 seconds. One Python subprocess executed all listed programs, giving each case its own namespace. The tests compared the projected values the programs printed to the routes within 0.001, including raw attribution and the first five odds and compared saved and regenerated text exactly. They covered snapshots, both replacement trace steps, non-causal attention, small vocabulary readouts, long IDs, inert quotes and backslashes, callers with gradients disabled, cache use as a context starts sliding and regeneration with recorded non-default settings. Programs in this run occupied at most 28 actual lines.
- Two serial Vitest groups passed 112 tests across Explore, Step through, Attribution, Timeline, Runs and ReproduceThis. The tests exercised selected inputs, errors, empty and loading states, copy and keyboard focus. The TypeScript check and a Vite production build passed.
- Local Chromium opened the live Timeline at 390 × 844 in the dark theme and 1240 × 864 in the light theme. Enter opened the two new disclosures and Space copied their source exactly. Both viewports stayed within the page width, and the browser recorded no console errors or page errors. A copied map program reproduced all 57 coordinates, fit and spread for snapshot 5 against checkpoint 20. The copied sample program reproduced both the saved text and its regenerated continuation at the nearest evaluation, step 10. The browser evidence and copied programs are in `/tmp/task22-revision/` for this session.
- Only Linux CPU execution and Chromium were exercised. Evaluation rows from before the new metadata can be read but cannot supply the original generation settings. Current run creation permits width 8 or greater. The small-vocabulary execution exercised fewer than ten score entries; the active-neuron count is bounded by the actual activation tensor for earlier checkpoints as well.

That review cleared the findings from the first review round. The later audit found the issues below.


### Follow-up verification

- A fresh Chromium session reached the Timeline map disclosure entirely by keyboard in both themes and viewports above. From the start of the page, Tab focused “Skip to the screen” and Enter moved focus to `main[tabindex="-1"]`. Nine Tabs traversed the run link, Play, Next step, speed, step slider, Explore link, Zoom in, map canvas and disclosure. Enter expanded it. Tab reached Copy, and Space copied the exact program. Shift+Tab returned to the disclosure, and Enter collapsed it with focus still on its button. The keyboard run used no programmatic focus, clicks or element-specific key presses. Its transcript is in `/tmp/task22-revision/tab.log`.
- The generation comparison now decodes all emitted token IDs together using the actual run tokeniser. An executed byte-pair case forces byte IDs 195 and 169. The original per-token text comparison failed, expecting two replacement characters where the program printed “é”. The updated snippets and generation API suites passed all 142 tests in 15.39 seconds with the same CPU command and a fresh private pytest directory.

- Repeated the complete keyboard traversal at 390 × 844 in **both** light and dark themes. With the skip link having focused the main landmark, Right Arrow advanced the scrubber from step 5 to 10 and Left Arrow returned to 5. Focus stayed on main for both keys. The next nine Tabs reached the map disclosure. Enter opened it, Tab reached Copy, Space copied the exact source, and Shift+Tab and Enter closed the disclosure with its button focused. Both page widths measured 390 pixels. The transcript is in `/tmp/task22-revision/tab-mobile.log`.
- The excerpt check found that the evaluation sample's list comprehension resembled an excerpt marker. Renamed its local variable to `draw` and kept the excerpt guard intact. The focused source and snippet suites (`tests/test_source.py tests/test_snippets.py`) passed 131 tests in 12.04 seconds.

## Second-pass commit verification

The isolated commit gate passed. `cd server && uv run pytest` passed 1,340 tests in 182.07 s (189.138 s wall). In `web`, `pnpm test` passed 733 tests in 133.41 s, followed by a passing typecheck and production build without a chunk-size warning (139.506 s combined). `pnpm --dir e2e exec playwright test --trace off` passed 3 tests in 24.7 s.

Linux CPU and local checkpoints were exercised. Accelerator runs, physical phones and other browser engines were untested. No remote model was needed or used. The checks used local execution. Remote model serving was not verified against the live service.

## Corrections following the 21-ticket audit

The following checks used macOS on Apple silicon with CPU checkpoints in a private temporary directory. Ticket numbers refer to the children of `lab-hny.22`. The fixes are awaiting independent review. The historical results above belong to their earlier revisions.

| Tickets | Behaviour and evidence |
| --- | --- |
| 1 | Attribution sends its selected measure when an open disclosure changes. `check_attribution` executes the program and matches every labelled contribution to `logit` or `logit_minus_mean`, with the raw bias and candidate score only in raw mode. The centred measure subtracts the part's mean push across the vocabulary. |
| 2–3, 16 | `check_surprise` compares all losses in passage order, both means, signed mean and selected-token changes, token and expected-token identity, probability, rank, context and the selected loss in nats and bits. It covers indices 0 and 3, same-run steps 5 and 20 in both orders and a different run sharing the same tokeniser. Within a run the panel uses later minus earlier. The hardest list uses the ten rows the current panel shows, fewer for short passages. Two-token “Hi” has one scored entry. |
| 4 | The subprocess scored 4,096, 4,097 and 20,000 supplied IDs. Every per-token loss and the mean were compared with `/api/inspect/surprise`. A 4,097-token generation prompt reproduced every emitted ID and cache flag from the stream. Only the final context is needed once the window has slid, and the copied program then recomputes that context on every draw. |
| 5–6 | A chart pointer press or arrow key selects the step for the program. Moving the pointer to Copy can cross other chart points, so hover previews preserve that selection. The Runs test selects steps 10 and 20 and an unevaluated step 5. CPU recomputed training and validation losses at 10 and 20 match their respective recorded rows within 0.001. The snippet endpoint rejects a saved snapshot at 5 that has no evaluation record. |
| 7–8 | In the distinct-token tie case with IDs 48 and 49, both displayed weights are 0.5000 and the first position wins. Its ID and text are checked. Timeline tests compare each head row to the API and check the uniform reference against the actual visible count, including the first position of an unmasked model. The web tests inspect the number of heatmap columns and every token's accessible description with both mask settings. |
| 9, 12, 14 | `check_odds` and `check_ablation` compare all ordered API candidates by ID, text and probability, including greedy, top-k, whole and edited distributions. A three-token vocabulary produces three rows. Compare offers separately named controls for its attention grid, lens and odds on both sides. The web test uses different token IDs and positions on the two sides. Executed grid, lens and odds programs at steps 5 and 20 are checked against those checkpoints' inspection routes. |
| 10–11 | `check_logit_lens` checks every stage's complete ordered guess list, the final answer ID, rank and probability, and both stream-size series. Expected sizes use the selected position and the arithmetic mean of all positions from `layers.resid_norm`. Full and stripped GPTs are covered. |
| 13, 15 | The neighbours program describes up to ten other tokens. The three-token case checks its two actual neighbours. Walkthrough prints the scores or probabilities shown by its operation, up to the route's limit of 50. A three-token checkpoint yields three in each operation. |
| 17–18 | `check_timeline_map` checks every saved coordinate, fit and spread against the aligned map endpoint. The disclosure names the saved and reference steps and explains playback interpolation. `check_timeline` checks the exact ordered labels and full rows for explicit steps, a single step, the default and the repeated list [15, 5, 15]. Duplicate output labels fail the parser. |
| 19 | `test_text_is_the_split_training_read` checks the declared `TokenSource` types on `Lab.text` and `Trainer.train_ids` and executes the documented contiguous-slice example on real encoded text with whole-source materialisation guarded. |
| 22 | The original Explore map checked the first three vocabulary points. Two new regressions failed against that template. Its program now prints every vocabulary ID, token text and coordinate in API order. This is separate from the aligned Timeline map. |
| 20–21 | The historical descriptions of loss selection, odds, attribution, Surprise and saved map coordinates have been corrected above. Generic token and embedding panels explain GPT-only Python availability. Their mounted dummy-kind test sees the panels, the explanations and no snippet calls. |

The saved-sample cases continue to check exact text, same-checkpoint CPU regeneration with recorded non-default settings, and saved text after weights have gone. The map cases continue to compare every coordinate against the route. Numeric comparisons use absolute tolerance 0.001, and the output tests check token identity, frame labels and ordering separately.

The pre-fix regression run had 49 server failures and 112 passes in 11.44 seconds. The six targeted UI tests failed in 2.19 seconds. Comparing the full Walkthrough output exposed four additional failing cases (two passed). The earlier five-row expectation had hidden the other 45 rows in a 57-token vocabulary.

### Verification of the revised programs

- The final focused command in `server` was `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MODELLAB_THREADS=1 .venv/bin/python -m pytest -n0 -q tests/test_snippets.py tests/test_lab.py tests/test_timeline.py tests/test_generate_api.py` with a fresh private `--basetemp`. All 218 tests passed in 15.37 seconds. The subprocess compiled and ran 104 actual endpoint-supplied programs in a fresh namespace for each case. The longest was 30 lines for a selected token compared across checkpoints. These were CPU fixture runs on this Mac.
- All 162 tests in the ten affected Vitest suites passed in 3.25 seconds. The TypeScript check passed. A Vite production build into a private directory passed in 202 ms without a chunk-size warning. The parent task records the full serial gates separately.
- Chromium at 390 × 844 in light and dark themes reached the main landmark through the skip link and the Attribution disclosure by Tab. Enter opened the program and Space activated Copy. In each theme the clipboard returned the endpoint's exact source for raw and centred attribution at snapshot 5, Surprise token index 3 comparing 5 with 20, and the recorded evaluations selected at 10 and 20. All ten copies executed and matched the real fixture routes. Each open view fitted within 390 pixels and the browser recorded no page errors.
- Moving the pointer towards the loss disclosure after keyboard selection exposed a hover change in the initial browser run. A focused regression then failed before the fix. Its final passing version checks that hover preserves step 10, deliberate pointer presses select 20 and 10, and arrow keys also select the evaluation. The two-theme clipboard pass used keyboard activation. The temporary loopback test server and browser were stopped.

The independent final review approved the fixes against all original findings and
the additional full-vocabulary-map finding, with no unresolved important or minor
issues. The parent full server gate passed **1,655 tests, four existing skips, in
119.96 seconds**, running alone with a private temporary directory on this Mac.

The final whole-web gate passed **839 tests across 75 files in 8.48 seconds**,
followed by typecheck and a production build without a chunk-size warning.
The full Chromium suite passed **eight tests in 20.1 seconds**. Its disposable
server shut down normally. These gates include the coordinated beginner/reset
and macOS fixes; their focused evidence is recorded separately.
