# Task 22 — Reproduce this in Python

Implementation status: reviewed by Codex, second pass. The server implementation is in `9a61da3` and the initial web work is in `14eb0b2`.

Explore sends the token IDs returned by the inspection, with the position, layer, head and settings used in that view. Compare provides a disclosure for each checkpoint. Step through retains the draw settings for the selected generated token, including across a branch or undo. The run loss chart can select a saved evaluation. One step uses the displayed batch and weight, and explains when shared dropout randomness prevents exact reproduction. Timeline can reproduce the selected attention or surprise frame.

The disclosure fetches on opening. A changed selection clears the old program while its replacement loads. The learner can retry a failed request, copy the exact source, or select it manually when clipboard access fails. The run instructions start a fresh interpreter. The revised inspection programs scope their gradient settings to the calculation.

## Checks

- Before completion of the WIP, the new tests detected stale displayed code, a reused draw taking the newly selected seed, missing Compare controls and missing One step and Timeline controls. The focused Explore, component and loss tests passed (94), as did the two Runs suites (37).
- On the branch baseline, all 647 web tests, type checking and the build passed. Under the filesystem sandbox, the server had 1,270 passes and one failure: the dataset peak-memory test could not reset its child process's peak via Linux procfs and calculated a negative memory delta. The same test passed with normal access to the counter. No assertions, limits or test selections were changed.
- Real Chromium at 390 px in both themes: the page stayed within the viewport with a snippet open. Verified keyboard disclosure and exact clipboard contents. Copied attention, generation, odds, One step and loss programs ran against the temporary trained run. The copied Timeline attention, Timeline surprise and One step programs matched the API within 0.001.

## Limits and questions

The original review identified missing Timeline aligned vocabulary map and saved-sample templates. The second pass below closes both gaps. The terminal and browser checks used Linux and Chromium with a CPU model.

## Full commit gates

- `cd server && uv run pytest` (private temporary directory, normal procfs access): 1,271 passed, 15 slow tests deselected, 254.12 seconds. This exceeded the handoff's 240-second target during concurrent validation.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 658 tests passed in 58 files (90.42 seconds), type check and production build passed.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 26.5 seconds.

## Second-pass fixes, 2026-11-29

Timeline now reproduces a selected vocabulary frame against the reference step returned by the map. Its snippet projects the two saved embedding tables with the lab's PCA, aligns all points, and prints the fit, spread and coordinates that the frame shows. Timeline and the run's Samples section both request the evaluation that supplied the displayed text. The sample snippet reads that evaluation directly, including when the weights have gone. New evaluations save the actual prompt, generation settings and training device. With a readable GPT at the same step and the recorded settings, the snippet also regenerates the continuation on CPU. Earlier evaluations still show their saved text. CPU and accelerator rounding can give different draws.

Step through records cache use from the first streamed token of each request and uses the server's confirmation of whether it applied the ablation. Requested switches are also confirmed on individual tokens so an interrupted stream can still be reproduced. Branches and Undo retain the sampled request's seed and settings. The earlier ablated Odds panel deliberately compared both models' raw probabilities. This pass adds a combined view that retains the original comparison and also shows the edited model's adjusted probabilities at the selected temperature and top-k. Ties at zero probability use the original logits, as in inspection.

Inspection programs leave the calling Python session's gradient mode alone. One step explicitly enables gradients for training even when the caller disabled them. Long ID sequences occupy one data line. The neuron snippet limits each list to the available entries. The embeddings introduction now describes a token row for both architectures. The shared disclosure provides keyboard activation, loading, empty and retry states, and clipboard status.

### Verification

- Before implementation, the focused Timeline test failed to find a reproduction button on its map. The snippet-list test failed because two templates were missing.
- `cd server && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MODELLAB_THREADS=1 .venv/bin/python -m pytest -n0 -q tests/test_snippets.py tests/test_generate_api.py` with a private pytest temporary directory passed 141 tests in 15.71 seconds. One Python subprocess executed all listed programs, giving each case its own namespace. The tests compared its printed values to the relevant routes within 0.001 and compared saved and regenerated text exactly. They covered snapshots, both replacement trace steps, non-causal attention, small vocabulary readouts, long IDs, inert quotes and backslashes, callers with gradients disabled, cache use as a context starts sliding and regeneration with recorded non-default settings. Programs in this run occupied at most 28 actual lines.
- Two serial Vitest groups passed 112 tests across Explore, Step through, Attribution, Timeline, Runs and ReproduceThis. The tests exercised selected inputs, errors, empty and loading states, copy and keyboard focus. The TypeScript check and a Vite production build passed.
- Local Chromium opened the live Timeline at 390 × 844 in the dark theme and 1240 × 864 in the light theme. Enter opened the two new disclosures and Space copied their source exactly. Both viewports stayed within the page width, and the browser recorded no console errors or page errors. A copied map program reproduced all 57 coordinates, fit and spread for snapshot 5 against checkpoint 20. The copied sample program reproduced both the saved text and its regenerated continuation at the nearest evaluation, step 10. The browser evidence and copied programs are in `/tmp/task22-revision/` for this session.
- Only Linux CPU execution and Chromium were exercised. Evaluation rows from before the new metadata can be read but cannot supply the original generation settings. Current run creation permits width 8 or greater. The small-vocabulary execution exercised fewer than ten score entries; the active-neuron count is bounded by the actual activation tensor for earlier checkpoints as well.

The fix review cleared the findings.


### Follow-up verification

- A fresh Chromium session reached the Timeline map disclosure entirely by keyboard in both themes and viewports above. From the start of the page, Tab focused “Skip to the screen” and Enter moved focus to `main[tabindex="-1"]`. Nine Tabs traversed the run link, Play, Next step, speed, step slider, Explore link, Zoom in, map canvas and disclosure. Enter expanded it. Tab reached Copy, and Space copied the exact program. Shift+Tab returned to the disclosure, and Enter collapsed it with focus still on its button. The keyboard run used no programmatic focus, clicks or element-specific key presses. Its transcript is in `/tmp/task22-revision/tab.log`.
- The generation comparison now decodes all emitted token IDs together using the actual run tokeniser. An executed byte-pair case forces byte IDs 195 and 169. The original per-token text comparison failed, expecting two replacement characters where the program printed “é”. The updated snippets and generation API suites passed all 142 tests in 15.39 seconds with the same CPU command and a fresh private pytest directory.

- Repeated the complete keyboard traversal at 390 × 844 in **both** light and dark themes. With the skip link having focused the main landmark, Right Arrow advanced the scrubber from step 5 to 10 and Left Arrow returned to 5. Focus stayed on main for both keys. The next nine Tabs reached the map disclosure. Enter opened it, Tab reached Copy, Space copied the exact source, and Shift+Tab and Enter closed the disclosure with its button focused. Both page widths measured 390 pixels. The transcript is in `/tmp/task22-revision/tab-mobile.log`.
- The excerpt check found that the evaluation sample's list comprehension resembled an excerpt marker. Renamed its local variable to `draw` and kept the excerpt guard intact. The focused source and snippet suites (`tests/test_source.py tests/test_snippets.py`) passed 131 tests in 12.04 seconds.

## Second-pass commit verification

The isolated commit gate passed. `cd server && uv run pytest` passed 1,340 tests in 182.07 s (189.138 s wall). In `web`, `pnpm test` passed 733 tests in 133.41 s, followed by a passing typecheck and production build without a chunk-size warning (139.506 s combined). `pnpm --dir e2e exec playwright test --trace off` passed 3 tests in 24.7 s.

Linux CPU and local checkpoints were exercised. Accelerator runs, physical phones and other browser engines were untested. No remote model was needed or used. The checks used local execution. Remote model serving was not verified against the live service.
