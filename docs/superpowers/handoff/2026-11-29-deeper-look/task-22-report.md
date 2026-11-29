# Task 22 — Reproduce this in Python

Implementation status: web half complete, UNREVIEWED. The server implementation is in `9a61da3` and the initial web work is in `14eb0b2`.

Explore sends the token IDs returned by the inspection, with the position, layer, head and settings used in that view. Compare provides a disclosure for each checkpoint. Step through retains the draw settings for the selected generated token, including across a branch or undo. The run loss chart can select a saved evaluation. One step uses the displayed batch and weight, and explains when shared dropout randomness prevents exact reproduction. Timeline can reproduce the selected attention or surprise frame.

The disclosure fetches on opening. A changed selection clears the old program while its replacement loads. The learner can retry a failed request, copy the exact source, or select it manually when clipboard access fails. The run instructions start a fresh interpreter. Inspection snippets disable gradients in their interpreter, which can affect a subsequent training snippet in the same session.

## Checks

- Before completion of the WIP, the new tests detected stale displayed code, a reused draw taking the newly selected seed, missing Compare controls and missing One step and Timeline controls. The focused Explore, component and loss tests passed (94), as did the two Runs suites (37).
- On the branch baseline, all 647 web tests, type checking and the build passed. Under the filesystem sandbox, the server had 1,270 passes and one failure: the dataset peak-memory test could not reset its child process's peak via Linux procfs and calculated a negative memory delta. The same test passed with normal access to the counter. No assertions, limits or test selections were changed.
- Real Chromium at 390 px in both themes: the page stayed within the viewport with a snippet open. Verified keyboard disclosure and exact clipboard contents. Copied attention, generation, odds, One step and loss programs ran against the temporary trained run. The copied Timeline attention, Timeline surprise and One step programs matched the API within 0.001.

## Limits and questions

The server has no template for a Timeline aligned vocabulary map or a saved sample. Those views have no reproduction control. If the owner wants those two outputs to be reproducible, their server templates need a separate decision. The terminal and browser checks used Linux and Chromium with a CPU model.

## Full commit gates

- `cd server && uv run pytest` (private temporary directory, normal procfs access): 1,271 passed, 15 slow tests deselected, 254.12 seconds. This exceeded the handoff's 240-second target during concurrent validation.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 658 tests passed in 58 files (90.42 seconds), type check and production build passed.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 26.5 seconds.
