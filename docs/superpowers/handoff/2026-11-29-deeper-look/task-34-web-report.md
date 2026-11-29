# Task 34 — Downloads and tasks, web half

Status: reviewed by Codex, second pass.

The Downloads navigation entry opens the transfer forecast, settings, grouped downloads and background tasks. The forecast labels the speed behind its estimate and accounts for unknown file sizes. History is paginated. The page can show a task even when the downloads folder is unavailable. Damaged and set-aside records have their own states and actions. Changes to speed, concurrency or queue state require a user action.

The detail page shows source and destination, integrity and size checks, timing, speed samples, and the history of state changes. Pause, resume, retry, cancel and removal use the existing server actions. Destructive actions ask for confirmation. Speed samples can be read by keyboard or touch. Progress events update current transfer counts. The chart independently refreshes the durable measurements while a transfer is running.

The implementation adapts the MIT-licensed Outpost Downloads design using Model Lab components and tokens. It adds a source excerpt around the server's existing queue forecast calculation and a glossary explanation of the terms shown on the page. The public interface and behaviour of the download manager are unchanged.

## Checks

- Tests first failed on missing overview, detail and control components. A chart test failed on a tap and a live-detail test exposed a real issue where frequent progress messages postponed the next speed sample. The implementation handles both.
- A focused run of overview, detail, controls, layout and app tests passed all 42. A separate run of detail, controls and chart tests passed all 27. The pre-fix full suite had one asynchronous assertion fail. The corrected test waits for the progress value to render.
- `cd server && uv run pytest`, with a private temporary directory and normal access to procfs: 1,271 passed, 15 slow tests deselected, 237.63 s. The source and documentation tests also passed (39).
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 28.3 s.

## Browser check and limitations

The live public-text attempt used the ordinary download manager. The direct connection to raw.githubusercontent.com failed with “Network is unreachable”, including outside the filesystem sandbox. The environment's proxy could retrieve all 1,115,394 bytes of Tiny Shakespeare. A local fixture served those bytes to the scratch lab and the browser check used a reduced size threshold to exercise the full transfer path. No test or production network safeguard was disabled in the repository.

Chromium at 390 × 844 in both themes showed no page overflow. Keyboard checks covered navigation, settings, individual and bulk pause/resume, live chart readings, cancel and Escape, history removal and retry after a 404. Both transfers reached a ready dataset with matching SHA-256 checksums. They resumed at 284,672 bytes and 268,288 bytes respectively. Each recorded nine speed samples. The browser and scratch servers were stopped and their data removed.

Final web gate: `cd web && pnpm test && pnpm typecheck && pnpm build` passed (682 tests in 61 files, 90.17 seconds). No open design questions.

## Codex second pass

The review checked the overview, detail, task list, actions, loading and empty states, and error recovery against the HTTP routes. The queue plan gives `free_bytes`, `pending_bytes`, `free_after_bytes`, `reserve_bytes` and `enough`. Its projection subtracts the remaining known writes from current free space. Unknown remaining sizes are excluded. The minimum for the plan can be lower than the reserve used for an active training run. The overview reads the grouped list, plan and settings under `/api/downloads` and reads other work independently at `/api/tasks`. Details, history and actions use the existing download ID.

The reviewer found a one-byte disk shortfall could disappear when the displayed values rounded to the same unit. The refusal now gives the exact byte counts and shortfall. Cancelling a normal download moved its row to History and removing a history entry deleted its row; keyboard focus could land on the page body. The list returns focus to a heading that survives the change. The review also found that the Hub explanation could be read as a single limit for two different quantities. The copy now distinguishes the up-to transfer size of a split's Parquet files from the limit on extracted text. The interactive confirmation in the dataset picker belongs to Task 21.

`pnpm --dir web exec vitest run src/features/downloads/DownloadsOverview.test.tsx` initially had 2 failures and 7 passes. One failure showed the missing exact-byte refusal. The other showed that focus did not reach the remaining heading. After the fixes, `pnpm --dir web exec vitest run src/features/downloads` passed all 24 tests in 3 files (1.67 seconds).

The download manager was not verified against the live service. The first pass used a local fixture for the transfer after a direct public-host connection failed. Reading the public text using the environment's proxy was a separate document access check. The lab's fetcher retained its address checks. No physical phone or real offline external service was used.

The second browser pass used the built application at 390 × 844 in both themes. Starting at the main landmark, the keyboard opened Cancel. Escape returned to its opener with the partial file present. Confirming removed the partial file, moved the row to History and focused the In progress heading. Removing the history row focused History and its detail endpoint returned 404. The chart keyboard path and set-aside removal passed. Invalid on-disk JSON exercised quarantine. A deliberately failing formatter exercised the damaged-record fallback. Replacing the downloads directory with a file in the test lab produced a real 503, and the retry worked after restoring it. Intercepted disk-plan responses covered one byte short and exactly at the reserve. Neither theme overflowed. The temporary servers and data were removed. The fix rereview found all three original findings addressed.

The isolated commit gate passed. `cd server && uv run pytest` passed 1,323 tests in 173.53 s (180.018 s wall). In `web`, `pnpm test` passed 733 tests in 109.75 s, followed by a passing typecheck and build without a chunk-size warning (117.320 s combined). `pnpm --dir e2e exec playwright test --trace off` passed three tests in 32.3 s.
