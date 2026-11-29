# Task 34 — Downloads and tasks, web half

Status: implemented, UNREVIEWED.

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
