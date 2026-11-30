# Task 30 web review fixes

This records the changes for `lab-hny.31.5` through `lab-hny.31.11`. The original task report records the initial implementation.

- The folder picker moves focus to the current folder before descent or ascent can remove the control. Tabbing from there resumes inside the picker. A refresh hides the cached child list and clears the hidden form path and Add source readiness. The error state shows the server's recovery hint and lets the reader retry.
- The source form preserves the server-selected path exactly, including the relative path for a registered location. Manually typed paths still have their surrounding spaces trimmed. Tests select the trailing-space sibling alongside a folder with the otherwise identical name.
- Folder, Outpost library and portable dataset source controls wait for the server's mode. Settings waits before showing the chat switch, address and connection instructions or requesting models. Errors can be retried. In network mode the browser uses its authenticated Settings endpoint for model requests and displays the current origin with `/v1` for other programs that can reach it. The guide and Settings explain that only loopback connections are exempt from the Bearer key requirement, and that a specific network bind may have no loopback listener.
- The browser journey waits for the dataset's detail page, checks **Ready** and verifies that **The start of the text** begins with the fixture sentence. The guide follows those same steps. The test harness awaits a failed server launch and cleans its fixture directory even when the executable is missing. A separate component test now closes the live stream, answers the session probe with a 401, signs in again and verifies that the original route and stream recover.

## Verification

| Check | Result |
| --- | --- |
| Sources and Settings regressions before the changes | 7 expected failures and 25 passes. Focus fell to the page, the cached folder stayed enabled while reopening, both kinds of folder path lost their trailing space, and the mode and address checks failed. |
| `pnpm exec vitest run src/features/datasets/{Sources,Datasets,HubSource}.test.tsx src/features/settings/SettingsScreen.test.tsx src/app/Layout.test.tsx src/api/{client.test.ts,events.test.tsx}` from `web` | 107 passed in seven files. |
| `pnpm build` from `web` | TypeScript and the production build passed. |
| `node --check e2e/network-mode.mjs` | Passed. |
| Missing Python executable | With copies of the original and updated harness, both reported `ENOENT` and exited with status 1. The original left one temporary fixture directory. The updated harness left zero. The isolation folders were removed afterwards. |
| `node e2e/network-mode.mjs` | Passed in Chromium on this Mac's non-loopback IPv4 interface with isolated sessions at 390 × 844, in light and dark. From the protected dataset page, the keyboard selected the root, descended, went up, descended again, added the source, submitted the dataset, and opened its detail. Both themes showed **Ready** and the fixture sentence. Settings displayed the address of the specific network interface. No off-origin page request, page error or horizontal document overflow was detected. SIGTERM completed application shutdown in 144 ms while the second browser's event stream was open. |

The Browser plugin was unavailable, so the repository's Playwright Chromium runner was used. The restricted environment refused the local socket bind. The passing checks were run with permission for that bind, using fresh fixtures and a disposable access token. Chromium ran on the same physical computer as the lab. A second physical device and other browsers were outside these checks.

## Deletion preview keyboard focus

The full browser gate exposed `lab-hny.31.13`. On opening the deletion preview, focus sometimes fell to the page and stayed there after the confirmation field appeared. The existing browser test reproduced it in two of eight repeats. A temporary Chromium trace with a disposable sample dataset recorded the failure in one of 16 repeats. The focus callback ran while the confirmation field was absent, then the field mounted with the page still focused. Two component checks reproduced the same timing gap for opening the preview and restoring focus after a refused deletion.

The confirmation field now takes focus when it mounts. Closing the preview through **Keep my data** or a refused deletion restores focus to **Preview deletion** once the button is available and enabled.

| Check | Result |
| --- | --- |
| `pnpm exec vitest run src/features/settings/{ResetData,SettingsScreen}.test.tsx src/app/Layout.test.tsx` from `web` | 34 passed. The focused regressions exercise the timing gap, cancellation by keyboard and focus restoration after a refused deletion. |
| `pnpm --dir e2e exec playwright test lab.spec.ts --grep 'previews and confirms' --repeat-each=8 --trace off` | 8 passed in 10.1 seconds with the existing browser test untouched. The command built the current web app, and the local lab closed cleanly. |
