# Task 30 — network mode

Implemented on the requested branch. This is the implementer's report. Independent review, full gates and the commit belong to the controller.

## Access and public interfaces

The entry point reads the operator's settings once, before opening services or starting workers. Network mode is off by default. The normal default bind remains 127.0.0.1. With `MODELLAB_NETWORK=1` the default becomes 0.0.0.0 and `MODELLAB_ROOTS` is required. `MODELLAB_BIND` selects an IP or localhost. `MODELLAB_HOSTS` adds accepted names to the loopback names. With no supplied hosts, the lab reads its hostname and local interfaces without going online. A missing removable root does not prevent startup or the use of another root.

The outer Host/Origin check protects static assets, boot pages and every API route. Conflicting headers are refused. Uvicorn's proxy-header processing is explicitly disabled, so only the actual socket peer receives a loopback exemption. Remote requests to both API namespaces, including unknown routes, go through authentication. Public browser routes and assets can load the sign-in screen. The reset gate remains inside authentication, and the token exchange is a normal route behind the reset gate.

A fresh token contains 32 cryptographically random bytes. An exclusive, owner-only staging file is written, flushed and published without replacing an existing credential. The selected data directory must be owned by the service account, with no write permission for group or other users. Directory descriptors and non-following opens protect the credential. The opened token file must be regular, single-link, owned by the service account, mode 0600 and contain the expected URL-safe token. First network startup prints the token in the terminal. Later starts print its path. Network-mode request-target logging is disabled to avoid logging credentials accidentally added to a URL.

- `POST /api/access` accepts a bounded JSON body containing the token. On success it returns `{"signed_in": true}` and sets a session cookie. The cookie is host-only, HttpOnly, SameSite=Strict and Secure on HTTPS. Its value is a separately derived credential. The app never stores the caller's access token in a URL or browser storage.
- Remote `/api` requests accept a Bearer token or the browser cookie. Remote `/v1` requires the Bearer token and its existing separate enable/disable switch. Failures use the 401 `access_required` LabError shape. Comparisons use constant-time comparison. Failed credentials are delayed. Eight incorrect credentials lock that peer's credential checks for the remainder of a 30-second window. Anonymous initial page requests do not consume those attempts. The peer table is bounded.
- In network mode, `GET /api/settings/chat/models` and `POST /api/settings/chat/completions` reuse the existing model and completion handlers and their switch and privacy checks. These support the browser's Settings controls without exposing the Bearer key to JavaScript. The normal local Settings screen still uses `/v1`.
- `GET /api/system` adds `network`, `machine`, `roots`, package version plus checkout commit where available, logical CPU count, total memory and data-filesystem free bytes, and the worker's active run ID and queue length.
- `GET /api/roots` returns `{"roots": [...]}`, empty with the mode off. `GET /api/browse?path=...` returns the canonical path and the directory's plain child folders. A disallowed request returns `path_not_allowed`; a chosen unavailable folder returns a reconnect message.

## Files and worker integration

The per-data-directory folder policy is installed before startup recovery. New selections are canonicalised, while a saved canonical path must also pass its bounds check when reopened through the existing anchored directory and identity checks. Dataset sources cover the legacy `source_dir`, folder, registered in-place and copied folder, Outpost directory, ZIM file and portable export source. The default suggestion is empty if it would disclose a disallowed folder. Uploads, pasted text, samples and the lab's managed internal outputs retain their normal paths.

The same checks cover archive registration and reopen, registered storage and its benchmarks, external downloads, token and weight placements, and legacy linked downloads storage. A server-side portable dataset export must have an allowed, existing parent; it cannot publish a new directory at the path of a configured root. Disconnected media is never provisioned to satisfy a root. Dataset and byte-pair encoding workers receive the operator's immutable root sets. Retry, startup recovery, linked-file reads and previously queued runs go through the policy. Reset preserves the token and external files.

The browser retains the requested URL while signing in. A refusal switches to a password field with instructions, loading and error states. A successful sign-in clears stale queries and remounts the original screen. A late refusal from the preceding session cannot relock it. Failed EventSource handshakes check the status via a normal JSON request. The header shows the real machine name and network mode. Folder, Outpost and portable dataset imports offer a native keyboard folder picker. Registered sources still save relative paths. The picker shows loading, unavailable and empty states.

## Verification

| Check | Result |
| --- | --- |
| Initial server tests, before implementation | Ten expected failures. Missing roots route, network config, authentication, credential file validation and browse policy. |
| Initial browser tests | Two expected failures. The access-token field and shared-folder picker were absent. The existing 22 tests passed. |
| Additional red checks | Server-side dataset export could select an unshared parent; the legacy linked downloads catalogue opened outside the allowed folders. The browser-only Settings route was absent; the old Settings page displayed a loopback address. Conflicting Host headers gave the wrong response, and a stale response relocked the UI. Focused regressions now pass. |
| Focused server group | 154 passed in 11.29 seconds. Includes all registered API methods without credentials, token persistence/unsafe entries, distinct peer attempts, a real checkpoint producing one token via browser Settings, reset preserving the access token, and a previously queued real run denied its old external weight destination. |
| Related existing serve, app, datasets, Hosts and download guard tests | 97 passed in the restricted environment. One actual loopback bind was denied by the execution environment. The same live-event shutdown test passed separately with local socket access (0.33 seconds). |
| Browser component group | 71 passed across access/layout, HTTP client, event reconnects, dataset sources and Settings. TypeScript and production web build passed. |
| Real non-loopback Chromium | On this Mac, two isolated 390 × 844 browsers, light and dark, opened the deep link, signed in using the private disposable token, received the real SSE connection, chose a shared subfolder by keyboard and built a dataset from its text. No off-origin page request or horizontal overflow. With the second tab's stream open, actual SIGTERM completed cleanly in 162 ms on the first passing journey and 143 ms on the final build. |
| Cleanup | The standalone harness closes Chromium, waits for the process and removes its temporary input/data directory. No contact with Outpost, no deployment, and no owner data used. |

The real-browser harness needs permission to bind the non-loopback interface. Two earlier runs reached sign-in and the live stream but did not commit a native macOS select option using the initial keyboard sequences. The final harness uses the native select's type-ahead and verifies the actual selected value. This is a test on this computer's physical network interface, with the browser on the same computer. It does not test routing from a second physical device, an SSH server, a NAS or an internet deployment.

Focused commands from the repository (run pytest from `server`, pnpm from `web`, and the standalone Node check from the repository root):

```sh
.venv/bin/python -m pytest -n0 tests/test_access.py tests/test_hosts.py tests/test_locations.py tests/test_location_recovery.py tests/test_openai_api.py tests/test_reset_data.py tests/test_downloads.py::test_nothing_in_the_download_manager_touches_its_folder_but_through_safefs -q
pnpm typecheck
pnpm exec vitest run src/app/Layout.test.tsx src/api/client.test.ts src/api/events.test.ts src/features/datasets/Sources.test.tsx src/features/settings/SettingsScreen.test.tsx
pnpm build
node e2e/network-mode.mjs
```

## Files in this task

New files:

- `server/modellab/access.py`, `server/modellab/path_policy.py`, `server/tests/test_access.py`
- `web/src/features/access/AccessPage.tsx`, `AccessPage.css`, `FolderPicker.tsx`, `session.ts` (all four in the access folder)
- `e2e/network-mode.mjs`, `docs/running-on-another-machine.md`, this report

Modified files:

- Startup and routes: `scripts/start.sh`; `server/modellab/__main__.py`, `app.py`, `config.py`, `hosts.py`, `openai/routes.py`.
- Storage and workers under `server/modellab`: `locations.py`, `storage.py`, `datasets/build_process.py`, `datasets/builds.py`, `datasets/encoded.py`, `datasets/export_routes.py`, `datasets/routes.py`, `downloads/records.py`, `downloads/safefs.py`, `tokenisers/encode_process.py`.
- Under `web/src`: `api/client.ts`, `api/events.ts`, `api/types.ts`, `app/Layout.tsx`, `app/Layout.test.tsx`, `features/datasets/Sources.tsx`, `features/datasets/Sources.test.tsx`, `features/settings/SettingsScreen.tsx`, `features/settings/SettingsScreen.test.tsx`, `features/train/Train.test.tsx` (typed system fixture), `content/explain.ts`, `content/explain/chat.ts`, `content/explain/start.ts`.
- `docs/glossary.md` adds the access token and network mode.

## Decisions and follow-up

- A non-loopback bind without network authentication is refused. The container-specific local publishing configuration belongs to Task 31.
- Browser sign-in does not relax the Bearer-only `/v1` policy. Task 28's architecture documentation should include the two network-mode Settings routes and the remote filesystem distinction.
- Startup credentials remain after data reset. No worker, export collection or Ollama reset entry was added by Task 27.
- The real SIGTERM check required no change to `LabServer.shutdown`. The separately tracked neuron work bundled in lab-hny.42 remains outside this task.

## Fix round 1 — server, lab-hny.31.1–.4

- Archive and named storage registration pass the checked canonical path directly to the anchored directory open. The regression instruments the selected path and refuses a second resolution, for both endpoints.
- The downloads catalogue creates its plain `files` child through the descriptor of the opened catalogue. Its intentional existing-symlink branch remains separate. Tests detach the catalogue between opening it and creating the payload child. The missing name remains missing and a replacement directory stays empty.
- The folder policy binds the startup root tuple, a stable absolute data-directory key, and the original data directory's device and inode. A worker snapshot carries all three. Requests and child jobs reject a moved or replaced data store. Authentication still precedes the data check. The reset preview and Settings cannot operate on a replacement store. A disconnected shared source remains independently usable after reconnection; validating the local store does not require removable roots to be online.
- A configured existing file and an unexpandable home-folder setting give `bad_roots`. An unexpandable browsing selection in network mode gives `path_not_allowed`. A missing configured removable folder remains valid.

The six initial focused cases failed before the corrections (both second-resolution checks, pinned download creation, immutable roots, changed data-directory identity, invalid roots). A follow-up API test showed `/api/system` still answered from a replacement data directory. The network middleware now verifies the startup binding before passing authenticated API requests on. The expanded checks passed, including both catalogue displacement tests.

From `server`, `.venv/bin/python -m pytest -n0 tests/test_access.py tests/test_hosts.py tests/test_locations.py tests/test_location_recovery.py tests/test_openai_api.py tests/test_reset_data.py tests/test_downloads.py::test_nothing_in_the_download_manager_touches_its_folder_but_through_safefs --basetemp=/private/tmp/task30r1-final -q --tb=short` returned **163 passed in 11.38 seconds**. The intermediate focused Task 30/locations group passed **64 in 7.48 seconds**. The correction changes `server/modellab/{access,app,config,locations,path_policy,storage}.py`, `server/modellab/datasets/builds.py`, `server/modellab/downloads/records.py` and `server/tests/test_access.py`. The system response schema is unchanged. The web and browser follow-up has a separate owner.

## Fix round 2 — server, lab-hny.31.12

Folder policy lookup now selects the requested store by its stable startup name or recorded canonical alias before checking that store's original filesystem identity. Looking up a healthy store leaves unrelated stores alone. The moved store still refuses requests and worker snapshots taken using either its original name or its displaced inode. An old canonical name still finds its policy even if both the original alias and its data directory have changed.

A two-store regression failed on the previous implementation: browsing the second store returned 403 after the first store moved. The corrected test checks real requests to both apps, their worker snapshots and the second store's separate root restrictions. A second regression covers a disappeared startup alias and a replaced canonical data directory.

From `server`, `.venv/bin/python -m pytest -n0 tests/test_access.py tests/test_locations.py tests/test_location_recovery.py --basetemp=/private/tmp/task30r2-green -q --tb=short` returned **69 passed in 7.70 seconds**. Only `server/modellab/path_policy.py`, `server/tests/test_access.py` and this report changed in this server round.

## Controller integration checks

Independent security review approved server fix round 2; independent web review
approved web fix round 1. Details and all twelve ticket pointers are in
`task-30-review-findings.md`; the separate browser corrections and actual preview
check are in `task-30-web-fixes-report.md`.

The full server suite ran alone on this Mac with Python 3.15.2 and a private
temporary directory: **1,771 passed, 4 skipped in 128.68 seconds** (129.94 seconds
including launcher overhead). Command: `cd server && uv run pytest --basetemp=<private temporary folder>`.
Log: `/private/tmp/outpost-task30-server-final.log`. No server tests were skipped
or weakened to obtain this result; the four existing skips remain visible.

Final web gates: **874 passed in 77 files**, typecheck and production build
passed with no chunk-size warning. The first full browser run found a real reset
focus race (11 passed, 1 failed); lab-hny.31.13 records its reproduction, fix and
independent review. After that web-only fix the full web gates passed again and
the full local Chromium suite passed **12 tests in 36.1 seconds**. Its disposable
server (PID 11378) logged complete shutdown. Log:
`/private/tmp/outpost-task30-e2e-verified.log`. The backend was unchanged after its
successful full gate. All thirteen review findings and parent lab-hny.31 closed.
