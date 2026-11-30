# Task 4 implementation report

Base: `4d4f16d98caf4ee7a52cc53591c6faf57ac25e13`. The reviewed AI-assisted coding chapter and its reader corrections were already present when the recorder guide integration was applied. The controller holds their separate verification and reference overlay.

## Learner journey

Open **Outpost recorder** at `/recorder`. Set up explains the three jobs with a local flowchart, distinguishes explicit preparation from offline runtime operation, takes an installed Ollama tag and an optional tools switch, and shows measured network checks, current work and saved identities. Opening the page only reads. Ordinary library questions require at least one imported copy with usable extracted text. Before any imports, **Test an empty library** deliberately asks a real grounded question in a fresh owned conversation. No answer or model call is assumed. Continuing a conversation selects an ID from the running session's own sidecar.

Stop reply sends the cancel request for the actual recorded turn and shows a pending stop until the service settles. Stop setup is a separate operation. Setup, ask and history views share the operation status. The latest service operation and the admitted turn's receipt keep distinct identities when another operation supersedes one. The Downloads task board links recorder rows to the screen or the exact turn. The Settings reset preview shows the service's capture count, including zero.

Saved capture, turn, stage and selected exchange use URL parameters; URL reload and navigation work without a running instance. Setup traffic has its own timeline. The question, passage pack, ordered messages and tools, model exchanges and final Outpost reply can be inspected individually. The inspector keeps original raw bytes separately from parsed projections. Source pack recognition is limited to the corroborated envelope and known message layout of Outpost revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. Individual numbered headers inside quotes remain ambiguous. Final Outpost source metadata is distinct from a model request.

Exact recorded byte totals, individual message content UTF-8 bytes, recorder timings in milliseconds, Ollama timings in nanoseconds and reported token counts use separate labels. A missing reading stays unavailable. Raw request/response previews fetch at most 65,536 bytes each and disclose the returned and total sizes. Visible text projections have a further 8,000 UTF-16-unit display limit. The raw-body attachment and settled-session ZIP preserve all available recorded bytes. Rendering captured text never follows its links, loads its media or feeds it to the diagram renderer.

The final answer stage reads the exact independent result when the selected turn is in `confirmed_turn_ids` and supports original-schema manifest results. A partial, active or interrupted capture can have a confirmed final Outpost reply. The UI preserves its source, observation time, state, notice and any bounded-result explanation. The raw reply, saved Outpost text, text projection of displayed blocks, original structured fields, marker decisions and saved sources can be compared. Outpost's `omitted` is a history count. Delete requires a separate confirmation and returns focus to the history heading. Downloads are native attachments; they can stream independently of the React page. The exact API error can open in the separate tab when an attachment is refused.

## Changed files

New recorder files, all under `web/src/features/recorder/`:

- `RecorderScreen.tsx`, `RecorderSetup.tsx`, `RecorderQuestion.tsx`, `CaptureDetail.tsx`, `ExchangeEvidence.tsx`, `FinalAnswer.tsx`, `Display.tsx`.
- `queries.ts`, `types.ts`, `evidence.ts`, `recorder.css`.
- `RecorderScreen.test.tsx`, `RecorderRoute.test.ts`, `evidence.test.ts`.

Existing web integration files:

- `web/src/app/nav.ts`, `web/src/app/routes.tsx`, `web/src/api/types.ts`.
- `web/src/features/downloads/TaskList.tsx`, `web/src/features/downloads/queries.ts`, `web/src/features/downloads/DownloadsOverview.test.tsx`.
- `web/src/features/settings/ResetData.tsx`, `web/src/features/settings/ResetData.test.tsx`.
- `web/src/features/guides/guideCatalogue.json`, `web/src/features/guides/guideAssets.ts`.
- New browser test `e2e/recorder.spec.ts`.

Reader documentation and report:

- `README.md`, `docs/architecture.md`, `docs/data-reset.md`, `docs/downloads-and-tasks.md`, `docs/glossary.md` and new `docs/outpost-recorder.md`.
- `docs/real-world/README.md`, `docs/real-world/system-overview.md`, `docs/real-world/rag.md`, `docs/real-world/serving.md`, `docs/real-world/agents.md`.
- `docs/superpowers/handoff/2026-11-30-recorder/task-4-report.md`.

No runtime, server or sibling Outpost code was changed. The new guide reuses the privately prepared teaching material. Its five diagrams, pinned source references, stream reader, experiments and terminal controller are available through Guides. The controller operates only the loopback service and checks operation IDs. Its normal completion and cancellation paths were run directly from the published snippet against a labelled in-process HTTP fixture, including byte-preserving document text, one send, independent result, stop and ZIP readback.

## Red and green evidence

The initial route regression failed on missing navigation; its focused rerun passed after the lazy route and utility entry were added. The first five component tests failed against the empty feature shell on loading/prepare, error/retry, the deliberate empty-library action, independent answer replay and deletion focus. They then passed through the screen's normal entry point.

Two additional parser regressions reproduced a historical source-like message getting classified when a later unrelated user question existed and a final SSE data line getting dispatched without its required blank terminator. Both now pass. Other observed red/green fixes cover a lost admitted-turn link after replacement, malformed session IDs reaching the API, an offline browser pausing loopback actions, a running model's identity missing on reload, the bounded independent-result error disappearing behind the manifest fallback, and the Settings reset preview discarding a zero capture count. A test typecheck caught an unsupported matcher option. The final typecheck passes.

Final focused runs:

- `pnpm --dir web exec vitest run src/features/recorder src/features/downloads/DownloadsOverview.test.tsx src/features/settings/ResetData.test.tsx src/features/guides/catalogue.test.ts`: **43 passed** across six files in 3.26 s.
- `pnpm --dir web typecheck`: **passed**.
- In `server/`, `.venv/bin/python -m pytest -n 0 -q tests/test_docs.py tests/test_guides.py`: **23 passed** in 0.44 s.
- `git diff --check`: **passed**.
- `python3 /private/tmp/modellab-recorder-guide/check-controller.py`: **2 labelled controller fixture cases passed**.

Component coverage includes import/readiness failures, a continued owned conversation, cancellation of the exact turn, zero generation calls, partial/cancelled/failed/interrupted capture states, stale old-session body completion with identical exchange IDs, safe previews and chart source/units, event-to-task reconciliation, explicit unavailable measurements, export links and focus.

## Rendered checks and remaining acceptance

The Browser plugin was unavailable. Pinned local Playwright Chromium used the built web app and a temporary loopback lab with recorder API fixtures. The first sandboxed port bind was refused. The local-only test command then ran with permission to bind. Corrections during browser verification included waiting for an enabled control before focusing, scoping a text locator to its disclosure, using the server attachment filename rather than a forced HTML download of an error response, and selecting the exact history heading.

`MODELLAB_LEARNING_SCREENSHOTS=1 pnpm --dir e2e exec playwright test recorder.spec.ts --trace off --output /private/tmp/modellab-recorder-ui-browser --max-failures=1`: **4 passed in 10.9 s**. Light and dark, 390×844 and 1280×844, each completed prepare/start/check, deliberate empty-library refusal, text import, library question, message and measurement inspection, cancellation, shutdown, final-answer replay after reload, ZIP byte comparison, cancel/confirm deletion and focus restoration. All five local reader diagrams rendered in every profile and the runtime source link resolved. The phone and desktop checks found no horizontal document overflow, page errors, console errors or requests outside the temporary lab. The browser configuration built the current app before the run. The server logged a complete shutdown; the test exited.

Screenshots are private, one setup and one replay per profile under `/private/tmp/modellab-recorder-ui-browser/`:

| Profile | Directory (files in each: `recorder-setup.png`, `recorder-replay.png`) |
| --- | --- |
| Phone, light | `recorder-recorder-lifecycl-97dda--fixtures-at-390px-in-light-chromium` |
| Phone, dark | `recorder-recorder-lifecycl-7a86b-l-fixtures-at-390px-in-dark-chromium` |
| Desktop, light | `recorder-recorder-lifecycl-82c08-fixtures-at-1280px-in-light-chromium` |
| Desktop, dark | `recorder-recorder-lifecycl-a15a8--fixtures-at-1280px-in-dark-chromium` |

The synthetic fixtures verify UI behaviour and the byte-for-byte download of a constructed fixture archive. They do not establish real model inference or independent parity across a real Outpost/Ollama exchange. Task 5 owns that acceptance. Hidden reasoning, exact per-section tokens, unseen retrieval candidates and ambiguous passage boundaries remain unavailable. Large or unclassified evidence can be inspected through the exact attachment/export. The controller owns full gates, independent review, integration and final protected LAN startup. No implementer test, browser process, runtime or model download remains active.

## Independent review fixes, round 1

All four Important findings in `task-4-review.md` were reproduced against the frozen original UI. This round changes seven files: `web/src/features/recorder/CaptureDetail.tsx`, `web/src/features/recorder/ExchangeEvidence.tsx`, `web/src/features/recorder/evidence.ts`, `web/src/features/recorder/RecorderScreen.test.tsx`, `web/src/features/recorder/evidence.test.ts`, `web/src/app/Layout.test.tsx` and this report. The Layout test adds one path to the overall Task 4 file list. The HTTP, storage and export contracts are unchanged.

1. The question stage now identifies the text submitted to the recorder. Outpost delivery is unconfirmed until an exact assistant ID is available from the host binding or saved result. A conversation ID can exist before Send. The regression exercises cancellation in that interval.
2. Generation rounds are compared in admission order across the capture, excluding setup POSTs. The timeline identifies a change within a turn or gives the numbers of the two turns when it crosses a turn boundary. A native version discovery probe before compatibility generation is shown separately with its path and recorded HTTP status. The screen leaves the reason for the protocol choice unconfirmed. Normal mixed setup traffic stays under setup.
3. For native NDJSON and compatibility SSE, complete events preceding a damaged event now retain their visible text, tool fields and choice identities. The UI reports where the projection is incomplete and preserves access to the exact body. A capped byte preview never treats its unfinished final line as a full native event. A cut UTF-8 character or invalid UTF-8 in a later event preserves the decodable earlier lines.
4. The shared layout test now expects the Outpost recorder in its actual position after Guides, keeps the complete ordered navigation assertion and verifies its destination. The destination checks also explicitly include Learning path.

**Red evidence.** `pnpm --dir web exec vitest run src/app/Layout.test.tsx src/features/recorder/RecorderScreen.test.tsx src/features/recorder/evidence.test.ts` produced **9 failed, 35 passed**. These covered the navigation list, pre-send question label, three protocol-history cases and prefix retention at both the parser and component level for both protocols. The component cases also require the incomplete-event warning and exact raw-body link. A subsequent focused case for a malformed newline-terminated UTF-8 event initially lost the earlier readable lines: `pnpm --dir web exec vitest run src/features/recorder/evidence.test.ts -t 'newline-terminated event'` produced **1 failed, 8 skipped** before its fix.

**Green evidence.** `pnpm --dir web exec vitest run src/app/Layout.test.tsx src/features/recorder` passed **48 tests across four files in 1.48 s**. `pnpm --dir web typecheck` and `git diff --check` passed. The final built-app run, `MODELLAB_LEARNING_SCREENSHOTS=1 pnpm --dir e2e exec playwright test recorder.spec.ts --trace off --output /private/tmp/modellab-recorder-ui-browser-fix1 --max-failures=1`, passed **4 Chromium fixture journeys in 10.7 s** with the same light/dark and phone/desktop profiles as above. Each completed the cancellation and saved replay journey with labelled fixtures. Screenshots are under `/private/tmp/modellab-recorder-ui-browser-fix1/`. The final local test server recorded a complete shutdown. There are no implementer processes, downloads or runtime instances still active.

The two Minor findings on terminal-example settlement and natural Tab/width coverage remain assigned to final review. Real-model acceptance remains Task 5. The controller owns broad gates, independent re-review and commits.
