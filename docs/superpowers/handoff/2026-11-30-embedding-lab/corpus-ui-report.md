# Phase 4A Prepare interface

The interface is ready for independent review. It adds the Embeddings utility at
`/embeddings` and opens a saved version at `/embeddings/:bundleId`. The authored
field-station lesson is the first action. Each stage explains why it is needed.
Document search by meaning and model training belong to a later stage.

## Review scope

- `web/src/features/embeddings/CorpusScreen.tsx`, `Catalogue.tsx`, `Bundle.tsx`, `Passages.tsx`, and `Grades.tsx`
- `web/src/features/embeddings/api.ts`, `useCorpusAction.ts`, `corpus.css`, and `CorpusScreen.test.tsx`
- `web/src/api/client.ts` and `client.test.ts`
- `web/src/app/routes.tsx` and `nav.ts`
- `web/src/features/guides/links.ts` and `web/src/features/learn/LearningPath.tsx`
- `e2e/embedding-corpus.spec.ts`

The shared client reuses the lab's error handling for a raw NDJSON File body
and for the explicit JSON export POST with the server's attachment filename.
Reads use short-lived React Query entries and AbortSignal. Draft root, submitted
text, preview, lookup, export and consent state stay in the current view.
Save and authored POSTs are allowed to finish if the view closes. The UI ignores
their obsolete return values. Upload cancellation explicitly offers a catalogue
refresh to check whether publication completed.

Changed selections erase preview and save actions while reading a new preview.
A stale save reports the required re-preview. Old bundles are still in the
catalogue. Damaged entries display bounded server recovery hints and honour
the cursor even when their page has no healthy IDs. The API contract is
`docs/superpowers/handoff/2026-11-30-embedding-lab/corpus-api.md`.

## Checks and recorded outcomes

The first test run against a mounted empty Prepare component failed on all four
missing learner actions, including the required code lookup and sparse grades.
The final targeted Vitest command passed 33 tests across three files:

```sh
pnpm --dir web test src/features/embeddings/CorpusScreen.test.tsx src/api/client.test.ts src/features/learn/LearningPath.test.tsx
pnpm --dir web typecheck
```

Logs are `/private/tmp/modellab-embedding-ui-red.log`,
`/private/tmp/modellab-embedding-ui-focused-final.log`, and
`/private/tmp/modellab-embedding-ui-types-final.log`. Focused additional coverage
includes obsolete question/preview responses, exact UTF-8 offsets with a skipped
segment, no markup interpretation, private export consent, aborted raw upload
and a damaged-only catalogue page followed by a healthy entry.

The real Chromium browser run from the disposable candidate at
`/private/tmp/modellab-embedding-ui-browser.XKf7VB` built the app and ran these tests:

1. **follows the real field-station lookup, alternative answers and explicit no-answer**
   Open from Learning path, navigate to the preparation guide, predict then
   submit by keyboard, see the two BRINE-410 results and separate BRINE-401
   result, inspect the original bytes, follow both grade-3 answers, find the useful
   grade-0 example and BRINE-401 distractor, compare the saved meaning question
   in exact lookup with its known answer, and find both CHART-116 slips while
   its jam question remains declared no answer. Check keyboard focus, 390 px in
   both themes, and full JSONL export/import against the byte-identical attachment
   and original bundle/corpus IDs. Console and page errors empty in this flow.
2. **previews a local source, imports sparse labels, refuses a stale save and resets only lab data**
   Preview and save an external Markdown fixture, retain two accented and emoji
   UTF-8 spans around an omitted line, confirm a copied inline image tag remains
   text and triggers no external call, import an actual label-only file with its
   returned IDs, keep absent grades ungraded and show the submitter's provenance,
   acknowledge private export, change 768 to 512 bytes and see one invalidated
   grade, refuse a save after editing the previewed source, re-preview and save
   a new unlabelled version, and check that existing reset navigates open tabs
   to Settings, deletes the lab bundles and preserves the actual external text.
   The stale URL shows the backend recovery state. Page errors empty throughout.
3. **explains the fixed pin and missing staging, then reads a verified stage if supplied**
   Show the real terminal command from the missing-stage response at 390 px.
   Copy the previously verified lab-owned stage and preview at 768 bytes. The
   actual totals are 48 passages (13 Train, 32 Validation, 3 Final), 10 sources,
   34 questions and 54 judgements. The new public bundle shows 45 weak heading
   judgements and 9 reviewed judgements. Read one labelled question, show the
   heading-derived provenance and verify browser requests stay on the lab origin.

```sh
PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
MODELLAB_THREADS=1 MODELLAB_LEARNING_SCREENSHOTS=1 \
MODELLAB_E2E_EMBEDDING_STAGE=/private/tmp/modellab-embedding-corpus-cli-wc354e6n/data-a/embedding_corpora/staged/outpost-docs \
pnpm --dir e2e exec playwright test embedding-corpus.spec.ts --trace off
```

Browser log is `/private/tmp/modellab-embedding-ui-browser-final.log`. Browser
plugin was unavailable. The default managed execution denied binding a loopback
port, so the browser suite ran with a temporary local-port approval. The isolated
candidate starts from `e78c120` plus enumerated UI and root source/guide overlays,
shares installed packages through links, resolves Python from the candidate,
uses a random loopback port and a temporary lab data folder, and removes that
folder on shutdown. The external input is another temporary sibling. The staged
data source is a lab-owned fixture copied into the temporary lab, with no Git
invocation and no sibling service. There were no owner-data operations, deployed
changes or commits. Full combined gates are owned by the controller. Chromium
headless covers keyboard and 390 px layout. Physical touch and other browsers
remain untested.

## Screenshot evidence

All screenshots are generated from real disposable data. The grade screenshot
shows the first four actual rows for a readable crop. No private owner text or
private paths are present.

- `/private/tmp/modellab-embedding-ui-browser.XKf7VB/e2e/test-results/embedding-corpus-follows-t-ee05d-wers-and-explicit-no-answer-chromium/embedding-prepare-desktop.png`
- `/private/tmp/modellab-embedding-ui-browser.XKf7VB/e2e/test-results/embedding-corpus-follows-t-ee05d-wers-and-explicit-no-answer-chromium/embedding-exact-desktop.png`
- `/private/tmp/modellab-embedding-ui-browser.XKf7VB/e2e/test-results/embedding-corpus-follows-t-ee05d-wers-and-explicit-no-answer-chromium/embedding-grades-desktop.png`
- `embedding-inspector-mobile-dark.png` and `embedding-inspector-mobile-light.png` in the same folder.
- `embedding-unicode-mobile-dark.png` and `embedding-boundary-preview.png` in the local-source test output folder.
- `embedding-missing-stage.png` and `embedding-pinned-preview.png` in the fixed-pin test output folder.

## Independent-review corrections

Review was scoped to the inherited data-root hazard and two focus regressions.
The original scoped patch is `/private/tmp/modellab-embedding-corpus-ui-fix0.diff`.
The correction delta is `/private/tmp/modellab-embedding-corpus-ui-fix1.diff`;
`git apply --check` accepted it against the original frozen files.

- Playwright now ignores an inherited `MODELLAB_E2E_DATA` in the runner and
  creates a private directory directly under the canonical OS temporary
  directory. The runner and its direct children verify the expected real path,
  runner PID and filesystem identity. The test server verifies the shared root
  before launch and before cleanup. Corpus journeys check the actual API's
  reported root before mutation, again before confirming deletion, and before
  copying a stage. Each staged parent must resolve to its own expected path.
  The disposable config-only probe reproduced the inherited root before the fix.
  The corrected probes preserved the sentinel in the inherited root and
  rejected an inserted symlink at the generated location. No destructive
  probe ran against an existing lab.
- Cancelling a pending upload now returns focus to the file input after it
  becomes enabled. Completing a private export returns focus to Export JSONL
  after the confirmation closes and the export control is enabled. Both
  additions to the keyboard unit tests failed first with focus on the document
  body and then passed. The browser private export also verifies restored focus.

The latest focused run passed 33 tests, and TypeScript passed. Logs are
`/private/tmp/modellab-embedding-ui-fix1-red.log`,
`/private/tmp/modellab-embedding-ui-fix1-focused.log` and
`/private/tmp/modellab-embedding-ui-fix1-types.log`.
Safe isolation probes are recorded in
`/private/tmp/modellab-embedding-ui-reset-red.log`,
`/private/tmp/modellab-embedding-ui-reset-green.log` and
`/private/tmp/modellab-embedding-ui-reset-identity.log`.

All same three Chromium journeys passed again in 7.3 s at disposable loopback
port 54443. The invocation used the browser command above plus an inherited
`MODELLAB_E2E_DATA` pointing to a second newly created temporary fixture
containing a sentinel. The full run, including reset and stage copy, left that
sentinel unchanged. The run used the verified staged fixture again and recaptured
screenshots at the same paths. Browser log is
`/private/tmp/modellab-embedding-ui-fix1-browser.log`. No owner path or live
server was used, and no commit was made. The correction is frozen for scoped
rereview.

## Combined web gate navigation assertion

The combined suite exposed one stale expected navigation list in
`web/src/app/Layout.test.tsx`. The unchanged exact-order assertion now includes
Embeddings between N-gram lab and Learning path, and the existing destination
assertion checks `/embeddings`. No production files changed in this follow-up.
The controller's failing run is
`/private/tmp/modellab-corpus-ui-final-web.log`. The focused command
`pnpm --dir web test src/app/Layout.test.tsx` then passed all 25 tests.
Log and narrow diff are `/private/tmp/modellab-embedding-ui-layout-test.log`
and `/private/tmp/modellab-embedding-ui-layout-test.diff`.
