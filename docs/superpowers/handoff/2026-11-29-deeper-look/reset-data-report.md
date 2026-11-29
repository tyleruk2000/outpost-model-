# Delete lab data from Settings — lab-hny.28.5

Implemented, awaiting independent review and combined repository gates. No current
user data was deleted; every endpoint test used a disposable pytest directory.
No commit or publication was made by this implementer.

## Behaviour

Settings has a separate deletion card. Preview lists the configured local data
folder and the owned entries actually present. The person must type
`DELETE MODEL LAB DATA` and press an explicit button; Enter in the text box does
nothing. Cancellation does not submit. Pending actions are disabled and guarded
against double clicks. Errors discard confirmation and require another preview.
There are loading, error and empty states. Focus goes into confirmation after a
preview, and back to Preview deletion on cancellation or deletion error.

The server exposes `GET /api/settings/reset-preview` and
`POST /api/settings/reset` with `{token, confirmation}`. A random preview token lasts
five minutes and is consumed by an attempt that reaches the validated handler; the tree's file metadata fingerprint
must still match. Deletion targets only datasets, tokenisers, runs, experiments,
uploads, downloads and settings.json. It does not delete the containing root,
unrecognised files, original source files, code, Outpost or external archives.
Linked collection roots, linked/special settings, mounted subtrees, special files
and overlapping archive roots are refused. Nested symlinks are removed without
following their targets. Archive local catalogue entries disappear, which the UI
says explicitly. The browser theme is retained.

An ASGI gate covers whole API responses (including generation and download/export
streams). Reset refuses another request already in flight; new requests are refused
while resetting. The idle event stream is exempt. Host/Origin checks remain outermost.

Background work is refused, never forcibly stopped or erased underneath a worker:
TaskBoard covers dataset builds/conversions, tokeniser training, encoding, neuron
indexes, training and queued runs. Additional checks cover transfer threads and
actual download workers (even cancelled ones), plus queued/running/verifying download
records. Scheduler admission is closed under its own lock and its thread is joined
before filesystem deletion. Existing background writers can outlive task register
entries, so a conservative thread-name check also covers dataset-, tokeniser-, run-,
convert-, neurons-, storage-, download-, encode and queue-hand-over threads. This
can refuse reset when a second app instance in the same process is doing work; that
is intentional. Future background writers must be added to this guard.

On success, adapters and One step state are forgotten, task progress/queue state is
cleared, and download and storage services are reconstructed. `lab.reset` makes
connected tabs navigate to Settings, clearing page memory; the initiating tab also
clears its query cache and navigates on the response. A partial filesystem or
reinitialisation failure fails closed: subsequent API work is refused until restart,
and the error says some data may have been removed.

Prepared/damaged filesystem entries are covered. A hostile local process racing
filesystem operations remains outside the repository's documented threat model.

## Tests and evidence

RED: `UV_CACHE_DIR=/tmp/modellab-reset-uv uv run pytest tests/test_reset_data.py -x
-n 0 --basetemp=/tmp/modellab-reset-tests`: the first reset test failed with the
expected missing reset-preview endpoint (404).

RED: `pnpm test src/features/settings/ResetData.test.tsx`: with a null component,
all three initial behavioural tests failed because Preview deletion was absent.
The cross-tab event regression separately failed because no reload was requested.
The special-settings regression failed on an attempted FIFO read (a guard prevented
actually blocking the test); the implementation now rejects it before reading.

GREEN, latest focused server run:
`UV_CACHE_DIR=/tmp/modellab-reset-uv uv run pytest tests/test_reset_data.py
 tests/test_settings.py -n 0 --basetemp=/tmp/modellab-reset-tests`
— 34 passed in 1.28 seconds (29 reset, 5 existing settings).

Coverage includes exact confirmation, stale/expired previews, every owned collection,
external source/archive preservation, nested links, linked collections, special
settings, nested mounts, each task kind, cancelled-but-live writer threads, queued
and exiting downloads, transfers, concurrent requests in both directions, partial
failure, host/origin protection and fresh dataset creation after reset.

GREEN web:
`pnpm test src/features/settings/ResetData.test.tsx
 src/features/settings/SettingsScreen.test.tsx src/api/events.test.tsx`
— 31 passed. Covers Enter, cancellation, double-click/pending, errors, empty data,
cache removal, successful navigation and cross-tab reset without stale event dispatch.
`pnpm typecheck` and `git diff --check` pass.

Whole repository tests/build and browser checks are owned by the coordinating agent
against the combined work. These are not claimed complete here.

## Changed files

- server/modellab/reset_data.py (new)
- server/modellab/app.py (router and middleware mounting)
- server/tests/test_reset_data.py (new)
- web/src/features/settings/ResetData.tsx and ResetData.test.tsx (new)
- web/src/features/settings/SettingsScreen.tsx (mount, preserving the parent's guide prop)
- web/src/features/settings/settings.css
- web/src/api/resetNavigation.ts (new)
- web/src/api/events.ts and events.test.tsx
- web/src/api/types.ts (lab.reset event)
- this report

The bead was created successfully. Its auto-export attempted git staging and was
refused by filesystem permissions; no staging or commit was subsequently attempted.
