# Task 26 — Storage and an archive location

Status: implemented, UNREVIEWED.

Storage lists runs, datasets, tokenisers and uploads with their sizes. It shows local free space, the configured archive and its connection state. A learner can change the archive folder, archive or restore a stopped run, follow its byte progress, or confirm an item's deletion. The runs list marks archived runs. Explore can read their saved steps while the original archive is connected. Continue and One step direct the learner to restore first.

The server keeps each run's settings, metrics and archive record locally. The record identifies its original archive and lists the names and sizes of the saved files. The transfer writes checkpoints and snapshots into a temporary folder on the destination disk. It verifies names and sizes before switching the recorded location and removing the old copy. After an interruption, the lab can use its record to clear an incomplete copy or finish an interrupted transfer. A missing or different disk marker leaves the run visible with its last recorded archive size. Training stays on the local disk.

The server changes are in `storage.py`, `storage_routes.py`, settings, app startup, run storage, training and the readers of saved steps. Upload and tokeniser deletion check for builds, training and run references. The web changes cover the Storage page, navigation, progress events, the Runs and Explore controls, Chat's checkpoint selection and the teaching text. The source excerpt and glossary describe the transfer the learner can see.

## Test evidence

The initial HTTP cases failed on the missing storage routes and setting. The first web tests failed on the missing Storage page. The integration tests exercise archiving a trained run, exploring its saved steps, restoring it, refusing active or queued runs and refusing to read from a different disk. Child processes exit abruptly during archive and restore so the recovery checks read the journal left by a real process exit.

- The focused HTTP, settings and dataset build tests passed (42). A damaged settings file with an archive path and no recorded identifier initially appeared connected. The fix requires a valid saved identifier before the folder can be used.
- The eight RunStore integration cases passed, including reading a step during a transfer and refusing snapshot deletion on an archived run. A wider run of queue, snapshots, Timeline and run tests passed (112).
- All 14 archive engine tests passed. Seven use a child process that exits during a specific write, rename or switch. Other cases check what happens when the mounted folder changes during a copy, when copied sizes differ, and when the destination fails to flush a directory.
- Chromium at 390 × 844 in both themes archived and restored three checkpoints and three snapshots from a trained run. Each transfer reported 5,331,504 bytes. SHA-256 matched for every saved file. The browser received progress and completion events, read real odds from the archived model, and kept the charts available when the archive went offline. A replacement folder was refused until the original marker was reconnected at its new path. Confirmed and cancelled deletions used disposable fixtures.
- A separate check copied 3,000,030 bytes between two Linux filesystems with different device IDs (`/tmp` and `/dev/shm`). File hashes matched on both archive and restore, and the source payload was removed each time. A physical removable disk and a mounted network share were not available for testing.
- The first keyboard check found that saving or clearing the archive folder and starting either transfer could move focus to the document body. After the fix, Save retained focus, Clear moved focus to the folder input and the transfer button retained focus as its action changed. The browser recheck passed in both themes.
- A full web run subsequently caught an intermittent loss of Save's focus as the archive setting refreshed. The keyboard test reproduced it twice in 40 attempts. The form now retains the entered path until the refreshed inventory confirms it. A test holds the inventory at its old value to cover that ordering. All 40 repeat attempts passed after the fix.

The model loader interface accepts a path. The lab checks the archive identity, run ownership and file size before passing that path to a model kind, including on cache hits. A third-party kind that delays opening the path still depends on what is mounted at the time of its open. The background copy uses open directory descriptors and has a separate check for exchanging a disk during the copy.

## Full gates

- `cd server && uv run pytest`: 1,323 passed, 15 slow tests deselected in 261.66 seconds. This exceeded the 240-second target. An earlier green run emitted seven Python warnings about forking a multithreaded process. The crash tests now start fresh child interpreters, as the other worker tests do. All 14 engine tests passed in 2.19 seconds and the final full run emitted no warnings.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 729 tests passed in 66 files in 102.68 seconds. Type checking and the production build passed.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 25.9 seconds.

The browser and test servers were stopped. No open design questions for this task.
