# Recorder model preparation review

## Spec compliance

**Issues found.** Ownership-checked staging cleanup, restart recovery, cancellation at completion and preservation of an explicitly chosen model need fixes. All 20 review-package files matched their supplied SHA-256 hashes against base `a338b00d909025d8da43e903913f6cd0a286a93f`.

**Pending acceptance.** The implementer reports a real local Ollama inventory request and fixture-based pull and browser tests. A real registry transfer, verification against the pinned manifest, offline startup and generation remain controller checks. This review started no services or downloads and did not repeat test runs.

## Strengths

- The two new routes accept fixed actions, and reject extra fields and query options. Reading status uses a saved receipt and a bounded local manifest. The model download and runtime image references are chosen by the server. See `server/modellab/recorder/routes.py:120` and `server/modellab/recorder/model_assets.py:195,276,347`.
- The publisher checks blob sizes and SHA-256 values and links a complete file into place without replacing an existing destination. It writes the tag last and verifies a destination installed by a concurrent writer. See `server/modellab/recorder/model_assets.py:71,100,119` and `server/tests/test_recorder_model_assets.py:164`.
- Progress identifies the individual model file when Ollama supplies measured bytes. The setup screen explains the separate runtime download, gives its destination and shows the time of the last check. Keyboard tests exercise cancellation and retry at 390 px in both themes. See `web/src/features/recorder/RecorderSetup.tsx:55` and `e2e/recorder-model-assets.spec.ts:33`.

## Issues

### Important

1. **Staging cleanup can delete a different directory.** At `server/modellab/recorder/model_assets.py:389`, the identity check and recursive deletion resolve the staging pathname separately. A concurrent rename in the shared model folder between those calls can direct deletion into a replacement directory. The earlier identity capture at line 382 also reopens a path after validating its owner marker. Anchor validation and recursive cleanup to the same open directory identity. Make final name removal refuse a replacement, and cover preservation of an unrelated replacement directory in a filesystem fixture.
2. **A restart can leave large publication files behind or prevent retry.** At `server/modellab/recorder/model_assets.py:102`, the publisher creates a randomly named file in the shared destination. Its only cleanup is a Python `finally`. A process exit during copying can strand hundreds of megabytes under a name unknown to recovery. The container journal has already been removed at line 328. An exit after the shared tag is linked leaves another full copy in staging, which a successful retry skips at line 380. An exit between creation of the staging directory at line 238 and its marker at line 248 also leaves a directory that every retry refuses. Keep enough private, durable ownership information to settle each phase, and check for previously owned staging even when the shared model verifies on entry. Add restart fixtures at those boundaries and verify preservation of unrelated files.
3. **The service can accept a cancellation and report success.** At `server/modellab/recorder/model_assets.py:392`, the last cancellation check precedes saving the receipt. Until the worker publishes its terminal state, `server/modellab/recorder/service.py:449` can still acknowledge cancellation. The worker then publishes success at line 525. Establish a finalisation boundary under the same service lock used by cancellation. Settle a request already accepted, and reject new requests once completion has been committed to. A test that pauses at the receipt write can check both possible outcomes without relying on timing.
4. **Returning from Downloads and tasks can replace the user's selected model.** At `web/src/features/recorder/RecorderSetup.tsx:40`, the manual tag lives only in the mounted setup component. Following the link offered at line 82 unmounts it. If the install finishes while the user is viewing progress, returning to Set up fills in Qwen3 even when they previously entered a different installed tag. Preserve the manual selection across the documented navigation path. Exercise entering a different tag, starting preparation, following the progress link and returning after success.

### Minor

- `web/src/features/recorder/RecorderSetup.tsx:56` gives the weight download size. Publication temporarily needs a second copy on the model drive, as the runtime guide explains. A short note beside the action would help a learner distinguish download size from required free space.

## Focused checks beyond changed hunks

- For the risk of removing a foreign Docker container, checked `DockerRuntime._owned` at `server/modellab/recorder/runtime.py:372`. It checks the generated name, labels and recorded ID. The new recovery path separately checks the image before removal.
- For cancellation and recovery during shutdown, checked the existing worker join and ownership-release paths at `server/modellab/recorder/service.py:784` and the startup recovery call at line 164. They cover an outstanding Docker journal. They cannot discover the host publication temporaries in finding 2.
- For interaction across screens and task progress, checked the recorder view switch at `web/src/features/recorder/RecorderScreen.tsx:62` and task link and byte rendering at `web/src/features/downloads/TaskList.tsx:8,37`. The task returns to the setup route, recreating its component.

## Assessment

**Task quality — needs fixes.** The explicit download boundary and no-replace publication cover the ordinary path. Address the four lifecycle and selection issues before real-model acceptance.
