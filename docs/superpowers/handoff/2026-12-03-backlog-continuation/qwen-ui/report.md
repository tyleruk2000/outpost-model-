# Fixed-Qwen UI device-check and measured-read migration

Candidate awaiting independent scoped review. Fresh private archive `/private/tmp/modellab-qwen-ui-admission`, exact root base `b3b2a91`, then the accepted Task 5 fix1 full patch applied before these amendments. The prior accepted package and its review remain untouched at `/private/tmp/modellab-qwen-lesson-ui`; its 13-file source snapshot is preserved here under `accepted-ui/` and checked against the accepted manifest.

## Frozen deliverables

- `ui-admission-incremental.patch`: changes against accepted Task 5 fix1 UI. This increment changes only tuning feature files and adds one test-only native inventory fixture.
- `ui-admission-full.patch`: all 14 UI/test/seam paths relative to b3b2a91, including the unchanged accepted Train/Runs/event seams.
- `deliverable-hashes.json`: root before, accepted-UI before and final after hashes for every path.

No root product changes, server/app registration edits, commits, downloads, model runs, full web suite repeats, or live owner actions occurred.

## Device check migration

DeviceStatus now reads `.check`, not `.admission`. The TypeScript DeviceCheck interface includes the reviewed queue-only scope, supported environment, observed device/dtype/result, every identity digest, required true verified flags and required false model/training/inference flags. UI eligibility rejects missing `probe_revision` and distinguishes lightweight-helper source from numerical-worker source; it also requires matching device, evidence, runtime, historical profile and current asset. It does not claim to authenticate trusted worker/history code: server registry still owns source integrity, current app lifetime and fresh execution admission.

The explicit **Check training device** action sends `{asset_revision, device}` to `POST /api/chat-tuning/devices/check`. Direct DeviceCheck response was confirmed with the queue implementer; the UI validates it against the request and refreshes passive Setup before advertising eligibility. Device selection, mount, navigation and GET do not perform the check. Missing assets/tools disable it. Pending checking, stop-waiting cancellation, busy/unsupported/error responses and retry are visible. A failed or cancelled recheck locally suppresses that device’s old successful eligibility until a subsequent successful explicit check, so an old receipt cannot keep Start enabled after a failed recheck.

The device picker is available before preparation so unavailable devices can be selected for an explicit check. Wording says eligible to queue, not ready to execute: this is a historical lightweight operation, no model was opened, and model/resource admission is checked again in the shared training slot after Start. Check provenance lists separate probe/helper, numerical worker, numerical history, app instance, evidence, completed profile/session, stable policy, runtime and asset identities.

## Measured saved reads

RunEvidence’s NativeOpenObservation is bound to the requested run and immutable identity before rendering. Explore/Inspect show direct stored BF16 element/tensor counts; unique live base element/tensor counts; alias-inclusive live named elements; actual tied-object/storage result and both stored alias shapes/ranges; actual trainable adapter tensor/element counts, device/dtype, and all 112 named shapes inside TableScroll. Counts are never calculated from the recipe or model name. No live-base dtype or memory peak is inferred from stored BF16 elements. Observation/source/frozen-parameter identities remain accessible.

Checkpoint `file_bytes` renders separately from process RSS and in-child MPS observations, with completed-file scope. Absent model observations and file byte counts retain the server-provided reasons; older absent properties use the contract’s explicit absence defaults. Reading/selecting these records performs no forward pass. The accepted stage controls, depth/selection behaviour, exact checkpoint event invalidation and unchanged-status comparison refresh tests remain intact. Backend still must emit `run.status` after durable comparison changes, even if ordinary status value is unchanged.

## Evidence provenance and tests

`contractExamples.test.json` is the independently reviewed admission-contract exported examples copied without production use. `nativeOpen.test.json` is the exact `server/tests/fixtures/chat_tuning_native_open.json` payload from retained Task 2 measurements: it contains no synthetic outer run identity. UI tests/harness wrap it in an explicitly illustrative outer identity, and use synthetic checkpoint size 16,384 bytes solely to exercise the reader. This does NOT authenticate a browser-run model observation or claim those checkpoint bytes were measured. Production bundles do not import these test fixtures or hardcode counts.

- `admission-red.log`: eight failures/26 passes after writing the new contract/interaction/read regressions and migrating ready mocks; missing explicit check and measured-read UI were observed before implementation.
- `admission-recheck-red.log`: failed recheck left old eligibility enabled; one failed/36 passed. Added local conservative invalidation and reran green.
- `admission-scoped.log`: **30 files / 525 tests passed**, covering tuning/train/runs/api/app. Tuning itself has 37 tests, including the previously accepted actual-Layout checkpoint/status event and stage-navigation regressions. New coverage includes explicit check body and passive selectors, no optimistic readiness from POST alone, cancellation/late result, busy/unsupported/failure, missing helper revision, failed recheck, wrong device/observation identity, actual inventory/shape rendering, separate file bytes and absence reasons.
- `admission-types.log`: typecheck passed.
- `admission-build.log`: production build passed.
- No full web/server suite repeated; root owns final integrated gates.

## Mock browser scope

Browser plugin unavailable; installed Playwright used with a private localhost Vite/MemoryRouter harness. `browser-check.mjs`, `admission-browser-evidence.json` and `admission-*.png` record 1440×1000 and 390×1000, both themes. Pass: stage keyboard and focus target, token keyboard selection, mode preservation, expanded prompt/labels/actual aliases/all adapter shapes, no horizontal document overflow, no console errors or outward requests. Initial reads/selections had zero writes. A second mocked setup exercised explicit check via Enter, refreshed eligibility, separate helper/numerical provenance, and no Start without preparation; exactly one explicit `/devices/check` write per scenario, no other mutations. Visually inspected the 390-light inventory viewport. Screenshots are illustrative UI records, not new native or backend acceptance.

## Remaining joined acceptance

The earlier DTO gap for measured inventory and completed-file size is now represented in the UI, but actual producer integration, source authenticity, backend events and real browser/device/training/evaluator acceptance remain dependencies. Queue implementation must produce checked current Setup/DeviceCheck records, actual NativeOpenObservation from the native opened reply and actual file_bytes from the completed descriptor. Root owns documentation/glossary (BF16 vs unique live counts, alias semantics, queue eligibility vs model admission), app registration and final full gates. No Gate 3 readiness or model improvement claim is made. Same independent reviewer should assess this incremental contract migration before integration.
