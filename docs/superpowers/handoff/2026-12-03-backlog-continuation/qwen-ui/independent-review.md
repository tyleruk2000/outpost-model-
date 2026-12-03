# Independent admission / measured-read UI review

Scope: incremental migration from the accepted Task 5 fix1 UI against contract base `b3b2a91`, including adjacent selection, event and teaching behaviour. Product source remained read-only. No root edits, subagents, downloads, real model runs, owner data access or full-suite repetition.

## Artifact identity

Independently verified:
- Incremental patch SHA256 `c05ba25e4f8b1f379c87c83acab61880cdca3c9162f43dc7433b1f9f5cb14729`.
- Full patch SHA256 `85a710154401df8d4fc80408e8282f00571131d15850cf79450b577909260666`.
- All 14 final file hashes match the manifest.
- Test-only `nativeOpen.test.json` equals the repository's retained `server/tests/fixtures/chat_tuning_native_open.json` payload. Its test/harness outer run identities and checkpoint bytes remain illustrative, not independently observed browser-run evidence.

## Strengths / spec alignment

- The new device action is explicit and sends only fixed asset identity and selected device. Mount, selectors and saved readers do not POST a check. Missing assets/tools disable the action. Device selection is available before preparation, permitting a person to request an unavailable device's check.
- `checkedDevice` separates queue-only checks from execution admission: supported environment, finite probe result, all distinct identity fields present as digests, matching requested/observed device, required verification flags true, and model/training/inference flags false. Setup eligibility additionally matches current assets/tools and its device/evidence/runtime/profile bindings. Helper, numerical worker, historical proof, current app, completed profile/session and stable guard policy are displayed separately rather than relabelled as one proof.
- A POST receipt is validated against the request, then passive Setup is refreshed; the response alone is not inserted as successful Setup. Failed or cancelled rechecks conservatively suppress that device's earlier eligibility in the mounted panel. Late cancelled responses cannot restore it. Error, busy and unsupported states retain an explicit retry action.
- Teaching says “eligible to queue”, explains that the lightweight check opened no model, and requires fresh model/resource admission in the training slot. It makes no inference capability promise.
- Native model observations are bound to the selected run and immutable identity. Their inventory is hidden when the pinned metadata is stale. Stored BF16 elements/tensors, unique live elements/tensors, alias-inclusive elements, actual shared-object/storage result, stored alias shapes/ranges and named trainable adapter shapes remain separate recorded quantities. No recipe-derived counts or BF16-to-live-memory calculation is introduced.
- Completed checkpoint file bytes are displayed separately from process RSS and device observations with explicit storage scope. Missing observation/size values retain server reasons or explicit absence defaults. Inspect retains the observation/source/frozen-base digests. Reading these values adds no model execution.
- Accepted checkpoint catalogue invalidation, unchanged-status comparison refresh, strict step selection and stage keyboard navigation remain intact. The increment leaves the accepted shared event/Train/Runs seams unchanged.

## Code quality and checks

The migration is confined to the feature DTO/helpers, presentation, tests and test-only fixtures. Existing bounded tables contain long alias and adapter records. No production import of the measurement fixtures or hardcoded inventory counts was introduced.

Independent targeted rerun passed: 2 files / 37 tests (`ChatTuning.test.tsx`, `ChatTuningLinks.test.tsx`). This includes explicit request/refresh, wrong device, missing helper revision, failed recheck, cancellation, absent measurements, wrong observation ownership and existing mounted event/stage regressions.

Reviewed supplied final logs: 30 files / 525 scoped tests passed; typecheck and production build passed. Reviewed the four synthetic browser receipts and harness scope: 1440/390 widths, light/dark, keyboard navigation, no document-width overflow, and only the explicit device-check write. This review did not independently run the browser and does not elevate its mock receipts to real runtime acceptance.

## Issues

### Critical
None found in this scoped candidate.

### Important
None found in this scoped candidate.

### Minor
No additional requested correction.

## Joined acceptance requirements

- Server registry, not digest syntax in the browser, authenticates the distinct helper/numerical/history sources, current app lifetime, actual probe and invalidation of obsolete checks. Actual execution still requires fresh DeviceAdmission in the owned slot.
- Backend must publish validated NativeOpenObservation from the real opened worker response and file_bytes from the completed saved descriptor. UI support closes the presentation gap; synthetic outer identities and illustrative sizes do not close producer or real acceptance requirements.
- Verify the agreed backend run.status publication after durable comparison transitions, even if ordinary status is unchanged, plus real checkpoint events through this UI.
- Root retains guide/glossary updates, real integrated browser/device/training/evaluator acceptance and full release gates.

## Declined to judge

- Authenticity of source/history/app-instance records and actual native device support: backend registry and guarded execution responsibilities outside this UI migration; checked the UI's scope and field binding only.
- Native counts and checkpoint bytes as newly produced joined-run measurements: producer integration and real acceptance are outside this patch; reviewed direct rendering, provenance and absence semantics.
- Real numerical updates, queue execution, resume parity and held-back evaluation quality: unchanged backend dependencies, not established by mock UI tests.
- Full release gates and independent real browser acceptance: root-owned; targeted tests and supplied mock browser evidence are not substitutes.
- Gate 3/export, private imports, arbitrary model support or live Outpost adoption: outside fixed authored Gate 2 scope.

## Assessment

**Ready for candidate integration: Yes.** The explicit device-check migration and measured-read presentation align with the reviewed contract, preserve the earlier fixes and introduce no blocking issue found in this scoped review.

**Ready for final release: Not established.** Actual producer/event integration, guarded current-device and model acceptance, documentation and root gates remain necessary. No real capability or improvement claim follows from this UI verdict.
