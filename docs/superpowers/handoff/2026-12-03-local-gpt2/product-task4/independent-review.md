# Task4 production integration — independent review

**Verdict: ACCEPTED for this frozen parent integration component.** No actionable finding confirmed. This does not establish actual guarded prepare/compare/training, product activation or fresh native proof for the changed source identity.

## Frozen identity verified

Reviewed the complete eight-file patch and surrounding asset/job, auxiliary scheduler, host, app shutdown and reset behaviour in `/private/tmp/gpt2-product-task4-integration` against its separate baseline.

- Patch SHA256: `8dfbff221775969b6e20d411b102b03d15bd8a4268c10adb7776c91ef28606c6`.
- Independently verified all eight before/after hashes, packaged replacement bytes and every preservation-manifest hash.
- Independently checked all nineteen source-lock entries against candidate bytes and canonical revision `4f74ff037ad572a463c9519015a864b42271251b44845205493a92b2ba584262`.

## Reviewed behaviour

The factory binds GuardedExecutor to this exact TrainingWorker verifier and passes operation/kind/check_stop through the accepted auxiliary interface. A missing approval remains unavailable even with a genuine lease. Every product factory kind passes the same conservative predecessor guard; heavy operations also retain the scheduler's post-reservation guard. Recovery catches unresolved ownership to preserve passive access and refuses further jobs. The already accepted conservative terminal non-scan/no-child rule remains explicit; this patch does not fabricate a teardown receipt or exclude its current operation.

Operator source configuration is captured as a configured filename and parsed afresh for permission. The bounded checked configuration bytes/identity and source ID contribute to permission revision. Removal or private-state changes revoke current access; merely moving the original source does not invalidate an owned immutable copy while its configuration remains authorised. Source permission/catalogue checks do not open model contents. Existing explicit private consent, current asset readiness and receipt rechecks remain in force.

Job threads use retention_host.start_thread with the app's host, reserving ownership before dispatch and holding it until the real target returns. A failed registration of a never-started thread no longer creates an unjoinable owner. If dispatch actually began, the instance/thread remain retained. No alternate scheduler or process-recovery mechanism was introduced.

Shutdown attempts jobs before assets and before the worker. Unconfirmed jobs prevent asset-handle closure; app error collection still attempts remaining owners and reports failure. Reset adds only owned product roots, checks service activity and shared-worker busy state, repeats ownership/idle checks at the final deletion barrier, and closes/rebinds services only within the deletion path. Pre-deletion refusal preserves the existing usable pair; post-deletion failure retains the established reset-failed fence. TaskBoard consumes generic JobInfo metadata without source paths, names or private content.

Startup and sources GET are passive; public routes do not claim prepare/compare/train support prematurely. Existing Host/Origin/access/reset machinery protects registration. The source-lock boundary follows root's explicit execution-component ruling; app/reset/tasks integration remains separately reviewed and release-commit-bound.

## Independent checks

Executed from the candidate, with its server on PYTHONPATH and unhandled-thread warnings promoted to errors:

`test_gpt2_services.py`, `test_gpt2_jobs.py`, `test_training_auxiliary.py`, `test_reset_data.py`: **78 passed in 3.54s**.

These include real shared-lease verification, configured permission revocation, no private source read before consent, passive sources GET, all-kind prior custody refusal, host lifetime retention, no-child missing-approval refusal without Popen, real-app reset refusal/rebinding, last-barrier reservation, and shutdown refusal retaining assets. No model/native job or full-suite rerun was performed. Root's reported full-gate result is separate evidence, not an independent execution here.

## Remaining boundary

The accepted tiny native proof belongs to source `5d9f8e18…`, not this changed `4f74ff03…` identity. Later Task5 worker/protocol/supervision and joined execution-lock changes require newly frozen identity and fresh actual guarded proof; this review does not relabel earlier evidence or activate readiness. Actual guarded preparation/comparison/run integration and final product acceptance remain later tasks.

## Supplemental root integration declaration review

**Accepted** the narrow `web/src/features/guides/guideApiPaths.json` addition of `/api/fine-tuning/gpt2/jobs/{job_id}` and `/api/fine-tuning/gpt2/sources`. Inspected the actual two-line diff: these are exactly the two GET endpoints declared by the newly registered product router; POST actions are correctly absent, and insertion preserves lexical order. No execution-source file changes are part of this supplemental declaration.

Independently ran root `server/tests/test_guides.py`: **2 passed in 0.90s**, including equality of the complete declared list with actual application OpenAPI GET endpoints. No outstanding supplemental finding.

## Correction: missed source-entrypoint integration gap

**The original Task4 component acceptance is superseded pending a narrow source-entrypoint correction.** Root subsequently executed the actual metadata-only `checked_sources()` entrypoint and reproduced `ValueError('unexpected source inventory path')`: Task4 expanded the manifest to nineteen dependencies but left supervisor `SOURCE_FILES` at the prior fourteen. The exact-set validator rejects this installation before any native launch, and its sandbox read allowlist would also omit the additional files.

My original review independently checked the nineteen manifest hashes/canonical revision, but did not compare the manifest with the supervisor tuple or invoke `checked_sources()`. That verification was insufficient and missed the real integration defect. The original 78 passing checks and file-hash observations remain valid but did not cover this entrypoint. Root's reproduction log is `/private/tmp/modellab-gpt2-task4-source-entry-red.log`.

Required correction: include all five Task4 additions (optional preparation, parent preparation, parent services, shared auxiliary and training worker) in the tuple, rehash the changed supervisor in the manifest, and add a test invoking actual `checked_sources()` against the installed manifest rather than only checking the manifest's hashes. The tuple also supplies the sandbox read allowlist. No prior authority dependency may be removed. A separately reviewed supplemental fix and fresh joined native proof remain required; no native job was launched for this reproduction.

## Supplemental source-entrypoint correction — accepted

**Task4 component acceptance restored with the root supplemental fix.** Inspected the unstaged three-file delta against the staged original integration: supervisor `SOURCE_FILES` adds precisely the five already-locked dependencies, the manifest changes only the resulting supervisor hash, and the existing source-set test now invokes actual `checked_sources()` and verifies its canonical revision. No policy, numerical worker or proof-source changes are included.

Independently invoked the actual root entrypoint without launching a child and verified nineteen unique tuple entries equal all nineteen manifest members, every checked byte accepted, and resulting revision `99df048c3b9ba5aad30ae04ba97634e06d53f1f92af7fb96c3d1e4ff83a7ac07`. Compared the old packaged manifest with root: same members, only `examples/standard_tools/gpt2_product/supervision.py` changed to hash `8704f3573c6446113db3ae91662fb63ecacaa5bfe1cf9a4988e9d024e312b463`.

Root's completed admission/supervision check reports **80 passed, 1 skipped in 3.90s**. The independent exact source-entrypoint test result is recorded in the following verification note. The defect and original review limitation remain preserved above. This source revision supersedes the original Task4 manifest revision; earlier tiny native evidence remains tied to its old source, and joined Task5 changes still require a fresh freeze/proof.

Independent verification note: `test_source_lock_and_metadata_bounds_match_frozen_dependencies` **1 passed in 2.10s** against current root. No native/model job was run for this supplemental review. No outstanding supplemental finding.
