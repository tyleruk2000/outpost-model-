# Explicit recovery of the audited resource-proof refusal

Private proof-only candidate, implementing root-approved design SHA46f2ffdb399240add8d983a50248b86a11892aaaef9475c676ebfd553cecf602. No backend/source-lock changes, old-journal writes, server/process/model jobs, native probes or fault mutation performed. Original journal remains23 records, head2e013c8b2c5196067fc39d786ea2f73a2b90782a75689c7d77c2386732aa1396.

## Files and binding

`recovery.py` has passive `plan`, and root-scheduled explicit `reconcile`, `corrupt`, `finish --execute --workspace ...` actions. It requires exact reviewed workspace, source3907d24, original marker/root/data identities, old journal count/head/binding and pinned old runner. `reference.json` is a bounded frozen capture of the independently audited old chain, resource operation/owner IDs, immutable owner receipts/config/prefix/server8 sample/exit files and audit/design hashes. Its SHA is hardcoded in the helper. It does not invent new process evidence or approval.

Only successor path `evidence/faults/standard-40-resource-recovery-v1` receives new records. Its versioned binding includes full original binding/head/count, report pins, root/data/marker/config/source, new helper digest, unchanged original fault/base mechanics digests, exact run/lineage/goal40, resource operation/two owner IDs, committed prefix and pad identity/path. Original source code and its journal-bound runner hash47618f6f… remain unchanged. Both chains use bounded canonical/hash validation. Unknown helper/report/source/head/owner/prefix/pad changes refuse.

`reviewed-resource-reconciliation` explicitly records historical resource stage **refused**, reviewed registered constructor settled without launch, pad absent **now**, and storage causation as inference from frozen code/recorded over-cap bytes. It never appends resource-observed/stage-finished for the old stage, backdates pad removal, changes old collector output, manufactures a child exit or treats launch.json as Popen. Actual terminal must remain registered_without_launch, constructor_finished, launch_attempted=false, no returncode; supervisor no exit/RSS/stages; exact receipts remain hash-bound.

## Execution mechanics

A recovery-specific Workspace subclass supplies explicit successor initialisation/binding while reusing unchanged reviewed API/server/sampler/owned-base corruption/cleanup methods. It does not override Journal.latest or invent old events. Under the exclusive proof lock it checks both historical evidence and current product settled guard, exact latest server cleanup and inventories. A frozen typed Reconciliation reference binds prerequisite run/prefix for explicit corrupt/finish implementations. Stage state allows exactly one reconciliation, then one corrupt and one finish; refused/unresolved/replayed stages refuse. Request UUIDs are journalled before API calls. Corruption touches only exact disposable owned weights with original preserved/restored via reviewed helper. Finish requires unchanged40 goal and all41 tensor/manifest comparisons against original control. No acceptance_complete=true.

## Remaining-proof checker

`remaining_proof.py` gains one narrow branch: if the exact successor directory exists, load the exact reviewed recovery helper bytes by SHA before execution and require its complete joined original+successor proof. Missing/incomplete/refused successor does not fall back. Normal strict four-stage path remains unchanged. It requires original completed deadline + preserved resource refusal, exact one reviewed reconciliation, completed corrupt/finish and latest actual cleanup. `remaining-proof.patch` is relative to previously accepted helper SHA50163d69f5b9e99a10051d093cc352d191665a1c85384da546f13ca8ca548faa; full updated helper is included for review.

## Verification

Initial test collection RED for missing recovery helper. Six initial lifecycle/contradiction tests passed after implementation. Added copied-evidence tests for changed original head/report/binding/prefix/pad/owner, cleanup unknown/live/stale, old refusal cannot be successor, helper-binding change and verified loader. Joined recovery19 + existing remaining17 + independent replay2 = **38 passed in1.76s**, joined.log. Tests copied only bounded evidence into pytest temporary folders; did not mutate original workspace. `python3 recovery.py plan` returned without application imports/execution. No actual reconcile/corrupt/finish invocation occurred. Full actual execution remains unmeasured and requires independent review/root lane.

## Limits

Durable recorded custody is checked, not relabelled independently observed historical watchdog settlement. Sparse logical bytes are not physical disk or memory pressure. No transient-process absence is inferred from sampling. Later runtime errors must stop and retain exact new refused journal for review, never issue replay UUIDs. This package enables only the root-reviewed recovery lineage; it is not a generic refusal waiver.

## Fix1: captured journal snapshot race

Independent probe reproduced mutation after the initial captured read: old code parsed old bytes but recorded a later file hash as its baseline (`race-red.log`). Chain validation now records length/SHA from the exact parsed raw bytes, with file identity captured before the read and checked immediately after capture and before/after each bounded final reread. A same-byte inode replacement and mutation during the final reread also refuse. No separate later pin becomes the baseline. Updated the remaining-proof exact helper hash accordingly. Final joined **41 passed**, including independent race and prior replay probes (`fix1-final-green.log`). No workspace journal writes or execution jobs.
