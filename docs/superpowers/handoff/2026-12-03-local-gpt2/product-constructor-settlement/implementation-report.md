# Registered constructor settlement — frozen independent review candidate

Candidate `/private/tmp/gpt2-constructor-custody/tree`. Exact baseline `/private/tmp/gpt2-constructor-custody/rebased-baseline`, root commit `22e8807a084b3f046fc490991a6fe747270a1e62`. Root and old round4 workspace unchanged. No model/native product jobs were run.

- Component `full.patch`: `fa92a4eb2c8600f0e6a52b9290f80f3682d29b167fb47c049c65a5cf0f6bfff1` (15 files).
- Separately testable proof collector `proof.patch`: `6de9bb6263c6fdf0b1528923c29693fe24e17d11caeb0ec4778af4fd7bc85e1e` (2 files).
- Canonical source revision: `c3c35f41421beead6227e9b47376b74c407f1ce024879899da366f05bd249567`, 39 entries. One new source member: `server/modellab/fine_tuning/gpt2_constructor.py`. Policy unchanged; exact accepted held-source runtime/publication changes remain present. Comparison differs from baseline only by the constructor-authority keyword. Both patches apply-check cleanly to baseline. Exact before/after hashes and file snapshots are adjacent.

## Correction and ownership contract

A registered native owner is distinct from an operation that never registered an owner. New construction receives the concrete CheckedRuntime, exact actual lease and worker class at all four admission/preparation/training/comparison call sites. Before __init__, the actual object is registered with a callback that stays false until durable terminal publication. An immutable constructor claim binds operation/request or run identity, generation, execution digests and owner UUID. Run claims also carry the immutable lineage preimage; its digest must equal run.json lineage_revision, with the same four execution digests.

JobDirectory marks allocation before mkdir and binds its exact name/device/inode through an independently held child descriptor immediately after opening the new directory, before staging/sentinel work. A separate immutable child-binding file distinguishes no allocation from lost/replaced allocation. Claim/binding files are pinned by held descriptors and full stat stamps through terminal publication; a byte-identical replacement refuses.

Immediately before native Popen, the supervisor rechecks checked_sources equality and check_stop. Only after both pass does it irreversibly mark launch attempted, followed directly by Popen. A thrown Popen with no returned handle remains unknown even if a later process audit sees nothing. This uncertainty affects worker_unsettled and both scheduler paths, so cleanup cannot release its reservation or issue a never-launched witness.

After constructor finally and actual process/lock/watchdog settlement, the shared terminal writer syncs one exact outcome: registered_without_launch (false attempt marker, no fabricated return code) or child_exited (actual integer return code and exact supervisor digest). It explicitly joins any already-dead watchdog outside scheduler locks before claiming watchdog_joined. Terminal file and directory fsync, claim/child/path rechecks, and exact terminal reread all precede the callback flag. The callback itself is a memory-only boolean read. Publication failure retains custody. Closing metadata descriptors happens after durable settlement; this does not change process/lock ownership evidence.

Claim-write failure stays unresolved. Retrying a terminal write resyncs its actual file and directory and rechecks the same pinned metadata; repeated pinning is idempotent and does not leak descriptors. Source/generation/request rebinding, uncertain allocation, live process/lock/watchdog, or contradictory supervisor diagnostics refuse. Never-launched receipts reject samples/checkpoint/stage observations, nonzero/negative/boolean/nonfinite RSS/CPU counters, signal outcomes, or child-exit evidence.

The shared guard requires a complete claim/terminal for every claimed owner and exact unique coverage of every child in a claimed operation. A successful first owner cannot hide a second incomplete claim, including a second owner without a child directory. Legacy integer-return-code/confirmed-exit receipt behaviour remains only for operations without any claims. Zero-ever receipts plus claims are contradictions; ever_registered is never reset or relabelled. Old round4 records receive no migration or automatic reconciliation.

## Bounds and tests

Registration caps apply before claim publication or __init__: 41 training owners (zero/validation plus remaining updates), two comparison, one admission/preparation. Each owner has at most three 8192-byte metadata files: at most 1,007,616 bytes/123 entries per training attempt, 49,152 bytes for comparison. The existing aggregate metadata inspection budget accounts for every record. Whole-attempt storage counts these operation-root files as temporary work; the training preallocation reservation explicitly adds the three-record bound. Comparison's additional ledger metadata remains bounded separately from its two existing bounded arms. Policy limits are unchanged.

Concrete tests use actual TrainingWorker, AuxiliaryLease/PendingCustody and Gpt2RunLease; no optional model is loaded. They cover both finally-to-fsync barriers, all 41 owners, auxiliary limits, genuine supervisor failure before directory allocation and during copy, exact child binding, actual source-file mutation at the final prelaunch check, immutable lineage, malformed/contradictory/incomplete records, failed durability, descriptor replacement/retry, and source/generation changes. A harmless Python child deliberately launched before its Popen wrapper raises retains its inherited private flock; production keeps custody unresolved. The test owner alone terminates/reaps its retained harmless handle. Another harmless child proves actual exit terminal and mixed-owner completeness. No global native lock was probed.

Initial fixture setup had missing required JobInfo fields; that harness error was corrected and `red-corrected-fixture.log` records the three actual baseline failures. Further RED logs cover claim fsync failure, watchdog join, review-discovered diagnostics/lineage, generation rebinding, and metadata descriptor retry. No failed harness setup is counted as production RED evidence.

Existing numerical/provider structural fixtures explicitly adapt their fake runtime/lease at a test-only seam: assert exact expected runtime/class, then preserve the real pre-init registration and cleanup implementation. They make no durable authority claim. The separate new concrete tests are unmodified by that adaptation. Assets' independently scoped migration patch was reviewed/applied to four test files, preserving root's held-source tests.

Final verification:

- **293 passed in 26.26s**: constructor, existing custody/providers/segments/comparison, run ownership, guards/no-native, auxiliary, runtime, storage and docs (`parent-final2.log`).
- **63 passed, 1 skipped, 3 deselected in 4.75s**: bounded optional supervisor/cleanup, source lock, collector and sampler. Numerical/model tests explicitly deselected; real-app opt-in disabled (`optional-final.log`).
- **1 passed in 1.98s**: final refreshed source inventory through actual checked_sources (`source-final.log`).

Parent command from candidate:

```
PYTHONPATH=/private/tmp/gpt2-constructor-custody/tree/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_constructor_custody.py server/tests/test_gpt2_custody.py server/tests/test_gpt2_prepare_jobs.py server/tests/test_gpt2_segments.py server/tests/test_gpt2_comparison.py server/tests/test_gpt2_run_ownership.py server/tests/test_gpt2_ownership.py server/tests/test_gpt2_run_guard.py server/tests/test_gpt2_run_no_native.py server/tests/test_training_auxiliary.py server/tests/test_gpt2_runtime.py server/tests/test_gpt2_attempt_storage.py server/tests/test_docs.py -q -n 0 -o addopts='' -p no:cacheprovider
```

## Proof collector and remaining acceptance

The separate proof patch archives exact constructor claim, child binding and terminal bytes under their original relative names, with 8192-byte per-record bounds and a separate registered_owner_record_files count. It does not relabel false/null supervisor receipts as child exits or claim an independent custody audit. Existing sampled PID/creation and native-flock evidence remain distinct. Fresh actual API/native proof, root gates and final independent review are outstanding. Previous round4 evidence remains bound to its old source and its unresolved receipt.
