# Component 3b4a independent review

Verdict: changes required for exact persisted descriptor identity joining. Frozen patch 962948586625050f8b54d779634a92ca5ddbac085324a7d10d0a10847b94ed30 and all seven manifest file hashes independently verified. No private implementation files or root files edited; no native/process/guard/model/browser work.

## P2: persisted job and startup descriptor identities are not joined

qwen_constructor._role validates the plan schema and operation/binding/role/source identities but does not compare its inherited job descriptor device/inode with the child identity in the binding and observed directory. A plan naming an unrelated job inode can be fully rechained through launch, supervisor and terminal digests and still return completed.

qwen_ledger_io.read_ledger hashes startup.json against startup_sha256 but does not compare the plan's inherited startup device/inode with the actual pinned file. A fully rechained plan naming another startup inode still passes the real filesystem reader. This is distinct from changing file bytes: exact byte hashes alone do not establish the required inherited-file identity.

Require the job-role identity to equal the bound child identity in the pure validator, and require the startup-role identity to equal the opened startup file in the raw reader. Keep existing mode/schema, byte hashes, linked stamp and final callback checks. Update structural fixtures to describe their actual joined identities. The author agrees these joins belong to this schema slice, not the later process wrapper.

Independent probes: /private/tmp/test_qwen_c3b4a_review.py. Fresh result: 2 failed, 4 passed in 0.93s; log /private/tmp/qwen-c3b4a-probes.log. The failures are test_rehashed_plan_job_identity_must_match_bound_child and test_rehashed_startup_identity_must_match_pinned_file. Four strict command/output probes pass (false or integer command completion; absent or malformed output digest).

Fresh supplied focused suite plus first five probes: 1 failed, 40 passed in 0.24s; log /private/tmp/qwen-c3b4a-review.log. This includes all 11 new schema/filesystem tests and the existing constructor/ledger/launch tests (36 supplied cases). Tests use synthetic structural evidence only and never claim native success.

## Boundaries reviewed

LaunchDescription moved to a dependency-light parent leaf; optional access shares that implementation. Launch/supervisor plan and profile revisions join exact persisted plan digests. Exit0 alone cannot advance a second child or complete the composite: strict true commands_completed and a nonnull valid output digest are required. Raw profile/startup reads are bounded, nofollow, single-link, owner/mode checked, with final linked stamps after the last callback. Output digest is a receipt assertion here; actual command/output validation and native provenance remain a future wrapper responsibility.

The report honestly records the intentionally unresolved attached-native path and old conservative launch writer. This schema slice supplies no executable authority, native settlement, source approval or public readiness. Existing broader reader cleanup ownership is not redesigned by this patch. Acceptance will remain limited to schema/structural joins after correction.

## Correction rereview — accepted at schema component scope

Verified corrected full patch 12d7aa1fe233cdb33f6ca026bed01bc7ad503fe873f6ae7dcec3fbd247565421, incremental d041d7016caa901f7770eac0e2be76f5bfb4a7e2aa9f9d7e6fc141fffc2fb5cc, and all eight final manifest hashes against the private tree.

Fresh scoped run: 51 passed in 0.27s across the unchanged six independent probes, new checked-in regressions, native-join/constructor/ledger/launch tests. Both original RED cases now pass. Three additional independent final-callback substitution probes passed in 0.97s: replacing input, output or model after initial identity capture and during the final callback is refused. Probe file /private/tmp/test_qwen_c3b4a_final_pin_review.py.

The pure plan validator joins inherited job device/inode to the bound observed child. The raw reader now joins startup device/inode/mode to its pinned descriptor, retaining byte-hash and post-callback linked identity checks. Input/output/model entries must match the actual directory type, owner, mode, device and inode and retain original linked stamps through the final callback. Fixtures now use actual disposable filesystem identities. Native-lock and numeric descriptor lifetime checks remain the later actual wrapper/aggregate-guard boundary, not inferred from persisted FD numbers.

No actionable finding remains in this correction. Accepted only as the strict persisted schema/reader component; no native launch, successful process custody, checked executable authority, guard proof or production readiness is claimed. Tests ran without subprocess/native/model work or root edits. Unreviewed wrapper drafts are explicitly outside this package.
