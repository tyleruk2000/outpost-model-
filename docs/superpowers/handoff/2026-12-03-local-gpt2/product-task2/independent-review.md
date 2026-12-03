# Task2 fix1 independent scoped review

**Verdict: ACCEPTED for the reviewed Task2 component.** All three original findings are resolved. No further actionable finding was confirmed in the frozen changes. This verdict does not activate the product or substitute for the final-source guarded probe, root shared-lease/host integration, Task3 preparation implementation, or full repository gates.

## Identity and scope

Verified both patch hashes and every candidate/package replacement file against the fourteen-file hash manifest:

- Full patch: `3ca3c00875698e15e46d402d01c54d3410f9ca3d77a22ce184dc3a879c23e4a9`.
- Incremental patch: `b7a906c0f70408dca3c52223e35da9653638c30f9452e8273aa34b4344b378fb`.
- Verified all fourteen product source-lock entries against actual candidate bytes, with canonical manifest revision `5d9f8e185451728f26fcb6d535921750f0541c68e8b873bc314dd914c47c2a99`.

Reviewed the incremental changes against the original findings, their surrounding final implementation and new custody, activation, reason-code and descriptor-race tests. Original candidate remains separate. No root edits, owner data access, model allocation or native guarded job was performed.

## Resolved findings

1. **Constructor/cleanup custody:** `construct_owned` allocates and registers the actual worker before its constructor, with a false settlement callback throughout construction. Cleanup and registered settlement inspect the actual process, inherited lock and live watchdog; closed alone cannot release ownership. `CleanupUnconfirmed` carries the instance and exception chain. JobService retains the entered context and owner thread while retrying cleanup, exposes interrupted/unconfirmed state, refuses closure while unsettled, and confirms teardown before context exit. Scheduler confirmation failures retain active ownership and conservatively block further work. Restart reconciliation covers interrupted cleanup-unconfirmed records. The actual harmless-child tests exercise constructor failure, returned abort failure and closed-but-live watchdog, inherited flock exclusion, cancellation/close refusal and eventual confirmed settlement.

2. **Revoked current readiness and publication:** GET, same-operation retries and passive reopen now project current availability through the held immutable asset identity, rather than returning historical available=True. Historical receipt bytes stay unchanged. The final admission checks revalidate activation after the executor returns, throughout source verification and after staged receipt writing before exclusive rename. Tests cover revocation after staging, cancellation at publication, GET/retry/restart and immutable lineage preservation.

3. **Policy identity:** retained scan, current service, trusted installed policy and returned execution must match. Obsolete scans refuse before copy/execution; mismatched execution refuses publication; final checks repeat the identity requirement.

## Additional seams

The keyword-only factory passes operation identity, kind and check_stop. No-child scan also confirms teardown before leaving the context. The production verifier remains default-deny and requires root's currently held concrete identity; Task2 does not introduce a competing queue.

`AssetPreparationAuthority` is a frozen, validated identity tuple attached to an open receipt. Its base digest comes from recorded exact-base preflight, separately from the asset revision. It is not an access grant: Task3 must retain the receipt and recheck it on every authorisation callback through publication, as stated in the report.

Public refusal categories are fixed allowlisted strings; native expected refusal frames carry fixed codes and do not echo exception/source content. The descriptor-close correction serialises held-directory writes/replacements and close with the same re-entrant handle lock. The supervisor's late receipt path checks retained handles under that lock. Confirmed child settlement remains independent of receipt-message success.

## Independent verification

- Candidate parent tests `test_gpt2_assets.py`, `test_gpt2_jobs.py`, `test_gpt2_routes.py`, `test_gpt2_custody.py`, `test_gpt2_activation_rechecks.py`: **45 passed in 14.83s**.
- Selected supervisor tests `test_owned_job_close_waits_for_inflight_receipt_write`, `test_idle_abort_races_close_without_thread_or_child_leak`, `test_model_slot_stays_owned_until_child_reaped`, with unhandled-thread warnings promoted to errors: **3 passed, 20 deselected in 2.83s**.
- Harmless child processes only; their tests explicitly clean up/reap them. Optional tiny preflight/model tests were not independently rerun during root's heavy-lane use.

Author evidence separately reports 101 parent tests and 132 optional tests passing; those broader counts are not relabelled as independent executions. The earlier real guarded tiny proof retains its old source revision and is not evidence for this changed source.

## Root integration boundaries

Use the accepted shared auxiliary lease/verifier, preserve check_stop calls for ordinary cancellation, and register JobService threads with retention_host before relying on reset race exclusion. Keep the accepted predecessor guard conservative for terminal non-scan/no-child records and every actual child; this fix grants no exclusion bypass. Final-source guarded proof requires root lane authorisation. These are pending integration/proof obligations, not unresolved findings in this scoped fix.

## Final-source actual tiny guarded evidence — read-only acceptance

**Accepted as actual tiny guarded preflight evidence for source revision `5d9f8e185451728f26fcb6d535921750f0541c68e8b873bc314dd914c47c2a99` only.** Inspected `native-evidence/result.json`, the retained driver and log, all child artefacts, source lock and policy. No rerun or model load was performed during this verification.

Independently checked all nine evidence-manifest hashes; driver equality with `/private/tmp/gpt2-task2-fix1-native-probe.py`; all fourteen source entries against both the frozen candidate and current integrated root; canonical source revision; exact supervisor/result equality; policy/runtime/launch/source/profile agreement. The driver explicitly requires the actual process to poll as exit 0, no recorded worker failure, no unsettled process/lock/watchdog, and confirmation of every registered custody callback before recording success. Its final cleanup retains custody through confirmation. The supervisor records `child_exit_confirmed=true`, integer return code 0, no signal/stop reason.

The child recorded refusal of all three outside-read, outside-write and network probes. Its authored development base has **3,016 parameters**; independently counted from the saved safetensors header. Reconstructed the exact BaseReceipt digest from original file hashes/lengths, runtime identities and frozen recipe: `04f0ff777076d5b0f369d5d58eea87315f10d1f7d227d72f184de381757973ca`, matching inspect/preflight. The loaded-weight hash and recorded tokeniser identity match the original bytes/config. Preflight reports CPU FP32, finite logits/loss, loss 5.576285362243652, and **zero updates**. All six original files independently rehashed equal both recorded before and after inventories; input bytes total 20,422.

Resources: **339,148,800 bytes peak sampled child RSS**, consistent with the maximum of 19 retained samples and below the 4 GiB limit; **2.2253 s** supervisor wall time; **26,413 bytes** sampled peak job footprint and zero sampled temporary footprint, below their configured bounds. Stage and runtime receipts agree with the frozen policy. These are sampled observations, not a claim that sampling catches every instantaneous peak. Child stderr contains only the retained Transformers default-loss notice.

The driver uses an explicitly fake isolated probe lease (`actual_shared_scheduler=false`, `activation_mode=unavailable_fake_lease_probe_only`). This proves the tiny guarded source/preflight/custody path, **not production scheduler admission, installed approval, full-size readiness, training, Task3 preparation or future source revisions**. Task3's new files were neither locked nor executed by this proof. Any later locked-source changes need evidence bound to their new identity; this result must not be relabelled.
