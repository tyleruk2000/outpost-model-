# Task 4 scheduler reconnaissance

Read-only proposal; no implementation or tests run. Based on current TrainingWorker, accepted `chat_ownership.assert_jobs_settled`, app/reset wiring and the Task 2 private job layout. Task 2's pending custody fixes must define the final teardown-confirmation seam before Task 4 uses it.

## Proposed API

- `TrainingWorker.auxiliary_operation(operation_id, cancelled) -> ContextManager[AuxiliaryLease]` as planned. Fail immediately with a bounded busy/closing/cancelled refusal if a run is active, `_starting` is claimed, another auxiliary is owned, or any training run is queued. No second queue and no auxiliary priority over queued training.
- `AuxiliaryLease`: immutable operation identity, owning worker/data-root identity, issuing process identity and private instance token; `assert_owned()` with `assert_active()` as the Task 2 compatibility alias. Production verifier must check the exact currently registered lease object issued by this worker, not duck typing, an operation string or `assert_active()` alone. Missing, foreign, stale, closed and fabricated leases fail.
- Release requires the Task 2 custody owner's affirmative confirmation that all child/process-group, inherited lock and watchdog responsibilities have settled, including no-child/prelaunch failure. Align a narrow `confirm_teardown()`/settled-custody handoff with the Task 2 fix; do not invent a separate cleanup rule. Exiting a context with unresolved custody must retain `_auxiliary`, its strong ownership reference and busy/reset protection, rather than clear the slot on exception.
- Watchdog-facing `assert_active`/lease verification must not take TrainingWorker's condition, call the disk ownership walker, wait for pause or invoke arbitrary callbacks. Use the immutable identity plus exact current owner token and cancellation/revocation Events; all registration/invalidation transitions occur under `_changed`. Cleanup remains permitted after cancellation while new model work is refused.

## Shared worker changes and a required race fix

Add `_auxiliary` as a distinct owner, not a fake `_run_id` or overloaded run-shaped `_starting`. Include it in `_busy`, `work_status`, `_claim_next`, `_hand_over_in_background`, immediate launch guards and shutdown. New training requests can queue while auxiliary work owns the slot; queue capacity must count them as waiting. Stop for a run must not touch another operation's cancellation Event. After one confirmed release, invalidate the lease and clear `_auxiliary` under `_changed`, notify, then invoke ordinary FIFO handover outside the condition.

**Do not miss direct Continue:** `start()` currently checks `_busy` at lines 947ff, releases `_changed`, then invokes `_prepare_continuation` at lines 963ff without claiming `_starting`. That method can open MiniLM training or reconstruct a native GPT. An auxiliary claim can otherwise enter between those steps even if every busy check is updated. Reserve the immediate preparation path under the same condition before heavy restore, or funnel it through the existing claimed-start flow. Release only the caller's own reservation on failure/Stop; a stale finally must not clear a newer claim. Queued handover already claims `_starting` before preparation and provides the useful model. Preserve explicit Tiny operation checks and history-rewind ordering.

The prior-child guard runs after exclusive scheduler reservation and before any model load/restore; repeat at final launch as existing paths do. It must not be called from each native callback after the current operation has created its own unfinished job, or it would refuse itself. Scheduler admission and prior-job diagnosis are separate duties.

## Extend the accepted prior-job rule, not replace it

Keep one root-owned entry point: extend existing `chat_ownership.assert_jobs_settled(data_dir)` (or have that existing entry delegate to a shared implementation) to inspect both layouts. Every current caller—app activity, reset idle check, reset deletion barrier, `_prepare_continuation`, `_launch`—then gets the GPT-2 coverage. Auxiliary admission calls the same API. Preserve compatibility/error semantics for existing Qwen tests; do not create a second process-scanning or lock-file recovery policy.

Qwen layout stays `chat-tuning-jobs/{worker,probe,base,tuned}-*/supervisor.json`. GPT-2 Task 2 currently writes `gpt2-work/<operation UUID>/job.json`, then `gpt2-worker-<hex>/supervisor.json` below that operation; temporary `.job_<hex>` records and `outside-sentinel-gpt2-worker-<hex>` are its known metadata/sentinel siblings. Actual worker output/model/cache remains inside its job directory.

Reuse the accepted held-directory/no-follow checks, bounded enumeration/receipt reads and before/after identity checks. For each native child directory require actual `child_exit_confirmed is True` plus an integer return code, including nonzero. A failed JobInfo alone never proves child exit. Missing/malformed/nonterminal child receipts, unexpected/unsafe entries and interrupted ownership lacking affirmative reconciliation refuse all heavy kinds and reset. Bound aggregate work across nested operations, not independently with an unbounded outer loop.

Scan operations legitimately create no native child: distinguish a bounded checked scan record from native prelaunch debris. Do not simply require supervisor.json in every operation folder. Conversely, do not treat an interrupted admit operation or missing/corrupt job metadata as harmless merely because no process is visible. Coordinate exact allowed operation states with Task 2 recovery. Terminal native receipts can establish child exit even when the job result publication was interrupted; any remaining metadata reconciliation is explicit. No process guessing/killing, flock deletion or 'restart means settled' assumption. The inherited global model flock remains a secondary exclusion aid, not the shared scheduler or an ownership recovery certificate.

## Job service, reset and lock ordering

Scan needs job/task/reset ownership and retained-host thread lifetime, but no heavy model slot. Split Task 2's current unconditional `lease_factory(check_stop)` use by job kind: scan obtains only that existing host/work admission; admit (later prepare/compare) acquires the auxiliary lease. Bind the operation ID through the actual request/job, not browser-provided lease data.

Order: retain host operation/thread admission; acquire `_changed` briefly to reserve scheduler ownership; release it before filesystem scans, assets locks, native work, job callbacks, lease callbacks or joining threads. JobService must not hold its `_lock` while acquiring/releasing the worker condition. Likewise worker shutdown must not call JobService.close under `_changed`. Keep reset's existing host-quiesce → short busy checks → transfer-lock deletion order; do not hold `_changed` while joining owners or entering transfer/storage waits. Use `retention_host.start_thread` for `gpt2-*` jobs and add that prefix plus actual JobService/auxiliary busy state to reset checks. Add gpt2-work/assets/preparation roots only through root's reviewed inventory integration.

Shutdown first closes new admission, sets auxiliary cancellation, then waits outside locks. Unconfirmed constructor/abort/watchdog custody keeps the thread and/or retained auxiliary owner visible; bounded close reports unresolved and cannot publish an idle state. Persist the terminal job result only after custody settles; an unresolved prior-server job must remain guarded on restart even if its user-facing operation failed.

## Focused test scope

Use Events/barriers for the scheduler races. Cover: active/queued/starting native GPT, Tiny, embedding, MiniLM and Qwen exclude auxiliary; auxiliary allows new run queuing but no immediate heavy load; cancelled acquisition does not launch; exact/foreign/stale lease identities; direct-Continue preparation versus auxiliary admission; one release wakes FIFO once; delayed old release cannot clear a new owner; run Stop isolation; reentrant callbacks and shutdown without lock inversion; scan owns reset lifetime without taking model slot; constructor-unconfirmed and closed-watchdog cases retain ownership through eventual settlement.

Extend the accepted actual harmless prior-child test in `test_chat_tuning_registration.py` to GPT-2's nested job layout. Exercise both prior Qwen and GPT-2 jobs through the real guard API and all-kind pre-restore/launch/auxiliary/reset paths. Before the test-owned child exits, no loader runs and all data survives. Only after confirmed exit and truthful terminal receipt may launch/reset proceed. Also test missing/corrupt receipt, bool return code, symlink/replacement, scan-only operation and failed-native operation metadata. No model execution is needed for these ownership tests.

## Root-approved Task 2 factory binding

Root subsequently confirmed the exact service injection signature:

```python
lease_factory(*, operation_id=request.operation_id,
              kind=job.info.kind, check_stop=check_stop) -> contextmanager
```

Task 4 should implement that adapter directly: scan retains reset/host ownership without the heavy slot; admit/prepare/compare binds the named operation to `worker.auxiliary_operation`. Continue using `production_lease_verifier` to recognise the concrete currently held auxiliary lease and its `assert_active` compatibility method. The adapter must not accept a scan-only lease as production model permission. This resolves the provisional factory-signature question above; custody release consumes the original implementer's reviewed final settlement seam.
