# Queue comparison/custody hook — independent review

Reviewed frozen six-file patch `2d438534e7a0f22790880c977a8f5a1e381527aedd6c4d269de987edd2989c32` and verified all deliverable after hashes. This review is limited to the comparison hook and its use of the independently accepted custody amendment. Root app/reset edits and numerical code are outside scope.

## Interim verdict

**Request changes: one confirmed P2 custody finding.** Actual joined CPU proof is still running; this report will record its result separately when available. A successful normal-path proof will not resolve the exceptional cleanup case below.

## P2 — Keep service custody until the accepted settlement predicate is satisfied

`chat_run.py:_allocate_worker` now owns EvaluationWorker and DeviceProbe, but delegates failure cleanup to the old `reap_native`, which loops only while `not native.closed` and removes registration whenever `native.closed` is true (candidate lines 142–156). That is weaker than the accepted `chat_custody.unsettled` contract: a live watchdog, live process or inherited lock still requires custody regardless of the closed flag.

This is a reachable supervisor boundary: `NativeWorker._finish` sets `closed=True`, then `abort/close` calls `_join_watchdog`; the latter may raise `RuntimeError('native watchdog exit unconfirmed')`. The accepted evaluator cleanup consequently raises `CleanupUnconfirmed`, but the service's final cleanup skips the closed object, clears busy/registration, and permits the shared worker call to return. A constructor that fails across the same boundary also loses registration through `_allocate_worker`.

Confirmed without launching any child using a NativeWorker subclass whose constructor sets `closed=True`, a reaped process, no lock and an alive watchdog, then raises the actual watchdog-unconfirmed error. After `service.allocate_native(...)` unwinds:

```
chat_custody.unsettled(worker) == True
service.busy == False
worker in service._active == False
```

Use the accepted actual settlement predicate/cleanup helper for all service-owned workers, retaining the strong reference, busy state and owned call/slot until settlement is confirmed. Add constructor and returned-worker cleanup tests for closed-but-watchdog-alive (and an unsettled lock/process observation), with cleanup eventually confirmed. Also preserve the original constructor exception chain. The fix is service orchestration only; no native numerical source change or heavy rerun is needed for this case.

## Other inspected boundaries

The hook closes training before invoking evaluation and stays inside the shared training call. Phase writes emit run.status even while ordinary status remains running. The stop callback reads Events and the existing stop boolean rather than taking the worker condition or waiting on pause; pause waits are at arm boundaries. DeviceRegistry passes the service factory and release hook. The accepted evaluator's final publication callback rechecks exact checkpoint identity/revision, inputs, assets and dependencies. Passive reads use the accepted verifier and preserve aggregate incomplete status for available partial evidence. Comparison state does not alter checkpoint catalogue revision. No second finding is presently identified in those seams.

## Completed scoped code-review result

The scoped code review is complete: **one actionable finding, the P2 above**. No additional fix request. Independently ran the new orchestration test file: **16 passed in 1.54 s** with private candidate imports, the existing server interpreter, no pytest cache and no full suite. The custody tests use explicitly harmless children and clean them up; no model/helper execution was initiated by this reviewer. The retained combined log reports 243 passing checks and was not repeated wholesale.

Root accepted the finding and directed the original implementer to complete the existing round-zero proof before fixing the service predicate. Final acceptance remains withheld until that correction is rereviewed and the separately authorised final CPU proof is supplied. The original proof must stay identified with its frozen original hook rather than silently relabelled as fixed-source evidence.
