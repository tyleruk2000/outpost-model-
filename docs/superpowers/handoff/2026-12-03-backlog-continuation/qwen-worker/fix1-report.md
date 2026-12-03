# Task 2 fix round 1 — lifetime supervision

Status: P1 and accepted P3 addressed; awaiting the same independent reviewer's scoped rereview. No main changes, new downloads, full server/web gates, owner data or release.

## Preserved original

`round0/` retains the original private tree, patch, source/deliverable/evidence hashes, report and numerical summaries. Original real jobs and red logs remain in their original locations. The original accepted numerical proof remains historical; it is not relabelled with the new source identity.

- Full replacement patch SHA-256: `63cf94de727c0d1cdad5d8a71cc813071ee1a28685081150838d7070842b9ddf`.
- Incremental `fix1.patch` SHA-256: `701e1ec8294d3faf1e4ca97340395d02d74dee15e042cdc68363324da5a28174`.
- Six changed paths: supervisor, supervisor tests, native maths, native recipe summary, native tests, source-hash lock.
- Frozen recipe, runtime versions, resource thresholds, timing caps, cadence, loss tolerance and device comparison tolerances are unchanged.

## Reproduction and change

Running the reviewer's original `review_idle.py` reproduced the defect: after 0.20 s, an owned child with a 0.05 s total budget was alive with zero samples. `fix1-idle-red.log` preserves this. The adapted `fix1_review_idle.py` invokes `_start_watchdog()` because its synthetic fixture uses `object.__new__` and bypasses the constructor; production starts the watchdog immediately after spawning and capturing the owned child's identity, before its first probe. With that real lifecycle entry, `fix1-idle-green.log` shows the child already reaped without another command. The later command only surfaces the stored timeout.

The watchdog runs for the full live owned-job lifetime, including gaps and pauses. It independently checks total elapsed time, the active stage deadline, external child RSS and parent memory pressure, and polls the caller's nonblocking cancellation check. Sampling waits at most 125 ms and shortens its wait to the nearest deadline. Queue pause remains outside the worker; do not pass a blocking `wait_if_paused` as `check_stop`. That hook is only an immediate cancellation/error check, as used by the existing asset seam.

Failures are stored before termination. Every command checks stored failure before writing and again before returning a decoded result. A failure which arrives while a valid reply is buffered wins over that reply. A later command or close raises the stored failure rather than publishing success. Successful repeated close returns the original close result; abort and failed-close cleanup are idempotent. Context exit always joins cleanup, including when a watchdog has already marked the worker closed.

Coordination is explicit:

- The command lock serialises public command/close operations.
- The lifecycle lock serialises **all** poll, signal and wait operations, retaining the original creation-time/group identity checks and preventing competing waiters from recycling ownership.
- The I/O lock prevents pipe closure during select/read/write. Watchdog cleanup can wait at most the bounded select interval for that lock in the fixed serial protocol.
- The state lock protects failure, stage deadline, samples, receipt finalisation and the closed flag. A failure before finalisation enters the final receipt; a cancellation callback after successful finalisation cannot rewrite it as a failure.
- Cleanup stops the watchdog, confirms owned child exit, closes pipes, releases the inherited slot lock, removes only the owned model snapshot, and writes the receipt. Joining happens outside cleanup locks and never on the watchdog's own thread. An unconfirmed reap remains a refusal with `child_exit_confirmed=false`; the slot is not released as though exit succeeded.

External RSS history retains at most 15,000 samples and separately retains lifetime peak/count. Native MPS history now uses a 15,000-item deque with a small lock around append and lifetime counters; dropping old samples cannot drop the lifetime driver/current-allocation peaks or total count. The native close summary uses those lifetime counters. The stale four-update / step-two maths description now says the actual 12-update / step-four scope.

## Focused proof

- `fix1-red-process.log`: five new lifecycle tests failed against the prior implementation (missing continuous watchdog).
- `fix1-red-native.log`: bounded-retention test failed at 16,001 retained samples.
- Final `fix1-process.log`: **20 passed**. Covers idle deadline/RSS/parent pressure/cancellation without another command, pressure after a successful command returns, a second unaffected process surviving, buffered-success refusal after watchdog failure, repeated close/abort and eight concurrent close/abort races with no child/thread leak. Existing frame, guard-environment and inherited-slot tests remain green.
- Final locked/offline optional project `fix1-native.log`: **14 passed**, including the explicit approved local tokenizer fixture, bounded native retention and lifetime-peak preservation after the peak sample has left the deque.
- `git apply --check task-2.patch` passes against main. Incremental patch applies to the preserved original tree.

Commands:

```text
PYTHONPATH=<private-tree>/server server/.venv/bin/python review_idle.py
PYTHONPATH=<private-tree>/server server/.venv/bin/python fix1_review_idle.py
PYTHONPATH=<private-tree>/server server/.venv/bin/python -m pytest <private-tree>/server/tests/test_chat_tuning_process.py -q
UV_CACHE_DIR=<private>/uv-cache UV_PYTHON_DOWNLOADS=never MODELLAB_TEST_QWEN_BUNDLE=<existing-approved-bundle> uv run --project <private-tree>/examples/standard_tools --locked --offline pytest <private-tree>/examples/standard_tools/tests/test_chat_tuning.py -q
server/.venv/bin/python fix1_matrix.py
examples/standard_tools/.venv/bin/python fix1_compare_real.py
server/.venv/bin/python fix1_validate_receipts.py
```

## Source-bound native proof

Bounding native telemetry changes the trusted child source identity. Therefore a fresh sequential CPU/MPS authored quartet was required for this fix; the old source-bound checkpoints were not reused or relabelled. The new source revision is `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`. All four jobs finished and were reaped with exit zero. `real/{cpu,mps}-fix1{,-restore}/result.json` links their actual profiles, supervisor receipts and checkpoints.

The updated child/source lock is identical across those four receipts and current artifacts. The final supervisor-only close/finalisation race refinements were verified by the targeted disposable-child lifecycle tests; they do not alter the locked native maths/telemetry code or require another numerical quartet.

`fix1-parity-summary.json` independently reloads the actual safetensors and establishes every named tensor bitwise equal at steps 8 and 12 after fresh same-device restore from step 4: 449 CPU / 450 MPS tensors. Subsequent losses are exactly equal, and the actual first-update AdamW reconstruction still passes unchanged tolerances. Whole file metadata differs as expected because independent timing/resources are retained. No cross-device bitwise claim is made.

`fix1-measurement-summary.json` records actual inventories, source/guard identities, resources and saved-step measurements. Every saved step was revalidated with the final strict contract. CPU full run wall time: 15.195 s; peak sampled RSS 3,827,154,944 B. MPS full run wall time: 16.362 s; peak sampled RSS 4,495,114,240 B. Native driver/current allocation remain separate observations, never summed with RSS.

## Integration boundary remains unchanged

Task 3 must still wire the explicit current-session device admission action/registry, queue ownership, checked publication and Continue history rules. A saved command reply is not itself permission to publish: immediately check `worker.check_stop()` at the publication boundary and respect any stored worker failure; use the context manager or `close`/`abort` to confirm teardown. The continuous watchdog now enforces resource lifetime even while Task 3 waits in its own pause loop. Source identity is path-independent; every actual profile/session needs its own fresh binding. No inference readiness, generation results, export or other platform is established by this fix.

## Final close-exit regression

A final self-audit reproduced a child which sends a valid close response and then exits 7. The first fix could ignore that late error after setting closed. `fix1-red-close-exit.log` records the real-child failing regression. Final cleanup records a nonzero close exit before finalisation; any public close/command cleanup error after finalisation is also stored and reflected in the receipt. Late watchdog cancellation callbacks after a completed successful close remain ignored. The final 20-test supervisor run passes, including repeated close retaining this failure. This is a supervisor-only correction; locked native source and the completed fix1 quartet are unchanged.
