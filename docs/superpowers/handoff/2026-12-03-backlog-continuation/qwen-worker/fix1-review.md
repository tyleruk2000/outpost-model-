# Task 2 fix1 independent rereview

**Verdict: accepted for Task 2 integration.** The original P1 lifetime-supervision finding and P3 stale description are resolved. No further actionable finding arose in this scoped rereview. This is acceptance of the worker component, not app, device-admission, inference or release readiness.

## Exact candidate

- Full replacement patch: `63cf94de727c0d1cdad5d8a71cc813071ee1a28685081150838d7070842b9ddf`.
- Incremental patch: `701e1ec8294d3faf1e4ca97340395d02d74dee15e042cdc68363324da5a28174`.
- Current native source revision: `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`.
- All 18 current deliverable hash entries and all 57 fix1 evidence hash entries independently verified. Full patch apply-check passes against the root checkout. Root files were not edited.

## Resolution and lifecycle review

The constructor starts continuous supervision immediately after capturing the owned child identity, before probing. Total and stage deadlines, RSS, parent pressure and the nonblocking cancellation callback are checked throughout command gaps and pause periods. The watchdog stores refusal before cleanup; commands check that failure before pipe access and before returning success. Main-thread process operations and watchdog cleanup share the lifecycle lock. Pipe closure is coordinated with I/O, and command/close operations are serialised separately. Cleanup releases the model lock only after confirmed exit. Watchdog joining happens outside cleanup locks and never joins the current watchdog thread.

I independently reran the original synthetic idle scenario through the new lifecycle entry point: with a 0.05 s budget, after approximately 0.204 s the child was already reaped and a sample had been recorded; the next command surfaced the stored timeout rather than causing the first enforcement. This directly closes the original finding.

External RSS retention is bounded at 15,000 entries with separate lifetime count/peak. Native allocation retention is a 15,000-item deque with locked lifetime counters/peaks; close joins the sampler before reading totals. Evicting the historical peak sample cannot erase the reported lifetime peak. The copied module description now reflects 12 updates and step-four restore.

Failure finalisation was specifically reviewed: a valid close reply followed by exit code 7 becomes a stored RuntimeError before successful finalisation, and repeated close raises it. Concurrent abort/close cannot bypass the owned-child reap. Late watchdog callbacks after completed successful finalisation do not rewrite the success record; explicit command/cleanup failures remain persistable. The declared requirement that `check_stop` be immediate/nonblocking is consistent with using it from the watchdog; Task 3 must keep its pause wait outside that callback.

## Independent verification

Using the existing installed interpreters, with bytecode and pytest caches disabled:

- **20 supervisor tests passed** in 1.51 s: idle deadline/RSS/pressure/cancellation without another command; post-command pressure; buffered-success refusal; unaffected second process; repeated close/abort; eight concurrent abort/close cases; close reply then exit 7; prior protocol, guard and inherited-lock checks.
- **14 native tests passed** in 2.61 s, including the approved local tokenizer and new bounded-retention/lifetime-peak test.
- Independently read the refreshed actual safetensors: **449 CPU / 450 MPS named tensors** at steps 8 and 12 exactly match their fresh step-four-restore runs. Subsequent losses, targets, example IDs and positions digests match. All four exit receipts report confirmed exit zero, the exact current native source revision and their actual profile hashes.
- Rechecked all target predictor positions, native loss means at the unchanged 2e-5 tolerance, gradient clipping, moment operands and reconstructed first AdamW coordinate. Post-weight reconstruction errors remain CPU `1.3853567246277163e-11`, MPS `4.804453493031935e-12`; before/after frozen-base digests match.

The numerical jobs predate final supervisor-only close/finalisation refinements, as explicitly recorded. The refreshed quartet binds the exact current child source; the final supervisor refinements are exercised by the focused real disposable-child tests. This is a valid separation of the evidence and does not relabel an old native source. No model run or full suite was repeated during this review.

## Issues

- Critical: none.
- Important: none remaining in this reviewed fix.
- Minor: none remaining from the original findings.

## Declined to judge / retained integration obligations

- Task 3 current-session DeviceAdmission action/registry, path-specific profile binding and passive readiness remain outside Task 2; this review grants no current-session admission token.
- Task 3 queue lifecycle, RunStore publication and Continue history changes remain unimplemented here. At publication, recheck stored worker failure through `worker.check_stop()` and respect completed/failed lifetime state; use managed teardown. A successful command alone does not authorise publishing a failed job.
- The measured native inventory requires the separately reviewed additive public DTO mapping; it is not automatically exposed by this acceptance.
- Inference, held-back quality, export, other platforms, UI and live release remain outside scope and unavailable unless separately proved.
- Full integration gates were not run under the scoped review brief; they remain root's responsibility.

**Assessment:** integrate this exact replacement candidate as the reviewed Task 2 worker. Preserve the original and refreshed evidence identities and carry the stated Task 3 obligations forward.
