# Independent Task 3 queue review

Reviewed frozen patch SHA-256 `c93104a57089f18b7a58d605bae57c6d90739348d03a58a31f0c0b00a7d43fdb` against the approved Task 3 plan/readiness amendment, current continuation ledger, design, accepted contracts, supervisor and device helper. Read-only review of candidate and root source; only this review report is written. No heavy model run, download, app change, full suite or subagent was started.

## Verdict

**Request changes for one narrow P2 error-handling defect.** Otherwise the inspected candidate meets its component scope and the retained numerical/lifecycle evidence is substantiated. This is not Task 3 product completion: root app/reset/shutdown integration, full gates and later joined browser acceptance remain outside this patch. Task 4 evaluation remains pending, with no inference or quality claim.

## Finding

**P2 — Validate decoded checkpoint container types before mapping operations** (`server/modellab/tuning/chat_saved.py:55–70`, exception boundary at line 105).

`read_file` assumes that decoded JSON is a mapping before `header.pop('__metadata__')`, and similarly calls `shapes.values()` before establishing that `named_shapes` is a mapping. A corrupt complete file in the supported rename-before-event recovery path has no event digest to reject it before decoding. A JSON scalar/null header consequently escapes as `AttributeError` instead of the promised structured `chat_checkpoint_changed` refusal. Dedicated run/step GETs call this path without converting that error, so the normal damaged-file recovery path can return an internal server error. Continue precheck can likewise fail with an unhandled error. It does not authorise training or rewind history, but it loses the useful refusal/recovery contract exactly when the saved state is damaged.

Confirmed minimal probe, against candidate imports, without native tools:

```python
header = b'null'
path.write_bytes(len(header).to_bytes(8, 'little') + header + b'payload')
# Capture path with Folder.anchored / CompletedFile.capture.
read_file(handle, identity=None, step=0)
```

Observed: `AttributeError: 'NoneType' object has no attribute 'pop'`; `isinstance(error, LabError)` is false. `identity=None` is immaterial because the failure precedes identity validation. Use a valid identity to exercise the same issue through an actual run with no checkpoint event. Existing event-pinned corrupted files correctly fail their hash check first.

Requested correction: explicitly validate decoded header, metadata, manifest, named-shape and tensor-record container types before their operations; ensure malformed JSON structure always becomes `invalid()`. Add malformed scalar/null header and malformed named-shapes regressions, including at least one dedicated-reader or Continue case proving structured refusal and unchanged files/history. No numerical worker change or fresh heavy proof is needed.

## Independently checked evidence

- Verified the patch digest, every one of the ten candidate file hashes and all entries in `evidence-hashes.json`.
- Ran the new candidate tests through the existing server interpreter with private PYTHONPATH and pytest cache disabled: **41 passed in 0.69 s**. The retained broader named regression log reports **133 passed, 1 skipped**; that broader set was not repeated in this review.
- Read all sixteen actual `supervisor.json` files from `owned-job-summary.json`, verified each receipt hash, and checked `return_code == 0`, `child_exit_confirmed == true`, and no stop reason. These are retained completion receipts, not a new process execution.
- Independently parsed safetensors headers and compared each final named tensor's actual payload bytes from the retained uninterrupted and continued runs: **449/449 CPU** and **450/450 MPS** match exactly, including AdamW and RNG records. Shapes/dtypes, run identity, step and next cursor match; both cursors are 12. Final complete-file hashes match their respective API proof reports.
- Checked all five continued-run checkpoint events for each device against actual files: event byte counts and SHA-256s match. Resource observations exist with CPU RSS, and separate MPS active/driver readings for MPS. File hash differences between uninterrupted and continued runs are not being called tensor differences.
- Final CPU proof records tools ready with both devices unavailable before the first explicit check. Constructor refusal test exercises actual NativeWorker platform refusal before a job/child exists; partial constructor custody test retains the allocated object until a later successful reap. Tokeniser preparation uses the same owned allocator and managed job root.

The first standalone malformed-header probe used macOS's symlinked default temporary path and was refused by Folder.anchored before reading; rerunning in `/private/tmp` produced the confirmed AttributeError above. One evidence-inspection script initially looked for `rss_sample_count` in the API resource DTO; the DTO instead exposes `child_rss_bytes`, separate device readings and sample interval. The corrected inspection confirmed those actual fields. Neither exploratory error is a product defect.

## Spec and quality assessment

Typed ChatInputs and cross-kind refusal are enforced before recording. Queue capacity is checked before preparation and during creation, and model open occurs only in `drive` after the existing worker owns its shared slot. Queued Continue does not rewind in generic preflight. Native restore, current preparation/check/assets, checked source, exact latest file and stop rechecks all precede the sole rewind. Final-step Continue refuses optimiser replay.

The registry keeps historical check receipts per app instance, reads actual accepted dependencies passively and invalidates unavailable/changed dependencies. Tool installation readiness is independently computed, removing the first-check bootstrap deadlock. Sync route functions keep passive dependency walks off the async event loop. Native open is followed by actual boundary probing and fresh current process/profile admission before updates or rewind.

Publication uses the completed output descriptor, validates its byte count/digest/manifest, streams through exclusive RunStore save, rechecks cancellation/assets and preserves complete-file authority across rename-before-event interruption. The event exposes checked file bytes and actual resource fields. Saved reads perform no native model work. Native-open inventory is saved directly with provenance/digest rather than inferred from file size.

Force cancellation uses the immediate event callback. Pause waiting is outside the supervisor callback and polls health at 125 ms. Actual NativeWorker allocation is owned before constructor invocation; no-job refusal releases unowned state, while partial custody retries reaping. Shared worker in-progress ownership prevents delete while training; generic capability, archive/storage mutation and snapshot paths refuse the new kind. Shared worker/registry edits are narrow; numerical source is unchanged.

## Root integration boundaries

Keep exactly one assets `/setup` and `/prepare` owner. Wire the accepted helper/dependency reader, service, managed prepare callback and router. Reset must include `chat-tuning-jobs`, refuse unconfirmed service/asset/worker ownership, create a fresh registry after reset and explicitly rebind downloads after an aborted reset. Joined tests must verify these, including read/delete/archive/restored capability boundaries.

Shutdown ordering is material: cancel/wait assets and confirm not busy, close downloads, shut down the existing worker (normal stop then force/reap), finally close the chat service/registry. Closing registry eligibility before legitimate final checkpoint publication would break this contract. These root-owned edits were intentionally absent and are not certified by this component review.

Task 4 must close/reap training before sequential evaluator arms while retaining the shared slot, and publish run.status for durable comparison phase/result changes even when ordinary status is unchanged. Current pending/unavailable comparison responses correctly avoid inventing results.
