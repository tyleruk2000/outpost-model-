# Independent Task 2 review

Reviewed candidate patch SHA-256 `5034487fead1213d92542bb3558227dda3aa34994299d671a9e8aa1655c5ef69` against the approved Task 2 plan, global constraints, fixed Qwen design and integrated frozen contract. Repository checkout remained read-only. No full training quartet, download, owner-data operation, release or full server suite was run.

## Strengths and independently checked evidence

- All 18 deliverable ledger entries and 52 evidence ledger entries hash correctly. Patch apply-check against the current checkout passes. The private contract file is byte-identical to the integrated contract.
- Independently ran focused tests with the installed interpreters, bytecode and pytest caches disabled: **13 native tests passed**, including the actual local tokenizer fixture; **10 supervisor tests passed**, including real disposable process reaping. No model was trained by this review.
- Independently loaded final CPU and MPS safetensors, rather than relying on parity-summary.json: all **449 CPU / 450 MPS named tensors** at steps 8 and 12 exactly match the fresh step-4-restore runs, including RNG, adapter tensors and named moments/counters. Subsequent steps 5–12 match loss, targets, example and positions digest. All four supervisor receipts confirm exit code zero and reaping, match the current source revision and actual profile digest.
- Independently checked each recorded native loss against the contributing target mean at the unchanged absolute 2e-5 tolerance and each predictor index against target index minus one. The code uses actual-device log-softmax and unshifted library labels. The failed CPU-recomputed MPS attempt remains honestly recorded.
- Reconstructed the actual selected AdamW coordinate, checked clipped versus raw gradient and first/second moments. Absolute reconstructed post-weight errors: CPU `1.3853567246277163e-11`; MPS `4.804453493031935e-12`. Frozen-base digests before/after match.
- Exact local asset hashes, actual class and tied storage, expected named q/v adapters, full FP32/device placement, no fallback, fixed optimiser options and cursor order are explicitly checked. Restore validates the original bounded header and named inventory before safetensors materialisation, validates finite moments/counters/RNG before mutating live state, and puts moment tensors on the parameter device while preserving CPU optimiser counters.
- Native and server framing implementations are identical and bounded. The environment is constructed without ambient credentials/proxies; the profile denies network and protected external reads/writes, with actual per-job refusal probes retained. Source imports and policy roots are repository-relative; no temporary pilot helper is needed by the deliverable. Relocation changes the actual profile and correctly requires fresh admission evidence.
- Checkpoint RSS and MPS observations have distinct scopes and are not added. Inventory is measured and retained at the internal seam rather than silently altering frozen public DTOs.

## Issues

### Important — P1: no external supervision while the worker is idle or paused

**Locations:** `server/modellab/tuning/chat_process.py:168–210` (checks exist only inside `command`), and `examples/standard_tools/chat_tuning/maths.py:88–109` (unbounded in-child sample list).

After a command returns, nothing watches the owned live process until another command is called. Task 3 explicitly plans live pause through `ctx.wait_if_paused`; during that wait the heavy model and inherited model-slot lock remain held, but the advertised total 1800-second deadline, external RSS threshold and parent-memory-pressure stop are not enforced. The native MPS sampler continues appending every 125 ms without a count bound. It therefore also defeats the report's bounded sample-history claim during a long pause. A later command notices expiry and aborts, but that does not enforce the deadline while the person leaves the run paused.

**Reproduction:** `review_idle.py` beside this report constructs the same owned sleeping subprocess used by the existing supervisor tests, sets the total budget to 0.05 s, then waits 0.20 s without a command. Output: child still alive, zero RSS samples; only the subsequent `command('update', {})` detects expiry and reaps it. This is a lifecycle check, not a numerical/model test.

**Required fix:** provide continuous owned-job deadline/RSS/parent-pressure supervision for the worker lifetime, including queue pause and command gaps, with safely coordinated abort/receipt/lock cleanup; alternatively expose and require a demonstrably bounded idle supervision API in the Task 3 lifecycle (including its pause loop), and do not call this queue-ready before that integration test exists. Bound native telemetry retention independently, retaining total count/peaks if old samples are discarded. Add a real disposable-child test that exceeds the total deadline without issuing another command, plus paused memory-pressure and bounded telemetry tests. Retest the targeted suites; a full numerical quartet is not intrinsically required for a supervisor-only change, but changing locked child code changes source identity and requires an explicit decision about updated evidence.

### Minor — P3: stale copied module description

`examples/standard_tools/chat_tuning/maths.py:1` still describes four updates and reopening step two. This implementation runs the frozen 12-update recipe and proves restore from step four. Correct the docstring so code readers are not taught the superseded pilot scope.

## Integration rulings and declined to judge

- **Passive readiness / DeviceAdmission publication:** deliberately deferred to Task 3, as declared in the package; Task 2 does not make setup ready. Task 3 must provide the explicit current-session verification action, exact actual profile/session binding, source/runtime/hardware checks and queue-owned admission. I did not judge absent HTTP/device UI wiring as an additional Task 2 defect.
- **RunStore atomic publication and Continue history handling:** Task 3 responsibility. Worker-local files are complete exclusive publications, not app checkpoints. Task 3 must withhold them after worker failure and recheck authorisation and exact selected source before visible history changes. I did not infer that integration from the worker tests.
- **Public measured inventory mapping:** additive read-only seam needing root/Task 3 review; no frozen DTO amendment is implied by this report.
- **Inference, held-back improvement, export, other hardware/OS, UI keyboard/layout, live release:** outside Task 2 and explicitly unavailable; not judged or inferred from successful training.
- **Fresh repeated model quartet / full gates:** intentionally not duplicated under the review brief. Existing receipts and saved tensors were independently verified; this does not constitute a new native execution session or current admission token.

## Verdict

**Task 2 integration: with fixes; do not mark fully accepted/queue-ready yet.** The core native mathematics, exact saved state and retained same-device proof are strong and independently verified. Resolve the idle/paused lifetime supervision gap (or explicitly assign and verify its enforcement at the Task 3 seam before acceptance), then review the focused fix. No inference or app-release readiness is established.
