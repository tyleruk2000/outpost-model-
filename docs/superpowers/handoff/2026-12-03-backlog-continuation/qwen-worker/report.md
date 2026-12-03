> Current candidate: see [fix round 1](fix1-report.md). Original round-0 results below are historical; final source-bound proof is in fix1-measurement-summary.json and fix1-parity-summary.json.

# Task 2 native authored Qwen worker — candidate for independent review

Status: implemented in a private checkout only; **unreviewed**, not integrated or
released. No main changes, commits, downloads, owner-data reads, live Outpost work,
held-back model evaluation or inference were performed. Root owns independent
review, Task 3 publication/admission wiring, full gates and release.

## Deliverable

- `task-2.patch`: 17 new owned files; apply check against main passed.
- `deliverable-hashes.json`: exact SHA-256 of every deliverable and patch.
- `tree/examples/standard_tools/chat_tuning/`: fixed targets, mixed byte spans,
  native recipe/maths, strict one-file safetensors, framed worker.
- `tree/server/modellab/tuning/chat_process.py` and `chat_protocol.py`: trusted
  supervisor, explicit preparation callback and validated saved-evidence adapter.
- `tree/runtime/chat_tuning/`: approved policy derivative, source lock and notes.
- Focused tests only. No duplicate full server/web gates; those belong to root.

The child algorithms derive from the reviewed exact Qwen pilot's `targets.py`,
`trainer.py` (architecture, named LoRA, update, clipping and allocator sampling),
`checkpoints.py` (named state and RNG validation) and `guard.py` (native policy,
minimal environment and owned-group checks). Byte intersections derive from
Task 0's reviewed `contract_token_parity_fix2.py`. There is no learner runner,
arbitrary command, remote code or model download path in this worker.

## Final actual jobs (all completed and reaped)

The retained final source revision is `6f41cad1103724c93711b0ae0aaa0c16e47d985aa9a7db99c7099f4baea84057`. The last quartet is
`real/{cpu,mps}-release` and `real/{cpu,mps}-release-restore`. Each `result.json`
names its exact owned job; each job retains `supervisor.json`, `profile.sb`,
`stderr.log` and its bounded completed checkpoint outputs. Native snapshot model
copies are removed only after confirmed child exit. Original bundle bytes and
live frozen model tensors were checked unchanged.

| Device | 12 updates, total supervised wall | Fresh restore from 4 through 12 | Peak sampled child RSS, full run | Peak sampled MPS driver B, full run |
| --- | ---: | ---: | ---: | ---: |
| CPU | 16.065 s | 14.426 s | 3,816,407,040 B | None |
| MPS | 16.541 s | 16.489 s | 3,649,175,552 B | 3161128960 |

Time scopes include snapshot verification/copy, tokenisation, model load, hashes,
updates, saves and confirmed close. CPU and MPS observations are not forecasts.
Driver allocation and process RSS overlap on unified memory; they are not added.
`measurement-summary.json` holds exact counters, inventories and every checkpoint's
paired external RSS/native allocator readings. MPS current, driver and recommended
allocation are observed inside the owning child. Each saved reader DTO at
`output/step-N-validated.json` passed the final strict Task 0 contract.

Both fresh processes restored real nonzero named AdamW state at step 4, then
reproduced steps 5–12 losses exactly and **every tensor at steps 8 and 12 bit for
bit** (449 CPU tensors; 450 MPS tensors). `parity-summary.json` records the checks.
Whole safetensors files are not byte-identical: their manifest deliberately
contains independently observed timings/resource records. Tensor-state exactness
is distinct from complete-artifact digest identity. No CPU/MPS cross-device parity
claim is made. Before outcomes, the harness declared CPU bitwise, and MPS max abs
1e-6/mean 1e-7 numerical tolerances; actual same-device differences were zero.

`compare_real.py` independently reconstructs the first selected coordinate's
AdamW arithmetic from actual before/gradient/clip/m/v/t/after operands. Error from
the actual saved FP32 after-weight is below 2e-9 on both devices (exact errors are
in the parity receipt). Every contributing target uses logits at j−1 exactly
once, direct log-softmax on the actual training device, then transfers only the
scalar. Native loss/mean tolerance remains the approved 2e-5. These are training
measurements; they establish no held-back answer improvement.

## Exact bounds and refusal behaviour

- Verify/copy, preparation, load/restore: 600 s each; total external training
  ceiling 1800 s from owned job construction; inference reports unavailable.
- 8 GiB sampled child RSS, 12 GiB in-child sampled MPS driver bytes, 125 ms sampling.
- Parent available memory: at least 8 GiB at job admission and again immediately
  before model open; stop below 2 GiB while supervising. No hard allocator quota
  is claimed or required by the frozen policy.
- 16 MiB one-file checkpoint, 256 KiB framed reply, 8 KiB request, 64 KiB stderr,
  sequence max 128 and bounded resource sample history. The fixed recipe has
  12 updates, one example, 128 positions, saves 0/1/4/8/12.
- Check available space on the owned job volume against the frozen Gate 2
  admission budget. Source asset verification does not write its source volume.
  Task 1 independently checks asset destination space; Task 3 must check its
  checkpoint/RunStore destination volume as well.
- Source, recipe, runtime, model identity, device, cursor, exact adapter names,
  shapes, dtypes, finite values, second moments, counters and native RNG states
  are checked. Restore reads the bounded original safetensors header and all
  bytes once from a checked no-follow descriptor; no pickle loader exists.
- Original model files pass CompletedFile checks at actual copy opens, fresh
  receipt checks across boundaries and child-side pinned SHA-256 checks on the
  private snapshot before native model open. Worker policy contains train rows
  and train case-prefix IDs only.
- Child environment is built explicitly, with no ambient credentials/proxy/home
  variables. The tested Seatbelt policy denies network and outside protected
  reads/writes. Per-job actual socket/read/write refusal probes run before use.
- The inherited private flock survives parent death while an owned model child
  lives. The ordinary app queue remains a separate required owner. Tokeniser-only
  preparation does not acquire a heavy-model slot. Exit/group ownership checks
  use original creation time, leader identity and unreaped Popen state.
- Cancellation, stage deadline, RSS, parent pressure and oversized reply tests
  reap a real owned process. There is no partial-checkpoint publication into the
  application's RunStore here. Only exclusive completed worker-local files exist;
  Task 3 must withhold them after any worker/job failure and publish atomically.

## Integration APIs and actual readiness gap

`prepare_authored(receipt, check_stop) -> contract.Preparation` is the requested
Task 1 callback. It uses reviewed `AssetReceipt.files` checked handles and
`receipt.recheck(check_stop)`, stages a tokenizer-only private snapshot, and
computes canonical preparation identity from the **validated** JSON model dump
excluding `preparation_revision`. The actual final reviewed Task 1
`verify_local_bundle -> ChatAssetService.prepare -> prepare_authored` handshake
passed; `asset-seam-result.json` records digest
`4f266e8c698c47871093b8ca2abd8f95b00e543f94aa7a7756aa0c235baf56e8` and four train rows.
That seam test preceded final additional source-lock/resource fields; the callback,
preparation policy and resulting digest are unchanged. The final quartet also
requires exactly this digest at native open.

`NativeWorker(receipt, check_stop, weights=True, job_parent=..., restore_file=...)`
provides serial `command(name,payload)`, `close()` and context-managed forced reap.
`restore_file` is a server-owned CompletedFile, copied to one fixed job name.
The caller owns the shared training slot and supplies only validated frozen input.
Commands: `prepare {}`, `open {identity}`, `update {}`, `save {}`,
`restore {step,sha256}`, `evaluate {}` (unavailable), `close {}`. `probe {}` is an
internal boundary check. Save's receipt contains digest, exact bytes, strict
manifest and actual resources. `step_evidence(...)` translates native operands and
validated preparation into the strict existing `StepEvidence` DTO; it does not run
the model. Use `saved['manifest']['evidence']` as the owning native update.

**Readiness publication is deliberately not implemented here.** Setup remains
passive and unavailable unless Task 3 supplies reviewed explicit admission wiring.
Neither this report nor a successful tokenizer preparation may automatically mint
`DeviceAdmission(native_device_verified=True)` or imply inference readiness.

An explicit tool/device verification action must refresh current runtime/source,
OS/hardware and native-device evidence, run the current path-specific guard probe,
and bind a current session/profile before setup can advertise that capability.
Task 3 must decide the action/receipt plumbing; existing `Prepare authored examples`
remains tokenizer-only and must not secretly perform model training. The current
worker checks exact Darwin 15.6.1/arm64/Apple M2 Max, locked package versions, source
hashes and actual parameter device/dtype at explicit open. The reviewed final
numerical proof supplies the source/runtime/hardware-specific same-device history,
not a reused current-session admission token.

Deployment path changes preserve `source_revision`, runtime and the stable frozen
`GUARD_POLICY_SHA256`. They necessarily change the actual profile because its
allowlisted job/source paths differ. Use the stable guard-policy digest in
`RunIdentity.guard_revision`; bind `DeviceAdmission.profile_revision` and
`session_revision` to a newly generated current worker/session. Call
`contract.verify_admission` with that actual current profile/session, never compare
a new job against an old temporary profile. No DeviceAdmission builder or persistent
current-session registry is supplied by Task 2: this is a concrete Task 3 seam/gap,
not a claim that passive setup is already ready. Start must recheck receipt, source,
runtime, current profile/session, memory/space and opened snapshot in its owned
slot before training or history rewind. Review/approval must settle this wiring.

## Measured inventory requested by the UI owner

The native open reply includes `inventory` from actual stored/live tensors:
architecture, layers/head sizes, stored dtype-element totals, stored tensor count,
unique live elements/tensors, alias-inclusive counts and explicit tied object /
storage names. `adapter_inventory` reports actual named shapes, trainable tensor
and element counts, dtype and device. Save reports actual complete file `bytes`.
These native receipts are **not silent additions to frozen public DTOs**. Task 3 /
root must review an additive public read-only mapping for the UI. Until then the
UI should keep those unavailable rather than hardcode a count.

## Verification and preserved failures

Final focused commands/results are in `final-native-tests.log` (locked/offline
optional project; explicit approved local tokenizer fixture) and
`final-process-tests.log` (existing server interpreter, private package path).
Tests cover strict frames; actual group reaping under stop/time/RSS/parent pressure;
source environment fence; inherited slot lock; exact label shifts, Unicode and
whitespace/control-token exclusions; strict one-file save/restore; malformed
metadata, shapes, negative/nonfinite moments/counters and RNG with unchanged live
state on refusal. There are 13 optional-runtime and 10 server tests.

Red logs: `red-server.log`, `red-native.log`, `red-package.log`, `red-reply.log`,
`red-finite.log`, `red-atime.log`, `red-native-loss.log`. Initial failures and fixes:

1. Outer tool sandbox refused sandbox-exec (exit 71); authorised escalation ran
   the fixed offline native guard itself. `real/cpu-first`/`cpu-first.log` retain
   the attempt. The early supervisor also exposed a process-disappearance race;
   final exit handling drains bounded replies before interpreting completed exit.
2. First real profile refused package discovery because only the package subpath
   was readable. Added literal read permission for its parent directory, without
   allowing sibling code contents. `real/cpu-native` retains the attempt; early
   stderr was only returned through the tool transcript, not retained by that
   supervisor revision. All later supervisors retain bounded stderr.
3. Snapshot identity initially compared access time as well as stable identity;
   reading changed atime and correctly stopped `real/cpu-final`. Fixed to compare
   device/inode/size/mtime/ctime/link count, matching CompletedFile semantics.
4. `real/mps-final` stopped at update 12: CPU log-softmax recomputation of MPS
   logits differed from native loss by 2.4547e-5. No step 12 was saved. The pilot
   only captured step 1; capturing every step exposed this. Fixed measurement
   scope to the actual native device, without relaxing the frozen tolerance.
5. A process-limit test used buffered stdin unlike production. It blocked, was
   interrupted, and revealed BrokenPipe during cleanup; final tests use the actual
   unbuffered pipe setup and cleanup tolerates an already-broken input stream.
   The overwritten interim log's four failure names were
   `test_supervisor_limits_reap_real_owned_child[deadline|rss|parent_memory|oversize_frame]`.
   The detailed traceback remains in the conversation tool record, not the final
   overwritten log. Final repeated run passed all four and confirmed reaping.

Intermediate successful native attempts are retained (`cpu-native2`, `cpu-final2`,
`cpu-restore`, `cpu-accepted*`, `mps-native-loss`, `mps-restore`, `*-locked*`). Only
the last `*-release*` quartet has the exact final child source lock and per-checkpoint
resource receipt. `final-parent-open.json` records an additional actual guarded
open/save0/close and explicit inference-unavailable reply; its child revision
preceded the final checkpoint resource addition.

## Unavailable / still required

No inference, held-back rubric results, quality comparison, export, CUDA, Linux,
other Apple hardware/OS, generic generation or OpenAI capability is established.
Task 3 must publish via RunStore, implement queue lifecycle/Continue prechecks,
current admission actions/registry and atomic history handling. Task 4 must measure
actual generation under its own frozen budgets. Root must run integration/full
gates and arrange independent code/numerical review before any release. Task 2's
low-level trusted controller is not an externally routable API.
