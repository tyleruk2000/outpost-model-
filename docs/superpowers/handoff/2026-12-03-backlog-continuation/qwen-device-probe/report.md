# Explicit lightweight Qwen training-device probe — review candidate

Status: private candidate; independently unreviewed. No main edits, routes, app registry, full gates, downloads, owner data, model opens, fitting or generated replies. This new package leaves the accepted Task 2 package unchanged.

## Patch and stable identities

Six new files in `device-probe.patch`, SHA-256 `4f7d547dd3c7684d335c100d18f11f031e36352ee174be0f635cc9d80d9579bf`. `deliverable-hashes.json` records each file. Apply-check against the root checkout passes.

- Numerical worker source remains `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`. No file named by its original `runtime/chat_tuning/source-hashes.json` changed; its accepted quartet remains valid.
- Separate probe revision: `474b20a887cbd372efe8eead59cd4cfb38db66add855cf6c0cfa98448893f884`. The new lock pins the fixed helper, server wrapper, compact history, and **the exact accepted lifetime supervisor and protocol files**. It does not merely trust inheritance by name.
- Compact historical proof SHA-256: `05698ee7ffbb88a8cc1988e3071ad29cddbc32d8daa422366295f4d6820d2635`. The verification function hardcodes this trusted digest and also validates the current numerical-source/runtime/asset/recipe/platform/policy bindings.

`runtime/chat_tuning/numerical-history.json` is a durable compact receipt derived from the accepted fix1 actual artifacts. CPU and MPS are separately bound to their real file digests, canonical tensor-state digests/counts at steps 8/12, nonzero restart from step 4, subsequent loss equality and supervisor receipts. The canonical tensor digest orders names, hashes JSON `[name,shape,dtype]`, then contiguous original tensor bytes; scalar tensors are flattened before viewing their bytes. It records the origin evidence hashes and the independent accepted review's repository path and SHA-256, independently matched against root's archived review. No runtime read of `/private/tmp`, prose report, model file or full checkpoint is needed to verify this fixed history. Historical training support is not a current live admission and establishes no inference support.

## Actual final disposable probes

| Device | Observed dtype | Observed result | Supervised lifetime wall | Peak sampled child RSS |
| --- | --- | ---: | ---: | ---: |
| CPU | float32 | 4.0 | 0.682 s | 203,898,880 B |
| MPS | float32 | 4.0 | 0.875 s | 345,096,192 B |

The actual operation is `[[1,2],[3,4]] @ [2,-1]`, squared and summed, on the selected native device only. It uses FP32, checks every operand/result's actual device/dtype, synchronises MPS, then transfers only the scalar result. No random values, training updates, model weights, optimisation or text generation occur. Both final processes exited zero and were reaped; source/runtime/profile and allocation observations are retained under the exact job paths in `final-jobs.json`, and bounded complete evidence is in each `completed-evidence.json`.

The helper checks installed pinned versions and exact Darwin/arm64/macOS 15.6.1/M2 Max identity, disabled MPS fallback and absence of ambient credential/proxy variables. Its actual Seatbelt profile separately proves socket connection, outside read and outside write refusal. It can read its fixed helper, fixed runtime policy, optional interpreter/environment and owned job only; **the model asset directory is absent from its readable roots**. The helper never imports the numerical worker package. Original asset handles are checked by the parent before/after the job without reading model tensors in the helper.

## Lifetime/resource enforcement

The probe subclass reuses the accepted full-lifetime watchdog and cleanup implementation without editing it. Verification has a 600-second lifetime ceiling; sampled checks remain at most 125 ms apart. The frozen 8 GiB child RSS, 12 GiB MPS-driver limit, 8 GiB parent availability admission and stop-below-2-GiB parent thresholds are unchanged. Owned job space requires the frozen cleanup reserve; no 1.5 GB asset copy is made. Stage/idle cancellation continues via the immediate nonblocking callback, and callbacks must never wait for queue pause.

Native MPS allocation is sampled inside the helper until close, including idle command gaps. It stores only the latest driver/current/recommended values, lifetime peak and total count (O(1) retention); over-limit/telemetry errors end the helper, and the external supervisor observes the failed exit. Native resource values and external RSS are separate scopes and are not summed. Successful return requires confirmed reaping, a stopped watchdog, nonempty RSS observation, no stored failure and matching source/profile. Proof retains the full supervisor file digest plus bounded summary; published completed evidence is explicitly capped at the existing 256 KiB receipt bound.

## Frozen callable contract for Task 3

Module: `modellab.tuning.chat_device_probe`.

```text
check_training_device(receipt, device, app_instance_revision,
                      check_stop=lambda: None, *, job_parent=None) -> DeviceCheck
verified_numerical_history(device) -> (binding_with_device_history, history_sha256)
verified_probe_sources() -> probe_revision
dependency_fingerprint(receipt, device) -> dict
```

`receipt` is the reviewed Task 1 `AssetReceipt`; `device` is only cpu/mps. `app_instance_revision` is the server-generated 64-hex app identity, never an HTTP-supplied admission. Supply a lab-owned `job_parent` for Task 3 reset inventory; the fallback is an owned temporary directory. The callback is immediate/nonblocking and must raise on cancellation. Errors/refusals propagate as validation, OS, interruption or timeout errors for Task 3 to map to its structured response. There is no route or registry in this patch.

The function fingerprints dependencies before the check and rechecks identical dependencies, original asset handles and cancellation after the child is reaped. It returns a strict historical `DeviceCheck` only after its bounded proof has been written. The DTO uses the independently amended contract: `source_revision` is the numerical source; `probe_revision` is the separate helper/supervisor lock; `profile_revision`/`session_revision` name this completed helper job. All work flags remain `model_opened=false`, `training_performed=false`, `inference_available=false`. The actual result is observed, not substituted by a schema fixture.

`dependency_fingerprint` returns exactly:

```text
source_revision
probe_revision
numerical_history_revision
runtime_revision
guard_policy_revision
asset_revision
platform_revision
runtime_install_revision
asset_handles_revision
```

It is passive: no subprocess, helper, package import, weight load or network. It reads fixed bounded history/source files, obtains current native platform facts through the OS sysctl API via ctypes, and fingerprints the optional installation. The install fingerprint includes interpreter/config identity, exact pinned distribution METADATA/RECORD hashes and a bounded stat inventory of their recorded source/binary files (up to 50,000, excluding disposable bytecode). Metadata version mismatch, absent file, escaped install path or over-bound record refuses. It detects replacement or edits through device/inode/size/mtime/ctime/mode; it is an installation identity check, not a byte-for-byte authenticity proof of every third-party binary. Actual runtime package versions and native arithmetic are freshly checked in the helper. Asset fingerprint includes all original handle identities and the receipt handle; `receipt.recheck` runs first.

Task 3 owns cache equality/invalidation, app restart/generation ownership, queueing, shutdown/reset cancellation and structured HTTP errors. Its passive Setup can call the fingerprint but must never call `check_training_device`. For live run admission, authenticate the checked historical binding via `verified_numerical_history` and the current numerical source; then use the run's **own** actual NativeWorker guard/profile/session and model-open device/dtype observations. Do not reuse this completed helper's historical profile/session as live authority. The inherited watchdog does not make any helper result transferable to a different live process.

## Verification

- `red.log`: missing helper/history functions failed before implementation.
- `red-fingerprint.log`: missing passive installation fingerprint failed before implementation.
- `final-focused.log`: **34 passed** — 14 helper tests plus the unchanged 20 accepted supervisor tests copied into the private test directory for this scoped gate. Tests cover absent/changed history, changed numerical source, changed reused supervisor lock, missing or mismatched runtime, unsupported platform, observed device/dtype/arithmetic/boundary lies, cancellation/deadline/pressure while idle, cleanup, bounded native allocator state/limit and package-file fingerprint invalidation without spawning.
- Two actual final guarded CPU/MPS probes passed. `real-results.json` is the final strict DTO pair; `final-jobs.json` identifies exact final completed proofs. Earlier lightweight checks remain under `real/` and are not relabelled with the final helper source lock.
- An initial combined test command accidentally selected the root tests directory's conftest while using the deliberately partial private server tree, producing `ModuleNotFoundError: modellab.app` before test collection. The corrected scoped run uses the exact accepted supervisor test file copied privately, so no full app gate is implied. No production change was made to work around that harness issue.
- The history-building audit initially attempted a scalar byte view without flattening and was corrected before producing its receipt. Actual checkpoint equality was independently reloaded during extraction; no numerical job was run or changed.

Commands used the existing server/optional interpreters, explicit private PYTHONPATH and the fixed existing bundle receipt. Actual native execution required the same authorised outer-sandbox escalation as accepted Task 2 because macOS disallows launching Seatbelt from the outer tool sandbox. All final owned jobs are complete; no process is left running.

## Remaining review/integration obligations

This candidate requires independent helper/history review. It depends on the reviewed DeviceCheck contract amendment; it does not edit that contract. Root/Task 3 must wire the explicit action and registry, guard current-session live model admission, and include the owned probe-root inventory in reset/shutdown. No inference, export, new hardware/OS or live application release is claimed.
