# Managed catalogue host candidate

2 December 2026 · lab-g3c.11.7 · Private current-source integration

The current source copy is based on checkout `e0331661037b0151065a889dfe5f455a557d68bf` plus the source present when the isolated workspace was copied. The independently approved publication and external-reader sources remain separately frozen. This merge preserves the bounded saved-run inspection metadata, native CPU dropout receipt, new tokeniser fitting checks, Tiny publication and cache callbacks. The private base after merging those, before host changes, is `merged-foundation`.

- The four parked host verification cases replayed successfully.
- Red regressions reproduced live release after a timed debugger shutdown, managed reset deleting despite an independent reader, and a cancelled ASGI caller releasing ownership while its underlying synchronous endpoint still used the catalogue.
- The revised owner reserves exact work before dispatch. Eager construction is covered before recovery. A failed build or an explicitly closed unstarted app releases its own authority. Teardown stops new requests while retaining real jobs and admitted resets. A cancelled ASGI or offloaded caller cannot revoke a reservation for a worker that has already started.
- The request ticket includes streaming and ready-claim work. Root-using background jobs have their own reservations. Download scheduling reserves around actual queue work, with independent child tickets for started transfers. Idle event streaming, in-memory expiry timers, network-only watchdogs and process RSS sampling need no storage ticket. The training hardware thread does hold a ticket because it reads its run files and appends measurements. Dataset and encoder cancellation retain a still-running spawned child where a timed join can return first.
- Managed reset pauses new admission reversibly and takes exclusive external-reader admission. Idle and download scheduler checks run outside the storage mutation lock. The planned file fingerprint is recomputed under that lock immediately before mutation. Refusal of a changed plan reopens the original download catalogue. Tests use owned disposable paths.
- Accepted local volume tests use a recognised physical filesystem. Release testing has verified Darwin only. This candidate has no automatic retention policy, guarded checkpoint retirement or owner catalogue enrolment path.

The host-only and combined candidate patches have strict forward and reverse checks. The foundation host patch is relative to the isolated combined writer/reader base. The full private gate is underway. One open review item is classifying an independent Lab call inside a hosted task without silently bypassing its external lease. The next revision will add an explicit hosted Registry call and a real contention regression. The current snapshot awaits that correction and independent host review before any further integration.

## Revised candidate and first full gate

The frozen first full gate recorded 3,299 passed, 17 skipped, 97 failed and 212 setup errors in 496.26 seconds. Most failed/setup groups were blocked by the test sandbox's local TCP or Unix socket permission. The partial source copy omitted tracked coding and recorder runtime scripts and .dockerignore. One real compatibility failure let an unenrolled reset proceed after a late neuron worker finished during its idle check, where the existing legacy timing returns busy.

The revised isolated source restores the legacy reset timing and keeps managed scheduler quiescence outside the transfer lock. Its entire source/runtime fixture tree was filled from the captured commit without overwriting candidate code. A new contention test first reproduced independent Lab calls borrowing the owner role inside an active host task. The fix leaves those calls external, with explicit hosted adapter use only when the caller opts in and an actual matching host ticket is active. Real external exclusivity now refuses the independent calls and a spoofed flag without a ticket, while the hosted adapter reads the actual authored step.

The focused revision command passed 59 cases with three supported-platform skips. Its one remaining case needed a Unix socket denied by the sandbox. The next complete gate requires local socket permission. Review the revised hashes and private source, not the first candidate snapshot. Production integration and any future pruning remain deferred until this gate and independent review finish.

## Async dispatch review correction

Independent review found an offload reservation leaked when the scheduler raised before invoking its worker. An enrolled disposable root reproduced the stuck owner: after closing the host, a real second owner could not enter even though no activity had started.

The correction fences unclaimed callbacks and retires their reservation under the same lock used to claim the work. It runs on every dispatch outcome. Already claimed work still holds its own reservation through actual completion. A real contender now enters after the rejected dispatch, and an explicitly invoked delayed callback does no work. The affected host and legacy reset suite passed all 17 tests in 10.43 seconds. The first approved socket-enabled full gate continues against the earlier immutable role revision. The corrected source is in the separate `review-fixes` copy. Independent review and a final full gate remain pending.

## Final staged source evidence

The socket-enabled full gate on the preceding role revision completed 3,606 passes and 17 skips, with three failures in the old Hub test wrappers. Each wrapper omitted the existing `expected_folder` keyword while forcing an interrupted write. The final private candidate reuses the exact tracked test file from `7fa4c0b`. That fixture changes only the two wrappers to forward their keyword arguments, retaining every assertion. This is a checkout fixture refresh and is outside the combined retention patch.

The final candidate is `final-candidate/server`. Twenty targeted cases passed in 9.11 seconds with local socket access. They include the three Hub cases, the legacy neuron/reset timing, role isolation, rejected async dispatch, actual foreground/capture/ready work, spawned-child contender and reset/teardown tests. Independent enrolled-root checks also covered rejected, unclaimed-success and cancelled dispatch outcomes.

The combined patch SHA-256 is `b7aab241c6e94dc65b243300072295d2832f5f5a11326c22b346a8854dc13927`. Its 52 source hashes match the final tested copy, and strict forward/reverse application checks passed. The host-only patch for the private writer/reader base is `d7c8f02285caea3ec79460bee2aee7b3f26c74e4a5b649abf9bca3fa26225fee`. The root will run one combined current-source gate after integration with the independently reviewed work. This patch remains isolated until then. All managed fixtures used disposable data and Darwin was the verified runtime.
