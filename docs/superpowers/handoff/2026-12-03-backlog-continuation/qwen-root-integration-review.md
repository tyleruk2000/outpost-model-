# Root Qwen integration review

Scoped review of the current root working tree, based on main 768830d. This is not full release acceptance. Reviewed app registration/lifecycle/system activity, reset recreation/rebinding/barriers, the two root-owned TrainingWorker terminal-receipt checks, focused tests, passive browser setup test, API activity type, reader guide and catalogue/README/glossary links. The separately reviewed queue/parser, numerical, ownership-guard and custody-helper internals were treated as dependencies. The known queue hook closed-but-unsettled reaper finding is intentionally not duplicated here.

## Finding

**P2 — An asset shutdown refusal skips the remaining owned cleanup.** In `server/modellab/app.py`, `stop_services` awaits `_close_chat_assets` before downloads, `worker.shutdown` and final `chat_runs.close`, with no error aggregation/finally. The helper deliberately raises when a synchronous/background asset writer remains busy beyond five seconds. If that happens, none of those later cleanup attempts runs. A different, otherwise stoppable training/native child can consequently keep running during application exit, and device/evaluator custody is not given its final cancellation/reap attempt. Reporting the first failure honestly does not make skipping the remaining owned cleanup safe.

Confirmed with a bounded real TestClient lifespan and a fake asset close refusal, no model or child process: `/private/tmp/test_qwen_root_shutdown_review.py`, log `/private/tmp/modellab-qwen-root-shutdown-review.log` (1 passed). The recorded cleanup sequence was exactly `['assets']`; downloads, worker and final chat cleanup were not called. Test finally explicitly closed the disposable remaining services.

Smallest correction: preserve the required order while attempting the remaining cleanup actions after an ordinary cleanup exception; retain/raise all failures at the end, without converting unconfirmed ownership into success. Root's proposed ordinary `Exception` collection and final `ExceptionGroup` is suitable. Add asset-refusal and worker-shutdown-refusal tests asserting that later owned cleanup is attempted and the original errors remain visible. Do not catch process cancellation/KeyboardInterrupt as ordinary success.

## Inspected boundaries that stand

- One setup route delegates to the application service; fallback supports isolated asset component tests. Passive service construction and setup do not launch native work or install/download tools.
- Root normal shutdown order is assets close-and-wait, downloads, ordinary worker shutdown, then final chat service close, preserving training's valid device eligibility through its last publication. The issue is its exception path only.
- Reset preserves its existing request/host exclusion and checks the managed terminal receipts before deletion and again at the final deletion barrier. Current-service busy checks remain. Successful reset replaces the registry/service and binds the fresh downloads service; pre-deletion abort rebinds downloads without prematurely closing chat service. Unknown receipt debris remains an explicit conservative refusal, not orphan recovery.
- Launch and continuation checks precede native model construction/restoration. They deliberately refuse unresolved managed prior jobs across model kinds. The system's added public boolean exposes unsettled work without returning paths or process facts; ordinary busy remains an observation rather than an admission lease.
- The passive browser test covers actual local API setup, keyboard stage selection, desktop/390 widths, both themes, and blocked/recorded writes and outward requests. It is correctly limited to absent-data setup, not full native browser proof.
- Guide text distinguishes authored inputs, answer-only targets, coordinate capture, stored bytes versus sampled memory, literal scores versus semantic judgement, available versus complete comparison, CPU success versus partial MPS base failure, and unverified Ollama export. The Terminal code validates physical practice-root and local network mode before explicit actions. Its actual execution remains a release requirement, as root already records.

## Verification / remaining gates

Independent targeted app/registration run: `/private/tmp/modellab-qwen-root-review-tests.log` (result appended below after completion). Existing supplied evidence also reports 50 app/registration tests passing. No full suite, heavy model, live owner data, external network, reset of owner state, or root source edits were performed for this review.

Acceptance is pending the single shutdown exception-path fix and scoped rereview. Final integrated queue/custody proof, exact Terminal execution, full native browser evidence, repository gates and deployment/data preservation remain separate pending gates.

Independent targeted result: **50 passed in 3.31 s**. The success-path suite passes; the separate injected refusal demonstrates the missing error-path cleanup.

## Fix round 1: accepted within root integration scope

The shutdown finding is closed. `stop_owned` preserves the existing threaded cleanup order, catches ordinary `Exception` values, continues through downloads, worker and final chat custody cleanup, then raises an `ExceptionGroup` retaining the original exception objects. It does not swallow cancellation/KeyboardInterrupt as ordinary cleanup failure. The existing synchronous publisher/event-bus cleanup has no new native/asset operation; this correction is appropriately local.

Independently reran all five shutdown-focused tests: **5 passed in 2.68 s**, `/private/tmp/modellab-qwen-root-shutdown-rereview.log`. Tests cover normal order, bounded asset writer waiting/refusal, and both asset and worker failure with subsequent owners attempted and original errors retained. Supplied broader app/registration fix gate: **52 passed**. No further actionable findings in the reviewed root scope.

Reviewed fix bytes:
- `server/modellab/app.py`: `c040a4ad3fb07d5547ac14572185ea6362d15e935e93dad2047dd1995f836eda`
- `server/tests/test_chat_tuning_registration.py`: `deb7a3004199997737e55a81e02ca5704aa53d2aa0d6a6bea6dd6d1cd928d339`

This closes root wiring review only. The separately reviewed queue reaper correction/native proof, exact Terminal execution, complete browser proof, full repository gates and release/data preservation remain their own acceptance gates. No owner data or heavy model work was used in this rereview.
