# Native Qwen custody amendment — independent review

**Verdict: accepted for scoped component integration.** The constructor-custody defect is closed at these evaluator/device entry points. No blocking findings remain in this six-file amendment. The service's active-worker registration, queue hook and release remain separately reviewed/root-owned obligations.

## Reviewed identities

- Amendment patch SHA-256: `6701ea3b363fede073dfcac10d8927612b57357537e68b361953e62089ee893c`.
- Evaluator source: `f332ec8c456764d79f6ab0ab6cd84928373bd94f90a4d1d94b034b90ace7d0a7`.
- Lightweight-probe source: `1fdb168a50d8bffea5117f01bdc10236b5943c29f166e908cc7a6e78c97e5769`.
- Accepted numerical source, unchanged: `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`.
- Custody helper SHA-256: `a7bd40f3c6115c0c04419e48978d65e13416e1b9c68a7cd581ecf2050ca2ccf4`.

Independently verified all six deliverable after hashes, all four baseline before hashes and every listed artifact hash. Both production source verifiers and the accepted numerical-source verifier return the stated revisions.

## Custody and failure-classification assessment

`construct_owned` holds a local strong reference before invoking `__init__`. If initialisation fails, it retries cleanup on that exact instance; if the child, inherited model-slot descriptor or watchdog remains unsettled, `CleanupUnconfirmed.worker` preserves an explicit recoverable strong reference. The chained cleanup/constructor exceptions retain the original probe failure. A confirmed cleanup permits the original constructor exception to propagate, rather than replacing it with unavailable evidence.

Evaluator construction and injected factory calls now occur outside the operational-failure catch. Constructor/factory failure therefore cannot become a successful unavailable comparison, bypass reap checks or advance to the tuned arm. Returned workers go through `cleanup_owned` in `finally`; an unconfirmed cleanup there is also fatal. The existing narrow classification of the two known supervisor bound errors is unchanged and only applies after construction returns. The device entry point has the same preallocation seam and unconditional cleanup finally.

The helper checks process liveness, inherited lock ownership and watchdog liveness, and treats a failed liveness probe conservatively as unsettled. It does not infer reap from an abort attempt. Existing process ownership, signalling, watchdog, resource and guard implementations are unchanged. There is no new permission, timeout or stderr-cap allowance.

The injected `worker_factory` is a trusted internal service interface, not user-supplied code. The service must register before initialisation and retain that registration until confirmed cleanup. This amendment enables that ownership but does not itself certify the separately owned service implementation. Likewise, callers of the default helper must retain `CleanupUnconfirmed.worker` while recovery remains necessary; the exception is a custody transfer, not automatic cleanup success.

## Independent verification

- Ran the candidate custody and evaluator tests: **48 passed in 1.92 s**. These include the original evaluator/device constructors with real harmless sleeping children, unconfirmed cleanup, exact retained worker reference and original exception chain, plus injected-factory exception identity/no-next-arm assertions. Test fixtures explicitly reap their disposable children.
- Inspected the reported 82-test focused log and separate two-test service-custody log. Those wider/service tests were not independently repeated in this review; service integration remains separate.
- Reopened both new comparisons with subprocess creation prohibited. CPU and MPS passive reads succeeded without importing Torch or Transformers.
- Independently checked every new comparison's evaluator/probe dependency identities, actual job configuration, distinct session identity, profile hash, raw supervisor hash and exact checkpoint hash. All four evaluator child exits are confirmed. Every raw input/loss/generation case equals the previously independently checked fix1 observation; the accepted prior source identity remains separate.
- Independently checked both fresh lightweight completed-evidence records, source identities, actual profile and supervisor hashes, zero exits and confirmed reaping. Both report FP32 4.0 while explicitly retaining `model_opened=False` and `inference_available=False`.
- No heavy model runs, native inference reruns, full gates or root implementation edits were performed during this review.

## MPS and scope verdict

CPU comparison is complete. MPS base retains its unchanged stderr-bound refusal (exit -9), five completed replies and final actual partial reply/loss; MPS tuned completed. The aggregate helper correctly returns incomplete for MPS. This remains accepted failure retention, not evidence of a fully complete paired MPS inference run. Native guard, stderr and resource limits are unchanged; failed close-time allocation observations are not fabricated.

Accept this exact amendment with the separate queue/service custody integration. Root still owns active/reset inventory, cancellation/phase events, prepublication checks, passive GET integration, readiness/browser checks, full gates and release. Earlier component acceptance does not exempt those integration requirements.
