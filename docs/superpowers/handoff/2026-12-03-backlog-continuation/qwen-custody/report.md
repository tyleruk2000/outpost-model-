# Native Qwen constructor custody amendment

Private candidate, independently unreviewed. Six paths only; no root app/queue edits, numerical code, original lifetime supervisor, protocol, guard, limits, recipe, model assets or training updates changed. Root owns queue integration and release gates.

## Reproduced defect

The original `evaluate_comparison` assigned its worker only after the constructor returned. An injected original probe failure plus unconfirmed abort left a real harmless sleeping child alive after the evaluator returned ordinary unavailable evidence, with both worker objects garbage-collected. The inherited flock prevented a second child but supplied no application cleanup reference. Original diagnostic: `/private/tmp/modellab-qwen-evaluation/custody_probe.py` and `custody-probe.log`; its finally block killed/reaped the disposable child. No native model was used for that diagnostic.

The analogous `with DeviceProbe(...)` expression could also fail before entering the context and leave no caller reference. Device checking already propagated the exception, but the registry could drop its active flag without retaining the actual instance.

## Amendment and callable interfaces

New `chat_custody.py` supplies internal `construct_owned`, `cleanup_owned`, and `CleanupUnconfirmed`:

- Allocate the instance with `__new__` and retain it before calling `__init__`.
- On constructor failure, retry owned cleanup without losing the original exception chain.
- If the process, inherited lock or watchdog remains unsettled, raise `CleanupUnconfirmed`, with the actual instance held strongly as `.worker`. The caller can retain and retry cleanup on that exact worker. Cleanup exceptions remain chained to the constructor failure.
- A service can instead supply its own preconstruction registration factory. That trusted internal factory must retain the worker before `__init__`, and keep it registered until confirmed reap. Factory exceptions propagate unchanged; they are not converted to unavailable inference observations.

Both entry points accept a new keyword-only `worker_factory=None`:

```python
evaluate_comparison(..., worker_factory=None)
# Factory call:
worker_factory(receipt, identity, saved, arm, check_stop, job_parent=job_parent)

check_training_device(..., worker_factory=None)
# Factory call:
worker_factory(receipt, device, check_stop, job_parent=job_parent)
```

Without a factory, each uses `construct_owned` with its fixed native worker class. Evaluator construction is deliberately **outside** the ordinary operational-failure catch. An unconfirmed constructor cleanup cannot produce unavailable evidence, skip reap verification or start the tuned arm. Returned workers also pass through `cleanup_owned` in `finally`; unconfirmed cleanup there is fatal, not ordinary unavailability. The original supervisor implementation remains unchanged.

Queue owner has aligned `ChatRunService.allocate_evaluation` and `allocate_device` with these signatures. The service allocates/registers with `__new__` before `__init__` and retains `_active` while cleanup is unconfirmed. These queue/service changes belong to its separate package, not this patch. Existing stop, phase, publication and reader signatures otherwise remain unchanged.

## Source identities and preservation

Both independent source locks now pin the shared custody helper and their changed wrapper. Training source/history is unchanged.

- Evaluator: `f332ec8c456764d79f6ab0ab6cd84928373bd94f90a4d1d94b034b90ace7d0a7`.
- Lightweight probe: `1fdb168a50d8bffea5117f01bdc10236b5943c29f166e908cc7a6e78c97e5769`.
- Accepted numerical worker: `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`.

`baseline/` retains the four changed pre-amendment files; `baseline-files.json` records accepted file identities. Accepted evaluator fix1 source/proofs remain untouched at `/private/tmp/modellab-qwen-evaluation/`; accepted lightweight helper evidence remains under `/private/tmp/modellab-qwen-device-probe/` and its committed report. Old proof is never relabelled. Existing saved checks/comparisons retain their old source identities; the new current-dependency checks do not silently migrate them. Fresh checks below bind this candidate.

`custody.patch` is an amendment relative to those accepted files, SHA-256 `6701ea3b363fede073dfcac10d8927612b57357537e68b361953e62089ee893c`. Root apply-check passes. `deliverable-hashes.json` records all six before/after identities and evidence hashes.

## Tests and service integration evidence

`red.log`: three custody tests failed against the accepted implementation. `green.log`: all three passed after amendment. The tests exercise original evaluator/device constructors and inherited abort/watchdog code with a real harmless sleeping child, isolated inherited flock, injected probe failure and unconfirmed wait/signal. No native model or guard claim comes from these injected tests. Every test explicitly kills/reaps its disposable child and closes its isolated lock descriptor.

The evaluator regression proves one base construction only, a live child recoverable through the fatal exception's `.worker`, and the original probe-failure chain. Device regression proves the same reference/chain. The service-factory seam regression proves exceptions are returned identically without another arm or child.

`focused.log`: **82 passed** across custody, evaluator, original supervisor and lightweight helper tests. No full app/server/web gates were run.

The queue owner reports **79 passed** for combined queue/hook/custody checks. I separately reran its two actual-child service regressions, `test_chat_comparison_queue.py::test_service_retains_actual_failed_constructor_until_reap`: **2 passed** (`service-custody.log`). For both evaluator and device factories, the service kept child and active ownership while abort refused; `close(.05)` reported busy; only externally confirmed child exit allowed cleanup to drop ownership and propagate the original exception chain. The service tests live in the queue owner's private tree and are not included as owned implementation files here.

## Fresh actual guarded evidence

All six new native processes exited and were reaped. They used the mandatory actual Seatbelt fence through authorised outer-tool escalation, without widening its permissions. The same fixed inference, stderr and lifetime/resource limits remain. No jobs remain active.

| Native check | Whole owned-job wall | Peak sampled child RSS | Result |
| --- | ---: | ---: | --- |
| CPU lightweight | 1.076 s | 203,079,680 B | FP32 4.0; exit 0 |
| MPS lightweight | 1.080 s | 344,784,896 B | FP32 4.0; exit 0 |
| CPU base | 19.717 s | 3,669,884,928 B | six complete replies; exit 0 |
| CPU tuned | 17.234 s | 4,193,419,264 B | six complete replies; exit 0 |
| MPS base | 12.817 s | 4,516,610,048 B | retained partial final reply; stderr-bound refusal; exit -9 |
| MPS tuned | 12.865 s | 3,013,099,520 B | six complete replies; exit 0 |

The lightweight checks opened no model, performed no training and established no inference readiness. `probe-results.json` and each `probes/{device}/probe-*/completed-evidence.json` retain their source/guard/profile/session/resource evidence.

The comparison used the same exact accepted final checkpoint artifacts. CPU aggregate remains complete. MPS aggregate remains incomplete: the base arm's last text is still `Larch station has four pumps`, unavailable with no rubric scores and its separately measured NLL retained. Native graph-write denial is not hidden or reclassified as successful completion. No extra capability or cross-device parity is claimed.

Both new receipts were atomically published through `recheck_comparison_inputs` and reopened through the passive reader. `verify_real.py` independently checked exact prefix bytes/IDs, raw generated-ID decoding, answer-only denominators/weighted losses and confirmed reaping; `verified-real-summary.json` is fresh. Comparing all raw case `input`, `loss` and `generation` fields to accepted fix1 found **no differences** on either device/arm. These are new measurements, not substituted old values. `verify_passive.py` successfully reopened both receipts with subprocess creation prohibited and no Torch/Transformers import. RSS and native MPS allocator observations remain separate; absent failure-time close observations are not fabricated.

## Review and remaining ownership

Independent review of this amendment is required. Root/queue owner must pass their registered factories and retain custody through constructor and cleanup failures; the factory seam alone does not substitute for service registration. Root owns integration, active/reset inventory, phase events, passive GET/browser checks and full release gates. No further native work is needed for this candidate unless review changes its locked source.
