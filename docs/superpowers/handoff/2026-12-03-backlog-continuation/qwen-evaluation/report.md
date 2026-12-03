# Task 4 — fixed Qwen held-back comparison

Private review candidate on the bb8bcf7 archive. No root edits, app/queue edits, new downloads, training updates, owner data, live port, export or adoption. Root owns integration and full gates. This candidate is **unreviewed** until the independent review is recorded.

## Frozen deliverable

Eight new files in `task-4.patch`; SHA-256 `b84cf3125a7905c700c1e4afc3ce101a50515a0d779c0e7378709602b87075e2`. `deliverable-hashes.json` names their exact hashes. Apply-check against the root checkout passed.

Evaluator source revision: `5fa2c07cb28957bb26244932542420608cf7ab870ee0c21326260e93ab09f0b3`. Its separate lock pins the helper, optional arithmetic, server supervisor wrapper/reader, original supervisor/protocol, frozen contract and authored fixtures. All accepted numerical-worker files remain byte-identical; source remains `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`. Original training proof/history therefore stays valid. The separate pure queue-status projection is included in the deliverable hashes, outside the evaluator execution lock; it performs no inference or identity admission.

## Implemented behaviour

The queue supplies its already owned post-training phase and an exact step-12 saved handle. The evaluator validates the final manifest and current source/runtime/platform/asset dependencies, closes/reaps each arm before starting the next, and inherits the accepted cross-process model-slot lock. Fresh base and tuned processes both check the original safetensors checkpoint; only the tuned arm copies its exact adapter tensors. The base explicitly disables adapters. Both use eval mode, FP32, the fixed eager/no-cache mathematics, greedy argmax, seed zero, exact no-thinking template prefix, stops 151645/151643 and 64 generated positions.

The single evaluate command has a frozen **120-second total per-arm budget across all six cases**, including gaps. It is not reset per token or case. The accepted 1,800-second owned-job lifetime watchdog, stage ceilings, external RSS/parent-pressure checks, native MPS allocation checks, process-group ownership and confirmed reaping remain. No guard or resource threshold was enlarged. Native guard probes actually test forbidden socket connection, outside read and outside write. RSS and native MPS values remain separate observations and are never summed. A killed arm may have no close-time native allocation summary; that absence is retained, not filled with inferred values.

The evaluator alone receives the checksum-pinned held-back fixture and prefix file. The accepted training policy retains only the four training cases. Actual local-tokeniser tests proved this separation and all six generation prefixes. Answer-only held-back NLL uses one causal shift, actual non-masked label counts (including the turn terminator), and separately records sum/count, row mean and token mean. Predeclared observations are the first known target's actual probability and five highest-probability candidates. These do not grade semantic correctness.

Each generated token updates a bounded atomic progress record. A timeout or operational output limit retains completed rows, measured losses and actual partial generated IDs/text. Only the two positively identified inherited supervisor messages `native stderr bound` and `native reply bound` classify ValueErrors as operational unavailability; unrelated identity, source and schema errors stay fatal. Operationally failed cases have no invented rubric scores. Literal sentence shape and citation membership are separate from fact support, citation support and abstention, which remain `unreviewed`. Whole-arm failure remains visible even if earlier cases completed.

Reports validate exact case order, prefix bytes/IDs, source, checkpoint, generation stops, finite values and bounds. Published ReplyArms are independently reconstructed from their raw reports. Receipts include checkpoint hash, source/dependency identities, raw replies/IDs/NLL observations, actual guard/profile/session, supervisor file hashes and separate resource observations. Every dependency is rechecked after each arm and at publication. An exclusive atomic rename refuses duplicates. The passive reader rechecks current identities and all saved evidence; it imports no optional numerical package and starts no process.

Cancellation propagates to the queue after confirmed cleanup, so a cancelled queue does not start another arm or publish over its stop decision. Its job-owned progress record remains available for the queue's owned-job inventory; cancellation does not fabricate a complete comparison. Training saves are never modified or removed by evaluation.

## Exact integration seams

`modellab.tuning.chat_evaluation`:

```python
envelope = evaluate_comparison(
    receipt, run_id, identity, saved,
    job_parent=owned_run_jobs,
    check_stop=immediate_nonblocking_queue_cancel_check,
    phase_changed=publish_phase_and_run_status,
)
publish_comparison(
    owned_run_directory, envelope,
    lambda: recheck_comparison_inputs(receipt, saved, envelope, check_stop),
)
status, reason = comparison_status(envelope)
response = read_verified_comparison(owned_run_directory, receipt, run_id, identity, saved)
```

`publish_comparison` lives in `chat_results`; `comparison_status` lives in `chat_comparison_status`. `saved` is the Task 3 Saved interface: `handle.open()`, `manifest`, `revision`, `recheck()`. No import of unreviewed queue internals is required. Only exact final step 12 is eligible. The training child must already be closed/reaped, while the existing queue slot remains owned. Phase callbacks are `base`, `tuned`, `measured`; publish `run.status` even if ordinary run status is unchanged. Final aggregate status must come from the tested helper, and its durable transition also emits that event. Do not advertise a successful comparison from `ComparisonResponse.status='available'`: that status means checked saved evidence is available; the helper can correctly return `incomplete`.

The publication callback is mandatory: it verifies all source/runtime/asset/checkpoint dependencies immediately before rename. The real harness uses exactly that callback. A replacement-after-evaluation regression proves no comparison file appears when the checkpoint changes in that gap. The GET seam runs passive filesystem checks and should stay off the async event loop, consistent with Task 3's dependency fingerprint.

## Verification

- Server evaluator + unchanged accepted supervisor: **65 passed** (`focused.log`). New evaluator tests: 45; supervisor tests: 20.
- Optional evaluator + unchanged numerical worker: **19 passed** (`native-final.log`), including five evaluator tests with the explicitly supplied approved local tokenizer.
- RED logs retain missing implementation failures, publication/source boundaries, output-limit classification, and aggregate status regression. The first real-tokeniser test exposed the correct train-only runtime policy; evaluator-only held-back input loading fixed it without changing that policy.
- `verify_real.py` independently reconstructs complete prefix bytes/IDs using the actual local tokenizer, decodes persisted generated IDs, checks first-target identity and actual denominators, recomputes weighted losses, checks frozen-base equality across arms and confirmed reaping. It performs no forward pass. Results: `verified-real-summary.json`.
- Actual native execution used authorised outer-tool escalation because nested Seatbelt cannot start inside the tool sandbox. Each child still ran inside the fixed native guard.

Commands use existing server/optional interpreters with private `PYTHONPATH`; no installs or downloads. Full app/server/web gates are intentionally root-owned and not claimed here.

## Actual final observations

All four final processes were reaped. Both final receipts passed the production publisher and passive reopen. CPU receipt: 43,872 bytes; MPS receipt: 43,512 bytes.

| Device/arm | Whole owned-job wall | Peak sampled child RSS | Exit / result |
| --- | ---: | ---: | --- |
| CPU base | 18.911 s | 4,051,517,440 B | 0; six complete replies |
| CPU tuned | 17.748 s | 4,639,178,752 B | 0; six complete replies |
| MPS base | 11.483 s | 4,768,301,056 B | -9; reaped at unchanged stderr bound |
| MPS tuned | 12.663 s | 4,478,009,344 B | 0; six complete replies |

CPU aggregate: complete. MPS aggregate: **incomplete**. MPS base completed five replies and all six answer-only losses before native graph-write denial messages reached 64 KiB while writing the last reply. Its actual partial `Larch station has four pumps` is retained with status unavailable, no rubric scores and the separately completed loss. No claim of fully successful MPS inference or cross-device numerical parity is made.

On CPU, token-weighted validation NLL fell from 2.5411696911 to 0.8580162004 over 20 labels; final NLL fell from 1.0995294322 to 0.2962271979 over 46 labels. These are measurements on the frozen small authored set, not evidence of general improvement. Both arms still answer the wrong entity in the Spruce case: base `Pine camp has two radios. [1]`, tuned `Pine camp has two radios [1].` Tuned Larch cites `[1]`. All semantic dimensions remain unreviewed rather than being marked correct by literal formatting.

The exact final checkpoints are the accepted source-bound artifacts copied into disposable run directories: CPU `d541010d74cc591a0df5eb1d7df012508285ee5325f3806663bbc67410641451`; MPS `08e7c6cff9d86ff8da3a0ba2e4c6a643601ba1e96a755cdfc7f2e1527538de69`.

## Native graph-write investigation and retained history

`round0` retains the first CPU comparison and MPS denial/refusal. `round1` retains the next source-bound CPU comparison and repeated MPS refusal. They have their original source identities and are not relabelled as final proof. No training model or recipe was changed in response to held-back replies.

A read-only Foundation probe showed that explicit `CFFIXED_USER_HOME=<owned job>/cache` redirects its home/cache lookup inside the already allowed cache. This evaluator-only setting inherits no owner environment and widens no fence; exact code and actual profile files record it. **It did not eliminate MPSGraph's denied writes.** Their underlying purpose is not conclusively established, so they are described as native graph writes, not definitively as ordinary cache traffic. No stderr filtering, debug-dump suppression, outside-job allowance, injection or quota increase was used. Failed logs and progress remain. The final behaviour preserves that refusal as incomplete measured evidence.

## Remaining obligations

Independent review is required. Root/Task 3 must integrate the owned queue hook, final status helper, dedicated passive GET and both status events, while preserving saves and cancellation semantics. Root owns registration/reset/job inventory, UI state rendering, browser verification, full gates and release. MPS graph-write refusal remains an observed limitation, not a silently deferred success. No live deployment or external action occurred.

### Final passive-reader and denial-path checks

`verify_passive.py` successfully reopened both final receipts with `subprocess.Popen` replaced by a function which raises immediately. Neither `torch` nor `transformers` entered the server interpreter. `passive.log` retains both results.

A kernel-only query restricted to the earlier owned PID 81016 and its twelve-second lifetime identifies the denied native graph destinations under the system-provided user temporary directory, ending `T/com.apple.MetalPerformanceShadersGraph/mpsgraph-81016-*`. `mps-denial-paths.log` retains the exact paths. This confirms the destination is outside the owned job even with explicit `TMPDIR`/Foundation-home settings; it does not establish whether those graph files are cache or debug products. No permission change was made.


### Review fix round 1

The one-sentence literal check now covers the whole meaningful reply and permits only citation markers after its terminal punctuation. See `fix1-report.md` for RED→GREEN evidence, preserved reviewed files/evidence, the new evaluator identity and four fresh guarded arm processes. The fresh actual raw input/loss/generation records and all retained rubric scores match the prior observations exactly; malformed trailing text now fails the new regression cases. Same-reviewer rereview is pending.
