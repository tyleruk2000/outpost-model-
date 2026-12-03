# Queue comparison hook fix 1 — independent rereview

**Scoped code verdict: accepted. The sole P2 is closed.** Final integrated acceptance still awaits the separately authorised fixed-source CPU proof; the original-source proof remains round-zero evidence.

Verified full patch `fd156f7030130426683c42ce9e58ff4a0b2e1b8d8b9049ad7dee2d33dd48e2c2`, incremental patch `7ce41db80ef50b4a4e572dd8cd274dac6e9993a49e3b2e29cd0460c665b7f863`, and every one of the seven candidate after hashes. Only the service reaper and its regression fixtures change in this fix; numerical/evaluator/device/custody sources stay pinned and unchanged.

`reap_native` now requires both its existing closed/early-unowned condition and the accepted `not unsettled(native)` predicate before dropping registration. A closed worker whose process, inherited lock or watchdog is still active therefore keeps its strong reference, service busy state and calling operation blocked. Cleanup retries continue until actual settlement; the constructor's original error then propagates. The tests for genuine early refusal remain compatible. Giving the old fake process objects a poll method accurately models that stronger production predicate and is not a production bypass.

Independently ran both the comparison orchestration and accepted queue test files: **82 passed in 4.27 s**. This includes new closed-but-watchdog-alive constructor coverage, returned-worker watchdog/process/lock cases, existing actual harmless-child constructor cases and the old queue lifecycle regressions. The new tests observe busy/registration and bounded-close refusal before release, then confirm settlement and cleanup before the caller returns. The retained wider log reports 247 passing checks; it was not repeated wholesale.

No additional actionable finding in this narrow correction. No root/source edits, heavy model/native helper run, full suite, owner-data access or live app operation was performed by this reviewer. Root may proceed with the final frozen-source CPU proof. Preserve the round-zero report and proof association separately; append final proof verification when received.

## Final fixed-source proof verification

**Final component verdict: accepted.** The requested fixed-source CPU proof is now independently checked. No outstanding finding remains in the reviewed queue/comparison/custody component. Root guide/browser, full app/reset/shutdown gates and release decisions remain separate.

Verified the fixed proof artifact manifest SHA-256 `376363c183ab68f57d095139405cad5e60c4d2251653a28e67ec0784b6c8bdd6`, every artifact it names, and all 36 source/harness bindings against the current private candidate. The manifest binds the accepted fixed hook, all seven deliverables, native/helper/evaluator source locks, the exact harness, saved comparison/checkpoints and five supervisor receipts. The original round-zero proof remains separately associated with its original hook.

Actual fixed-source CPU run `09bedad8a982` reached update 12 and saved steps 0, 1, 4, 8 and 12. Its comparison is available and aggregate status complete. Re-read each actual supervisor receipt and compared it to the proof: device check, tokeniser preparation, training, base evaluator and tuned evaluator all have confirmed child exit, return code zero and no stop reason.

The retained allocation observations show the same active run ID throughout both evaluation-arm starts. Before base allocation, training is closed with exit zero. Before tuned allocation, both prior children are closed with exit zero. Inspected the harness's observation placement immediately before delegating to production allocation; it asserts actual child poll results, rather than inferring ordering from final receipts. The saved phase sequence is base, tuned, measured, published, each with ordinary status running; the last comparison status is complete. The harness asserts service idle before writing its result and final ordinary run status finished.

Independently reopened the actual saved run with subprocess.Popen forbidden. `run_evidence` and `saved_comparison` exactly reproduced the proof's catalogue and comparison DTOs, with aggregate complete; all five checkpoints validated at their exact revisions. No Torch or Transformers module was imported. No additional model/helper process, inference or heavy proof was run by this reviewer.

This validates the claimed complete CPU component path. It does not upgrade the separately documented incomplete MPS paired-evaluation result, certify product browser acceptance or make a model-quality claim.
