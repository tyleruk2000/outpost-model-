# Qwen root acceptance evidence review

Verdict: the inspected Gate 2 evidence is consistent with the actual saved inputs, checkpoints, comparison records and current pinned sources. No material evidence or documentation gap found. This is acceptance of the inspected proof, not a declaration that the pending full server gate or the checked-in opt-in Playwright run has passed.

## Independent checks performed

All 12 entries in `qwen-acceptance/artifact-hashes.json` match their durable files. The current reader guide's sole Python block is byte-identical to `guide-request.py`, SHA256 `dcd893158b570fa88cb190e17101097a7590454e5cb13e5b4f7979b6d792779b`. The execution receipt returns zero and its retained log identifies actual run `adb530cba251`.

I independently checked all current source-lock members against disk. Resulting identities are:

- Numerical worker: `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`.
- Device helper: `1fdb168a50d8bffea5117f01bdc10236b5943c29f166e908cc7a6e78c97e5769`.
- Evaluator: `f332ec8c456764d79f6ab0ab6cd84928373bd94f90a4d1d94b034b90ace7d0a7`.

I streamed and rehashed all nine actual admitted base files against the frozen asset manifest: **1,519,207,673 bytes**, exact expected hashes. No model was loaded. The canonical preparation digest matches the run identity, and every measured target ID/position agrees with the admitted row's original input IDs and unshifted labels; the eleven targets exactly cover its non-masked labels. Each prediction position is `j − 1`.

Using only the standard library and retained checkpoint values, I independently recomputed mean negative log probability and the selected first AdamW update. The absolute errors reproduce the reported values: **3.112454161069422e-8** against native mean loss and **1.3853567381802434e-11** against the stored updated coordinate. This checks the stated arithmetic, not a new model forward or general model quality.

For steps **0, 1, 4, 8, 12**, I compared every tensor's dtype, shape and raw payload digest between uninterrupted run `adb530cba251` and continued run `477ead963295`, and separately against final reviewed queue-proof run `09bedad8a982`. All match. Counts are 113 tensors at step 0 and 449 at each later save. Continued manifests retain the same input identity, step and next cursor. The stop receipt records execution reaching step 2 with only steps 0 and 1 committed; Continue therefore restores step 1 and retains goal 12. The two app-instance identities differ.

Both comparison JSON receipts recompute to their declared canonical digests, bind their exact step-12 file SHA256 and the current evaluator identity, contain six cases and record no operational arm failure for these CPU runs:

- `adb530cba251`: `f8d0eb31e17e6338e0b986a33e2c3572e6722bdf41c42e3f3149ebfed46dde27`.
- `477ead963295`: `6aea728eedbe85af40e3c1de162864b8b9f94404a76bffda5121f48fe6328b7d`.

All eleven named native job supervisor receipts confirm exit with return code zero. All twelve original run files still match the pre-reopen hashes. The standalone browser server metadata identifies different OS processes, 90013 and 92946, for the initial and reopened reads. Their server exit receipts use SIGINT/return code -2 (the retained logs show KeyboardInterrupt); that should not be described as a server exit-zero proof. The separate native-child receipts are the exit-zero proof.

## Browser, guide and automation boundaries

The retained browser programme checks actual API-selected step 1 targets, probabilities/NLL and five update operand values, all six original/tuned reply pairs, twelve width/theme/depth states, unavailable step 2, and the reader guide. Both original and fresh-process browser receipts retain the same checkpoint/comparison identities and empty write/outward/page-error lists. The public saved screenshot is byte-identical to the fresh-process `saved-1440-Light-Inspect.png`, SHA256 `b22129f5753bfab5c881ed20be3c766820dd0d876fda67f306c8fa6d55f18cb5`.

The guide continues to distinguish fixed authored training from custom-model workflows, CPU completion from the separately measured incomplete MPS base arm, available evidence from complete evaluation, and literal grading from semantic correctness. It does not claim verified Ollama export or general understanding.

The checked-in `e2e/chat-tuning.spec.ts` is an opt-in real API/browser test with explicit local admission and CPU training, followed by read-only browser checks. Static inspection found no material issue. It asserts three update operand rows; the retained prototype additionally asserts before/after target probabilities and missing-step/guide behaviour. Those additional prototype assertions are actual evidence, but the checked-in test should not be called byte-for-byte identical coverage. Its exact execution remains pending and must be reported separately from the already executed prototype.

## Scope and remaining gates

Checks were read-only, standard-library file/JSON/hash/arithmetic inspection. No model loads, process starts, live owner actions, external requests or root source edits occurred. The initial root wiring shutdown finding was fixed and accepted in the separate root integration report. The pause callback compatibility correction and final queue hook have their separate reviews.

The full corrected server suite, final opt-in checked-in Playwright execution, final source/gate reconciliation, commit and deployment backup/data-preservation checks remain root responsibilities. Do not infer their success from this report.
