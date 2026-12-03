# Independent older full checkpoint review

**Specification verdict.** Approve the frozen correction for the two reported defects in the inert transaction. Retirement requires a genuinely issued proof for the exact keeper and rechecks it at the final move and unlink callbacks. Ordinary Continue after successful retirement matched uninterrupted native CPU training in both storage layouts.

**Quality verdict.** Request changes before integrating older full checkpoint recovery or activating policy. A genuine replacement proof makes recovery refuse its own verification activity. This affects both a newly elected Host and the original Host after its proof expires. The staged bytes survived in all four cases. A pending catalogue-wide intent prevents subsequent retirements. The earlier successful recovery reused the still-valid original proof.

## Important finding

In the reviewed source, server/modellab/training/retention_continue.py line 249 issues a new proof after the exact keeper is observed. The managed source registration in server/modellab/inspect/checkpoint.py line 551 and its release increment the operation generation twice. Server file modellab/training/retention_retire.py lines 265–270 require absolute zero for a fresh Host and equality with the original approval for the original Host. In a quiet catalogue, the proof read alone invalidates both comparisons.

On fresh Host election, operation/browser generations started at 0/0 and became 2/0 after proof issuance. On the original Host, the approval recorded 2/0 and renewal produced 4/0. Operation and browser protection sets were empty at each measured endpoint. The original proof failed outside host admission, failed on the new Host, and was garbage-collected after its final reference was released. For the same-Host check, only the verification clock was advanced to model expiry, then both proof issuance and validation ran normally. All attempts used an actual worker storage operation. All checked stages retained their original inode and SHA-256 and the intent survived.

Recovery authorisation needs to account explicitly for its own keeper observation while retaining checks on external readers, intervening protection changes, and exact source, stage and publication ownership. Acceptance should cover renewal, fresh Host election, a competing use, and both layouts.

## Narrow correction and independent evidence

- The exact proof class has object-identity equality. The weak registry receives the instance only after native verification and successful exit from the selected-source context. Retirement requires the exact class, keeper identity and scheduled update. The closure checks Host identity, monotonic deadline, training inputs, tokeniser, checkpoint identity and CPU selection. This supports the stated cooperative in-process contract.
- Both mutation callbacks run the native proof recheck after the earlier authority and descriptor checks. They then resample operation/browser protections and the final deadline. Cooperative cancellation delivered at the final move callback preserved the full canonical version with no staged payload in both layouts. The frozen suite covers the changed-input unlink case for both layouts. These are sampled boundaries under the managed guards.
- Healthy settlement preserved the exact versions and SHA-256 of every other native saved file, including steps 0 and 4 and the step 3 snapshot. The retired source disappeared from the local ownership receipts or named-placement manifest. The keeper and snapshot retained registered ownership. Both layouts cleared the private stage and durable intent.
- The normal HTTP Continue action resumed each retired run at step 4 and finished at step 6. Model keys and tensors, AdamW groups, slot keys and tensors, batch generator and CPU dropout generator matched uninterrupted native control. The fixture used dropout 0.35.

Independent logs in /private/tmp/modellab-correction-verdict-t7xiy5ew are review-check.log (two Continue passes, two expected-success recovery failures), move-check.log (two cancellation passes), settlement.log (two ownership passes), diagnosis.log (two fresh-Host diagnosis passes), and reissue.log (two renewal diagnosis passes). The diagnosis tests pass by confirming refusal and preserved bytes. Earlier evidence recorded 60 passing focused cases in 41.29 seconds. This review ran its own focused tests on Darwin CPU.

## Exact source and tests

I reconstructed the server from Git archive at 551c2931ac993ef046c04f3d8293ebae66fd0294, checked each patch hash and forward application, and compared 442 reconstructed Python implementation and test files with the supplied private candidate. Independent test sources are in /private/tmp/modellab-correction-verdict-t7xiy5ew/server/tests.

| Patch in application order | SHA-256 |
| --- | --- |
| Snapshot retirement A-r4 | 9c1d490f22240122b4105fb72a786ae492005614a67ad0c826df6de78fc708ca |
| Confirmation B | 729f4f906f7fa1a10c8ffd204150d3a01c345c63591de7d24045124cac16d4c8 |
| Continuation proof C-r3 | 27deb7843daef1b7240299fe21d5251d1af6dd79e6325c75feed71984faa456f |
| Older full extension | 6f39eecd75bfe5b42dab7aaa64fd8c5d2c0cecf7539636da7428768d5fa244ea |
| Reviewed correction | f1d093c97edf48b5ad85fbae69bcb54f4ab53923fe95bf8f4714ca69cc49a8b4 |

| Corrected file | SHA-256 |
| --- | --- |
| server/modellab/training/retention_continue.py | af4378decb815a0ac9d8a11970261b2be729c33cc236fd61fc491be0ca8dadb2 |
| server/modellab/training/retention_retire.py | ac91b4d17445e53ab1ac47b422a08a0511bbc575b2ba6b44e84d992782092c26 |
| server/tests/test_retention_independent_review.py | f2c83670171be696a8a4806c6333fff04f618bcaf3ed9ac5257ef84709f25480 |

## Remaining integration scope

One-use confirmation under the actual guards, cross-process reader contention, startup settlement and reservations, worker scheduling, publication invalidation, and public controls require separate integration evidence. Final-state proof has no next update and cannot authorise retirement under this contract. Tests here exercised a new Host in the same process and the CPU path on Darwin. Process crash or power-loss recovery, Linux filesystems and real accelerators remain outside these results. All checkpoint creation and retirement used disposable pytest catalogues.

## Independent test hashes

```
d6d962fb5f6d98bf4028a746f16ace373802dfd1ecf5cdd9738901595567801f  tests/test_correction_review_lifetime.py
61d250aca858254a08d6abcf129cf6010c110aaf2782fa2020c8906f99c0b970  tests/test_correction_generation_diagnosis.py
745a6bb251e4be6b4378ca012f5b661641cde9492674fd4c00c462bbe32ea100  tests/test_correction_reissue.py
e29c9583d28159d897b8fd114b3290811d2c73735b45c611c2b28fc6d8e7428e  tests/test_correction_settlement.py
```
