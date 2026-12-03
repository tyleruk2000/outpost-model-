# Independent Task 1 backend review

Reviewed base `551c293` and frozen nine-file patch SHA-256 `c02b2f6a1b16a2bdb829d31750d534b842652987b0b9ec42a25b34e6dd2e476d`. Verified the patch digest and every candidate-file digest against the manifest. Reviewed the native plan/global constraints/review focus, approved own-model design, task report and numerical/privacy/comparison receipts. Repository and candidate source were not modified; test work used a disposable copy.

## Strengths

- The dedicated strict admission DTO and internal NewRun authority keep generic HTTP config from manufacturing a fine-tuning origin. Exact source selection uses the existing bounded reader, preserves model shape and tied parameters, copies unique FP32 arrays without a pickle loader, and checks the source again before atomic publication.
- Publication occurs under worker guard then transfer lock. Dataset reader lifetime spans preparation/publication; catalogue identity, source descriptor and staged evidence are checked before the ready rename. Queued launch verifies the owned seed and recorded inputs; removed lineage cannot silently become random initialisation.
- Fresh child zero contains exactly the parent arrays and an empty AdamW state, with the original dictionary and real unknown target IDs. Parent weights/history, tokeniser and original dataset hashes are preserved by executable checks. Continue uses the child's full save and restores CPU dropout and batch RNG independently of the deleted parent.
- Effective privacy is inherited from either input, feeds existing model-use consent, and suppresses unconfirmed generated samples in both persisted metrics and live events. Ordinary training behaviour remains covered.
- Matched new-validation comparison correctly uses child zero versus final. Parent versus child fixed-prompt inspection remains available. The evidence reports the slight loss increase honestly.

## Issues

### Critical

None found.

### Important

None found.

### Minor

None requiring a code change identified in this backend candidate.

## Independent verification

In `/private/tmp/modellab-native-fine-tuning/review-copy/server`, using the existing repository venv with `MODELLAB_THREADS=1` and `PYTHONPATH="$PWD"`:

```sh
python -m pytest -o addopts= -q tests/test_native_fine_tuning.py tests/test_initial_checkpoint.py tests/test_queue.py tests/test_dataset_privacy.py --basetemp=/private/tmp/modellab-native-fine-tuning/independent-pytest
```

Result: **88 passed in 21.82 s**, exit 0. This includes all 24 native cases: real snapshot initialisation, immutable parent inventories, both privacy directions, actual training targets, stale admission, generic spoof refusal, changed catalogue/seed, disconnect/publication rollback, zero-stop, parent deletion, queue claim/lineage changes and nonzero-dropout restart parity. An initial review-copy collection attempt omitted the repository scripts directory; copying the complete candidate tree resolved that review harness omission before the successful run.

Also inspected and reran the supplied privacy and comparison proof programs against the disposable copy; both exited 0. New receipts are under `review-copy/`. Both private-input directions emitted zero persisted/live sample characters and enforced 403 without / 200 with model-state consent. Parent and child-zero logits matched exactly, final logits differed, direct mismatched validation was refused, and matched child-zero/final mean losses were 2.0831648390752235 and 2.086243167356833 nats per target.

The earlier full-server run is **interrupted/unverified**, per root's process check; it is not a passed gate. The root owns the joined full-suite run. This review did not duplicate it or use live data/downloads/external services.

## Recommendations

Integrate this frozen backend candidate, retain child-zero versus final as the new-validation UI contract, and run the required joined server/web gates before release. No backend correction requested by this review.

## Declined to judge

- Task 2 UI, keyboard, responsive/theme and browser acceptance: explicitly subsequent work, absent from this backend patch.
- Task 3 release documentation, deployment, owner-data backup and live verification: root-owned later release work.
- Local GPT-2/custom Qwen and other pretrained architectures: separate approved product branches, not this native recipe.
- Accelerator training/restart parity: this recipe explicitly pins CPU; no accelerator support is claimed.
- Cleanup of hidden staging folders after an uncatchable process kill: documented limitation; such folders are not queue-visible runs and are included by reset. Did not fault-inject an OS kill or power loss.
- Full-suite success: cannot be judged from an interrupted log; remains a release gate, not an inferred pass.

## Assessment

**Ready to merge? Yes, for Task 1 backend integration; release remains gated by the joined checks.**

No actionable correctness, privacy or lifecycle defect was established in the reviewed patch. Independent focused tests and real reader-path proofs support the source preservation, exact initialisation, inherited privacy and restart claims within the bounded CPU recipe.
