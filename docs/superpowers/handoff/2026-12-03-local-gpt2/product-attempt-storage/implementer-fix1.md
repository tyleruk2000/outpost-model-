# Whole-attempt GPT-2 storage enforcement

Frozen candidate `/private/tmp/gpt2-attempt-storage-fix1`; exact baseline `/private/tmp/gpt2-attempt-storage-baseline`. Patch `storage.patch` SHA256 **6988dbde42c272e602d2b316202b7081572b4a1bbd9bfe4b95072525da72ded9**. Eleven files, including four production Python files, source manifest, and six test files. Exact before/after hashes and files are adjacent. Read-only `git apply --check` against current root passed. Root's integrated run-no-child work is preserved. Pending independent review; no root writes or guarded/model jobs.

The policy is byte-for-byte unchanged. The 37-member baseline source union is preserved and extended to38 with gpt2_attempt_storage.py. Every manifest hash and actual checked_sources entrypoint passed the source-lock test. Canonical source revision **26b9b4359ddecb28d0591ba005d49ca443927e917642b4788db8a5d3f963f45a**. This is a new execution identity requiring later native proof; no earlier proof is relabelled.

## Design and boundaries

`AttemptStorage` holds no-follow descriptors for the current operation and the same run's `gpt2` tree. Constructor checks canonical layout, same data root/run id, exact concrete Gpt2RunLease and its operation identity bound before disk writes. It is accounting, not a new execution authority. Existing concrete scheduler/runtime admission remains required.

Every scan counts all segment directories in this attempt, not only the current child, plus all saved/pending run files. Work bytes are conservatively all temporary. Run dotfiles/cache count as temporary too; all run files count toward the whole job. Limits remain2GiB total and1GiB temporary. Traversal is metadata-only, no model/checkpoint reads, no symlinks or special files; regular hardlink entries are each counted conservatively, bounded4096 entries/depth12, and rechecks held ancestors. As with the existing guard, concurrent child writes are sampled observations rather than hard allocator quotas. Atomic disappearing child scratch names may be skipped during a sample; reservations and repeated monitoring provide the bounds at write boundaries.

Start's pure shape/goal budget includes all retained checkpoint source outputs, published saves, one live model/preparation/restore and two checkpoint temporaries, plus conservative per-segment evidence allowance. Actual aggregate checks run before each native construction, again before its model/input copy, after staging, during each native disk-health sample, and before publication creates any pending checkpoint. Publication also checks actual totals through its existing authority callbacks. Its reserve includes incoming checkpoint plus two journal records and index scratch. Refusal leaves the previous committed prefix unchanged.

Storage callbacks never enter `pause_health` or take the worker condition. The native supervisor receives the concrete storage owner only for train mode and verifies it belongs to this lease and job parent. Other modes refuse an unexpected attempt owner. Accounting's private lock serialises its own observations; health callbacks keep existing lock-free scheduler checks. No new heavy slot exists.

After confirmed process exit, native-lock release and watchdog join, the supervisor removes only captured staged input copies and the captured job-owned cache directory, with identity checks through its held JobDirectory. The existing model cleanup remains. No output checkpoint/vector is removed. An unsettled process/lock/watchdog refuses cleanup; a replaced cache is retained and refused. Watchdog-self finalisation defers this cleanup until an external owner has joined it. The existing caller cleanup then releases descriptors. Original source/asset/preparation inputs and prior published checkpoints are never deletion targets.

## Observations for Task9

The live concrete owner `lease.attempt_storage.check()` returns current `job_bytes`, current `temporary_bytes`, and cumulative `peak_job_bytes`/`peak_temporary_bytes`. These include actual publication observations after child close. Inspect before execution's input stack closes; the scalar peak attributes remain readable after descriptor close. Supervisor terminal receipts additionally expose `whole_attempt_peak_job_bytes` and `whole_attempt_peak_temporary_bytes`, or null for nontraining modes. A child's receipt reflects the shared attempt peak at that child's close, so final Task9 evidence should also capture the concrete owner's final peaks after last publication. Paths or source text are not in these observations. Reservation estimates are not presented as measured peaks.

## Comparison scope

Root ruled two-arm comparison remains separately guarded per child. It receives no training attempt budget. The new safe staging/cache cleanup applies to both arms: base closes and reaps before tuned construction, so base model/cache/preparation/restore copies do not accumulate into the tuned arm. Outputs remain available for held probability verification/publication.

After both arms close, the retained per-arm payload is at most256KiB probability vector plus bounded terminal/launch/stderr metadata and fixed profile. Using4MiB supervisor receipt allowance,16KiB launch,64KiB stderr and a conservative1MiB fixed-profile allowance gives less than11MiB for both retained arms, below either cap. During the second arm, known payload bounds are one1GiB cache/dotfile allowance, <=512MiB bundle, <=128MiB prepared input, <=16MiB restore, and <11MiB combined retained evidence: below2GiB total. Under comparison's existing temporary classification only the active arm's cache/dotfiles remain; the prior arm's are removed. This is a code-bound calculation, not an actual comparison resource proof; whole-attempt training's stricter work-as-temporary classification is not silently claimed for comparison.

## TDD and verification

- Initial aggregate tests:11 missing-API setup errors, then11 green. Separate missing training seam/plan-bound tests were RED, then green.
- Publication over-budget probe initially demonstrated no refusal, then passes before creating pending checkpoint state. First invocation omitted required positional store/run fixture arguments; corrected before recording the actual RED.
- Three root/layout probes were RED then green after exact same-root/run/operation binding.
- Cleanup methods were missing (RED); actual harmless protocol child tests now verify exit0 cleanup, live/lock/watchdog refusal, replacement refusal and output preservation. No native sandbox/model constructor is used by these tests.
- Final parent joined command: **206 passed in19.14s**, unhandled thread warnings treated as errors. Covers aggregate storage, checkpoint publication, training, run no-child/ownership, checkpoint validation, actual harmless segment lifecycle, comparison and preparation.
- Final optional command: **85 passed,1 existing skip in3.43s**, covering new cleanup, existing supervisor and admission/source-lock tests. Existing optional tiny numerical tests use authored fixture tensors, not a guarded/native full model workload.

Reproduce parent gate from candidate:

```sh
PYTHONPATH=server:server/tests /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_attempt_storage.py server/tests/test_gpt2_publication.py server/tests/test_gpt2_training.py server/tests/test_gpt2_run_no_native.py server/tests/test_gpt2_run_ownership.py server/tests/test_gpt2_checkpoint.py server/tests/test_gpt2_segments.py server/tests/test_gpt2_comparison.py server/tests/test_gpt2_prepare_jobs.py -q -o addopts='' -p no:cacheprovider -W error::pytest.PytestUnhandledThreadExceptionWarning
```

Reproduce optional gate:

```sh
PYTHONPATH=server /Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python -m pytest examples/standard_tools/tests/test_gpt2_attempt_cleanup.py examples/standard_tools/tests/test_gpt2_product_supervision.py examples/standard_tools/tests/test_gpt2_product_admission.py -q -o addopts='' -p no:cacheprovider -W error::pytest.PytestUnhandledThreadExceptionWarning
```

Earlier broader runs exposed test fidelity gaps, now corrected: the admitted receipt stand-in lacked its real `records`; training and comparison share a stand-in constructor which must require storage only in train mode; the optional interpreter lacks parent Pydantic, so the real parent-budget/native-sampler integration test belongs in the server interpreter while harmless optional lifecycle tests remain optional. A widened run before fixture correction recorded19 failures/19 teardown errors from that reused constructor. The corrected joined gate passes. Source-sensitive preparation tests also correctly refused the changed but not-yet-rehashed private source; the candidate now includes the complete38-member manifest. Logs are retained, not erased.


## Independent-review fix1

Original package remains frozen unchanged. Incremental patch SHA256 **465da30b41d1f29471870ab7a2426a1d94dac3c8b45915d6794ff19da7bc1cd8**. Full patch **6988dbde42c272e602d2b316202b7081572b4a1bbd9bfe4b95072525da72ded9**. Source revision **26b9b4359ddecb28d0591ba005d49ca443927e917642b4788db8a5d3f963f45a** retains the same38-member union. Readonly root full-patch apply-check passed.

Independent probes in `/private/tmp/test_attempt_storage_review.py` were both reproduced RED before modification. The native checkpoint writer legitimately links a temporary name to its target before unlinking the temporary; refusing st_nlink2 during sampling could abort valid saves. Accounting now counts every regular-file directory entry, including each hardlink name, conservatively against both applicable byte totals. This grants no read/content/publication authority. All single-link requirements in checkpoint validation/publication and all deletion identity checks remain unchanged. The original unsafe-entry test is narrowed to symlink/FIFO refusal; the independent link-window regression is retained in the component tests.

The second probe used an actual TrainingWorker with two paths under a different data root. Matching operation/run directory names alone were insufficient. Constructor now requires the operation root equal lease.worker.data_dir and the run root equal lease.worker.store.root/run_id/gpt2. Both bindings are rechecked on every accounting check; two added root-rebinding cases were independently RED then GREEN. Test stand-ins now provide their real fixture data/store paths. No scheduler admission or lease ownership rule was broadened.

Final exact fix1 source: **211 parent joined tests passed in19.22s**, including both original independent probes, with thread warnings treated as errors. Optional/source-lock/cleanup gate: **85 passed,1 existing skip in3.51s**. Parent reproduction uses the command above plus `/private/tmp/test_attempt_storage_review.py`. No guarded/model jobs and no physical host-pressure work. Only the accounting module, its tests, publication fixture path metadata and one corresponding source hash differ incrementally; staged cleanup/supervisor/publication production logic is unchanged from the original frozen component.
