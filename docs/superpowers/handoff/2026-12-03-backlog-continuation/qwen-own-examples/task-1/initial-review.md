# Own Qwen Task1 independent review

Verdict: changes required for one P2 integration-boundary finding. Scope is the six-file Task1 package only, not app registration, native preparation/training, custom source proof or release.

Reviewed frozen patch `f405b0b05c88be75b671c3fcb677a53e4855712e9b0699c45bc2edbf100ba8bc` in `/private/tmp/qwen-own-task1/tree`. Independently verified all six deliverable hashes against package/hashes.json and all 20 preserved fixed-Qwen hashes. The separately reviewed auxiliary import seam is a dependency, not part of this patch.

## P2: require concrete scheduler ownership before opening import/read storage

`server/modellab/fine_tuning/qwen_data.py:297` accepts arbitrary `worker` objects; `operation` trusts whatever context manager `worker.auxiliary_job` returns. The later `_Scope` exact-type check establishes only that a local wrapper was constructed, not that the worker issued a real active shared lease. The factory therefore does not enforce the report's actual TrainingWorker/non-heavy reset/shutdown ownership contract.

Confirmed reproduction: `/private/tmp/test_qwen_task1_review.py`, with output `/private/tmp/qwen-task1-review-probe.log`. A fake worker with only data_dir and auxiliary_job yields a SimpleNamespace containing operation_id and no-op assert_active/register_owner/confirm_teardown. Calling the production `ExamplesService(fake).import_bytes(...)` successfully publishes the owned manifest and rows, without a shared worker reservation or retained owner. The test expecting refusal fails. This is a trusted-integration/default-deny defect, not a claim that a browser can supply Python objects.

Require the actual existing TrainingWorker and its concrete issued, active, non-heavy lease, bound to the same worker/data root/operation, before any directory/file opens. Keep the existing real lease and reset/shutdown implementation; do not introduce another scheduler or make a structural callback count as custody. Cover fake worker/lease refusal, wrong worker/root/operation refusal, and continued success through the existing real-worker tests. Any separate structural test seam should be explicit and should not weaken the production entry point.

## Verification and scope

Independent command in candidate/server:

`/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest tests/test_qwen_examples_contract.py tests/test_qwen_examples_data.py tests/test_training_auxiliary.py -q -n 0`

Result: 73 passed in 1.09s. Independent custody probe: 1 failed as expected, demonstrating the finding.

Read the approved plan's Task1 and global constraints, the complete three new Python modules, supplied tests and generated contract machinery, and the reused held-directory/shared-lease mechanisms. The parser preserves source bytes/order, enforces split/family/exact-prompt checks and separates the 256-record import ceiling from the 12-training-row recipe bound. Private raw/canonical reads require current confirmation and pinned permission evidence; revocation invalidates held access. Streaming body/header limits and no-store route handling are present. Exclusive staged publication/idempotency, descriptor identity checks and sticky unconfirmed-close ownership are covered with real workers in the supplied suite. No additional confirmed substantive findings from this review.

No root edits, application/native/model jobs, global native-flock probes, downloads, or broad gates were performed. Acceptance of the remaining component awaits the narrow custody correction and same-reviewer verification. Actual custom native/API/browser acceptance remains future work.
