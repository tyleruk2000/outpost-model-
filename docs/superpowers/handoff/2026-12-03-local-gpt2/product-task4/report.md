# Task 4 parent production wiring — frozen candidate

Candidate `/private/tmp/gpt2-product-task4-integration`; identical before tree `/private/tmp/gpt2-product-task4-integration-baseline`. No root edits, commits, optional model jobs, owner data, downloads, network calls, product activation or retention feature activation. Pending independent review.

## Baseline and patch

The baseline is root `ed17877baf42db8ca104009c1cf1f749fa51e14f`, accepted Task2 fix1 full patch (`3ca3c00875698e15e46d402d01c54d3410f9ca3d77a22ce184dc3a879c23e4a9`), accepted product Task3 fix1 full patch (`4650b0b5941384650528b59d3ee39bc03c338d340487f6e85f49625f2736549c`), and the current root's four accepted scheduler files: worker.py, auxiliary.py, reset_data.py, test_training_auxiliary.py. All four baseline bytes were checked equal to root on freeze. The worker includes the latest docstrings and check_can_delete's `_starting` guard with `status != 'queued'`; the baseline reset uses worker.work_status()[2]. Task4 does not alter worker.py or auxiliary.py.

Eight-file `full.patch` SHA256: `8dfbff221775969b6e20d411b102b03d15bd8a4268c10adb7776c91ef28606c6`. `git apply --check` passed against the identical baseline. `hashes.json` records every changed before/after hash and preserved proof/policy/authority hashes. `files/` holds exact replacements. Patch is incremental to this baseline, not a replacement for prerequisite patches.

## Behaviour

`gpt2_services.open_services(data_dir, worker, bus, *, host=None)` passively binds AssetService and JobService. The production executor receives the concrete worker's verifier; its policy identity comes from the installed bounded product policy. Optional `MODELLAB_GPT2_APPROVAL_FILE` is trusted operator configuration, validated by the existing executor. Missing approval keeps readiness unavailable. No model imports or dispatch occur during factory/catalogue GET. `MODELLAB_GPT2_SOURCES_FILE` is captured at construction; its bounded contents are reread for every permission check. Only a currently configured ID is authorised. Permission revision includes configuration identity and source ID; removal/private changes revoke held authority. No source path is opened for permission or catalogue access, and disappearance of an original folder does not revoke an already-owned copy while its configuration remains authorised. Existing private acknowledgement remains mandatory before source bytes.

Exact keyword-only lease factory passes `operation_id`, `kind`, `check_stop` to `worker.auxiliary_job`. The shared conservative predecessor guard runs before every product kind. Recovery consumes that same guard; unresolved ownership leaves passive access working and further work refused. The existing scheduler supplies scan/reset ownership separately from its heavy slot, verifies exact held identity, retains registered workers before construction, and releases only after confirmed teardown. No competing queue or cleanup predicate was introduced.

JobService accepts a thread starter. Production uses existing `retention_host.start_thread(thread, host=host)`; explicit `gpt2-` names participate in reset checks. A launch-registration exception marks a never-started thread failed without leaving an unjoinable owner. A thread that actually started retains its existing custody. No parked retention feature is enabled.

App registration adds exactly the reviewed sources/scan/admit/job/status/stop routes under existing Host/Origin/access/reset middleware. Route success and bounded validation/source errors retain existing no-store headers. TaskBoard reads active JobInfo metadata only: generic title, job ID, kind/state, no source names, paths, private payloads or native imports. Counts include product ownership.

Shutdown calls jobs.close before assets.close and before worker.shutdown. If job close refuses, asset handles stay held; the app's existing ordered error collection still attempts the other owners and surfaces failure. Reset includes only gpt2-work, gpt2-assets and gpt2-preparations alongside the existing allowlist; checks product active work plus scheduler busy before deletion and at the last barrier; closes services only once deletion starts; rebinds the pair and TaskBoard after success. An abort before deletion retains the original usable services. A failure after deletion starts leaves the app's existing reset-failed fence.

## TDD and checks

Logs under `logs/` preserve actual outputs, including mistakes/interruption rather than replacing them:

- Initial six service/app/reset cases RED (missing composition/router/state), then six GREEN.
- Recovery's first draft had an invalid extra AdmissionRequest field; corrected before calling it reproduction. Corrected RED showed the shared guard's LabError escaping recovery. Catching that bounded refusal now leaves services readable and work unavailable.
- Thread-registration refusal RED showed `cannot join thread before it is started`; the minimal failed-start custody update made it GREEN.
- Expected source-lock member-set RED named the five absent dependencies. GREEN after explicit source-lock refresh.
- Final combined bounded parent gate: **271 passed, 1 deselected in 16.64 s**, warnings-as-errors (`gpt2-task4-parent-final.log`). This includes all Task2 asset/job/custody/activation/routes/contracts, Task3 preparation, predecessor GPT2 guard/all-kind barriers, accepted auxiliary scheduler, reset, and metadata TaskBoard tests. The single deselected test is `test_a_running_run_and_a_queued_one_are_listed`, because root owns the current training/full-gate lane.
- Two extra final lifecycle/last-reset-barrier checks were then added; the complete new services file is **23 passed in 1.42 s**, warnings-as-errors (`gpt2-task4-services-final.log`). These new tests required no production edits. They assert ordered shutdown attempts and retained asset handles on failed custody, plus a real scan reservation appearing at reset's last barrier.
- Optional exact source-lock test: **1 passed, 57 deselected in 2.16 s**, no model allocation or native product command.
- Existing teaching-docstrings check: **1 passed in 0.19 s**.
- Earlier overly broad selection was interrupted after **59 passed in 12.43 s** when noticed it included the real TaskBoard training case. It had not reached that file (the preceding five files alone contained 71 cases, later 72 after one addition). No real training case ran; the narrowed set subsequently completed **72 passed in 12.84 s** with fixture/child/owner teardown. Both logs retained.

Combined command from candidate:

```
PYTHONPATH=server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_services.py server/tests/test_gpt2_assets.py server/tests/test_gpt2_jobs.py server/tests/test_gpt2_custody.py server/tests/test_gpt2_activation_rechecks.py server/tests/test_gpt2_routes.py server/tests/test_gpt2_contracts.py server/tests/test_gpt2_preparation.py server/tests/test_gpt2_ownership.py server/tests/test_training_auxiliary.py server/tests/test_reset_data.py server/tests/test_tasks.py -k 'not a_running_run_and_a_queued_one_are_listed' -q -W error::pytest.PytestUnhandledThreadExceptionWarning -o addopts='' -p no:cacheprovider
```

No full server/web gate claimed; root is running the shared gate. No fresh native proof claimed.

## Source identity and integration limits

Source identity changes honestly from accepted Task2 `5d9f8e185451728f26fcb6d535921750f0541c68e8b873bc314dd914c47c2a99` to `4f74ff037ad572a463c9519015a864b42271251b44845205493a92b2ba584262`. Only gpt2_jobs' existing entry changes; five new entries cover gpt2_services, accepted parent/optional preparation, and concrete scheduler auxiliary/worker authority. All other existing entries, immutable product policy, DTOs and proof namespace bytes remain unchanged.

Per root's explicit ruling the source lock names execution components, not whole-app integrity. App/reset/tasks wiring is separately reviewed and release-commit-bound. Task5's author owns optional worker/protocol/supervision changes; none changed here. The joined source will require another source-lock amendment and fresh actual native proof after review/freeze. The previous tiny probe cannot be relabelled as this source, actual scheduler acceptance or product activation.

Conservative guard behaviour is deliberate: a failed/interrupted nonqueued native admission with no child receipt still blocks subsequent work/reset even when the immediate failure was missing approval. No fake terminal receipt, silent reconciliation or exclusion of the current record is introduced. Test `test_missing_approval_admission_never_launches_native` proves no Popen and verifies the subsequent refusal. Queued checked no-child work remains allowed by the accepted guard.

Actual guarded prepare/compare/run lifecycle remains Task5/6, and approval/full production acceptance remains later work. No extra public DTO or route promises those operations here. Deferred minors: none identified by author; independent review still required.
