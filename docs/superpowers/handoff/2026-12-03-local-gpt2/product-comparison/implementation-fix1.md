# Task7 parent comparison fix1 — actual scheduler composition

Private baseline: root commit edbd415939d0a35b85cf6b4f52bc99c77be34e16, archived without root edits. Candidate /private/tmp/gpt2-product-task7-parent-fix1/tree. Only provider and its tests are delivered; root auxiliary/custody/jobs sources are dependencies, not modified.

The reviewer reproduced a real integration blocker: AuxiliaryLease has no kind attribute. The first test fixture invented one, so it did not exercise the production scheduler interface. This fix removes that assumption rather than changing the scheduler to accommodate it.

## Correction

Comparison authority now requires the supplied production verifier to accept the exact lease, an actual PendingCustody instance attached to that lease, matching request/lease/custody operation_id, custody.kind == compare, and custody.matches_lease(lease) is True. These checks repeat throughout input reads, both observations and the final publication callback. No boolean property or fabricated lease class grants authority.

All comparison execution tests now issue actual TrainingWorker.pending_job_custody and enter actual worker.auxiliary_job. They use worker.verifies_auxiliary_lease, actual constructor registration/ever-owner accounting, and actual confirmation/release/pending-finish teardown. They explicitly assert the real lease has no kind property. Only numerical runtime/worker responses remain substituted; child processes are real harmless Python children. The native model runtime is not exercised.

New regressions reject actual heavy leases with a wrong-kind ticket, no ticket, another operation ID, and a foreign TrainingWorker's genuine ticket/lease. The live-watchdog, private/cancel, both-arm, final-publication and changed-evidence cases also now run through real scheduler custody. Every fixture retires pending/auxiliary bookkeeping after confirmed child settlement.

Root still owns full JobService compare dispatch and CompareRequest queued-record guard wiring. The provider fixture enters the real auxiliary lease while existing predecessors are settled, then creates the output parent; it does not pretend the not-yet-joined CompareRequest job guard or asynchronous HTTP path has been accepted. Mandatory publish(result,recheck), source/privacy/activation semantics and the rest of the provider API are unchanged.

## Frozen files

- Provider before: 6f648c4912480ee188e605a8e17207bcfce236c07ad1dd3bec6483e5486267a5
- Provider after: a94cf903e333309279979456dc9194e700bb688a9751f6d7a347594c2c4a4028
- Tests after: 42df04b5939133c6ff0940b5734c98554e6f53ec4b1f7b0762e0d93c6069c3e4
- fix.patch against the initial frozen two-file candidate: afdf24b512895b158cc946382efdcb6c93ede3670ffe3f437f0a0a04ea2f47b9
- full.patch against edbd415: 2a7c46d6230595044f804f74c622d2602e53df474d75458fa658d9567ce5d516

Exact file copies and before/after hashes are included. git apply --check for full.patch against the archived baseline passed. dependency-hashes.json records actual scheduler/runtime/contract/publisher dependencies. source-lock-addition.json replaces the old provider proposal with its new source hash. Root must preserve its current complete manifest/allowlist union; no source lock, policy or immutable proof file is modified here. Execution-source changes still require fresh joined acceptance evidence.

## RED → GREEN

- real-lease-red.log: the previous frozen provider with a genuine pending ticket/auxiliary lease fails the sequential comparison test at its nonexistent lease.kind check. One failed, 26 deselected.
- real-lease-green.log: 89 comparison/auxiliary/custody/no-native tests passed after the correction and initial negative cases.
- final-joined.log: 306 passed in 30.93 seconds, including all 31 comparison tests and the accepted parent lifecycle/publication/queue/auxiliary/custody/guard/docstring checks.

Final command from candidate/server using root's existing .venv interpreter:

```
python -m pytest tests/test_gpt2_comparison.py tests/test_gpt2_run_routes.py tests/test_gpt2_training.py tests/test_gpt2_segments.py tests/test_gpt2_checkpoint.py tests/test_gpt2_run_ownership.py tests/test_gpt2_run_guard.py tests/test_gpt2_publication.py tests/test_chat_ownership.py tests/test_queue.py tests/test_training_auxiliary.py tests/test_gpt2_custody.py tests/test_gpt2_no_native.py tests/test_docs.py::test_every_public_function_and_class_in_the_teaching_code_has_a_docstring -q -n 0
```

No model jobs, full-size allocation, downloads, network, owner data or root edits. Independent fix1 re-review remains required. Full JobService/API integration and guarded acceptance remain root tasks.
