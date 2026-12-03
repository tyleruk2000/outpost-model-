# Own Qwen Task1 concrete import custody correction

Candidate `/private/tmp/qwen-own-task1-custody-fix/tree`, copied from the frozen original Task1 tree. Original six-file package f405b0b05c88be75b671c3fcb677a53e4855712e9b0699c45bc2edbf100ba8bc remains unchanged. `fix.patch` changes only qwen_data.py and its test_qwen_examples_data.py. `full.patch` is the resulting six-new-file Task1 deliverable, excluding the independently accepted shared auxiliary seam. Exact before/after/patch/evidence hashes are in hashes.json. This author was the original finding's reviewer; a separate independent reviewer must accept this correction.

## Change

ExamplesService now requires the exact existing TrainingWorker and pins its worker instance/data root. Each operation refuses a rebound service or worker root and calls the existing canonical auxiliary.job with kind=import, so an instance-supplied structural factory cannot substitute for scheduler issuance. No shared auxiliary source or native heavy-lease verifier changes.

Before opening directories or registering I/O ownership, and at every scope check, require the exact AuxiliaryLease, same worker and operation, non-heavy reservation, no attached native pending custody, unchanged worker data root, and current registered/active ownership via the existing lease assertion. The same scope remains strongly registered before any directory open; the existing sticky-close and confirmed teardown lifetime remain intact. Factory kind is established by the canonical fixed import call because AuxiliaryLease itself does not persist kind. This adds no second scheduler, worker thread or optional import.

## Evidence

Added nine bounded cases: structural worker; structural, foreign, heavy, wrong-operation, stale and unissued leases; service and worker data-root rebinding. All use disposable roots and real workers/leases where applicable; the fake factory cases explicitly exercise rejected production integration substitutes. Existing 73 tests retain real upload/read, reset/shutdown and concurrent-heavy-progress coverage.

RED `red.log`: 6 failed, 3 passed, 26 deselected. The six missing checks failed by accepting publication; stale, unissued and wrong-operation checks already refused. An initial local test-edit command used the wrong relative working directory; it did not edit production and was corrected before the retained RED run. Tests preserve actual lease cleanup rather than suppressing shutdown failures.

GREEN `green.log`: 82 passed in 1.17s.

Command from candidate/server:

`/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest tests/test_qwen_examples_contract.py tests/test_qwen_examples_data.py tests/test_training_auxiliary.py -q -n 0`

No root edits, shared-source changes, app registration, native/model jobs, network, downloads or full gates. This correction does not make future custom preparation/training/comparison available. Task1 and this fix await independent acceptance; root owns integration.
