# Fault-runner fix1 — replay refusal and exact request custody

Private candidate: `/private/tmp/gpt2-task9-fault-runner-fix1/tree`.
Scope remains the two proof-only fault-runner/test files. No changes to the reviewed acceptance.py dependency, production execution source, policy or lock. No app, model or actual fault job ran; root native lane untouched.

Frozen identities:

- Full patch `5faec97d7ce7ef41ff5fe93c0f7f817c89687932efcf39c243f7ab86b5aa5a99`.
- Incremental patch `68b824aaecd3f637f998c4c27933b4a02ca76b8d3ed46e056e3ae2596de2f0fc`.
- Runner `0b1f71d024148be9aef596bd32f95ec4475349418705bd03a30bf68e49d09587`.
- Tests `6a626356896c71b90cb39449892825c7745767d331c9dfd9c7a10e507bb15501`.
- `hashes.json` records all before/after hashes. New-file full patch apply-check passed.

## Concrete review findings addressed

Independent reviewer reproduced both replay gaps at `/private/tmp/test_gpt2_fault_runner_review.py`: original20 tests passed,2 new probes failed. Original `corrupt_case` could enter again after unresolved `corrupt-intent`, risking recapture of the corrupted inode as the supposed original. Original `finish_case` could mint another Continue UUID after unresolved finish. The changed-base refusal POST also lacked a durable full request before dispatch.

Corrections:

1. `require_fresh_stage` checks historical stage admissions/outcomes and stage-specific intents. Main checks it **before server startup**, then records one fresh stage admission token. Every stage helper repeats the guard and accepts only that exact current admission, with no prior refusal/finish or prior stage request/fault intent. Existing legacy generic Continue events plus historical finish admission/refusal remain fail-closed.
2. Any existing corruption intent/creation/request/outcome/restoration refuses another corruption pass before even reading the current run/base. The exact archive remains the only recovery candidate; no automatic recapture or reconciliation was introduced.
3. Resource and finish use separate durable `resource-continue-intent` and `finish-continue-intent` records. `Workspace.continue_run` itself refuses an existing same-stage request before minting another UUID. Resource's completed request no longer has to be confused with finish's request.
4. Corruption refusal records `corrupt-continue-intent` with the complete run ID and exact request (lineage, consent and operation UUID) before HTTP POST. Exceptional dispatch still leaves that request durable, and future stage admission refuses replay.
5. Genuine deadline/resource records distinguish measured elapsed/failure/prefix/launch observations from causal attribution. Cause is explicitly inference from the frozen code path unless an actual diagnostic confirms it; the runner does not assert that a raw timeout/resource traceback necessarily exists.

## Actual verification

Four focused regressions were observed RED against the original candidate (`red.log`): unresolved finish, unresolved corruption, CLI refusal before server start, and missing corruption request journal. All four now pass.

Two additional checks verify one current admission token permits its first attempt while any existing request refuses, and that the stage-specific Continue request is durable before HTTP dispatch and cannot be minted twice.

Final focused suite: **26 passed in0.10s** (`final-tests.log`). This is helper/stage-boundary unit evidence only, with no server/model/fault execution.

```sh
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest \
/private/tmp/gpt2-task9-fault-runner-fix1/tree/examples/standard_tools/tests/test_gpt2_product_acceptance_faults.py -q -n 0
```

All original scope limits remain in `/private/tmp/gpt2-task9-fault-runner-package/REPORT.md`: actual fault choreography, native receipts/resources/numerics, queue-case extensions and browser acceptance remain unexecuted/outstanding. Physical memory pressure is not claimed. No activation receipt or acceptance success is generated. Independent scoped re-review is required before root integrates or schedules these stages.
