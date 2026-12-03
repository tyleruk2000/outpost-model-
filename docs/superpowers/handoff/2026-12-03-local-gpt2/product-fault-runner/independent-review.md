# Task9 fault runner independent review

Status: changes required before actual fault execution. No app, model, guard or real fault stage was executed by this reviewer.

Frozen package `/private/tmp/gpt2-task9-fault-runner-package` verified: patch SHA256 `632d6af8cbfa305906fccb761fee0063d142dd206b29b6d4c854de033d5eeee7`; runner `84d56db4e10be42fa97886fed14960b25e8d4385260692ad367d43be060b4e3d`; tests `a769bfc6dac8556ebbda28d59dd8d299a2d9f60db9eb57a81259a16509d030c6`; unchanged acceptance dependency `13517da1502c11ad29a2dbc586ba010344bca443e37238a3e3f33d6d7b59c60c`.

## Findings

1. P2 — unresolved fault stages can be replayed. In `acceptance_faults.py:468-481`, `corrupt_case` ignores an existing `corrupt-intent` without an observed outcome and enters the stage again. A crash with swapped bytes must require exact recovery rather than recapturing them as the original. In `:502-505`, `finish_case` ignores an unresolved earlier finish Continue and calls `continue_run` again, minting a new operation. Main `:533` also opens the server before checking stage prerequisites. Require stage-specific refusal before startup and mutation, preserving already completed resource-stage Continue history. Independent probes `/private/tmp/test_gpt2_fault_runner_review.py` reproduce both gaps.
2. P2 — the changed-base Continue request is not durably recorded before transmission. At `:485-487`, a fresh UUID is created and POSTed; only `corrupt-observed` later records the request (`:497`). A crash or uncertain response loses the request identity promised by the runner contract. Append the exact stage-bound request before POST and refuse unresolved replay.

## Verification and scope

Independent focused command used the root server virtualenv with `pytest <candidate>/tests/test_gpt2_product_acceptance_faults.py /private/tmp/test_gpt2_fault_runner_review.py -q -o addopts='' -p no:cacheprovider`: **20 passed, 2 failed in 0.10s**. Both failures are the independent replay probes; supplied helper tests pass. Original log `/private/tmp/gpt2-fault-runner-independent.log`.

Read the full runner, stage choreography, held-descriptor mutation/restore, sparse pad identity cleanup, journal chaining, source/workspace binding, process sampler and shared-lock evidence. No other actionable finding identified in this pass. Existing tests establish helper behaviour only; actual deadline, sparse logical storage refusal, changed-base synchronous refusal, numerical equality and next-slot settlement remain pending root execution and evidence review.

Evidence wording: timeout/resource origin must be labelled an inference from elapsed budget, failure, retained prefix and implementation when no raw exception diagnostic is available. Do not claim or invent a traceback. Sparse logical accounting is not physical disk pressure; process absence and flock availability alone are not a direct watchdog-join observation. Queued cancellation/config replacement and real memory pressure remain outside this runner's actual evidence scope.

Author and root notified; scoped fix review pending. Root production freeze remains untouched.

## Fix1 scoped re-review — accepted helper component

Verified full patch `5faec97d7ce7ef41ff5fe93c0f7f817c89687932efcf39c243f7ab86b5aa5a99`, incremental `68b824aaecd3f637f998c4c27933b4a02ca76b8d3ed46e056e3ae2596de2f0fc`, runner `0b1f71d024148be9aef596bd32f95ec4475349418705bd03a30bf68e49d09587`, tests `6a626356896c71b90cb39449892825c7745767d331c9dfd9c7a10e507bb15501`. Acceptance dependency remains exactly the original hash above.

Both findings resolved: historical same-stage admissions/refusals and specific fault/request intents refuse before startup and helper action; only the exact fresh admission token permits the initial call. Resource and finish request histories are distinct, so the ordinary staged path is preserved. Changed-base Continue now appends the exact request before HTTP dispatch. Exceptional outcomes retain the durable request and cannot trigger automatic replay. Causal evidence wording now explicitly distinguishes inference from an actual diagnostic.

Independent rerun of all26 supplied cases plus the two original reviewer probes (only candidate import path changed in `/private/tmp/test_gpt2_fault_runner_fix1_review.py`) yielded **28 passed in0.11s**. Reviewed incremental source and regression tests; no remaining actionable finding in this scoped correction. This accepts the proof helper component, not an actual fault exercise or release acceptance. All real execution/evidence limitations above remain. No model/app/fault work or production changes by reviewer.
