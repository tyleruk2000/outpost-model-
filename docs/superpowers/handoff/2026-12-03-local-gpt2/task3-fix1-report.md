# GPT-2 Task 3 fix round 1/5

Addresses the single P2 in `/private/tmp/gpt2-task3-supervised-review.md`. Private tree only; no root edits, default admission change, cap changes, downloads, owner inputs or full suite. Original patch/source/evidence manifests and actual v1/v2 jobs remain unchanged.

## Reproduction and minimal fix

A parameterised lightweight real-child test simulates available memory after admission. At 6 GiB the running-pressure check remains satisfied, open refuses before command bytes are written, but restore originally reached the child. RED: **1 failed, 3 passed**, `/private/tmp/gpt2-task3-fix1-red.log`; the sole failure is `[6-restore]`.

The one-line production fix applies `minimum_parent_available_bytes_before_open` immediately before dispatch to both `open` and `restore`. At 6 GiB, both refuse with no stdin write and the owned child is reaped. At exactly 8 GiB, both dispatch and close successfully. The independent below-4-GiB running-pressure policy is untouched. The regression observes actual child stdin writes, not just an error message.

Parent suite after fix: **30 passed, 2 skipped in 1.30 seconds**, `/private/tmp/gpt2-task3-fix1-parent-green.log`. The two skipped real-guard cases are run in the explicit guarded invocation before the numerical reruns.

## New source identity and proof

Only the supervisor's condition changes executable behaviour. The combined all-source manifest changes honestly to `47302001e46e21b1ed816e0f6c4954f47b33fdf202919a95f07d9447b399fc81`. The original final-source evidence remains bound to `32052be675ccc9daafc1dc8d8f33b908f9e73465b75e32d98f9a0260994df829`; it is not relabelled.

Root reserved one sequential lane for guarded tests, the final-source quartet and explicit original-directory relocation. The same frozen runtime/fixture, caps, recipe, seed/rate, authored text and comparisons are used. No cap is raised if a run refuses. Fresh results are under `/private/tmp/gpt2-supervised-proof-fix1/`. Scripts: `/private/tmp/gpt2-supervised-run-fix1.py`, `/private/tmp/gpt2-supervised-relocation-fix1.py`; the unchanged independent checkpoint verifier is `/private/tmp/gpt2-supervised-compare.py`.

Same-reviewer scoped rereview is required. This remains an exact authored-fixture supervised prerequisite with `available=false`; generic user-source admission, app/product behaviour and pretrained quality remain unestablished.

## Final exact-source results

Explicit guarded suite: **32 passed in 3.13 seconds**, `/private/tmp/gpt2-task3-fix1-guard-green.log`.

All five jobs completed with confirmed exit zero and no stop reason; watchdogs joined and inherited heavy slot released. Full / resumed / zero comparison / final comparison / relocated-source comparison wall seconds: **9.643 / 8.987 / 7.529 / 7.453 / 7.412**. Corresponding sampled peak RSS bytes: **2,396,831,744 / 2,490,122,240 / 1,986,117,632 / 1,951,809,536 / 1,933,066,240**. No cap was changed.

`independent-parity.json` verifies all **98 named tensors plus complete manifests bitwise/exact at steps 2 and 3**; subsequent update records remain exact after excluding only timings. Actual AdamW reconstruction error remains 6.729537916499995e-10. Matched held-out targets/prompt/observations are unchanged from the original measured values, not invented improvements. Original source bytes are unchanged; original path was absent during the final owned-copy reopen and restored in finally.

All new actual results, profiles, receipts, checkpoints and comparisons are under `/private/tmp/gpt2-supervised-proof-fix1/`. Original evidence/report/patch/hash files remain preserved. The revised handoff and browser-example source revision refer to these new runs only. The same reviewer should rereview the narrow change and fresh identity evidence; no full-suite or product-readiness claim is made.

## Frozen rereview package

- Incremental patch after original Task 3: `/private/tmp/gpt2-task3-fix1.patch`, SHA-256 `d53eaee90fc60e2e4fc7564fc91e515a844c4ae2221e53a02d6551fefee508f2`.
- Full replacement patch: `/private/tmp/gpt2-task3-fix1-full.patch`, SHA-256 `b3c7c478786918e909d46c6290dc435f727fbf76e5786fe1ca54533904e5853c`.
- Before/after source hashes: `/private/tmp/gpt2-task3-source-hashes-fix1.json`.
- 68 actual evidence hashes: `/private/tmp/gpt2-task3-evidence-hashes-fix1.json`.

Five changed paths: the one-line supervisor fix, source-hash lock, four-case test, updated measured handoff and updated browser-example source revision. All other original Task 3 files and every previously reviewed Task 1/2/structural source are unchanged. Incremental patch passes `git apply --check --whitespace=error` against the original candidate; full patch passes `git apply --check`. The original disclosed trailing EOF blank line is unchanged.

Focused command: `MODELLAB_AUTHORED_GPT2=/private/tmp/gpt2-fullsize-authored-v3 PYTHONDONTWRITEBYTECODE=1 /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_gpt2_tuning_supervised.py -q -p no:cacheprovider` → **32 passed**. No full suite.

New quartet command: installed server interpreter `/private/tmp/gpt2-supervised-run-fix1.py`; relocation: same interpreter `/private/tmp/gpt2-supervised-relocation-fix1.py`; independent checkpoint verification: installed optional interpreter `/private/tmp/gpt2-supervised-compare.py /private/tmp/gpt2-supervised-proof-fix1`. All completed successfully under the reserved lane and unchanged caps.
