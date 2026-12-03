# Main sampler custody evidence fix1

Private candidate `/private/tmp/gpt2-acceptance-custody-evidence-fix1/tree`. Same two proof-only files; no app/worker/policy/source-lock changes and no native/model/app/global-lock jobs. Full scope remains in `/private/tmp/gpt2-acceptance-custody-evidence-package/REPORT.md`.

Frozen full patch against root c46f0b1: `973c51de7b0688bd765f90b73f701f27073f236026d530ca071a2a81e42a9f01`.
Incremental correction: `f215faeb9707f3cf3ded8874f30028254f0ea878e74d96060f49fe57ddb45974`.
Runner SHA256: `757c900868f746901c573bdf04738d1b2fbd931689bb8891e15aaa330befea3f`.
Root baseline, previous candidate and corrected file hashes are in `hashes.json`. Full patch apply-check passed against exact baseline files.

## Findings corrected

Independent probes `/private/tmp/test_gpt2_sampler_review.py` demonstrated two issues; equivalent focused regressions were observed RED in this private candidate (`red.log`,2 failed):

1. Nonzero reaped server exit now sets `_custody_unconfirmed` **before** writing the exit receipt or clearing the process reference, then raises. The original return code remains recorded. A subsequent start on that object refuses before Popen; exit7 is not mistaken for settled custody.
2. `Sampler.__exit__` now retains its cleanup exception separately. When a body/API exception is already active it returns false, preserving that original exception instead of replacing it. Without a body exception, sampler cleanup failure still raises. `execute` records the original `execution_error` and distinct underlying `sampler_cleanup_error`; later server-close refusal remains separate `custody_error`. A sampler cleanup error also prevents a successful custody receipt.

The test injects an OSError sampler-write failure while an actual API-path ValueError is active; `result.json` retains both exact bounded type/message records and acceptance_complete=false. The abnormal-exit test additionally verifies restart refusal and retained exit7 evidence.

Final bounded suite: **29 passed,1 skipped in1.21s** (`final-tests.log`). The skip is the existing opt-in real-app test. Checks use only harmless Python children, process-identity reads, disposable loopback fixtures and private temporary locks; all test children/threads/pipes settle. No real app/model or existing global native lock was used.

```sh
/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest \
/private/tmp/gpt2-acceptance-custody-evidence-fix1/tree/examples/standard_tools/tests/test_gpt2_product_acceptance.py -q -n 0
```

The original proof limits remain explicit: exact sampled PID/creation identities plus a current existing-flock probe do not establish unobserved short-lived processes or Python watchdog joins, and cannot retroactively improve round1 evidence. Scenarios and sampling intervals are unchanged. Independent scoped re-review is required before the next actual acceptance run.
