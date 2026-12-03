# Managed Qwen job ownership guard

Candidate only; independent review and root integration remain required. Two new files, no pinned worker/supervisor edits, no app/reset/worker wiring and no root edits.

`assert_jobs_settled(data_dir)` passively checks `chat-tuning-jobs`. An absent root or empty root passes. Each `worker-*` or `probe-*` directory must have a plain, stable `supervisor.json` object with `child_exit_confirmed is True` and an actual integer return code (including nonzero). Boolean return codes, duplicated JSON keys, malformed/deep JSON, missing receipts, prelaunch debris and unconfirmed exits refuse with `LabError(409, chat_ownership_unresolved)`. The fixed `outside-sentinel` is accepted only as a checked plain file. Other root entries refuse.

Directory-relative no-follow opens and before/after descriptor/path identity checks cover the data root, jobs root, job directory and receipt. Nonblocking plain-file opens prevent FIFO reads. Receipt reads are limited to 4 MiB each, 16 MiB aggregate, and 4096 root entries. These are conservative inspection limits, not promises that unlimited historical jobs can be reset. Oversized histories refuse with the same unresolved diagnosis; no evidence is silently skipped. Job contents other than the terminal receipt are not recursively read; native output/cache content does not establish process exit, and reset's existing inventory/delete policy remains responsible for those files.

The caller must hold operation/launch exclusion and invoke this assertion again at the final deletion barrier. This check is neither a lifetime lock nor an atomic grant for future work. It does not inspect or signal processes, and never guesses that a missing process means the child ended. Prelaunch debris may permanently refuse pending a separate explicitly checked reconciliation mechanism; the hint says automatic recovery is not available. Terminal receipts are trusted output of the existing managed supervisor, under the repository's existing non-hostile-local-owner threat model.

## Verification

Initial RED: test collection failed because `modellab.tuning.chat_ownership` did not exist (red.log). First GREEN: 32 tests passed. Expanded adversarial verification: 37 tests passed in 1.77s (green.log). Tests cover worker/probe missing and nonterminal receipts, strict field types, successful and failed terminal exits, malformed and duplicate JSON, linked root/job/receipt/sentinel, unexpected entries, replaced receipt/root during reads, FIFO, per-file/aggregate/count bounds, deeply nested JSON, and unchanged saved bytes.

Command: `PYTHONPATH=/private/tmp/modellab-qwen-ownership/tree/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest -q --confcutdir=/private/tmp/modellab-qwen-ownership/tree/server/tests /private/tmp/modellab-qwen-ownership/tree/server/tests/test_chat_ownership.py`

Patch applies cleanly to root via `git apply --check`. Frozen patch/source hashes: hashes.json. No models, downloads, owner files, resets, live app requests or child processes were used. Root still needs actual reset refusal/preservation tests and shared scheduler integration tests; this component does not claim those are done.

## Narrow evaluator-prefix amendment

At root request, permit exact `base-*` and `tuned-*` evaluator job prefixes in addition to `worker-*` and `probe-*`, with identical terminal receipt requirements. Previous patch/report/hashes/test output preserved under round0. Prefix RED: 1 failed, 52 passed; GREEN: 53 passed. Only the prefix expression and corresponding success/unresolved parameter cases changed. No other implementation changes.
