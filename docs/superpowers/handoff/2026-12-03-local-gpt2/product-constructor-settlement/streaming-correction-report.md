# Preserve streaming proof capture — frozen narrow correction

Candidate `/private/tmp/gpt2-constructor-streaming-fix/tree`; baseline sibling `baseline` is the accepted constructor source `c3c35f41421beead6227e9b47376b74c407f1ce024879899da366f05bd249567`. Captured root-before hashes verify the two production files match root's applied, uncommitted component. No root edits or model jobs.

Patch `912d65d6458bf446d177d9c313556a3293cf9dd30c9560216786e75a471cf5c4`: three files (guard, new tests, source manifest). New canonical source `d868648d8d683ce2f5d8dbc9a2395a22fa806fb40a91bbd1326f110f2dbd631f`; unchanged39 members/policy, only guard hash updated. Exact before/after hashes and file copies adjacent.

## Diagnosis

The constructor integration eagerly materialised `_entries`. The existing mutation test resumes its generator immediately after yielding no-native-owner.json. Previously the consumer had pinned that receipt before the generator resumed; eager enumeration moved the mutation before descriptor capture. The existing descriptor pin still rejected changes after capture, but the earlier streaming capture boundary was lost. This was independently reproduced with the **unchanged original test RED** (`red-original.log`). Six analogous claim/binding/terminal mutations in job/run operations were also RED (`red-streaming.log`, six failed/eleven passed).

## Minimal correction

Both operation types again stream `_entries` exactly once. Each claim/no-native proof is pinned at encounter and remains held through the complete operation. Child metadata is collected within the existing per-file and aggregate byte/entry limits; only the claimed-versus-legacy decision is deferred until the complete walk. This permits claim records to appear before or after child directories without eager enumeration. Legacy children still require true child_exit_confirmed and an integer return_code; missing, malformed or boolean-return receipts refuse. The original Qwen receipt path shares the same unchanged predicate. Full claimed-owner/child coverage and zero-ever contradictions remain mandatory. No weakened original assertion or test hook change.

## Verification

**267 passed in2.25s** across new streaming tests, all no-native tests (including original full-gate failure), constructor custody, GPT-2 and Qwen ownership guards, run guards/no-native and docs (`green-joined.log`). New tests explicitly cover both claim/child entry orders for job/run, mutation immediately after yield and separately after `_read_json` returns, missing/malformed legacy child evidence, and shared aggregate byte/entry limits. The original root failing test file is unchanged. A mechanical replacement error in the first local implementation was corrected before the green run; it is not counted as RED evidence.

Final actual checked_sources normal-entry test: **1 passed in2.65s** (`source-green.log`). No full suite rerun or model job. Parent's preceding broad result remains1failed/4765passed/21skipped; this package addresses that exact failure but does not relabel the previous full gate green.

```
PYTHONPATH=/private/tmp/gpt2-constructor-streaming-fix/tree/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest server/tests/test_gpt2_guard_streaming.py server/tests/test_gpt2_no_native.py server/tests/test_gpt2_constructor_custody.py server/tests/test_gpt2_ownership.py server/tests/test_gpt2_run_guard.py server/tests/test_gpt2_run_no_native.py server/tests/test_chat_ownership.py server/tests/test_docs.py -q -n 0 -o addopts='' -p no:cacheprovider
```

Independent review, root integration and fresh source-bound actual proof remain outstanding. All old proof workspaces stay unchanged.
