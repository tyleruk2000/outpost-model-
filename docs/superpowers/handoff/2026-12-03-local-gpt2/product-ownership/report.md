# GPT-2 extension of the accepted shared ownership guard

Private candidate, **unreviewed**. Baseline `ee74d6ecd2c947ea9f90052d5afc48f690afa4d7`, isolated source snapshot `/private/tmp/gpt2-product-ownership`. Only `server/modellab/tuning/chat_ownership.py` and new `server/tests/test_gpt2_ownership.py` are delivered. No worker/app/reset edits, root changes, model work or owner data writes.

The existing sole `assert_jobs_settled(data_dir)` entry now checks both Qwen's existing jobs root and GPT-2's nested `gpt2-work/<operation UUID>/gpt2-worker-<32hex>/supervisor.json` layout. Its existing callers therefore inherit the added prior-child check; no competing process scan, lifetime lease or recovery rule is introduced. Existing `chat_ownership_unresolved` status409 and hint are retained; the message now refers to managed model jobs rather than chat alone.

GPT-2 operation metadata must pass the accepted strict JobInfo and matching ScanRequest/AdmissionRequest DTOs, exact operation/source identity and boolean privacy checks. Job metadata is capped at64KiB. Native receipt cap remains4MiB; aggregate16MiB inspection bytes and4096 enumerated entries apply across both roots and all operation levels. Metadata temporary/sentinel siblings are accepted only under exact generated names as bounded plain files. Native output/cache descendants are deliberately not recursively inspected: they do not establish child exit. All native directories require true child_exit_confirmed and an actual integer return code, including nonzero.

Confirmed with Task2 owner: child names/layout and existing supervisor receipt fields remain unchanged in its custody fix. Its job snapshot remains `{info, request, source_id, effective_private}`; unknown cleanup is recorded interrupted with cleanup_unconfirmed while thread/lease remain retained.

Root ruling incorporated: a checked scan-only record never creates a native child, and a checked queued/no-child admit record precedes running status and scheduler-owned native launch. Those may pass without native receipts. Any actual child still requires terminal evidence regardless of metadata state. No-child running/interrupted/failed/cancelled admit conservatively refuses because no affirmative no-child teardown receipt exists. There is no broad exclude-current parameter. This depends on Task2 preserving its queued→lease→running→native-launch ordering; its author has been asked to retain that invariant test. Future prepare/compare job kinds are currently refused until their owners supply the reviewed operation schema/layout.

Descriptor no-follow opens and before/after checks protect data/work/operation/native directories and metadata/receipts. The operation's job.json descriptor stays anchored until every nested child has been inspected; an in-place mutation after initial decoding refuses. Caller-held operation/launch exclusion remains required, as in the accepted guard. This is conservative prior-child evidence, not an atomic lifetime grant or automatic orphan reconciliation.

## TDD and verification

Initial new tests against unchanged guard: **42 failed,10 passed**, expected because the prior implementation ignored gpt2-work (`red.log`). First implementation: **105 passed**, new+original guard tests (`green.log`). An added late operation-metadata mutation probe exposed one remaining race: **1 failed,60 passed** (`races-red.log`). Keeping the operation record anchored through nested inspection fixed it.

Final focused command with private PYTHONPATH, existing server interpreter, no pytest cache and no xdist:

`pytest tests/test_gpt2_ownership.py tests/test_chat_ownership.py tests/test_chat_tuning_registration.py -q -n 0 -p no:cacheprovider`

Result: **138 passed in1.45s** (`focused.log`). Covers existing Qwen guard/app/reset regression tests; nested terminal/nonterminal/absent receipts; strict return code; scan/queued exceptions; unknown metadata and duplicate/deep JSON; links/FIFO; bounded files/aggregate/cross-root budgets; replaced roots and receipts; changed operation metadata; and the existing all-kind pre-restore/launch seams using the real extended guard. No optional model runtime is imported.

The new actual harmless prior-child test creates a disposable ordinary Python child waiting on stdin. While its receipt is missing, the real guard refuses and preserves job metadata. The test explicitly lets its own child finish, confirms exit0, writes that truthful terminal fixture receipt, and the guard then passes. The original Qwen fresh-app child/reset test also passed. Every test child is reaped in finally. No model child or native guard proof ran; full gates remain root-owned.

Frozen patch/source hashes and copies are in `hashes.json` and `files/`. Independent review is required before root integration. Root's Task4 scheduler lease remains separate and must consume this guard rather than reinterpret absent processes or delete lock files.
