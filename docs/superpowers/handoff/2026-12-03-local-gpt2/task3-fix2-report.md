# GPT-2 Task 3 fix round 2/5 — isolated test process only

Addresses the integration-only failure in `/private/tmp/modellab-gpt2-supervised-root.log`: the combined gate collected inputs/checkpoint tests, which legitimately imported torch into pytest's parent process before the worker import-isolation test ran. The root RED result was **111 passed, 2 skipped, 1 failed**, with the failure solely at `assert 'torch' not in sys.modules` in that shared pytest process.

The test now launches a fresh `sys.executable -I -c` subprocess with only the private standard-tools source path added explicitly. Inside that isolated child it imports the worker and asserts no torch import, checks the accepted frozen runtime and asserts no torch import again, then injects a mismatched torch version, requires the runtime ValueError and again asserts no torch import. A mismatch unexpectedly accepted is an explicit failure. The subprocess has a 30-second timeout and its nonzero exit/stderr fail the test. The no-model-import requirement was preserved and strengthened at the correct process boundary, not deleted.

Only `examples/standard_tools/tests/test_gpt2_tuning_supervised.py` changed. Before SHA-256: `d537427357a4fb6c3b0f31ac915ce87d68365cf126743681e1725c6c37d938d3`; after: `9e6f430bb4a9353a91bd877473b106410709e18d4b55cf67a56c72e81665151f`. The before hash matches the reviewed fix1 candidate exactly.

Incremental patch: `/private/tmp/gpt2-task3-fix2-test.patch`, SHA-256 `7803ce8c81655d26a6e25ff5d41b0a8027fe2a72a22db665a1f168429320f90a`.
Hashes: `/private/tmp/gpt2-task3-fix2-hashes.json`.
Combined test output: `/private/tmp/gpt2-task3-fix2-combined.log`.
Patch passes `git apply --check --whitespace=error` against the exact before-test file.

Exact scoped combined gate: **112 passed, 2 skipped in 12.66 seconds**. The two real-guard tests remain intentionally skipped without an explicit authored-fixture environment, matching the root integration command's scope.

Command:
`PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false /Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python -m pytest /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_gpt2_tuning_supervised.py /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_gpt2_tuning_inputs.py /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_gpt2_tuning_checkpoint.py -q -p no:cacheprovider`

Every production source hash still matches the frozen source lock, whose aggregate revision remains `47302001e46e21b1ed816e0f6c4954f47b33fdf202919a95f07d9447b399fc81`. Neither production source nor source-lock JSON was changed. Existing exact-source numerical evidence remains valid; no native quartet or full-size model job was rerun. Original packages/evidence remain preserved. No root edits, full suite, downloads or policy changes. Ready for same-reviewer test-only scoped acceptance.
