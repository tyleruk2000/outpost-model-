# Independent scoped rereview: GPT-2 Task 2 fix1

**Verdict: approved for Task 2 integration.** Both original P2 findings are resolved. No new actionable adjacent regression was found. This is approval of the optional-runtime proof, not full-size GPT-2 eligibility, Task 3 supervision or app readiness.

## Finding dispositions

1. **Validation before model allocation — resolved.** `examples/standard_tools/gpt2_tuning/checkpoint.py:149` now completes `_decode_container` before `open_recipe` at line 153. Lines 65–109 validate bounded manifest identity and controls, admitted input identities, complete names/shapes/dtypes/offsets, finite tensor contents, moments/counters and usable RNG state. Expected adapter dimensions derive from checked GPT-2 configuration, not model construction or checkpoint-declared shapes. Invalid-runtime reproduction now raises `ValueError: Checkpoint identity or cursor differs` without reaching the forbidden-construction sentinel. Twelve focused malformed-state cases cover the same boundary.

2. **Global thread-policy leak — resolved.** `examples/standard_tools/gpt2_tuning/recipe.py:22` now scopes one-thread CPU/FP32 execution and restores caller dtype and thread count in `finally`. Construction, update, comparison, save and restore use the scope; the old unscoped mutation is removed. The original probe preserves caller count 2 after successful open and refused restore. Tests also verify actual one-thread forward execution and restoration after construction/update/comparison/restore exceptions, with caller float64 and CPU RNG checks. Nested restore/construction scopes retain the outer policy correctly.

## Independent verification and adjacent checks

- Reran the full focused checkpoint module from the private candidate with the already installed optional interpreter, offline flags, no bytecode and no pytest cache: **45 passed in 16.91 seconds**. Includes fresh-process nonzero-dropout exact restart, complete saved-state equality and next update, matched comparisons, strict malformed state, exclusive/interrupted publication and both fix regressions.
- Reran `/private/tmp/gpt2-review-probes.py`: original construction-boundary and thread-policy reproductions now pass.
- Ran `/private/tmp/gpt2-fix1-adjacent-probe.py`: independently authored a two-layer GPT-2 fixture to exercise the new derived adapter schema beyond the one-layer test fixture. Four adapter parameters saved/restored correctly, and the next actual update receipt matched exactly. Caller two-thread and float64 defaults survived construction, update, save and restore.
- Independently verified all five candidate SHA-256 hashes and continuity from original `after` to fix1 `before`. Task 1 source/tests remain unchanged.
- Independently compared original and fix1 receipts: first actual update, both matched held-out/prompt comparisons, exact-restart flags and original-source hashes are unchanged.
- Reviewed incremental changes and current implementation. Safetensors checkpoint tensor decoding remains after bounded schema validation and before full model construction; this is the intended distinction. No general object deserialisation or new acquisition was added.

## Strengths

The fix is confined to the two reported boundaries. Deriving the fixed LoRA schema removes expensive model construction from refusal paths. Scoped thread ownership now applies to real operations as well as construction, while retaining the earlier CPU RNG isolation and numerical restart evidence. Original source evidence and the explicit tiny-fixture limitations remain intact.

## Issues

Critical: none. Important: none outstanding. Minor: none requiring changes.

## Declined to judge

- Full-size GPT-2 CPU/RSS/time eligibility, cancellation/timeout and native process guard: Task 3 prerequisites; still unmeasured/unmet by this proof.
- App admission, queue/Stop/Continue, privacy/reset/delete ownership, browser acceptance and deployment: subsequent product work.
- Concurrent in-process recipes: explicitly excluded by the single-operation worker contract; scoped process globals do not confer concurrency safety.
- Accelerator RNG/parity and other runtime/platform reproducibility: outside the same-runtime CPU proof.
- Hostile same-user directory mutation during final publication and power-loss recovery: subsequent owned-storage/supervisor policy, unchanged by these fixes.
- Approved Task 1 compatibility/size policy: retained as a prerequisite; not reclassified as general/full-size GPT-2 support.

No root checkout changes, downloads, package installation, live-owner inputs/services, subagents, full server/web suite or actual Qwen runs were used in this rereview. Root should record dispositions of the declined boundaries and keep product acceptance open.
