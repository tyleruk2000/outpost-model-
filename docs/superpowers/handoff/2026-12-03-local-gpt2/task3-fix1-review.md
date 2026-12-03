# Independent scoped rereview: GPT-2 Task 3 fix1

**Spec and quality verdict: approved for integration as the supervised authored-fixture Task 3 proof and product seam.** The single P2 is resolved. No actionable adjacent regression found. This does not enable generic GPT-2 admission or app readiness.

## Finding disposition

**Pre-allocation memory threshold on restore — resolved.** `examples/standard_tools/gpt2_tuning/supervision.py:339` now applies the unchanged 8 GiB available-memory threshold to both `open` and `restore` immediately before dispatch. The distinct below-4-GiB running-pressure threshold remains unchanged. The minimal condition change introduces no alternate allocation path or cap relaxation.

Independent rerun of the original lightweight real-child probe now refuses both commands at 6 GiB. The new four-case regression also checks actual stdin writes: neither command is written at 6 GiB, both are written at exactly 8 GiB, and refusal reaps the owned child. This addresses the interval between initial admission and model allocation rather than relying on the constructor's earlier check.

## Independent checks

- Ran parent-only supervisor/publication suite using the existing server interpreter, no bytecode/cache: **30 passed, 2 skipped in 1.22 s**. The two skipped real-guard cases were deliberately not rerun by this reviewer; their new frozen run is reported as part of the implementer's 32-pass guarded invocation.
- Verified full patch SHA-256 `b3c7c478786918e909d46c6290dc435f727fbf76e5786fe1ca54533904e5853c` and incremental patch SHA-256 `d53eaee90fc60e2e4fc7564fc91e515a844c4ae2221e53a02d6551fefee508f2`.
- Verified all **20** source hashes, before/after continuity against the original package, and all **68** actual evidence hashes. Inputs/recipe/checkpoint, structural policy, runtime policy/caps and other production code remain unchanged.
- Recomputed combined source revision **47302001e46e21b1ed816e0f6c4954f47b33fdf202919a95f07d9447b399fc81**. Every new quartet/relocation supervisor and launch receipt carries this revision and the unchanged policy. Every saved profile's actual SHA-256 matches its launch and supervisor profile identity.
- Checked all five new supervisor receipts: confirmed zero exits, no stop reason, wall times and sampled RSS below frozen caps. Full/resumed/zero/final/relocation wall times are 9.643/8.987/7.529/7.453/7.412 seconds; sampled RSS is 2,396,831,744/2,490,122,240/1,986,117,632/1,951,809,536/1,933,066,240 bytes.
- Independently parsed actual new published safetensors bytes without model imports: **98/98 named tensors and complete metadata exact at steps 2 and 3**. Next update records are exact after excluding only operation timing. Independently reconstructed first AdamW coordinate error remains 6.729537916499995e-10.
- Rehashed all five original fixture files and lengths; all match unchanged before/after evidence. New relocation receipt records the original absent during reopen, restored afterwards and unchanged bytes. Its actual comparison matches the final comparison exactly apart from operation timing.
- Confirmed old v2 evidence still names old revision `32052be675ccc9daafc1dc8d8f33b908f9e73465b75e32d98f9a0260994df829`. New evidence was produced rather than relabelling old execution. The earlier combined-source-lock concern is satisfied.

Verification script: `/private/tmp/gpt2-task3-fix1-review-checks.py`. No heavy model/guard rerun, full suite, downloads, owner data, subagents or root edits were used in this rereview.

## Strengths and remaining issues

The correction is one production condition plus targeted tests and honest source/evidence rebinding. Exact continuation and original-source preservation remain supported by independently checked actual bytes. Critical: none. Important: none outstanding. Minor: none requiring changes.

## Declined to judge

- Generic user-source admission, broader tokeniser graphs and arbitrary pretrained GPT-2 quality: outside the exact authored-v3 proof.
- App registry, permissions/privacy, queue/Stop/Continue, reset/delete, browser acceptance and deployment: subsequent product work.
- Other hardware/OS/runtime/guard combinations: remain unavailable outside the frozen policy.
- Arbitrary hostile same-user trusted-file edits and platform power-loss durability: outside the disclosed owned-storage/process-interruption contract; uncertain recovery still refuses.
- Exact instantaneous RSS/write peaks: evidence remains sampled observations plus separately checked byte allowances, not allocator quotas.
- Fresh heavy model or real guard execution by this reviewer: explicitly excluded; verified new frozen execution artifacts instead.

## Integration boundary

Integrate only the exact reviewed fix1 package and retain its source/evidence identity. This accepts the supervised full-size randomly authored GPT-2 prerequisite under the one tested guard/runtime/host, including exact continuation and owned-copy reopening. Keep default 64 MiB/16M admission unchanged and the authored proof policy `available=false`. Broader user-source eligibility and the combined own-model product ticket remain open until the separately planned app work is accepted.
