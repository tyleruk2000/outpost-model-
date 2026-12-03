# Independent review: GPT-2 Task 3 supervised proof

Reviewed the 12-file patch, actual private source, current Task 3 plan, approved structural-stage review, frozen-cap ruling in `docs/superpowers/handoff/2026-12-03-backlog-continuation/progress.md:333`, proof reports, browser examples and subsequent product plan. Root checkout remained read only. No model execution/training, acquisition, owner inputs, subagents or full suites were used in this review.

## Strengths

- Separate GPT-2 source/policy/fixture identity preserves the Qwen contract. The full-size selector is explicit and authored-v3-only; default 64 MiB/16M admission remains unchanged, and availability remains false.
- Parent custody retains open descriptors and bounded metadata, hashes/copies in chunks and does not import the model stack. Fixed child runtime is checked before model imports. Guard setup, inherited shared model slot, lifetime watchdog, deadlines, sampled RSS/pressure, bounded envelopes, ownership-checked termination and confirmed reap are retained.
- Full-size numerical evidence is substantive: actual original bytes remain intact; all 98 named saved tensors and complete checkpoint metadata match at steps 2 and 3; next update receipts match; matched zero/final comparison is separately reopened and source relocation is recorded. The random fixture and original authored dictionary are not misrepresented as pretrained quality.
- Held-directory exclusive publication protects previous destinations and records completion only after confirmed successful child exit. Incomplete/uncertain publication refuses recovery. Tests cover replacement, interruption, cancellation and lifecycle races. Reports distinguish checked allowances from sampled peaks and explicitly exclude power-loss guarantees.

## Issues

### Critical

None found.

### Important

1. **[P2] Apply the pre-allocation memory threshold to restore as well as open.** `examples/standard_tools/gpt2_tuning/supervision.py:339` checks `minimum_parent_available_bytes_before_open` only when `command == 'open'`. A `restore` command also constructs the full GPT-2 model via `restore_recipe`/`open_recipe`, but currently only receives the lower 4 GiB pressure check. If available memory falls from at least 8 GiB at worker admission to 6 GiB during preparation or an idle interval, restore proceeds even though an equivalent fresh open refuses. This bypasses the frozen model-opening headroom policy for continuation and comparison jobs. The constructor's earlier check does not protect the later allocation.

   **Independent reproduction:** used the existing lightweight `idle_worker` process fixture and patched only the parent available-memory reading to 6 GiB. `command('open', {})` refused with `insufficient parent available memory before model open`; `command('restore', {})` reached the child and returned `{}`. No model was allocated. Reproduction is retained in `/private/tmp/gpt2-task3-review-checks.py`.

   **Fix:** check both `open` and `restore` immediately before dispatch. Add a regression that simulates the drop after admission and proves neither command is written to the child below the 8 GiB threshold, while the separate below-4-GiB running-pressure policy remains unchanged. Do not raise caps.

### Minor

No separate actionable finding. The disclosed trailing blank line is not a correctness concern.

## Independent verification

- Verified patch SHA-256 `80503aa9377799edc58eed238dc9bbe50acbf05414d558cf0647dc6bad0a5456`, all **20** supplied source hashes (12 new plus unchanged reviewed files), all **63** evidence hashes and source revision `32052be675ccc9daafc1dc8d8f33b908f9e73465b75e32d98f9a0260994df829`.
- Rehashed all five original authored-v3 bundle files and checked exact lengths against before/after evidence; all match. Prior inputs/recipe/checkpoint and structural sources remain exact.
- Independently parsed the actual published safetensors containers using bounded raw file bytes, without importing a model. At both steps 2 and 3, compared every named tensor's dtype/shape and payload bytes plus complete metadata: **98/98 exact** each time. Compared actual full/resumed next-update records excluding only operation timing: exact. Independently reconstructed the first AdamW coordinate: absolute error **6.729537916499995e-10**.
- Inspected the actual five supervisor receipts: full, resumed, zero comparison, final comparison and source-moved comparison all show confirmed zero exits, no stop reason, the frozen source revision and observations below caps. Sampled RSS spans 1,937,113,088 to 2,556,116,992 bytes; recorded wall times span 7.340 to 9.642 seconds. These are sampled/observed values, not instantaneous hard ceilings.
- Ran parent-only tests with the installed server interpreter: **26 passed, 2 skipped in 1.22 s**. The skipped tests require explicit real guard execution; their existing frozen results were reviewed but not rerun.
- Ran the accepted structural/default-refusal suite with the explicit existing fixture and installed optional interpreter, offline/no-bytecode/no-cache: **14 passed in 3.03 s**. This does not open/train a full model.
- Read matched comparison evidence: same 63 targets, exact preparation and fixed prompt `[50256]`; losses 10.909350168137323 and 8.829932716157701; no generated text. These support measured random-fixture observations only.

## Recommendations

Resolve the one parent admission gap with lightweight regression tests. Preserve all existing evidence under its original source revision. A source change must receive a new hash/revision; do not relabel these actual jobs as having used revised source. The current lock is a single all-source manifest: changing `supervision.py` changes its entry in `runtime/gpt2_tuning/source-hashes.json` and the aggregate source revision checked by launch, child and proof receipts. It does not separately bind numerical code and supervision. Therefore an assertion of a complete quartet under the final revised source requires new exact-source quartet evidence (and a final-source relocation run if that remains part of the same claim). Existing runs remain valid historical evidence for the old revision, not final-source evidence. A narrower supervisor-only acceptance without another quartet would require an explicitly designed and reviewed split of those identity/evidence scopes, not an ad hoc relabelling. Root owns the decision and scheduling; no heavy rerun was performed by this reviewer.

## Declined to judge

- Generic user-source/full-size GPT-2 admission and broader real-world tokeniser graphs: the exact authored-fixture selector intentionally does not implement these.
- Product registry, dataset/privacy/consent integration, ordinary queue/Stop/Continue, reset/delete, UI and deployment: subsequent product plan, not this proof.
- Other hardware, operating systems, package versions or guard implementations: deliberately unavailable outside the frozen host/runtime contract.
- Pretrained usefulness, unseen pretraining provenance and generalisation: randomly authored weights/text cannot establish them; overlap remains unknown.
- Arbitrary hostile same-user edits to trusted code/runtime/operation journals and full ancestor-directory custody outside the designated owned output: beyond the disclosed fixed trusted-worker/owned-storage proof. Final-output replacement itself was reviewed and tested.
- Platform power-loss durability and reconstruction of uncertain operations: explicitly excluded; current recovery refuses uncertainty.
- Exact instantaneous RSS/temporary-write peaks: sampling and conservative checked byte allowances are distinct, correctly labelled here.
- New heavy model or guard runs: explicitly prohibited for this independent review; inspected frozen execution evidence instead.

## Spec and quality verdict / integration boundary

**With fixes; not yet approved for integration.** The measured exact-fixture execution, immutable custody, actual continuation and bounded publication evidence are strong, but restore bypasses the frozen pre-model-allocation memory threshold. Resolve that P2 without weakening limits, then obtain scoped rereview.

Even after that fix, acceptance is only the supervised authored-GPT2 prerequisite and frozen product seam. Keep default admission unchanged, authored policy `available=false`, broader model support unavailable, and the combined own-model product ticket open until the separately planned app work is accepted.
