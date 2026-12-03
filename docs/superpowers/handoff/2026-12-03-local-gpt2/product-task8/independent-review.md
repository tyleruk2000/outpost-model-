# Independent Task 8 component review

Reviewer: /root/gpt2_ui_review, 2026-12-03. Frozen candidate: /private/tmp/gpt2-product-task8. Patch SHA256 verified as 8a1705c1dd601231a6b24cefb96564ecb0e89bfec1a301237bad8ede2ceb4827. All ten owned source hashes match hashes.json. Root source and frozen candidate source were not edited. Added probes and preview live only under /private/tmp/gpt2-ui-independent.

Verdict: two P2 findings require fixes and re-review. This is a component review, not real API acceptance. Route registration, lifecycle/preparation/comparison integration and full disposable API browser flow remain outstanding.

## Findings

1. **[P2] Base Continue eligibility on committed state rather than progress.** `web/src/features/fineTuning/Gpt2FineTuningResult.tsx:101` requires `run.step < run.total_steps`. A failed/stopped/interrupted child may reach progress 3/goal 3 while only steps 0..2 committed. The component correctly reads and displays “Last committed step: 2. 1 updates remain towards the original goal.” but hides Continue. Root confirmed committed state is authoritative and parent lifecycle is not allowed to rely on progress always equalling a commit. Use committed evidence or an explicit continuation capability; preserve completed-status refusal and the separate no-step-0 recovery boundary. Independent probe `src/features/fineTuning/Gpt2ReviewProbe.test.tsx` fails because the Continue button is absent in exactly this state.

2. **[P2] Retire operation IDs after confirmed terminal jobs.** `web/src/features/fineTuning/Gpt2FineTuning.tsx:77-85` throws for failed/cancelled/interrupted jobs before clearing `operation.current`. Identical explicit retries therefore submit the same ID. The real scan/admit queue (`server/modellab/fine_tuning/gpt2_jobs.py:102-107`) returns the already recorded terminal job for that ID, so retrying cannot perform fresh work. The comparison path has the same structure in `Gpt2FineTuningResult.tsx:82-85`. Preserve IDs for unknown outcomes/transport retries, but retire them once a matching terminal failure or cancellation is confirmed. Independent added test “uses a fresh operation after a confirmed terminal failure” fails, demonstrating the same UUID on both explicit scan attempts. Existing transport-retry test remains green and should stay so after repair.

Both findings were sent directly to the author /root/qwen_queue_review.

## Independent checks

- Frozen supplied scoped suite: 4 files / 41 tests pass (GPT2 operations, saved results, wrapper and NativeFineTuning).
- `pnpm typecheck`: pass.
- `pnpm build`: pass (wrapper deliberately remains unregistered, so this is not live-route acceptance).
- Additional committed-progress probe: 1 test fails as described above.
- Additional terminal-job retry probe: 1 fails / existing 8 operation tests pass.
- Read actual source/diff, frozen generated DTOs and Task 8 requirements. Private acknowledgements are action-specific; source/dataset changes remount operation state, active requests have synchronous duplicate guards and abort/stale-result checks; selector/page actions perform metadata reads only. Exact saved read and comparison requests use specified lineage/publication revisions. Teaching distinguishes stored labels from next-position targets, real EOS from ignored padding, whole-document split from catalogue split, fresh optimiser from Continue, and measured loss from writing quality. Native change is pending-scope copy, covered by the native regression tests.

## Rendered fixture checks (not API acceptance)

Browser plugin not available; used installed Playwright Chromium against a private fixture preview on http://127.0.0.1:5198/task8-preview.html?origin=local. Initial sandbox rejected local listen and Chromium launch; authorised escalated retries succeeded. Listener stopped after checks. No model work, downloads or owner data were accessed.

Independently reran the provided fixture browser script in the private review copy. Source and dataset selection generated zero POSTs; meaningful content rendered; zero page errors; 1440 and 390 widths in light/dark had document scroll widths exactly matching their viewports. Focused scan button and keyboard-scrollable comparison region were verified (364px region / 624px content, ArrowRight produced scrollLeft=40). Visually inspected the 390 dark screenshot: text remains legible and tables are contained. Evidence JSON: /private/tmp/gpt2-review-browser-evidence.json. Screenshots: /private/tmp/gpt2-review-{1440,390}-{light,dark}.png. These are mocked component evidence only, not full application layout or actual source admission/training proof. The harness does not separately assert page title or gather console warnings.

Remaining mandatory boundary: reviewed backend integration and route registration, real disposable source/data scan → admit → prepare → Start → Stop → Continue → server restart → compare; full-page keyboard/access/focus and four viewport/theme checks against actual API responses. No claim of full Task 8 acceptance or product release.

## Fix 1 same-reviewer follow-up — 2026-12-03

Reviewed fixed candidate /private/tmp/gpt2-product-task8-fix1 and the four-file incremental diff. Verified all recorded owned hashes plus full patch SHA256 866ec8126ae784a8ff79363a65aa43fede903fa0e16ee76639bd590536a4d362 and incremental SHA256 4d93bc153294d9eca7011105c3d033a6a3b12926c6825c149562f6b25a6a328b.

Both P2 findings are resolved. Continue now requires explicit checked saved metadata, step0, a last committed step below the original goal, and a recoverable status; progress is no longer eligibility evidence. Empty saved metadata cannot invent a restore source. Known terminal jobs retire their operation IDs only when kind and operation ID match; unknown transport outcomes preserve IDs. Independent privacy acknowledgement remains required after the read.

Independent verification: updated supplied scoped suite 54/54 pass; typecheck and production build pass. The separate recovery probe and terminal retry probe pass against the fixed production components, alongside the original eight operation tests (10/10). The terminal probe now echoes the actual submitted operation ID to model a matching server receipt; an initial follow-up harness edit used the wrong callback argument signature, was corrected, and was not treated as a product finding. Reviewed new negative-boundary and comparison retry tests. No new actionable findings in this narrow fix.

Verdict: accepted at component scope after fix1. No new browser evidence was needed for the small conditional/operation-ID corrections; original mocked layout evidence remains limited as described above. Full Task8/product acceptance still requires actual backend integration, registration, real disposable API-backed browser flow and its keyboard/theme/layout checks. No source-root changes or native/model work occurred during review.
