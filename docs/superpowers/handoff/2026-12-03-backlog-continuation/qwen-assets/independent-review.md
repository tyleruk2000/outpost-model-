# Independent Task 1 review

Candidate: `task-1.patch`, SHA-256 `48657f36d9f8f8e767c53e5436ba15bf827fe17d5b4777f754b2a5c2d51ea0a1`.
Reviewed source: `/private/tmp/modellab-qwen-assets/tree/`. Root checkout read-only.

## Strengths

- Fixed strict route DTOs prevent request-supplied source paths or download URLs; setup retains unavailable runtime/device capabilities.
- Admission streams and checks the original and separately staged bytes, uses checked single-link handles, checks directory identity, and publishes exclusively with a durable receipt. Existing damaged publication is not silently overwritten.
- Real DownloadService fixture integration verifies the actual transfer manager and publication path, while avoiding network traffic. Busy ownership remains held across synchronous cancellation and background copy.
- The callback seam clearly separates assets/preparation persistence from later native runtime admission.

## Issues

### Critical

None found.

### Important

1. **[P2] Removed download history permanently prevents a new explicit attempt.** `server/modellab/tuning/chat_assets.py:300` (`_saved_download_group`, called at line 326).
   After a group has been cancelled, Downloads legitimately allows its records to be removed. The persisted group still names those records, and the list comprehension raises `LabError(download_not_found)` before reaching the cancelled-group fallback. Every subsequent explicit Download action encounters the same stale group; restarting does not repair it. Reproduced by starting without a scheduler, closing the lesson (cancels the group), removing one cancelled record through `DownloadService.remove`, and requesting Download on a fresh lesson service. It raises 404 instead of creating a new group. Handle specifically missing records as an obsolete saved group, then safely create a fresh fixed-manifest group on this explicit action; retain strict refusal for records whose identity disagrees, and define cancellation/retention of any remaining old members. Add a regression using real DownloadService removal.

2. **[P2] Downloaded-file verification bypasses the frozen verification deadline.** `server/modellab/tuning/chat_assets.py:366-367`; related pre-preparation verification at line 276.
   Only `verify_local_bundle` constructs the `STAGE_LIMITS['verify_seconds']` deadline. The download completion path hashes, copies and rehashes with `self._check`, which checks shutdown cancellation only. Consequently this potentially multi-gigabyte operation can continue beyond the declared 600-second verification cap, keep `busy()` held, and still publish ready assets. The preliminary file verification in `prepare` has the same omission, before the runtime callback can enforce its own native deadline. Reproduced with actual DownloadService plus fixture transport and a zero-second verification budget: the download path successfully publishes ready assets despite the expired budget. Use a shared bounded verification/copy check for all verification entry points, beginning after the transfers finish (ordinary paused/resumable network waiting need not consume this local-stage budget). Keep native preparation supervision as the separate Task 2 seam. Add expired-budget tests asserting no ready publication and released ownership.

### Minor

None raised.

## Evidence

- Independently ran the candidate asset and unchanged contract tests through the existing prepared Python environment with candidate source on PYTHONPATH: **62 passed in 2.65 s**. No installation/network or full suite.
- Verified the patch digest and SHA-256 of all four delivered files against `deliverable-hashes.json`; the candidate contract file exactly matches root's frozen contract.
- Independently rehashed all nine already-published real files against `pilot-receipt.json`: **1,519,207,673 bytes**, all lengths and hashes match. No additional copy/download/model execution.
- Isolated regression reproductions: `/private/tmp/modellab-qwen-assets/test_independent_review.py`. Both tests fail as described (**2 failed in 0.95 s**). They operate only on disposable fixture folders, use real DownloadService, and replace its transport with local fixture bytes where necessary.
- Read the complete asset module, manifest identity validation, route module, delivered tests, and relevant checked-file/DownloadService implementations. The review did not change the root checkout, branch or index.

## Declined to judge

- App router registration, access middleware and reset collection/idle wiring: explicitly root-owned later integration, absent from this patch; not accepted as already working.
- Native child-open receipt enforcement, guard/resource supervision, actual tokenizer computation and CPU/MPS availability: explicitly Task 2 responsibilities; callback remains unavailable by default and this patch makes no executable capability claim.
- Run queue, checkpoint/Continue and result readers: later tasks, absent from Task 1.
- Real outbound downloading and remote service behaviour: prohibited during this review; existing DownloadService integration exercised with local fixture transport only.
- Full repository gates, UI/browser behaviour, live owner setup and release readiness: prohibited/outside this isolated review; targeted tests and real local byte checks only.

## Assessment

**Ready to integrate: No — with fixes.** The immutable asset-copy boundary and passive capability reporting are well supported, but the normal Downloads removal/retry workflow gets stuck and verification limits are not enforced consistently across entry points. Fix and rerun these regressions before building on this candidate.
