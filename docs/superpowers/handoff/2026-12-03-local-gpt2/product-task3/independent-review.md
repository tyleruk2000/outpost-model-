# Independent Task 3 review

Reviewed frozen candidate `/private/tmp/gpt2-product-task3/tree`, patch SHA256 `a4f5afb6b6cc3874bf2cd295220630f95f1ed6fdb5a4f6a0bc7ccf2e65a349f5` (independently confirmed), against the local GPT-2 product plan Task 3 and approved own-model design. No candidate/root edits, owner data, model allocations, training, downloads or external calls.

Verdict: one fix required before accepting this component.

## P2 — Bound reads themselves, not only the preceding file size

`server/modellab/fine_tuning/gpt2_preparation.py:125`, `:384`, `:401` use `stream.read()` without a byte count after checking a captured size. `CompletedFile.open()` verifies the descriptor before yielding and after returning; it does not cap reads. A file growing after the pre-read check can therefore allocate beyond the 4 MiB metadata / 64 KiB marker / 128 MiB preparation bounds in the parent process. It is eventually refused, but only after allocation (and, at line 125, JSON decoding). This violates the component's strict allocation bound under the replacement/growth threat already handled elsewhere.

A bounded disposable probe (`/private/tmp/gpt2-task3-review-probe.py`) appends 128 whitespace bytes between opening and reading an otherwise genuine dataset metadata file. With the metadata cap set to the original fixture size, the call requests `read(-1)` and reads 1,533 bytes against an admitted/capped 1,405 bytes before raising `UnsafeFile`. No large allocation was necessary to demonstrate the issue.

Fix all three reads with explicit limit-plus-one reads (or a shared bounded helper), reject excess before JSON decoding, and retain the physical identity checks. Add deterministic growth tests for these parent JSON paths. The same fix should not weaken current privacy checks or permit opening prepared text before dataset/asset authority.

## Verification and scope

- Parent preparation + contracts: independently rerun, **87 passed in 3.19 s**.
- Optional tokenizer-only preparation: independently rerun, **11 passed in 7.19 s**.
- Inspected complete-document Unicode coordinates, canonical 90/10 reconstruction, source/index/path consistency, independent split hashes, explicit legacy refusal, strip/dedup/seed42 split, overlapping windows, EOS and unshifted labels, actual/pretoken bounds, privacy inheritance/rechecks, revision-bound asset authority and numerical base digest distinction, exclusive publication marker and current-source reopening.
- No further blocking finding in those reviewed paths. Worker result semantic provenance relies on the documented source-locked, owned-worker trust boundary; the parent is not independently re-tokenising.
- The 128 MiB preparation file allowance is not permission to send that payload in an existing small guarded control frame. Task 4 must use bounded checked launch/result files and wait for confirmed teardown before publication. Task 2 real authority integration and Task 6 journalling/recovery/custody remain explicitly outstanding integration work, not missing Task 3 features.

This review does not claim whole-product acceptance or execution of native/model jobs.
