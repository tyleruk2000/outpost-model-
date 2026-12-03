# GPT-2 product Task 1 — scoped fix1 re-review

Reviewed the single accepted P2 parser-compatibility correction in the private candidate. Incremental patch SHA-256 `a54d65a13a9a609afcf76694be0c80088b98c710dad72c3ca1c9f45e9aa1767c`; full patch `a4d5598420752e1fb1b7f446f4bd31e294a09b8d5cfe460862b5321a987b9271`. No root/candidate source edits, integration, downloads, owner inputs or heavy model work.

## Finding disposition and strengths

**Previous P2 resolved.** New product-only `_decode_header` strictly decodes UTF-8, rejects a BOM, passes text rather than bytes to the existing JSON decoder, and iteratively validates all keys/string values as Unicode scalars. It therefore removes Python byte-encoding autodetection and lone-surrogate acceptance while retaining duplicate-key/nonfinite checks. The validation remains behind the existing bounded header limit and performs no tensor loading.

Ten new tests compare rejection/acceptance with the pinned safetensors loader on tiny containers. Eight malformed cases cover BOM, UTF-16/32 variants and surrogate keys/values; two positive cases retain raw/escaped non-ASCII metadata and valid supplementary scalar pairs with exact source-byte preservation. Structural validation runs under tensor/model-loading sentinels. The source lock reflects the new product code; proof helpers and policy/DTO/TS contracts remain unchanged.

## Issues

Critical: none.

Important: none remaining in this scoped review.

Minor: none raised.

## Independent evidence

- Focused parser/source-lock regressions: **11 passed, 47 deselected in 2.80 seconds**, installed optional interpreter, no bytecode/cache, private temporary output.
- Reopened both original preserved raw repro bundles from the first review: lone-surrogate metadata now refuses with `Tensor header requires valid Unicode scalar strings`; BOM now refuses with `Tensor header must be UTF-8 without BOM`.
- Verified both patch hashes, all eight candidate file hashes and all eleven unchanged proof/train files against accepted root.
- Implementer reports 109 optional tests, 56 contract tests and strict TypeScript compilation passing. I did not duplicate unaffected full suites during this scoped correction.

## Declined to judge

- Source authorisation/scan consent/rechecks, actual guarded load/finite preflight and worker execution-source locking: remain Task 2/later as root ruled.
- Additional inherited numerical config settings beyond the listed standard124m shape/config fields: root explicitly retained them subject to actual finite preflight; this fix does not change that contract.
- Trusted activation, complete lifecycle/publication/recovery, product resource acceptance and UI delivery: later tasks, not implemented by a header decoder.

## Assessment and integration boundary

**Approved for Task 1 integration when root schedules it.** The only previous actionable finding is fixed with appropriately scoped tests and unchanged accepted proof dependencies. Keep the candidate private until separate root integration; approval of this correction neither activates the product nor completes its later acceptance gates.
