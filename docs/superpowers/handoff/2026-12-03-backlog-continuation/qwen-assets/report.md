# Task 1 — frozen asset admission implementation

Implemented privately; independent review and root integration remain required. No root source, owner data, Outpost, live service, branch, commit, environment or network was changed. No new model download or native model execution occurred. Deliverable is `task-1.patch`; `deliverable-hashes.json` records absent before-state and SHA-256 after-state for the four owned new files. Private checkout copied the integrated final Task 0 contracts, unchanged.

## Implemented

- Immutable pinned manifest preserves nine exact upstream filenames, per-file lengths/content digests and upstream Git/LFS identities, model, revision, source and Apache-2.0 licence. Import checks its canonical identity and total against frozen Task 0.
- Explicit local admission accepts only the server operator's `MODELLAB_QWEN3_SOURCE`. Sources and destination roots are anchored component-by-component; checked single-link handles reject symlinks, hardlinks, special files, replacement and partial/mixed content. No arbitrary browser paths or URLs.
- Stream verification of original bytes, independent owned copy, streamed staged rehash, file fsync and read-only file modes, durable receipt and exclusive digest-directory publication. Existing valid publication is reused only after content re-verification; damaged publication is refused, never overwritten. Interrupted staging never counts as ready. Every source volume is inspected; destination requires the frozen 3,678,046,706-byte budget. Sources remain unchanged.
- Passive setup reads receipt and file metadata only, never model bytes/download/runtime. Verified assets do not imply executable capability: training tools and both devices remain unavailable. The later runtime owner must supply reviewed current-session execution admission separately.
- Explicit acknowledged download uses nine fixed revision URLs through the existing DownloadService, preserving its configured per-file cap. Public group/job/transfer IDs are persisted; Downloads detail remains authoritative. A background owner waits for checked CompletedFile handles, holds claims until publication, and uses the same verifier/copier. Partial queue failure cancels unfinished owned transfers; completed ones remain intact. Reopening does not join or start work; a fresh explicit action can rejoin the exact persisted transfer group. Paused/attention transfers retain normal Downloads resume/retry semantics.
- Synchronous local/preparation work and asynchronous download publication share one nonblocking service lock. Shutdown requests cancellation; busy stays true until the actual owner unwinds. Worker names use `chat-tuning-assets-`. No process is launched here.
- Trusted typed preparation hook accepts an AssetReceipt plus cancellation check, returns frozen Preparation. Four ordered training rows and exact fixture/base/tokeniser/template bindings are required, no omitted/held-back inbox. The preparation revision is `contract.digest(validated_preparation.model_dump(mode='json') without preparation_revision)`, including schema defaults. Writes are bounded, durable and revision named; readers revalidate the full payload/hash. Callback is unavailable by default and never supplied from a request/environment. Runtime must enforce its own reviewed guard and stage deadline; this service does not claim native guard enforcement.

## Public routes / root-owned integration

Register `chat_assets_routes.router` directly; it already uses `/api/chat-tuning` prefix:

- GET `/setup` → Setup
- POST `/assets/use-local` with LocalAssetRequest `{}` → AssetStatus
- POST `/assets/download` with DownloadRequest `{acknowledge:true}` → DownloadStarted
- POST `/prepare` with PrepareRequest `{asset_revision}` → Preparation

Set `app.state.chat_assets = ChatAssetService(data_dir, downloads=existing_download_service, prepare_authored=reviewed_runtime_callback_or_None)` once during app lifetime. Existing request Host/Origin/access/reset middleware applies. Call `close()` on shutdown before closing downloads. Add `chat-tuning-assets` to reset COLLECTIONS (contains published assets, preparations, download-group record and `.stage-*` transient paths); add `chat-tuning-assets-` to WRITER_PREFIXES; reset idle checks must reject `state.chat_assets.busy()` before deletion. Hold the existing reset request gate across these routes and background handoff. Do not discard a service or reset while it remains busy after a bounded close. No app/reset files are in the patch.

## Shared private runtime seam

`AssetReceipt(asset_revision: str, files: Mapping[str, CompletedFile], receipt_file: CompletedFile)` is server-private. `receipt.recheck(check_stop)` checks the receipt identity and every current entry/descriptor. `read_receipt(data_dir)` is metadata-only; `verify_local_bundle(source, data_dir, check_stop)` hashes bytes. Heavy consumers must keep the checked receipt through admission and perform actual child-open identity checks: retain/serialize each CompletedFile identity and verify before/after child read; do not turn its path into an unchecked path-only load. The receipt is not a native execution-admission receipt.

`ChatAssetService(..., prepare_authored: Callable[[AssetReceipt, Callable[[],None]], Preparation] | None)` owns the preparation route. Callback must run only train input in the guarded optional runtime, recheck/open admitted handles and honour cancellation/deadlines. Task 2 owns native computation and runtime admission, Task 3 consumes `read_preparation(data_dir, revision)` / receipt on queue admission. Native startup/install/download never happens automatically here. Tools setup command remains the existing explicit standard-tools provision workflow; no unlocked prepare-tools HTTP action was added.

## Evidence

`final-focused.log`: **62 passed in 0.88 s** (21 asset tests plus 41 unchanged contract tests). Tests exercise actual filesystem publication, identity replacement, symlink/hardlink/partial/cancel/space refusal, bounded strict public requests, authentic preparation hash checking, busy ownership, completed-transfer cleanup, exact-group restart and real DownloadService verification/publication with only its network transport replaced by local fixture bytes. No real network was used. Initial RED and subsequent fixes are retained in `red*.log`; intermediate green attempts retain corrections to frozen DTO assignment and existing DownloadService detail shape. A cancellation cleanup race was reproduced as failing before repair.

`real-verification.json`: the existing `/private/tmp/modellab-qwen3-pilot-fix.S4yWua/model` was copied into isolated `real-data/chat-tuning-assets/<revision>`, all nine files streamed and rechecked against the independently accepted pilot receipt. **1,519,207,673 bytes**, upstream revision **c1899de289a04d12100db370d81485cdf75e47ca**, asset revision **78c18f2779924e2f9427fd085d00022d91d7865a660777f35a047de7069cfd8f**, Apache-2.0. Admission plus independent final per-file hash comparison took **4.050 s** on this machine. The receipt records every file hash/length/identity and passive unavailable execution capabilities. This is file identity evidence, not model load/training or guard evidence.

Full gates were not run, as directed. No independent review or app-level auth/reset wiring review has yet occurred. Runtime callback implementation, actual child identity enforcement, runtime/device admission, application registration and reset integration remain owned by Tasks 2/3/root. No product capability is claimed for them here.

## Review fix 1 — both Important findings addressed

Original package preserved in `round0/`; `fix1.patch` is incremental against it, and `task-1.patch` is the complete replacement patch. `deliverable-hashes.json` supplies both round-0 and final file hashes plus both patch hashes. Root source remains untouched.

1. Removed download history: specifically `download_not_found` marks a saved group obsolete. The explicit action still inspects every remaining record and verifies its exact fixed source URL, expected length and digest before any new work or cancellation. A mismatched remaining record refuses the entire action even if another record disappeared. For a valid obsolete group, unfinished remaining members are cancelled; completed files and all extant history are retained; a fresh nine-member fixed group is then queued and atomically recorded. Other lookup errors retain their failure semantics. Regression uses actual `DownloadService.remove`; additional coverage checks mixed queued/completed remnants and mismatch refusal.
2. Verification deadlines: `_verification_check` is now the single helper for local admission, pre-preparation file verification and post-download verification/copy/publication. The download stage starts its timer only after every transfer wait completes, so paused/resumable network waiting does not consume the local-stage budget. Every bounded hash/copy block and prepublication barrier uses the same deadline. Preparation's preliminary verification must finish before the separate native runtime callback starts; native supervision remains Task 2's own stage. Timeout leaves no new ready publication/preparation and releases the operation lock/claims.

Verification command (prepared Python; no install/network):

```
PYTHONPATH=/private/tmp/modellab-qwen-assets/tree/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest /private/tmp/modellab-qwen-assets/tree/server/tests/test_chat_tuning_assets.py /private/tmp/modellab-qwen-assets/tree/server/tests/test_chat_tuning_contract.py /private/tmp/modellab-qwen-assets/test_independent_review.py -q -o addopts=''
```

`fix1-final.log`: **69 passed in 1.43 s** (26 owned asset cases, 41 frozen contract cases, both reviewer reproductions). `fix1-red-corrected.log` runs the four new regression cases against preserved original source and records **4 failed** for the intended bugs. Initial red/green attempts are retained; one test incorrectly used `DownloadService.retry` on a cancelled record (retry only supports needs-attention), then was corrected to model mixed interrupted states through the actual manager's persisted state transition. The fixed source was restored before final checks. A fixture clock also advances 1,000 seconds per actual transfer wait to prove the deadline starts afterwards, without sleeping or making network requests.

No repeated 1.52 GB copy/hash or full-suite run was needed: manifest/copy algorithm and byte identities are unchanged, and the original real verification plus reviewer's independent file rehash remain the byte evidence. Same-reviewer re-review remains required before integration.
