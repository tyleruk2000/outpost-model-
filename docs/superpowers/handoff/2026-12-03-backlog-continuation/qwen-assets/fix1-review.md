# Task 1 fix 1 — independent scoped re-review

Full candidate patch SHA-256: `61c61c126cb982be59a729a90690bb2a81a62ebbd4f2a34ff10ffd5fc53d94c6`.
Incremental patch SHA-256: `91693788b68303467ff14b196df8436c3f3c9ce15ce58744b9d0df0442e8c69a`.

## Strengths and finding disposition

Both original Important findings are resolved.

- `server/modellab/tuning/chat_assets.py:308`: saved-group inspection handles only `download_not_found` as obsolete history, continues validating every remaining URL/length/digest, and performs no replacement work or cleanup before that validation finishes. For a valid obsolete group it cancels unfinished members, preserves completed members and permits a fresh explicit fixed-manifest attempt. The manager's actual terminal states and `download_conflict` exception semantics support this cleanup. The missing-history/mismatched-member regression prevents a missing record from masking inconsistent remaining identities.
- `server/modellab/tuning/chat_assets.py:159`, `:282`, `:394`: shared verification deadline now covers local verification, preliminary preparation verification and post-download verification/copy. The post-download deadline starts after transfer waits; network pause/retry time is excluded. The same deadline callback reaches bounded hashing, copying and publication barriers. Expired preparation verification prevents runtime invocation. Timeout unwinds busy ownership and download claims.

## Issues

Critical: none. Important: none remaining in this scoped fix. Minor: none raised.

## Independent verification

- Read the entire incremental patch and checked the relevant existing DownloadService state/cancellation semantics.
- Checked full and incremental patch SHA-256 values and all four final source/test file hashes against the deliverable inventory.
- Independently ran asset tests, frozen contract tests and both original reviewer reproductions against the final candidate with the existing prepared Python environment: **69 passed in 1.36 s**.
- Coverage includes removed-history retry, retained completed state, cancellation of unfinished remnants, refusal of mismatched remaining records, download verification expiry, pre-runtime expiry, exclusion of transfer waiting from the deadline, and busy/claim release.
- No root mutation, network, model execution, repeated real-file copying/hashing or full suite. Previous independent nine-file real-byte evidence remains applicable: manifest and copy algorithm are unchanged.

## Declined to judge

- Native runtime supervision and child-open identity enforcement: Task 2 seam, unchanged and outside this fix; successful verification does not establish native execution availability.
- App registration/access/reset integration and release gates: root-owned later work, absent from this candidate.
- Real network downloading, UI/browser behaviour and live-owner operation: outside this scoped read-only review and not performed.
- Broader unchanged Task 1 behaviour: prior review/evidence retained; this review is of the two requested fixes and their regression effects.

## Assessment

**Ready to integrate this Task 1 candidate: Yes.** Both reproduced defects are fixed, original reproductions pass, and focused regressions exercise the corrected lifecycle boundaries. This accepts the isolated Task 1 package, not later runtime/app integration or release readiness.
