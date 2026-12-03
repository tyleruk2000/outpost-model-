# Task 4 fix round 1 — independent rereview

**Verdict: accepted for scoped component integration.** The original P2 finding is closed. No new blocking findings were identified. App integration, readiness, browser checks and full release gates remain root-owned.

## Exact reviewed identities

- Full patch SHA-256: `b84cf3125a7905c700c1e4afc3ce101a50515a0d779c0e7378709602b87075e2`.
- Incremental patch SHA-256: `6a4a692ffc768b2ba3485818e83aa94c1009ddced5f9168d18b79feb41f39fd5`.
- New evaluator source: `5fa2c07cb28957bb26244932542420608cf7ab870ee0c21326260e93ab09f0b3`.
- Accepted numerical source remains `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`.
- Grader file SHA-256: `14094c9b95a0364028de82b00dc38c559b7fa0a7f5a8826139e021debecc8e13`.
- Evaluator test file SHA-256: `a8cc5232f93d2f4bf62d1c85ce0aded8da7d4146695974e973dcb01b968eb38c`.
- Evaluator lock SHA-256: `6c286b27ff9cbfdab59673435b0c4ea91a4bfaa0dd7b5489471898e86b7b89c7`.

Every file/artifact hash in `deliverable-hashes.json` and `fix1-incremental-hashes.json` was independently verified, including the three incremental before hashes against the archived original tree.

## Finding closure

The grader now uses a full match over the trimmed reply, permits only declared citation suffixes after terminal punctuation, and requires meaningful body text after removing citation markers. Both original counterexamples fail. Multiple sentences, trailing fragments/junk and citation-only bodies have regressions; valid citation positions and retained real replies pass. This remains a conservative literal heuristic, with fact support, citation support and abstention explicitly unreviewed. Citation membership behaviour is unchanged.

Independently ran the candidate evaluator server tests: **45 passed in 1.91 s**. The original reviewed implementation boundaries are unchanged outside the grader, tests and source lock. No heavy jobs, model forwards, full gates or root edits were performed for this rereview.

## Refreshed proof checks

The archived original CPU/MPS receipts still name evaluator source `7317821fe4b1afefac1698fca6c7e5fb6a8ec9a6dfcabb5d5ba77b5302be677d`; the fresh receipts and each actual job configuration name the new source. All four arms have distinct new session/profile identities. Profile bytes and supervisor-file hashes match the fresh receipts, and all four supervisor records confirm reaping. Exact step-12 checkpoint hashes remain unchanged.

Independently compared every old/fresh raw case record: inputs, losses and generations are identical, as are the public rubric scores for all retained cases. Those old raw observations had already passed this reviewer's independent low-level tokenizer decoding, denominator and aggregate checks. Freshness is separately established by the new job/config/session/profile and supervisor evidence; no old receipt was relabelled.

Both fresh receipts also independently passed the passive reopen script with subprocess creation prohibited and without Torch/Transformers imports in the server interpreter.

CPU remains complete. MPS base was reaped at the unchanged stderr bound (exit -9), while MPS tuned completed. The final base reply remains the actual partial `Larch station has four pumps`, unavailable with no rubric scores and its completed loss retained. The aggregate helper returns incomplete for MPS. This continues to **pass failure retention**, and still does **not** establish a fully successful paired MPS inference run. No guard/cap widening or stderr filtering is introduced by this correction.

## Integration limits

The original review's queue ownership, training-child reap, cancellation, phase/final events, mandatory prepublication dependency recheck, passive GET off the async event loop, job inventory/reset, UI and release-gate obligations remain in force. Accept this exact corrected component without advertising the incomplete MPS comparison as complete.
