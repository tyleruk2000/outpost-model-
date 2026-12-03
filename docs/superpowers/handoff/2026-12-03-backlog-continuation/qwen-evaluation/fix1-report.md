# Task 4 fix round 1 — complete literal sentence coverage

Status: P2 fixed; awaiting the same independent reviewer's scoped rereview. No root edits, training updates, guard/cap changes, downloads, owner data or full gates.

## Finding and correction

The old regex counted matching sentence fragments without covering the complete reply. The review's `One sentence. Another unfinished sentence` and `One sentence. !!!` therefore passed. The frozen rubric requires the requested one-sentence shape to be checked separately from truth.

The corrected conservative literal rule requires a full match: one meaningful body, terminal `.`, `!` or `?` punctuation, then only optional bracketed citation markers separated by horizontal whitespace. Citations may also precede terminal punctuation. A body containing only citation markers or punctuation is not meaningful text. Trailing fragments, extra junk, multiple sentences, line breaks and malformed suffixes fail. This is explicitly a literal shape heuristic, not a general linguistic or semantic judgement; fact support, citation support and abstention remain unreviewed, and citation membership is unchanged.

Twenty-one additional cases cover the review reproductions, further fragments/junk, multiple sentences, citation placement and actual retained base/tuned replies. `fix1-red.log`: **4 failed, 41 passed** before correction, including both review reproductions and a citation-only body. `fix1-green.log` / `focused.log`: **65 passed** (45 evaluator, 20 unchanged supervisor). `native-final.log`: **19 passed** (five evaluator, 14 unchanged optional worker).

Only three existing candidate paths change: `chat_results.py`, server evaluator tests and the separate evaluator source lock. Eight total deliverable paths remain in the full patch.

## Preserved identities and fresh proof

`review-round0/` preserves the original eight files, full patch, hashes, report, independent review, focused/native logs, raw CPU/MPS receipts and verification summary. Its evaluator identity remains `7317821fe4b1afefac1698fca6c7e5fb6a8ec9a6dfcabb5d5ba77b5302be677d`. None of that proof was relabelled.

The corrected reader/grader participates in the existing evaluator lock, so the new evaluator identity is `5fa2c07cb28957bb26244932542420608cf7ab870ee0c21326260e93ab09f0b3`. No lock-scope redesign or migration exception was introduced. Four fresh sequential guarded arm processes ran under this identity using the same two exact accepted step-12 checkpoints. Accepted training-worker source remains `63b4b7c3e8a971109635ba75bc737d913a1ec40b86260707825bb3e912c205c3`; no training proof was changed or repeated.

All four fresh children were reaped:

| Device / arm | Whole owned-job wall | Peak sampled child RSS | Exit / observed result |
| --- | ---: | ---: | --- |
| CPU base | 18.911 s | 4,051,517,440 B | 0; complete |
| CPU tuned | 17.748 s | 4,639,178,752 B | 0; complete |
| MPS base | 11.483 s | 4,768,301,056 B | -9; unchanged stderr bound, retained partial final reply |
| MPS tuned | 12.663 s | 4,478,009,344 B | 0; complete |

CPU aggregate remains complete; MPS remains incomplete. The original native graph-write denial and all existing limits stay visible. MPS base's final reply remains `Larch station has four pumps`, unavailable with no rubric scores and its actual completed NLL retained separately. No resource figures are summed across RSS and MPS allocator scopes.

`fix1-observation-comparison.json` compares the old reviewed and fresh raw case records: **every input, loss and generation field is identical for both devices/arms**, and every retained case's rubric scores are unchanged. This is an observed equality, not substituted old data. `verify_real.py` independently rechecked exact tokenised prefixes, generated-ID decoding, answer-only denominators/weighted losses and reaping; `verified-real-summary.json` contains the new actual run summaries. `verify_passive.py` again reopened both receipts with subprocess creation prohibited and no Torch/Transformers import.

## Frozen patches

- Full `task-4.patch`: SHA-256 `b84cf3125a7905c700c1e4afc3ce101a50515a0d779c0e7378709602b87075e2`.
- Incremental `fix1.patch`: SHA-256 `6a4a692ffc768b2ba3485818e83aa94c1009ddced5f9168d18b79feb41f39fd5`.
- Full patch apply-check passes against root; incremental apply-check passes in `review-round0/tree`.
- `deliverable-hashes.json` records final full deliverable/evidence identities. `fix1-incremental-hashes.json` records the three before/after file hashes and fix artifacts.

The callable queue/publication/reader/status interfaces are unchanged. Root integration and full app/release gates remain outside this candidate. Independent scoped rereview is still required before integration.
