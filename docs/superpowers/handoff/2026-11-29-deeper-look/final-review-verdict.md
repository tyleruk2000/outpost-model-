# Final Deeper look review

The independent whole-branch reviewer approved the final correction at
`71e82b7` on 30 November 2026, with no new blocking issue. All eleven original
finding groups and the subsequent cache and lock corrections are resolved.
This is a clean technical review, not approval of the separate library licence
exception. The owner decision `lab-hny.28.25` remains open.

| Finding | Reviewed outcome |
| --- | --- |
| Required run references | Missing GPT references and inconsistent provenance prevent unsafe deletion. |
| Completion request bodies | Both paths enforce the same 1 MiB bound before parsing; authentication and API-off checks retain precedence. Actual SDK verification includes 413. |
| Abandoned input preparation | Stop/requeue invalidates the original preparation claim without cancelling another interested reader. |
| Cache experiment | Labels and ratios reflect observed reuse; disabled positions and masking receive accurate explanations. |
| Neuron startup | Failed thread launch releases the reservation and remains retryable. |
| Finite activation storage | Large finite rows remain finite; mixed precision and old-index rebuilding are explained. |
| Signed neuron effects | Calculations, positive/negative tables and runnable snippets respect final normalisation. |
| Publisher and failure ownership | Closed apps release publishers; errors track their checkpoint identity. The later lock correction is independently approved. |
| Conditional teaching | Weight tying, masking, normalisation, residuals and firing explanations match configuration and measurements. |
| Joined bias labels | Sentence case is correct for both standalone and joined labels. |
| Damaged downloads root | The actual dangling-link condition has a regression for graceful unavailability. |
| Test module cache | A deterministic pinned-loader failure is reproduced; only test filesystem caching is disabled, preserving real route tests and the file allowlist. |
| Reset lock ordering | Identity reads occur outside the neuron lock. Real reset returns `reset_busy`; an older status read cannot erase a newer retry error. |

The reviewer independently probed the final lock ordering and observed the
worker's retained error. Both regressions failed against `973a2d9`; the fixed
neuron/reset/task-board group passed 82 tests. Full runtime gates passed 1,923
server tests with four platform skips, 969 web tests, typecheck and build.
Evidence and exact commands: `final-fix-wave-report.md`, `progress.md` and
`/private/tmp/modellab-final-91-qkale66z/`. The final gate and browser timings
are appended to the ledger before the handoff commit.

The original full review is in `final-review-findings.md`; earlier deferred
items and their dispositions are in `final-review-checklist.md`. The checklist
is historical preparation, superseded by this verdict and the fix reports.
`rulings.md` preserves the explicit implementation decisions in ledger order.

The remaining open Deeper look items are the licence decision and its affected
Guides/Task 28/project parents. NVIDIA verification is separately tracked;
later programme projects are outside the agreed scope. No PR or merge was made.

## Final handoff gate

Final handoff-commit gates pass: 1,923 server tests, four platform skips,
131.42s (132.65s command); 969 web tests in9.70s (10.11s command), typecheck
0.71s and warning-free build1.17s. Server ran alone with private data. Logs:
/private/tmp/modellab-handoff-gates-v4bdjyw5/. Browser gates on the unchanged
reviewed runtime passed13/13 twice in44.5s and44.7s, with clean shutdown.
No listener remains on8321. All verification processes have finished. Only
the pre-existing untracked Outpost connection design remains outside the
explicit handoff commit. No Outpost changes, PR or merge.
