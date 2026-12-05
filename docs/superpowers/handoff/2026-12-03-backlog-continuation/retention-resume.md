# Resume the inert retention candidate

> The patches named below were applied to the source tree in December 2026 and are in the Git
> history (commits titled "Apply Codex's parked ... for lab-g3c.11.8"). The patch files were removed.

No retirement code from this candidate is active in the product. Root preserved
the independently accepted narrow correction so it does not depend on temporary
files surviving. Recovery and runtime integration remain unimplemented; their
code has not passed independent review.

In an isolated checkout of `551c293`, verify and apply the four patches from
`../2026-12-02-retention-candidates/` in this order: `snapshot-retirement.patch`,
`confirmation.patch`, `continuation-proof.patch`, `older-full-unreviewed.patch`.
Then apply this folder's `retention-proof-correction.patch`, whose SHA-256 is
`f1d093c97edf48b5ad85fbae69bcb54f4ab53923fe95bf8f4714ca69cc49a8b4`.
Read [first review](retention-review.md) and
[independent correction review](retention-correction-review.md) for exact hashes,
test commands, scope and proven blockers. Check predecessors before applying to
any newer baseline; native fine-tuning may later modify the exact reader.

The corrected candidate rejects unissued continuation records and rechecks
actual current input evidence at the final file-operation boundaries. Sixty
focused checks passed, and independent ordinary Continue matched the control
after retirement on both local and named disposable storage.

Remaining reproduced defect: obtaining a legitimate renewed continuation proof
changes the operation generation. Same-Host recovery then rejects inequality;
fresh-Host recovery rejects nonzero generations. Tests confirmed all four
refusals preserve staged bytes and pending intent. Do not loosen generation
checks globally: intervening ordinary reads/protections must still invalidate
obsolete authority, and active exact uses must remain protected.

The attempted recovery implementer proposed a separate bookkeeping category for
its own verification reads. That is **not implemented or approved**. The task
was repeatedly interrupted by an automatic safety flag; its private candidate
and predecessor had no runtime differences when root inspected them. Preserve
the concrete defect rather than treating a proposal as a fix. A new correction
needs failing regressions, real same/fresh-process local/named recovery and
competing-reader evidence, followed by independent review.

One-use confirmation integration, destination reservations, startup settlement,
worker scheduling, publication invalidation, final-checkpoint eligibility,
policy UI and wider platform coverage still follow in the approved retention
plan. Keep owner policies and files untouched throughout disposable validation.
