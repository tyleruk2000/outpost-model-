# Private retention work remains unactivated

The released source protection and read-only Storage preview remain in place.
The seventh teaching candidate does not add policy activation, automatic cleanup
or file retirement. No owner retention policy has been enabled.

Independent review of private A-r2 snapshot retirement and C-r2 continuation
proof found five blockers despite their existing passing tests:

- A pending higher checkpoint publication was not included in the final check.
- A browser protection lease could expire during a slow authority check before
  the canonical file moved.
- The canonical payload folder's write permissions were not checked alongside
  the staging folder.
- Normalising a checkpoint archive for proof could accept a file that native
  Continue refused.
- The CPU proof did not use the same device choice as actual Continue for Auto.

These were reproduced on disposable data. The exact independent report is
`/private/tmp/modellab-revision-independent-6mJsDV/independent-retention-r2-review.md`.
The two original gates recorded 48 and 53 passes; the additional probes failed.
The author is preparing narrow corrections, which still need independent review.

Before activation, lab-g3c.11.8 must also demonstrate actual native Continue
following retirement of an older full checkpoint, under the correct shared
mutation guards, with conservative handling of unsupported filesystem authority.
Linux and actual accelerator behaviour have not been verified by these Darwin
CPU probes. The private implementation and integration boundaries are at
`/private/tmp/modellab-retention-preview-n_xk4e9z/retirement-integration-boundaries.md`.

The separate internal confirmation increment had twenty independent passing
preview/confirmation checks. This is approval of that inert internal contract,
not permission for retirement to proceed without the other acceptance gates.

## Subsequent private corrections

A-r4 (`9c1d490f22240122b4105fb72a786ae492005614a67ad0c826df6de78fc708ca`)
has independent approval for inactive snapshot staging/recovery: 65 checks
passed, including a further retained-checkpoint-directory authority fix.
C-r3 (`27deb7843daef1b7240299fe21d5251d1af6dd79e6325c75feed71984faa456f`)
has independent approval for the inactive CPU proof: five targeted checks passed.
These files are still outside this teaching release. Exact reports:
`/private/tmp/modellab-retirement-a-r4-independent-KnipSH/independent-retirement-a-r4-review.md`
and `/private/tmp/modellab-retention-r3-independent-Ur92oC/independent-retention-r3-review.md`.
The next private dependency is actual Continue after safely retiring an older
full checkpoint; those pending gates above still apply.
