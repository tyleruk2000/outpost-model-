# Finishing run, December 2026: ledger

One line per ticket or item. Evidence is the commit and, where one exists, a short
report next to the work. Earlier hand-over folders are history; nothing new is added
to them.

## Working copy found on 5 December 2026

Codex stopped part-way. Nothing was stashed; `main` matched `origin/main`. Six
untracked evidence folders were committed to `main` as they were, one commit each:

| Item | What it is | Reviewed? |
| --- | --- | --- |
| `2026-12-03-local-gpt2/product-fault-acceptance/recovery-helper/` | Proof-only helper for the GPT-2 resource recovery (lab-036.9) | By Codex's second agent; not in this run |
| `2026-12-03-local-gpt2/product-fault-acceptance/successor/` | Journal and audits of the recovered 40-update run | By Codex's second agent; not in this run |
| `2026-12-03-local-gpt2/product-fault-acceptance/queue-proof/` | Queue replacement proof: failed first attempt, corrected helper, result | Helper reviewed by Codex's second agent; the result is unreviewed |
| `2026-12-03-local-gpt2/product-e2e-verification/` | Browser gate logs and the recorder fixture correction | By Codex's root agent only |
| `2026-12-03-local-gpt2/product-release-acceptance/` | Source acceptance report and checklist | Unreviewed; production activation still pending |
| `2026-12-03-backlog-continuation/qwen-own-examples/task-2b-custody/component3b4b*` | Qwen custody patch, not applied to the source tree | Narrow slice accepted by Codex's second agent, with follow-up required |

Then `origin/claude/friendly-edison-ja2seg` was merged into `main` with no conflicts.

## Patch files under `docs/`

There were 22 (18 tracked, 4 in Codex's untracked work). Each was checked against the
tree in a throwaway clone.

Deleted, 11:

| Patch | Why it was deleted |
| --- | --- |
| `retention-parked/admission-foundation.patch` | Already in the tree, byte for byte (commit ac9e946) |
| `retention-parked/publication-original.patch` | Older draft, superseded by the publication code now in the tree |
| `retention-parked/publication-correction1.patch` | Older draft, superseded by the publication code now in the tree |
| `retention-parked/cli-original.patch` | Older draft, superseded by the external reader now in the tree |
| `retention-parked/host-partial.patch` | Older draft, superseded by `retention_host.py` in the tree |
| `2026-12-02-retention-publication/publication-candidate.patch` | Already in the tree, with later additions |
| `2026-12-02-retention-external-reader/external-reader-rereview.patch` | Already in the tree, with later edits |
| `2026-12-03-backlog-continuation/native-fine-tuning.patch` | Already in the tree (lab-036.8) |
| `queue-proof/fix.patch` | Proof-only, for a helper outside the repository; the patched helper is committed beside it |
| `recovery-helper/full.patch` | Proof-only and malformed; every file it would create is committed beside it |
| `recovery-helper/remaining-proof.patch` | Proof-only; its content is in the committed `remaining_proof.py` |

Older hand-over notes still name these files; they are in the Git history before
this commit.

To apply, 11 (not yet done when this line was written):

- Checkpoint retention, lab-g3c.11.8, in order: `snapshot-retirement`,
  `confirmation`, `continuation-proof`, `older-full-unreviewed`,
  `retention-proof-correction`.
- Qwen own chat examples, lab-036.10, in order: `component3a`, `3b1`, `3b2`, `3b3`,
  `3b4a`, `3b4b`.

## Tickets

| Ticket | Outcome |
| --- | --- |
