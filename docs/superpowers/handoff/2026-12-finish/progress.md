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

Applied, 11, one commit per patch, each checked by a second agent as identical to
its patch, then the patch files were removed (none remain under `docs/`):

- Checkpoint retention, lab-g3c.11.8: `snapshot-retirement` e902643, `confirmation`
  308ddf4, `continuation-proof` 9ba7642, `older-full-unreviewed` 0884e58,
  `retention-proof-correction` 87f96f8. 240 retention tests pass. The code is
  inactive: the app loads only the read-only preview route.
- Qwen own chat examples, lab-036.10: `component3a` e3fbab7, `3b1` edd1291, `3b2`
  fed4402, `3b3` fd7c876, `3b4a` 5f6d28a, `3b4b` ac08082, plus the review follow-up
  c46c495 (refuse a child payload that is not canonical). 192 tests run in the
  server gate. The code is inert: nothing in the app imports it.

The `*.sha256.json` and `*-hashes.json` files beside the removed patches stay as
history; they record the file hashes the earlier reviews accepted.

## Tickets

| Ticket | Outcome |
| --- | --- |
| Hard-coded interpreter path | Fixed in c7ede22 for `gpt2_product` and `gpt2_tuning`; reviewed. The GPT-2 product source identity changed from 3907d24… to ef2e4e5…, so the earlier acceptance evidence refers to the old identity and activation needs acceptance re-run (lab-036.9). |
| Dockerfile Guide links | Fixed in 2ec4a54, 1b115ea, ebcbc28; proved with `docker compose build` and a running container; reviewed. What the image still lacks is lab-9bu. |
| CONTRIBUTING.md and AGENTS.md | Brought up to date in e94bb41, dddd35d, 09120cb; reviewed. |
| lab-d0x | Filed: one failing test in the separate examples suite, older than this run. |
