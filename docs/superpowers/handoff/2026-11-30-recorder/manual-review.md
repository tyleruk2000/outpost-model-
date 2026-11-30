# Independent manual review

The reader verified the frozen snapshot hashes in
`/private/tmp/modellab-manual-review-sha256.json`. Original files are retained in
`/private/tmp/modellab-manual-reviewed-baseline/` for the scoped recheck.

Spec and quality verdict: revise three passages before sign-off. All nine chapters
are registered in Guides. Current, outside-app and planned activities are clearly
distinguished. No private career material was found.

## Important findings

1. **Identifier lookup (`lab-4gh.3.1`).** The printed finder fails its own promised
   `PX-17` and `Open the right manual for PX-17` examples. Separate navigation from
   factual answering while preserving unknown-ID and missing-fact abstention.
   References: first-project.md lines 29 and 66 onwards. Both failures were executed.
2. **Stop and Continue (`lab-4gh.3.2`).** Ordinary Stop saves the most recently
   completed step; Continue starts at the next step. Replaying work applies after
   an interruption beyond the last checkpoint. Random windows are the default,
   not the only sampling mode. References: training.md line 114; verified against
   training/loop.py lines 479–485 and 499–508.
3. **Approval example (`lab-4gh.3.3`).** The approval, expiry and duplicate-prevention
   pattern lacks a worked implementation. Its source link only demonstrates
   Outpost's read-only tools. Add an offline exercise for changed-argument refusal,
   one approved write and idempotent replay. Reference: agents.md lines 136–159.

## Worthwhile reader improvements

- `lab-4gh.3.4`: add an early copy-to-file and run-with-Python recipe to the index.
- `lab-4gh.3.5`: add a computed three-vector similarity and ranking exercise;
  distinguish illustrative arithmetic vectors from learned model outputs.

The reader highlighted the consistent fictional library, citation validity versus
factual support, held-out document families, and evidence lost between retrieval
and model input. External request contracts were checked against official Ollama
chat and embedding documentation. No live model calls were made.

The original writer is preparing fixes privately during the controller's full gate.
It will apply them after release, then report focused verification for re-review.

## Scoped recheck

Approved: all three Important findings and both reader improvements addressed,
with no new issue. The reviewer executed the corrected lookup and refusal cases,
approval/replay/changed-member cases, and scale-invariant vector ranking. It
checked Stop and Continue against the actual training loop. The five changed
pages are recorded in `/private/tmp/modellab-manual-fix-review.diff`.
