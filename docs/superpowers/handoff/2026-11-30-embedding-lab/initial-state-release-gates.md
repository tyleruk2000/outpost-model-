# Ordinary GPT starting-state release gates

Reviewed source: initial-state-report.md and initial-state-review.md in this
folder. Independent fix round 1 and the teaching copy both approved. Frozen
candidate `/private/tmp/modellab-initial-release-e8dfl4y2` is based on 30f5429
with only the explicitly listed initial-state files; the unreviewed general
inspection reader is excluded.

- Full server: **2,818 passed, 9 skipped**, 283.86 seconds. Explicit candidate
  PYTHONPATH; offline no-sync environment. Local fixture connections permitted.
- Full web: **1,234 passed in 98 files**; TypeScript check and build passed.
- Normal browser suite: **36 passed, 3 optional tests skipped**, two minutes.
  Includes the authored private initial-state run and existing training/Chat/
  storage/manual-learning flows. The browser used disposable data, not owner data.
- Final documentation check: **21 passed**. Final build passed after the README
  caption clarified evaluation loss versus per-update loss.
- Root compared every selected release file against its recorded SHA-256 before
  commit. The README image is the actual authored fixture, not simulated values.

Logs: `/private/tmp/modellab-initial-release-server.log`,
`/private/tmp/modellab-initial-release-e2e.log`,
`/private/tmp/modellab-initial-release-final-build.log`.
The durable reports contain commands and numerical fixture evidence. CPU dropout
continuation was verified; this is not a CUDA/MPS determinism claim. No new
baseline evaluation is invented for ordinary step zero. The larger microscope
workspace and evidence panels remain separate open Beads.
