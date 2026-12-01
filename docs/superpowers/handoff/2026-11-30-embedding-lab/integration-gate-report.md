# Current integration gates

Frozen core candidate `/private/tmp/modellab-core-spark-minilm-ly2pm8np`
contains reviewed Spark bridge correction 2, MiniLM A1/A2 correction 1,
and manual lesson changes. Source hashes are in its core-source-hashes.json.
Explicit candidate PYTHONPATH prevented the older editable installation from
supplying source. Whole default server command from server/: uv run --offline
--no-sync pytest, with MODELLAB_THREADS=1 and existing UV cache.

Initial result: 2,734 passed, 9 skipped, 3 failed in 274.42 seconds. Two
integration omissions were corrected in root-owned documents: examples README
now directly links lab_lifecycle.py, and guideApiPaths includes the new static
GET /api/datasets/processors. The third was the pre-existing sequential
macOS peak-memory test: built 20,463,616, encoded 28,131,328, whole 0 bytes.
The identical isolated test passed in 6.82 seconds. A correctness-preserving
measurement investigation is active; the whole gate is not yet green.

Frozen manual-only frontend candidate `/private/tmp/modellab-manual2-web-y78x1yhh`
passed all 1,174 tests in 94 files, separate typecheck and production build.
It excludes in-progress Spark UI. Actual guide browser verification rendered
20 route/theme/width combinations (1,440 and 390 px, light/dark), including
68 diagrams, with zero errors or page overflow. Both Spark README and
process.py source links opened by keyboard. Root later added the encoded
exchange limits paragraph to the Spark guide; the UI owner verified that
updated paragraph through its actual unavailable-runtime journey.

Local logs: /private/tmp/modellab-core-spark-minilm-gate.log,
/private/tmp/modellab-core-memory-recheck.log,
/private/tmp/modellab-manual2-web-gate.log,
/private/tmp/modellab-manual2-typecheck.log,
/private/tmp/modellab-manual2-build.log,
/private/tmp/modellab-manual-spark-guides-browser.log.
Browser evidence: /private/tmp/modellab-manual-spark-guides-1skVXD/evidence.json.
No owner data or live Outpost was used. Final gate and release entries follow.

## Corrected full core gate

Fresh frozen candidate `/private/tmp/modellab-core-spark-minilm-a2r7rswt`
passed **2,737 tests, 9 skipped in 279.32 seconds** with the same default
two-worker repository command. Both documentation corrections and the reviewed
independent whole-read measurement are included. All 245 frozen server Python
file hashes matched the workspace before checkpointing. Log:
`/private/tmp/modellab-core-spark-minilm-final-gate.log`. Optional Spark real
runtime and MiniLM actual-model controls remain the separate reviewed evidence
recorded in their task reports. Core gate is green; latest web correction and
combined browser gate still precede release.


## Combined manual, Spark and Delta release gate

Candidate `/private/tmp/modellab-spark-manual-delta-release-c7yj36qx`
passed 1193 web tests/95 files, typecheck and production build. Default
Chromium: 35 passed, 3 explicit opt-in skips (two Spark modes and staged
Outpost encoder journey), 2.0 minutes. Actual optional Spark operation has
separate reviewed runtime/browser receipts. Final README screenshot and Delta
row-import paragraph were rebuilt and checked in the targeted real browser
journey; no runtime source changed after the full suite.

The two actual Delta snapshots imported to separate datasets and retained
exact expected 112-character training / 12-character validation splits.
Version 0 remained unchanged after version 1. Four theme/width layouts rendered
12 diagrams with no page overflow; both source links worked by keyboard and
the README image loaded. Private fresh data only, no owner or Outpost changes.
Root guide/docs gate: 23 passed. See spark-manual-delta-release-qa.md for
commands, identities, screenshot evidence and the corrected harness assumptions.
