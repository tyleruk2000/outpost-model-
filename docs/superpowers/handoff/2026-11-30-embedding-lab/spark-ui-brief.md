# Spark Task 3: choose a real processor and inspect its evidence

Build only after the Task 2 backend review passes. Read that task's final
report for the exact capability response and persisted fields. Task 1 is
reviewed at `5754684`. The controller owns all guides, README, glossary,
catalogue and runtime provisioning. No backend or optional-worker edits.
Wait for the manual UI owner to release `Pipeline.tsx` before editing it.

## Files and interface

Own additive types in `web/src/api/types.ts`, the existing
`features/datasets/NewDatasetForm.tsx`, `Pipeline.tsx` and focused tests. Use
small sibling components `DatasetProcessor.tsx` and `PipelineProcessor.tsx`
if this keeps the existing files readable. A scoped stylesheet may use only
existing tokens. Add one opt-in real Spark browser journey in
`e2e/dataset-spark.spec.ts`; keep the ordinary browser suite usable without
the optional environment. Do not edit the manual lesson component.

`NewDataset.processor` selects `python` or `spark`; omitted means Python.
Dataset detail stores `processor` and nullable `processor_receipt`. Treat
omitted fields on old Python responses as the default, but never invent a
receipt for older data. `GET /api/datasets/processors` checks local installation
presence without starting a process or downloading anything. It returns
allowed source types and bounds, not a verified running-engine version.
Read the actual reviewed backend schema before defining these TypeScript types.

## New dataset interaction

Place the choice alongside cleaning. Python remains the default and can be
submitted while the optional availability query loads or fails. Show a clear
label and purpose: the ordinary pipeline extracts/cleans text; the selected
processor calculates each document's training and validation sections.

Offer **Python (default)** and **Apache Spark (local)** with a short reason
for each. Spark is a real local table-processing engine. It adds Java startup
and is not expected to speed up this small exercise. It neither tokenises nor
trains a model and does not use another machine. State the actual initial
source/bounds limitation: built-in sample, pasted text and supported uploads;
at most 1,000 retained documents, 4 MiB decoded UTF-8 per document and 16 MiB
total cleaned UTF-8, plus encoded exchange limits described in the guide.

Show loading, missing runtime, failed capability query and unsupported sources
with a specific recovery path. Link to `/guides/spark-processing` for setup, the exact work boundary and
the terminal counterpart; the controller owns that guide. Opening or choosing
the option does not install anything. A static available response means local
runtime files were found; the actual build still checks that they work.

If Spark is selected and the person later adds an unsupported source, keep
the selection visible, explain why creation is blocked, and offer switching
back explicitly. Do not silently change the engine. Guard both submit and
the mutation function before any Hub validation or other external request:
an invalid Spark selection must not cause a source fetch on the way to the
server's rejection. Recheck capability on an explicit retry if appropriate;
do not repeatedly poll or install tools. All Spark requests use the existing
background dataset/task presentation, cancellation and retry. Preserve name,
source order, cleaning and privacy selections in failure recovery.

## Pipeline result

Show the saved engine after reload, using the dataset's persisted receipt.
Use a compact diagram **extract → clean → split with chosen processor → save
records**, with a why for every stage. It should be clear that both paths
produce the lab's usual records and that training starts later.

For ready Spark datasets show its actual engine/version, retained document
count, training/validation character counts from the Spark receipt and the
measured Spark elapsed seconds. Explain that these character counts exclude
the separators added by the ordinary record writer and that this duration
is the Spark stage, not the complete build's wall time or resource use.
Surface source/output digests in collapsed evidence rather than overwhelming
the first view. Missing evidence stays unavailable, never zero or estimated.
Do not imply numerical improvement or a speedup. A normal Python dataset has
no Spark duration/receipt. Keep existing Pipeline text/record/shard and
resource explanations working.

## Checks and evidence

Write failing tests for default creation with optional query loading/error,
missing runtime, valid Spark request, source change after selection, rejection
before Hub fetch, background/failed/cancelled/retry state, receipt rendering
and older manifests. Drive a real sample selection through the built app with
the already installed optional runtime on disposable data: choose Spark,
make dataset, observe background work, reach Ready, open Pipeline, reload and
verify actual engine/counts against the API. Use keyboard controls, both themes,
1,440 px and 390 px, with no page overflow. Confirm loading the form starts no
job and no external request. Capture desktop choice/result screenshots.

No owner data, live service or Outpost changes, downloads, new dependencies,
commits or subagents. Root handles final combined gates, independent review
and release. Report exact paths/hashes/diff, actual sample receipt and runtime
commands at `/private/tmp/modellab-spark-ui-report.md`. Task 3 is not complete
until its actual runtime journey and guide instructions have passed.
