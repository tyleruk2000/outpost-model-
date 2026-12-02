# Core teaching visuals review

Reviewed the changed dataset, tokeniser, training and run detail components, including the shared loss chart’s other caller in the model microscope. The initial review found three corrections, now addressed below.

1. **Saved snapshots in the microscope.** `web/src/features/microscope/metrics/TrainingMeasurementsPanel.tsx` passes only full checkpoints to `LossChart`. The new table defaults its available saves to that list. An evaluation at a saved snapshot therefore reads “Unavailable”, even when the microscope displays that snapshot. The existing microscope test data already distinguishes full checkpoints 0 and 3 from snapshot 2. Include an evaluation at 2 and check that the new table reads “Snapshot”. Provide actual availability, including disconnected storage, at each caller or keep the new table specific to Runs.
2. **Initial chart selection.** `web/src/features/runs/RunCharts.tsx` uses the latest saved evaluation as its initial selected table row and Python reproduction step. The chart’s new selection marker reads only an explicit click or key selection. On opening a run, the pressed table row and reproduction already name a step while the chart has no matching selection marker. Use that effective step consistently. Test the marker before the first click as well as after changing the row. Preserve the microscope’s separate selected-save and compared-save markers.
3. **Saved tokeniser rules.** The “Saved for reuse” cell in `web/src/features/tokenisers/TokeniserList.tsx` says the byte-pair tokeniser saves the pieces and their IDs. The writer saves ordered pairs of IDs and their fitting counts. The loader assigns each new ID from merge order and reconstructs its byte sequence. The character format saves the characters in ID order and reserves 0 through its encoding convention. I fitted both tokenisers to `abab`, inspected their saved records and reloaded them. The character record contained `["a","b"]`. The BPE record contained only the merge of 97 and 98, count 2. Reloading it encoded `ab` as ID 256. Describe those persisted rules directly.

The training loss illustrations are labelled examples. Their two penalties agree with the negative natural logarithms of 0.5 and 0.01, rounded to 0.69 and 4.61 nats. Dataset counts and split colours come from the same two recorded totals. Imported and missing source histories have separate wording. Run evaluation rows match batch losses by exact step and leave missing readings visible.

The tables have row and column headers and labelled horizontal scroll regions. Native summaries and buttons support keyboard activation, arrows remain available on charts, and the flow has a narrow-width layout with text alongside its pictures. This pass checked source and fixtures. The coordinating agent owns rendered desktop and 390 px verification.

## Corrections and verification

The microscope now passes connected save availability to the loss table. Both callers must explicitly supply their availability data, and older records retain the checkpoint fallback. In Runs, the initially selected saved evaluation drives the table, chart marker and Python reproduction. In the microscope, the selected and compared save markers come from its own controls. The tokeniser table now describes the ordered character list and the counted merge pairs from which the loader reconstructs byte-pair pieces and IDs.

Before the fixes, four assertions failed at the affected boundaries, including connected and disconnected storage. After the fixes, all 61 tests in the three affected route and component suites passed. The project TypeScript check passed. This round used no browser or production build.

## Final release review

Approved the core visual corrections and the shared heatmap legend change. The linear legend now wraps whole items across lines, with a long endpoint allowed to wrap within the available width. The endpoint text, its position relative to the colour ramp and the accessible scale description still come from the same formatted domain values. The change preserves the stepped legend’s existing wrapping and colour labels.

I rechecked the final Runs selection, microscope save availability and tokeniser descriptions against the review findings above. The coordinator reported both browser tests passed after the heatmap correction. Their checked scenarios visit all 18 Follow stages and all five Tiny tabs at 390 px in both themes. This final pass inspected the code and browser assertions. No further release concerns were found within this review.
