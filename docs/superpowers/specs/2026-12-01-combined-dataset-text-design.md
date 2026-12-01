# Read all saved dataset text together

Owner explicitly selected 'All saved dataset text together', after a read-only
check found Radio Outpost contains six imported MCP passages: 1,888 training and
217 validation characters. Reading all cursors returned exactly four training
pages and one validation page; none was missing. No skipped files or cleaning
steps were recorded. The UI did not make that small saved scope clear enough.

Small approved change: keep the existing page-by-page viewer and add a deliberate
combined view of both saved splits. Reuse the existing page API, dataset metadata,
styles and error handling. No new server endpoint, original-source fetch, import,
model operation or data mutation. This is the separate current quick win; the
educational/RAG programme remains planning and Beads only.

Show full training and validation as two labelled sections, with actual counts and
clear saved-source scope. Do not imply they reconstruct original document order
or contain complete Outpost documents/library. Load only on click, expose progress
and cancellation/retry, verify page positions and final counts, and never label
partial or failed reads complete. Retain the original page/split when returning.
For datasets above 100,000 characters, retain existing paging and explain the
whole-view browser work bound with a link to the existing export facility. No
silent truncation. No unbounded request loop or browser allocation.

Implementation/checklist: failing focused web tests -> minimal component and
DatasetDetail/DataViewer integration -> exact Unicode and split/count/error/cancel
checks -> docs and type/build -> independent root review -> disposable browser
flow -> commit/push and idle data-preserving deployment. Server source is unchanged;
its preceding full 3215-test gate remains relevant. Preserve unrelated draft/audit.
