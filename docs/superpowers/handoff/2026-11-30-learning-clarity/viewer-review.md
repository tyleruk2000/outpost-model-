# Saved data viewer review

Initial review findings (all resolved in the scoped recheck below).

1. **Parquet continuations can mix file versions.** In `pages.py`, `_records` keeps the row group and character offset. The signature uses the hashes recorded in the manifest. The actual open shard is checked for size in `export_read.record_groups`, while the legacy reader also checks the open file's identity and change times. A same-size restore or replacement of a Parquet shard during paging can therefore resume in different content without reporting the stale cursor. Bind the continuation to the actual version of the shard being resumed. An ordinary file restoration in a temporary dataset is sufficient for a regression check.
2. **An incomplete records manifest bypasses the viewer’s recovery message.** `pages.read_page` indexes the `split`, `path` and `sha256` metadata before its handling for unavailable storage. A missing field raises an unhandled exception. Return the existing explained storage error for unreadable metadata, while preserving errors about a disconnected original or an unready dataset.
3. **The page-boundary note is inaccurate for Character.** `DataViewer.tsx` shows a warning about different pieces on each page even for a character tokeniser. The server cuts text at Unicode code-point boundaries, so the matching character tokeniser gives exactly the corresponding IDs. Explain the boundary effect specifically for byte-pair encoding and keep the page-only count for both types. A word crossing a boundary can be split differently when encoded on its own.

The dataset tab and tokeniser button expose both saved splits. The tokeniser route uses the selected tokeniser and only encodes the page after the user requests it. I traced document separators, UTF-8 offsets, empty splits, the signed dataset/split context and linked-source checks. Text is read in an existing limited child with two shared reader slots and an eight-second deadline. It uses a private temporary result file, with no catalogue or dataset writes. The new routes contain no outbound request.

Independent targeted checks passed on the initial implementation: four server-route tests using temporary datasets and three web integration tests. Browser verification and the full gate belong to the implementer and coordinator.

## Final scoped recheck

Approved. The Parquet reader checks the open descriptor version on entry and exit and includes its version in continuations. The saved-data reader explains incomplete manifest entries through its existing unavailable response. Character and byte-pair viewers now show explanations for the selected type. I re-read the changes and independently ran all six final route tests and all three viewer integration tests. All nine passed. The route suite covers exact Unicode text across real shard boundaries, a replaced shard of the same size and a missing manifest field.
