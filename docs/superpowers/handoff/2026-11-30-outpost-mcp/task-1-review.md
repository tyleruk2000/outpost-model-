# Independent review of the Outpost passage import

## Spec compliance

**Needs fixes.** Two synthetic checks found a mislabelled search result and a failed Read that retained an unacknowledged private copy. All 19 files in the supplied SHA-256 manifest matched the reviewed snapshot. The unrelated `Excerpt` declaration was outside this review.

## Important findings

1. **A valid title can become part of the excerpt.** At `server/modellab/datasets/outpost_mcp.py:165`, the row parser takes the first occurrence of the closing parenthesis, colon and space as the end of the title. In a synthetic result for the title “Maps (revised): drainage” and the excerpt “Rainfall.”, it returned “Maps (revised” as the label and “drainage): Rainfall.” as the excerpt. Outpost leaves titles, headings and excerpts unescaped. Detect ambiguous boundaries and either present the complete result text as an opaque field with its validated passage number, or give the specified narrower-search error. Add cases for that punctuation in the title and in the excerpt.
2. **A failed Read can leave the private passage published.** At `server/modellab/datasets/outpost_mcp_receipts.py:139`, the directory becomes visible under its final ID before the parent directory sync. If that sync fails, the cleanup at line 142 only removes the old staging name. A synthetic filesystem fault produced one complete receipt with its sidecar after the operation raised an error. The caller receives HTTP 507 and no receipt ID, while the private text remains and counts towards the quota. Handle failure after rename under the publication lock, clean up this operation’s published directory safely, and cover that boundary in the interrupted-publication test.

## Minor finding

- **The destination shown before Connect is only an approximation.** `web/src/features/datasets/OutpostMcpSource.tsx:65` appends a scheme and path to entered text. For example, `https://10.4.5.6:443/mcp` retains its explicit port in the displayed address, while `server/modellab/datasets/outpost_mcp.py:51` removes it. Expanded IPv6 spelling differs similarly. The adopted design asks to display the canonical URL before contact. Align valid examples with the server and label unsupported input before promising to connect.

## Verified behaviour

- The destination allowlist and localhost pin live at `server/modellab/datasets/outpost_mcp.py:28` and line 103. The transport disables environment proxies and redirect following, checks the response encoding, caps streamed bytes, and applies idle and total timeouts at line 109. Request cancellation and release of the shared allowance are handled in `server/modellab/datasets/outpost_mcp_routes.py:56`.
- The receipt reader verifies the pinned files, generated identifier, canonical endpoint, timestamp, byte count, SHA-256 and heading at `server/modellab/datasets/outpost_mcp_receipts.py:55`. Dataset construction copies these verified bytes and attaches their metadata at `server/modellab/datasets/builds.py:695`. The request and background reservations include the receipt ID at line 1005.
- The form aborts obsolete requests and checks the signal before accepting replies at `web/src/features/datasets/OutpostMcpSource.tsx:30`. It renders the preview as text and queues its receipt ID at line 112. The explicit private choice survives source changes at `web/src/features/datasets/NewDatasetForm.tsx:21` and the route honours an explicit false value at `server/modellab/datasets/routes.py:105`.
- The author’s local fixture covers an offline mixed-source build, deletion, damaged receipts, expiry, reset, export and reimport, retry and concurrent quota in `server/tests/test_outpost_mcp_datasets.py:59` onwards. I checked the frozen hashes and ran the two isolated synthetic checks above. The reported 254 server tests, 49 web tests and typecheck are the author’s evidence. Real-browser checks, the authorised live check and full gates belong to the coordinator.
