# ZIP import review

Reviewed independently by the zip_review agent. Scope: local ZIP preview and
selected-member import, existing dataset processing, no live data or Outpost
mutation. Larger teaching integrations remain deferred.

Findings fixed before release:

- Separate ordinary-upload and ZIP CSV field scopes, including Enter behaviour.
- Block Make dataset while an explicitly requested ZIP selection is importing.
- Determine extraction and background scheduling from the original archive path,
  so sanitisation cannot turn a structured table into plain text.
- Require an explicit text field when CSV or JSON-lines entries are selected.
- Bound actual streamed selection JSON before parsing (6 MiB, including escaping
  headroom), then validate member count and string lengths.
- Guard optional imported archive provenance before rendering it as text.

Rereview found the original findings addressed and no new blocker in the revised
forms, pending-import guard, provenance rendering or streamed request limit. Its
remaining test observation was corrected: CSV correctly builds in the background,
so the regression waits for Ready before reading the saved text. Both background
planning arguments now use the original member path.

Evidence: 16 focused archive tests pass, including real dataset creation,
unsafe/duplicate/link entries, malformed/over-expanded input, invalid selection,
CRC rollback, original structured type and chunked body bounds. Mixed-upload
client regression checks independent column choices and pending submission; the
explicit-column and duplicate-click cases are covered. Settings deletion tests
exercise disposable/mock data only. Final full gate results are in progress.md.

Browser proof: actual uploaded fixture ZIP -> selected file -> new dataset ->
View data. Preview deletion is verified but never confirmed on owner data.
Desktop 1440 dark and 390 light screenshots inspected; no page-width overflow.
All browser tests use a separate disposable application data directory.
