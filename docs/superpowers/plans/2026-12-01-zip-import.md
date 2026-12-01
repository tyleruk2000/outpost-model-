# ZIP import implementation plan

> Execute inline with the repository executing-plans workflow, then an independent review.

Goal: use a local Notion ZIP as dataset sources without manual unpacking.
Architecture: existing upload -> bounded preview -> selected member uploads -> existing dataset builder.
Stack: Python ZIP reader, FastAPI, React/TypeScript; no new packages.
Spec: ../specs/2026-12-01-zip-import-design.md

- [x] Add failing server tests for preview/selection, actual dataset creation/provenance, unsafe and corrupt archives, size bounds and rollback. Implement archive_uploads.py and routes with explicit selected members and current ZIP bounds; preserve archive/path metadata through uploads/builds.
- [x] Add failing client tests for ZIP upload, skipped/empty/error states and selecting files. Implement ArchiveUpload.tsx in the ordinary upload picker; bounded table and explicit selected import, cancellation and no duplicate adds. Keep existing upload tests green.
- [x] Document UI steps, limits, snapshot semantics, CSV handling and CLI calls. Verify Settings deletion presence without destructive action. Record the limited delivered scope in a child bead, leaving parent remainder deferred.
- [x] Run server/client/types/build and browser gates using isolated fixtures. Independently review archive handling and UI state transitions, fix findings, commit and push explicit paths. Update deployment only when idle and preserve owner data.

Review focus: malicious directory metadata before ZipFile allocation; actual expansion/CRC rollback; nested/unsupported files; same-basename paths; cancelled/failed concurrent client requests; duplicate clicks; privacy/source metadata; no changes to existing deletion semantics.
