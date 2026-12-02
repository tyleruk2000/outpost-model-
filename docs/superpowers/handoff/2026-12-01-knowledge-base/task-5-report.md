# Task 5 · Knowledge-base lab interface

The implementation is in the shared main checkout. No commit, push, deployment or application restart was made by this task.

## What is present

- The lab opens at `/knowledge`. Saved snapshots, searches, answer attempts and active jobs have their own opaque-ID addresses under it.
- The four stages keep the same document selection, question, search, passage selection and model within the working session. Loading a saved result reads its original evidence. Editing the setup invalidates the current input preview. Prior saved evidence remains readable.
- Preparation uses a ready dataset from Datasets, with a link to the existing manual import screen. The preview and save are separate actions. The view displays both saved split identities, document-local spans, overlap and measured character and byte counts.
- Search uses BM25 or an explicitly pinned scratch embedding checkpoint. It shows searchable candidates, actual word contributions, or the actual encoded prefixes, signed 32-dimensional values and cosine arithmetic. The stored PCA passage map and its numerical table use the receipt's coordinates and share the passage selection with the rank and source views. The two-dimensional map is a visual approximation. Rank comes from full-vector cosine.
- Input preview shows the assembled text and included or omitted passages. Native input displays exact token pieces and the context allowance. Ollama shows the exact submitted roles and options, with internal fit and tokens marked unavailable. Ollama discovery and answer generation require separate user actions. No-match searches require a deliberate switch to model-only.
- Answers preserve the original output, per-arm state, stop reason, source markers, saved measurements and native next-token candidate evidence where available. Search-only, model-only and RAG appear together. Private evidence export is confirmed, deletion previews the exact cascade, and history compares two saved attempts with changed variables labelled.
- Storage links to saved knowledge evidence, and Downloads and tasks links to the running job. The job view can stop active work and open any saved partial attempt.

## Checks

- Wrote interaction tests before the screen existed and observed the expected missing-module failure.
- `pnpm --dir web typecheck` passed after the final visual changes.
- `pnpm --dir web test src/app/Layout.test.tsx src/features/knowledge` passed, 33 tests. The eight knowledge tests include the full request flow, saved history, cancellation, real-shape PCA selection, explicit model-only and Ollama controls, paged comparison and deletion review.
- `pnpm --dir web build` passed before the final coordinate chart and selection refinements. The full web suite at that point passed 1,454 tests and failed on the old navigation inventory. That expectation is updated and passed on the focused rerun. A fresh full web gate after the pause is pending.
- `git diff --check` passed.

## Remaining verification

The Browser plugin was unavailable. The parent task owns the real-data Playwright acceptance and separate dense passage map browser test. Their results, 1440 px and 390 px screenshots in both themes and independent review should be recorded before release. In particular, verify repeated arrow navigation within the map because placing the selected SVG element last for visibility could shift browser focus after a render. The UI retains the full native receipt and explains the microscope's bounds without offering a link that could silently shorten it.
