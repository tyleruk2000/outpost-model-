### Task 21: Datasets — sources and statistics

**Files:** Modify `web/src/features/datasets/*`; create `Sources.tsx`, `Stats.tsx`; `api/client.ts` (multipart upload with progress); explain topic `datasets_sources`; tests.

**Behaviour:** The new-dataset form builds a list of sources: add a folder (path, extra extensions as chips), a web address, a public text from the list (with its size and licence shown), upload files (drag and drop or picker, progress per file, size limit stated), paste text (title and text), or the built-in sample; any mixture; remove a source before creating. The detail page lists sources with what was taken from each, skipped files with reasons, and a data explorer: statistics (characters, words, lines, distinct characters), commonest characters and words, a word-frequency curve against rank (the Zipf plot, log-log), the distribution of line and file lengths, a search box that finds a word or phrase in the text with its contexts, and a per-file breakdown with the note on what a model can learn from this much text. The Outpost guides stay the suggested first folder.

- [ ] **Step 1: Failing tests:** adding three kinds of source posts them in order; an upload posts multipart and its returned id is used; `upload_too_large` shows the limit; removing a source removes it from the request; the detail page renders sources and stats; states.
- [ ] **Step 2:** Run, fail, implement, pass; typecheck, build; browser check. Commit.

