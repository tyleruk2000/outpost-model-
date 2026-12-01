# Saved vocabulary visual teaching

Implement Task 6 of docs/superpowers/plans/2026-12-01-contextual-learning-help.md.
Owner authorises this teaching work and routine implementation choices.

Own ONLY VocabTable.tsx, new VocabularyOverview.tsx/.css/.test.tsx under
web/src/features/tokenisers, and focused tokeniser tests if needed. Root owns
glossary/README/catalogue; another agent owns dataset/shared help files.
No commits, new dependencies, subagents, live data mutations or service changes.

Read VocabTable, tokeniserOriginModel, TokeniserDetail Workbench and existing
tests first. Use saved vocab and matching graph already passed to VocabTable.
A graph is only supplied after matching revision checks. Piece length uses
pieceLength(graph,id), not decoded text length (partial UTF-8 bytes exist).
BPE base IDs 0..255 each one byte; learned pieces are recorded merges. Character
ID0 is unknown, remaining characters use Unicode code points, not UTF-16 units.

Above table show compact visual starting-pieces→learned-rules→saved-vocabulary
flow and size-distribution bars with explicit unit/count labels and equivalent
text. Bars should be keyboard buttons filtering the table by length, with
clear reset; combine existing text filter. Keep maximum rendered rows300.
Missing graph means unavailable BPE sizes, not zero; still show truthful counts.
Selected learned piece can show ordered left + right → result with existing
selection/inspector callbacks; no duplicate ancestry engine. Actual pair count
is the recorded count at that merge, not current dataset occurrences. Present
current source matching as current data, not an original fitting snapshot.
Define bytes/IDs/codepoints/whitespace at use; existing guideHref for links.
No all-vocab tiles or unbounded graph DOM; memoise O(n) summaries. Preserve
loading/error/retry/empty/mismatch and selection revisions.

Use relevant React/frontend/TDD skills. Test meaningful sizes, Unicode, special
unknown, missing graph, keyboard filtering, callback revision and bounded rows.
Check private/authored fixture browser at1440/390 both themes if practical;
report exactly what was run/source-only. Existing Playwright available.
Report /private/tmp/modellab-vocabulary-visual-report.md with file list, focused
tests, diff hashes, screenshots paths and limitations. Root integrates/reviews.
