# Task 1 keyboard fix re-review

**Approved.** The original P2 is closed. I found no additional issue in the two-file fix.

The walkthrough now keeps the same native summary when the selected line changes and while a different excerpt loads. The reader can fold the source, press Right twice, and reach the third embeddings step with focus still on the summary and the new source line marked. When navigation crosses into an uncached excerpt, the old listing disappears, loading feedback remains visible and the marked row appears when the request finishes. A failed request still exposes its retry control outside the disclosure. The change preserves the initially folded state for explanatory source.

I independently ran `pnpm --dir web exec vitest run src/features/explore/Walkthrough.test.tsx -t 'source summary'`. Both regressions passed. They exercise successive Rights from a folded disclosure and a delayed excerpt followed by Left back to the previous step. The browser replay and shared gates are recorded by the root separately.
