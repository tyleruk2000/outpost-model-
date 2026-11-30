# Independent review of Task 1

**Verdict — changes requested.** One keyboard regression needs a fix and a focused recheck. The application-wide palette belongs to Task 2.

## P2 — the walkthrough loses focus when the reader advances from the source disclosure

`web/src/components/CodeExcerpt.tsx:20` keys the entire disclosure by the selected line. The walkthrough handles Left and Right from its summary at `web/src/features/explore/Walkthrough.tsx:127`. With focus on “Read the embeddings code”, pressing Right advances from token lookup to position lookup. React replaces the focused summary, leaving focus on the document body. A second Right therefore misses the walkthrough and the reader stays on position lookup. This also interrupts a keyboard reader who closes the code, then advances a step.

I reproduced this with the real Walkthrough component and its existing trace fixture in a temporary copy. After the first Right, `document.activeElement.tagName` was `BODY`. After the second, the current step was still `pos_emb` instead of `add_emb`. Preserve a focused control inside the walkthrough as the selection changes, including when a different excerpt loads. Add a regression that sends two consecutive arrows from the summary, checks focus, and verifies that the newly marked source line appears. Retain Enter and Space for folding.

## Evidence

- All 26 reviewed paths matched the supplied SHA-256 manifest. I compared the isolated diff with the plan, design and report. The shared API change adds the optional excerpt line map.
- I checked the 28 context entries against the marked code and caller paths for dataset preparation, storage, tokenisers, training, inspection and chat. The 42 panel references resolve to 27 distinct excerpts. The optimiser is also covered for One step. The examples and topic-specific notes distinguish training losses from token surprise and sampling probabilities from drawing a token.
- I compared every served excerpt row with its original file line after allowing for the documented dedenting and step-marker removal. Both BPE excerpts contain gaps, and all 21 walkthrough markers resolve to displayed source rows. The One step forward matcher finds the actual cross-entropy return.
- The shared renderer emits React text nodes and fixed colour classes. Source numbers sit outside the code element. Guide and reproduction copy buttons use the source string. I inspected the existing multiline, hostile-text, disclosure, retry and line-range tests. The author reported 92 focused web tests, 58 server tests and a passing TypeScript check.
- The root's Chromium evidence at 1440 and 390 pixels in both themes confirms native Enter/Space toggling, exact manual selection of the displayed dataset excerpt, aligned gutters and no page overflow or page errors on the checked pages. The separate walkthrough keyboard regression above exercises an additional interaction.
