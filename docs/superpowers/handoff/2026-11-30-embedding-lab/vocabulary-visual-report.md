# Saved vocabulary teaching visuals

The saved vocabulary now shows how its starting pieces and fitted rules lead to numbered entries. A length chart uses saved rule byte counts for Byte-pair and Unicode code points for Character. The Character unknown entry has its own count. Length filters combine with text or ID and can be cleared without erasing the text. Lengths of one through eight have individual bars and lengths of nine or more share a labelled group. The table shows at most 300 rows.

A selected saved merge shows its left piece plus right piece leading to the result. Its count is the number of neighbouring pairs counted when the rule was learned. The operand controls use the original revision-aware inspector selection. A matching graph is required to show BPE lengths or construction, and entries remain searchable if the graph is unavailable. The keyboard disclosure defines whitespace and the length units, explains ID use and links to the tokens guide. It describes source search against the current training split.

## Files

- `web/src/features/tokenisers/VocabTable.tsx` integrates the charts, matched lengths, source inspector callback and table states.
- `web/src/features/tokenisers/VocabularyOverview.tsx` renders the summary, chart, reading help and ordered merge.
- `web/src/features/tokenisers/VocabularyOverview.css` contains the styles.
- `web/src/features/tokenisers/VocabularyOverview.test.tsx` covers partial UTF-8, a supplementary code point, the unknown entry, missing graph, keyboard filtering, callback revision, row and bar limits, empty state and retry.
- `web/src/features/tokenisers/TokeniserOrigin.test.tsx` has the Workbench regression test for a mismatched graph and successful reload.

## Verification

The focused RED run failed against the original table. `pnpm --dir web test src/features/tokenisers` passed 48 tests in 6 files after implementation. `pnpm --dir web typecheck`, a Vite production build into the private temporary folder, and `git diff --check -- web/src/features/tokenisers` also exited zero.

Browser plugin unavailable. Playwright Chromium loaded the production build from a separate loopback process against a mode-0700 temporary data folder. The browser flow created an authored private dataset through the normal UI and then fitted both saved tokenisers. The Byte-pair responses contained 263 saved entries and seven matching rules. At 1440 and 390 px in both themes, keyboard controls applied the length filter, combined it with a numeric text filter, opened saved merge 257, followed the left operand in the inspector and cleared the length filter, with focus and width assertions. Character at 390 px dark showed a genuine 27-entry vocabulary, including the moon as U+1F319 and unknown ID 0 separately. The length control excluded ID 0. The help opened and closed with the keyboard, disclosed its code-point explanation and exposed the expected guide destination.

Browser console errors and warnings were absent on the final run. Private fixture setup initially diagnosed a local virtual environment pointing to an old candidate server through its editable install. The final browser run explicitly set `PYTHONPATH` to the current server source, with no change to that environment. The standalone harness and production build log are in the same private evidence directory. The user’s running services and data were untouched. No commits or new dependencies. Full repository gates and independent review remain with the integrating agent. Stale and missing graph, loading, error/retry, partial byte, and oversized result fixtures were covered by tests without separate browser screenshots.

## Evidence

- `1440 light overview` (`/private/tmp/modellab-vocabulary-qa.me3tiP/vocabulary-1440-light.png`)
- `1440 dark overview` (`/private/tmp/modellab-vocabulary-qa.me3tiP/vocabulary-1440-dark.png`)
- `390 light overview` (`/private/tmp/modellab-vocabulary-qa.me3tiP/vocabulary-390-light.png`)
- `390 dark overview` (`/private/tmp/modellab-vocabulary-qa.me3tiP/vocabulary-390-dark.png`)
- `1440 light selected construction` (`/private/tmp/modellab-vocabulary-qa.me3tiP/construction-1440-light.png`)
- `1440 dark selected construction` (`/private/tmp/modellab-vocabulary-qa.me3tiP/construction-1440-dark.png`)
- `390 light selected construction` (`/private/tmp/modellab-vocabulary-qa.me3tiP/construction-390-light.png`)
- `390 dark selected construction` (`/private/tmp/modellab-vocabulary-qa.me3tiP/construction-390-dark.png`)
- `390 dark Character overview` (`/private/tmp/modellab-vocabulary-qa.me3tiP/character-390-dark.png`)

## Diff hashes

Workspace HEAD was `a0fafcf` when recorded. SHA-256 values for the combined scoped patch and changed sources follow.

```text
0bf0d320115594976382b205c2918441ee6b5b0a742944e00d34cd40e2ffbecd  /private/tmp/modellab-vocabulary-qa.me3tiP/change.patch
51240dbba3a1bbdcc15f5b3a7158e5013af3f5f98c17c7ae4ede6f1b44dc317c  VocabTable.tsx
1e866fc0a0be5973598a2c27c9a2f0d57993926f1f748ce4bf8a8ede7a3f658f  VocabularyOverview.tsx
7fef89af6c8ed473f7139b47227c679a69d1313f01e2879088eafdf768f38e14  VocabularyOverview.css
7824fe567da4957d10e0d5de528645b1d5a65b1b5dc3b4699f9d4c32b2bc02d6  VocabularyOverview.test.tsx
6f816ed0e7a88ead8da2453fbbb805d88253b1eb03eee1c3aab64f68692f06c8  TokeniserOrigin.test.tsx
```

## Fix round 1 · bar proportionality

The reviewed chart now gives every row the same three grid columns and displays the exact fractional fill subject to browser pixel rounding. The count stays visible for subpixel fills. Only `VocabularyOverview.css` changed in this round.

The temporary Chromium geometry assertion reproduced the accepted finding before the change. At 1440 px light, the full bar's track was 315.5 px while the three smaller bars had 320 px tracks, and the 1-piece fill measured 2 px. The rebuilt fixture passed the same geometry assertion at all four width and theme combinations. At 390 px in both themes the tracks all measured 158.65625 px, with fills of 158.65625, 2.46875, 1.234375 and 0.609375 px for 256, 4, 2 and 1 pieces respectively. Each fill was within 1/64 px of its expected fraction. The browser also passed the existing keyboard, layout, Byte-pair and Character checks with a clean console. Evidence screenshots above were refreshed after the change.

`pnpm --dir web test src/features/tokenisers` passed 48 tests across 6 files. `pnpm --dir web typecheck`, the temporary Vite production build and scoped `git diff --check` all exited zero. `Red geometry log` (`/private/tmp/modellab-vocabulary-qa.me3tiP/geometry-red.log`) and `green geometry log` (`/private/tmp/modellab-vocabulary-qa.me3tiP/geometry-green.log`) record the private Chromium runs.

SHA-256 after the fix follows.

```text
47ac54f68210fbfe49195e126f65844fed457b49cb782ee2f5d140994c0c2f9b  /private/tmp/modellab-vocabulary-qa.me3tiP/chart-scale-fix.patch
69223c933786f0472a1fa0633a50810c05e1c49d3dffc52edf2321d97d3da070  /private/tmp/modellab-vocabulary-qa.me3tiP/change-final.patch
aaff9ed51e8fba9fe75492cd5808b3b9af27d1f23ff9915829bf44ffe4633855  VocabularyOverview.css
```
