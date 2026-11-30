# Independent review of code context and colour

## Task 1 integration fix 2

**Approved.** The added-sources ordered list has the accessible name “Sources in
reading order”. The URL consent regression now checks that list, while retaining
its check for the exact cap, the disabled state before consent and the submitted
source data. The Runs regression reads the code element within “The program” and
compares its full text after each pointer selection, including the trailing
newline. This exercises the rendered listing across its syntax spans.

## Task 2 palette

**Changes requested.**

- **P3, unknown paths can announce the wrong current section.**
  `web/src/app/nav.ts:28` uses the first URL segment, so `/experiments` and
  `/experiments/one/extra` both tint the Not found page blue and mark Runs as
  `aria-current="page"`. The recorder is also an exact route, but
  `/recorder/extra` shows Not found with the recorder accent and current link.
  The router declares only `/experiments/:id` and `/recorder` for those features.
  Give unmatched routes the utility fallback and no current link, and cover
  an unknown descendant as well as the existing `/datasets-extra` case.

The six learning accents retain the labels and numbers. Valid detail URLs receive
their section's accent, including guide source and paired experiment pages. The
stylesheet scopes heading, action, navigation and learning-card colours to those
elements. I found no selector or token change that changes chart series, status
meaning, diagram internals or syntax colours. Focus rules remain visible on the
new surfaces. The wrapping rules allow navigation labels and page headings to
break at narrow widths. Rendered keyboard and 390 px checks belong to the root.

The palette files and report match the supplied SHA-256 manifest in the isolated
candidate. Re-running the reported sRGB calculations confirmed all 102 hex
tokens match between system dark and explicit dark. Across both themes the
minimum ratios include 6.18 for navigation numbers and primary labels, 4.87 for
accent text on the stronger wash, 5.42 for the focus ring on a wash, 3.31 for
control borders on a soft tint and 4.52 for unavailable primary labels.

I ran the following targeted checks in the isolated candidate. Seven tests
passed, with 60 outside the filter. A separate React Router match probe confirmed
that the invalid experiment and recorder addresses above select the catch-all
route while `currentNavItem` returns the named section.

```sh
pnpm exec vitest run src/app/Layout.test.tsx src/features/datasets/Sources.test.tsx src/features/runs/Runs.test.tsx -t 'accent|requires express consent to the reported cap|uses the loss chart'
python3 /tmp/modellab-task-2-contrast.py
```
