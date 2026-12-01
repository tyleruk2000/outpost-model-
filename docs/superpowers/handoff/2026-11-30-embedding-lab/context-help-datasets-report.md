# Contextual help and dataset teaching

Implemented on the shared worktree at base `005d267`. Changes need independent review before the reusable control is applied elsewhere.

## Shared control

`ContextHelp({ term: string, children: ReactNode })` renders a small semantic question-mark button. Its accessible name is `Help with ${term}`, with decorative glyph, `aria-expanded`, stable `aria-controls` and a labelled in-flow region (`About ${term}`). Click, Space or Enter toggles the panel. Focus stays on the button when it opens; Tab can reach guide links; Escape from the button or a descendant closes it and returns focus. Children mount only while open. It contains no loading, request, settings, portal or global event wiring. Place the button outside any interactive ancestry. The optional `.context-help-row` wrapper accepts a heading or field label followed by `ContextHelp` and puts the panel on a separate full-width grid row within the parent.

## Dataset teaching

- View data labels the setting explicitly and immediately updates the select's visible accessible description for practice versus held-back checking. A diagram branches saved text into the two uses without percentages. A short note covers browsing and encoding. The same component serves the standalone view and tokeniser source view, so tokenisation still requires the explicit action. Overview puts the same meanings and help next to actual saved totals.
- Expanded split help explains why held-back text matters, what Runs measures on actual next pieces and what separate tests are required to assess usefulness or factual accuracy. The links go to the current data workflow split section and the loss guide.
- Pipeline keeps the visual first and adds keyboard-operable native disclosures, one open at a time, below it. Extraction covers source reading, HTML markup, PDF text layers and missing text. Cleaning covers chosen rules, no-rules and missing-history states, trade-offs, and where to see actual cleaning evidence. Saving covers text, row origin and character position, why retaining the source matters, and when training starts.
- Split copy uses distinct cases for ordinary Python, ordinary Spark evidenced by the rule or a valid receipt, imports preserving labelled rows with any new documents using Python, converted legacy text (including a mixed rule present on the converted manifest), and unknown historical rules. Rounded-down final-tenth and fewer-than-ten cases are explained for ordinary builds. Whole manuals and versions grouped together, time splits and duplicate leakage are described as real-world choices. Examples are marked illustrative throughout.
- Sources checked in the worktree: `server/modellab/datasets/{extract,cleaning,build_process,export_read,store,records,pages}.py`, `examples/data_tools/spark/process.py`, `server/modellab/training/loop.py`, existing Pipeline and Dataset detail evidence, `docs/data-pipeline.md`, and `docs/real-world/data-workflow.md`. No API, server, guide catalogue, README or glossary files were changed.

## Verification

- RED before writing components: `/private/tmp/modellab-context-help-red.log`. Dataset and Pipeline added tests reported 10 failures and the shared-control suite could not import the missing component. Existing 23 tests in the run passed.
- GREEN: `pnpm --dir web test src/components/ContextHelp.test.tsx src/features/datasets/DataViewer.test.tsx src/features/datasets/Pipeline.test.tsx src/features/tokenisers/TokeniserOrigin.test.tsx` passed 42 tests in four files. `pnpm --dir web typecheck`, the Vite production build into an isolated output directory, and the scoped `git diff --check` passed.
- A full web run of the shared worktree passed 1,203 of 1,205 tests. Both failures were concurrent guide integration: `docs/chat-by-hand.md` was present while absent from the guide catalogue. Full web needs a re-run once the root finishes catalogue work. The focused verification uses the final UI sources. Server suite belongs to the integration gate and was not run here.
- The Browser plugin was unavailable. Existing Playwright Chromium drove a real local application with isolated build and authored private data at `http://127.0.0.1:60837`. All four 1440×900/390×900 and light/dark combinations passed the same checks. The live app was not used. The child server was stopped and reaped.
- The browser checked normal navigation into Overview and View data, the saved character text against the API-created fixture, paging, validation description and saved data retained through help, actual guide route and anchor, Tab/Escape focus, real Python Pipeline and its four stage disclosures, and selecting an actual unknown Character token from a Validation excerpt. Opening and closing help preserved the excerpt, split and unknown selection and sent no new API requests. No console warning/error, page error, off-origin request or horizontal document overflow was observed on any tested surface. Normal vertical document scrolling remains part of the app shell.
- Existing Vitest fixtures exercise Spark and historic import/conversion/unknown cases. The real browser fixture exercised an ordinary Python dataset and Character tokeniser. Related TokeniserOrigin regressions remain green.
- Browser script and logs: `/private/tmp/modellab-context-help-fixture/browser.mjs`, `/private/tmp/modellab-context-help-browser.log`. Authored-only screenshot evidence: `/private/tmp/modellab-context-help-fixture/screenshots` with 12 images. Useful representative views are `view-data-1440-light.png`, `split-help-390-dark.png`, `pipeline-split-1440-light.png` and `pipeline-split-390-light.png`.

## Glossary follow-up for root

Add or link **Text extraction** (turn a supported source into text for preparation) and **Text layer (PDF)** (the selectable text saved in a PDF apart from the picture of each page, which the lab reads without recognising letters in images). The glossary already covers data leakage, split, training split, validation split, parameter/weight, token IDs and loss.

## Exact scoped changes

Patch: `/private/tmp/modellab-context-help-datasets.diff`. Git blob hashes below cover the reviewed candidate files. No commits were made.

| Path | Base blob | Candidate blob |
| --- | --- | --- |
| `web/src/components/ContextHelp.tsx` | `new file` | `c5a58a326a0e3ba7d1bc48fb2064d4255b75e7e8` |
| `web/src/components/ContextHelp.css` | `new file` | `44f8992eea14f9fca8eee53413016a2e0681d71e` |
| `web/src/components/ContextHelp.test.tsx` | `new file` | `af97064df4f795be66840b66577f56cf69eab935` |
| `web/src/features/datasets/DatasetTeaching.tsx` | `new file` | `b57fbf01f64214a1a4a43a6b5cbd64eb7b1f8f95` |
| `web/src/features/datasets/DataViewer.tsx` | `cbec02bb72d1b6ccfcdbb71202a0e72a2491b40c` | `af140c583f87d7a32dc1efd36dd71297be900d2a` |
| `web/src/features/datasets/DataViewer.css` | `99f85fd546b732dec13db2299772f31ed27b113a` | `e50e8c4482d55694e34e2c34594d80d473121086` |
| `web/src/features/datasets/DataViewer.test.tsx` | `6c5c820e1b33fdf40a3f47cedecd02c023dc0b31` | `175a228dc5e2534dfec2357fcde88e2c7139819a` |
| `web/src/features/datasets/DatasetDetail.tsx` | `db679532e6e5c817446ae5f7fd1ef532264b49e8` | `31bedd658a753982d82611dc0c08816b5d92a373` |
| `web/src/features/datasets/PipelineProcessor.tsx` | `4389545cdb9ffed21760dde04d1c2d874ea14e6b` | `3fb3918024d2a35a9acff2ad0f6d38fe7698c971` |
| `web/src/features/datasets/processor.css` | `cd3ece415e0d7aaf614462b7c34d9fe0f88f51c3` | `01a1dd155fb6338ebcd99ea2bf930061822377fc` |
| `web/src/features/datasets/Pipeline.test.tsx` | `e9233d3f3a46e521b810cd0149fddeab592a23a7` | `e6f53ef129a1b0e4a924ae899b8ad9ac8a39e536` |

## Fix round 1

- **Ordinary imported cuts.** The text preparation and split evidence now detect non-empty `sources[].imported_from` together with a recorded empty cleaning step list. A regular import keeps its per-document split points, and any newly supplied documents use Python's ordinary rule. If cleaning ran, the ordinary rule can describe a fresh split when explicitly recorded. Missing cleaning history leaves the import's treatment uncertain. Converted legacy text and explicit retained historical rows still take precedence. The same provenance helper prevents the older, contradictory default rule from appearing under Records on disk and in Overview.
- **Historical rule prose.** “Split with Python” and its final-tenth example require the canonical saved statement, document unit, 0.1 fraction and null seed. Valid Spark receipts still independently establish the Spark method. Arbitrary historical prose at 0.1 is handled as saved split evidence without a final-tenth claim.
- **RED:** `pnpm --dir web test src/features/datasets/DataViewer.test.tsx src/features/datasets/Pipeline.test.tsx` reported 5 failures and 35 passes before implementation. Failures cover old rule prose, retained imported 75/25 records, unavailable import cleaning history and Overview's retained and unavailable states. Log: `/private/tmp/modellab-context-help-fix1-red.log`.
- **GREEN:** `pnpm --dir web test src/components/ContextHelp.test.tsx src/features/datasets/DataViewer.test.tsx src/features/datasets/Pipeline.test.tsx src/features/tokenisers/TokeniserOrigin.test.tsx` passed 50 tests in four files. `pnpm --dir web typecheck` and scoped `git diff --check` passed. Log: `/private/tmp/modellab-context-help-fix1-green.log`.
- **Actual 75/25 round trip:** `PYTHONPATH="$PWD/server" server/.venv/bin/python /private/tmp/modellab-context-help-import-75-25.py` wrote a private v1 Parquet export with two saved parts. The production export reader reported a 75-character cut and no stored row marker. The production builder kept the exact 75/25 text byte-for-byte and wrote the ordinary default rule with zero cleaning steps. The end-to-end front-end component fixtures match that public shape. Script output `/private/tmp/modellab-context-help-fix1-backend.log`. No services or live data were used in this round.
- **Patch and hashes:** Round-only unified diff `/private/tmp/modellab-context-help-datasets-fix1.diff` reverse-applies in check mode. Complete updated scoped patch `/private/tmp/modellab-context-help-datasets-fix1-candidate.diff`. Previous patch remains at the path above. Blob hashes for files not listed below are unchanged from the earlier candidate. No commits were made.

| Path | Before fix blob | After fix blob |
| --- | --- | --- |
| `web/src/features/datasets/DatasetSplitNote.tsx` | `5e3ca3a29577101769efc2d4df584fe5df353ab7` | `5e673fc790d7becefa883da0162b662768412967` |
| `web/src/features/datasets/PipelineProcessor.tsx` | `3fb3918024d2a35a9acff2ad0f6d38fe7698c971` | `6a56e7bbaef22254812909b12158584682a8a2a6` |
| `web/src/features/datasets/Pipeline.test.tsx` | `e6f53ef129a1b0e4a924ae899b8ad9ac8a39e536` | `94498050c39ae7163a46925c47b6dacd5629be90` |
| `web/src/features/datasets/DataViewer.test.tsx` | `175a228dc5e2534dfec2357fcde88e2c7139819a` | `bfe2edb117d82fa1ccc08db4755e6e1673b52380` |
