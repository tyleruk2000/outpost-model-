# Task 2 — colour across the lab

The existing six navigation numbers now carry the same accents as their current
page titles and primary actions. Datasets uses teal, Tokenisers violet, Train
amber, Runs blue, Explore plum and Chat olive. The Outpost recorder uses cyan
and the other utilities share the lab's indigo. Detail routes inherit their
section, including the paired experiment under Runs. Unknown routes use the
utility accent and leave all navigation links unselected. The current link has
both a coloured edge and a bolder label, with `aria-current` for assistive
technology.

The header and sidebar carry a soft indigo tint. Page headings have a tinted
band, while teaching panels and guide cards use a soft surface and a stronger
accent rule. Each labelled learning-flow step gets a tint and an accent rule.
The Guides catalogue and reader contents cards use the same treatment. The
recorder carries its cyan into its view tabs, introduction and section headings.
The page header and its actions can wrap at the existing phone breakpoint, and
long navigation or heading text can break within its available width.

Primary actions use the accent on enabled controls and a neutral surface and
outline when disabled, including focusable controls marked `aria-disabled`.
The theme switch's selected option uses an underlined label. Shared focus,
status, chart, code syntax and diagram colours keep their existing tokens.
The new section accent is scoped separately from those values. The dark hex
tokens in the Auto and explicit theme rules are identical. No copy,
dependencies, assets, external requests or new motion were introduced.

## Contrast

Ratios below are WCAG sRGB calculations from the CSS values. The soft tint
mixes 5.5% accent into the panel colour, while the stronger wash uses 16%.
Tables give minimums across all eight accents, including the utility fallback.

| Pair | Light | Dark |
|---|---:|---:|
| Primary-action label and navigation number on the accent fill | 6.18 | 7.23 |
| Primary-action label on its hover fill | 7.40 | 8.18 |
| Section accent on a soft teaching surface | 5.71 | 6.26 |
| Section accent on the stronger wash | 4.87 | 5.20 |
| Secondary text on the wash | 5.73 | 5.00 |
| Underlined link text on the wash | 6.99 | 5.76 |
| Focus ring on the wash | 5.42 | 5.76 |
| Control border on a softly tinted surface | 3.53 | 3.31 |
| Page action border against the wash | 4.00 | 3.48 |
| Sidebar metadata on its tinted background | 4.55 | 5.27 |
| Active theme text on the selected fill | 7.30 | 6.66 |
| Focus ring inside the active theme option | 5.66 | 6.66 |
| Disabled primary-action label on its surface | 4.52 | 5.79 |
| Disabled primary-action border on its surface | 3.30 | 4.10 |

## Verification

The five new navigation cases failed before the mapping was added and passed
afterwards. They cover the six labelled accents, switching sections, a dataset
detail, a paired experiment, a guide source file, a case-insensitive recorder
URL and the fallback for a similarly named unknown route.

```sh
pnpm --dir web exec vitest run src/app/Layout.test.tsx -t 'accent'
pnpm --dir web exec vitest run src/app/{Layout,App,HardwareMeter}.test.tsx src/app/theme.test.ts src/components/{ExplainPanel,ExplainPanel.retry,StateViews,CodeExcerpt}.test.tsx src/features/{datasets/Datasets,datasets/Sources,tokenisers/Tokenisers,train/Train,runs/Runs,explore/Explore,chat/Chat,guides/Guides,guides/GuideMarkdown,recorder/RecorderScreen,learn/LearningPath}.test.tsx
pnpm --dir web typecheck
git diff --check
python3 /tmp/modellab-task-2-contrast.py
```

The focused run passed all 284 tests in 19 files. The whitespace and colour
calculations passed. The initial broader run exposed the old exact-text lookup
for `print(20)` in Runs, which the Task 1 author updated to check across the
syntax spans before this 284-test run. The contrast script lives in `/tmp`.
TypeScript passed after the core palette change. The latest integrated rerun
reported two `TS18048` errors for a possibly undefined value in the concurrent
MCP importer's `OutpostMcpSource.tsx` at line 31. The parent notified that task's
owner and will check TypeScript again in the isolated UI snapshot.

The parent task owns the live Chromium desktop and 390 px checks, including
wrapped navigation and long labels, focus, both explicit themes and system Auto.
The Browser plugin was unavailable to this worker. Full gates, independent
review and any preview update belong to the parent task.

## Changed paths

```text
web/src/app/Layout.css
web/src/app/Layout.test.tsx
web/src/app/Layout.tsx
web/src/app/base.css
web/src/app/controls.css
web/src/app/nav.ts
web/src/app/tokens.css
web/src/components/ExplainPanel.css
web/src/components/LearningFlow.css
web/src/components/LearningGuide.css
web/src/components/Page.css
web/src/features/guides/guides.css
web/src/features/recorder/recorder.css
docs/superpowers/handoff/2026-11-30-code-context/task-2-report.md
```

The parent approved the additional CSS-only tint on the Guides cards and
recorder chrome. `tokens.css`, `ExplainPanel.css` and `guides.css` also contain
Task 1 edits in the combined snapshot.

## Review fix 1 — unknown routes

The Layout regressions render the real Not found page for `/experiments`,
`/experiments/example/extra`, `/recorder/extra`, `/guides/one/extra` and
`/datasets-extra`. Four initially failed because a matching first segment marked
a navigation link current. `web/src/app/nav.ts` now matches the full address
using React Router and each section's route patterns. Recognised detail routes
include `/experiments/:id` under Runs, the run timeline, download details and
guide source paths. The previous wildcard behaviour of Train, Explore and Chat
follows their existing route declarations. An unknown route gets the utility
accent and leaves every main navigation link unselected.

The accent filter passed all 11 cases after the fix. The full focused app run
passed 50 tests across four files. TypeScript and the whitespace check passed.
The only code changes in this follow-up are `web/src/app/nav.ts` and
`web/src/app/Layout.test.tsx`.

```sh
pnpm --dir web exec vitest run src/app/Layout.test.tsx -t 'accent'
pnpm --dir web exec vitest run src/app/{Layout,App,HardwareMeter}.test.tsx src/app/theme.test.ts
pnpm --dir web typecheck
git diff --check
```

## Integration fix — recorder route test

The full web test run exposed an exact object comparison in
`web/src/features/recorder/RecorderRoute.test.ts`. The recorder's navigation
entry gained an accent field. The test now checks the recorder's path, label
and utility placement with `objectContaining` and still checks that a saved
capture address resolves to the lazy recorder screen. The original web run had
1,035 passing tests and this single failure. The focused recorder route test
and the whitespace check passed after the test update.

```sh
pnpm --dir web exec vitest run src/features/recorder/RecorderRoute.test.ts
git diff --check
```

## Mobile follow-up — dataset catalogue

The 390 px preview showed dataset names and the Private badge split into short
fragments in the first table column. `web/src/features/datasets/datasets.css`
gives the catalogue's name column a 12 rem minimum and keeps Private on one
line. The existing sideways scroll region accommodates the wider table.
Long names can still wrap within the cell.

Both focused files passed all 15 tests. TypeScript and the whitespace check
passed. The worker's local verification environment denied the spare preview
port and blocked Chromium's macOS startup. The parent owns verification of
the full page at 390 px.

```sh
pnpm --dir web exec vitest run src/features/datasets/Datasets.test.tsx src/components/TableScroll.test.tsx
pnpm --dir web typecheck
git diff --check
```

The next 390 px preview showed readable names and badges, with some rows still
about 150 px tall. The off-screen Text from cell held a 47-character source
label in a narrow column. The catalogue now gives that column a 16 rem minimum
so those labels can wrap across fewer lines. The Made column uses the existing
single-line date style. The same two test files passed all 15 cases after the
second CSS edit, and `git diff --check` passed. The parent is checking the final
row heights and horizontal scrolling in the running page.
