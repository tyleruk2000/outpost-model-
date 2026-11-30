# Task 2: More colour throughout the lab

Read Task 2 of `docs/superpowers/plans/2026-11-30-code-context.md` and the linked
design. The owner explicitly requested much more colour across the app, while
learning remains the purpose. Task 1 supplies source syntax colours and labelled
input/operation/output diagrams; preserve these and their verified contrast.

Use the existing layout, components and local CSS. Choose a coherent richer
palette through semantic tokens, not one-off literal colours. The implementation
choice is delegated: no new design approval or visual companion question needed.
This is a shared UI colour pass, not a navigation redesign or a new feature.

## Concrete scope

- Give the six existing main learning sections recognisable colour accents in
  navigation, current page headings and primary actions. Retain their names and
  step numbers. Utility pages should also feel part of the palette. A route's
  detail pages retain its section identity. New future routes have a safe fallback.
- Apply tinted surfaces and strong, readable labelled accents to existing shared
  learning-flow and guide cards, teaching panel borders and page chrome. Use enough
  colour that datasets, tokenisers, Train, Runs, Explore, Chat, Guides and recorder
  visibly change. Do not turn every paragraph into coloured text.
- Preserve status colours as status, numerical chart scales and source syntax
  meaning. Do not assign colour alone to a state or change plotted measurements.
- Both light and dark themes, including system Auto, must match. Keep text/focus
  contrast and disabled controls distinguishable. Use all values through tokens.
  No animation, external fonts, assets, packages or calls are needed.
- Keep layout and keyboard behaviour. At390px, no page overflow. Test long labels
  and the existing horizontally wrapped phone navigation. No global CSS selector
  may accidentally recolour diagram SVG internals or code tokens.

## Ownership and boundaries

Own `web/src/app/tokens.css`, `Layout.tsx`, `Layout.css`, `nav.ts`, relevant shared
`base.css`/`controls.css`, `components/Page.css`, `LearningFlow.css`,
`LearningGuide.css`, and narrow teaching-panel chrome in `ExplainPanel.css`.
New small theme utility and corresponding focused tests are allowed. Avoid dataset
form/origin CSS and files: the MCP importer owns them. Avoid API types, backend,
source rendering, recorder-specific feature logic and n-gram code. Coordinate any
extra file ownership first. Root owns builds/full gates and commits.

## Verification and report

Run existing focused layout/theme/component tests and typecheck. A reversible
colour-only change does not need tests that merely copy CSS declarations. Test new
route mapping behaviour if introduced. Compute and document actual contrast pairs
for text on new surfaces and focus/controls in both themes. Root will run the
finished app in Chromium and inspect desktop/phone screenshots across sections.

Write `task-2-report.md` beside this brief with exact changed paths, choices,
commands/results and any concerns, then freeze for independent review. No
subagents, Beads, commits or modification of the running owner preview.
