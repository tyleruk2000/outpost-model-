# Code context and colour implementation plan

> **For agentic workers:** Use subagent-driven-development and focused TDD.

**Goal:** Make source excerpts understandable within a real application and make
the interface more visual and colourful.

**Architecture:** Shared excerpt context and safe source rendering; responsive
teaching panels; semantic theme tokens and shared application styling.

**Tech stack:** Existing React, TypeScript, CSS tokens and local browser tests.

**Spec:** `docs/superpowers/specs/2026-11-30-code-context-design.md`.

## Global constraints

- British spelling, plain language and accurate claims grounded in actual code.
- No Outpost edits, network on mount or external rendering service.
- All colours and type from tokens; both themes; keyboard and 390 px support.
- Preserve source text, copy behaviour, error/retry and walkthrough line selection.
- No commits by workers; root owns independent review and shared gates.

## Review focus

- Missing or wrong context: audit every excerpt against its real caller and output.
- Long source and filenames: no page overflow at 390 px.
- String content resembling HTML: render text without execution.
- Walkthrough selected line: remains visible after source or line changes.
- Theme contrast: inspect actual highlighted code and controls in both themes.

## Task 1: Code in context, diagrams and optional coloured detail

Ownership: `web/src/components/ExplainPanel*`, `CodeExcerpt*`, `ReproduceBody*`,
new shared source-rendering components, `web/src/content/explain*`,
`web/src/features/guides/GuideMarkdown*`, relevant guide CSS and tests, additive
code/diagram tokens in `web/src/app/tokens.css`, docs explaining this feature.
Do not edit dataset source forms, recorder or n-gram product files.

- [ ] Trace every excerpt used by ExplainPanel and write typed context metadata
  with trigger, location, input, operation, output and next step.
- [ ] Add meaningful tests for complete context coverage, disclosure, source
  fidelity, hostile strings, multiline strings and selected-line behaviour.
- [ ] Implement the responsive prose/diagram layout and source explanation.
- [ ] Implement shared safe syntax colouring and accessible collapse behaviour.
- [ ] Run focused component/content tests and typecheck; report changed paths
  and exact verification. Root arranges independent review and browser checks.

## Task 2: Richer colour across the application

Ownership: `web/src/app/tokens.css`, shared layout/navigation/control CSS and
components, relevant visualisation chrome (not numerical chart scales).

- [ ] Audit shared components and select labelled semantic learning-stage colours.
- [ ] Apply palette to visible navigation, headings, primary actions and teaching
  diagrams in both themes. Update the old monochrome design comment.
- [ ] Check contrast, keyboard focus and both-theme desktop/phone pages in browser.
- [ ] Independently review, run shared gates and deploy a reviewed snapshot.
