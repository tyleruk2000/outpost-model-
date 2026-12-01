# Contextual help: shared control and dataset teaching

The owner now prioritises teaching the existing app over more embedding/RAG
integration. Read `docs/superpowers/specs/2026-12-01-contextual-learning-help-design.md`
and Task2 of `docs/superpowers/plans/2026-12-01-contextual-learning-help.md`.
This is the first implementation group. Other pages wait for the reviewed
shared control. Main005d267 is authorised; preserve unrelated optional work.

## Owned files

Create `web/src/components/ContextHelp.tsx`, `.css` and `.test.tsx`.
Own `web/src/features/datasets/DataViewer.tsx`, DataViewer.css/test,
PipelineProcessor.tsx, processor.css, Pipeline.test.tsx, DatasetDetail.tsx
and focused tests for that detail wiring. Add a narrowly scoped dataset
teaching module if helpful; report its path before editing it.
No edits to API/server, shared guide catalogues, README/glossary or other
features. Root owns those. No new dependencies, commits or subagents.

## Shared pattern

Use a small semantic question-mark/help button with an accessible name that
includes its term, `aria-expanded` and `aria-controls`. Icon is decorative.
Opening renders a labelled in-flow panel: no portal, hover-only tooltip,
automatic fetch or state change beyond visibility. Preserve focus on the
button; Escape closes from inside and returns focus to the button. A local
guide link can be reached by keyboard. Keep the panel within its parent's
width; use existing type/colour/spacing tokens and restrained styling.

Suggested small API: `ContextHelp({term, children})`; children are local JSX
with headings/prose/links. Avoid a generic global content/tooltip framework.
Place it next to an existing heading/label in a wrapper, never inside an
input's label or another interactive element. The control's existing
accessible name must remain unchanged. A short visible explanation belongs
under important choices; do not hide the entire meaning behind an icon.

## Dataset View data

At `Dataset split`, immediately explain the selected split. Training text
supplies practice examples whose predictions change learned weights during
training; validation is held back to check predictions without updating
weights. Browsing either does not train. Give a compact visual showing
saved text branching to practice/update and held-back/check; both are text
until encoded with the chosen tokeniser. No invented percentages or counts.
Help opens deeper why, how comparison works, limits of lower validation loss,
and the linked concept/data guide. Make this understandable in the standalone
dataset viewer and the tokeniser's source viewer. Preserve paging, split,
source selection, selected token/origin and unknown-piece evidence.

## Text preparation stages

The existing Extract/Clean/Split/Save visual needs an expandable explanation
for each stage. Keep its concise visual first, with selectable help/depth
below or in each stage's own disclosure. For each stage include:

- What goes in and what comes out.
- Why it exists and what can go wrong if ignored.
- What this lab actually does, with correct source/cleaning/split evidence.
- A small concrete example clearly labelled as illustrative.
- How a real project uses the idea, and where to inspect this saved result.

Read the actual reader/cleaning/build and Pipeline evidence before writing.
Extraction converts supported source formats into usable text; it is not
always OCR. Cleaning applies selected rules, not an implicit universal
quality cure; removing duplicates/formatting can also remove useful material.
Do not claim a rule ran when it was not selected. Splitting follows the
actual recorded processor/history: new ordinary documents use the per-document
last-tenth rule, imported stored splits can be retained, legacy conversion
and mixed/unknown history must keep their current distinctions. Explain
real-world whole-document/family/time splits and leakage without pretending
the lab already applies them to ordinary datasets. Saving records retains
prepared text and provenance for viewing/tokenisation; it does not train,
store already learned facts or automatically update an existing model.

Training/validation labels in DatasetDetail should use the same explanations
without duplicating a full wall of prose. Reuse the local shared content where
appropriate. Guide links must exist already; root can add a precise guide
anchor later if necessary.

## Verification

Meaningful focused tests for local help/no network, keyboard focus/Escape,
unchanged field accessible names and selected split. Test dynamic split
teaching for newPython/newSpark, preserved import, mixed/converted and unknown
old records so explanations cannot regress the reviewed Pipeline semantics.
Use existing Vitest/test fixtures; include retained data-viewer/token-origin
behaviour. Real Chromium checks on a private authored fixture at1440and390,
light/dark, with no page overflow. Do not change the live app or owner data.
Browser plugin absent; existing local Playwright is approved. You may use a
frozen candidate/private server with explicit PYTHONPATH and installed deps.
Keep stdout/logs free of private source text. Stop/reap your own server.

Report API, authored content, exact paths/diff/hashes, RED/GREEN and actual
browser evidence at `/private/tmp/modellab-context-help-datasets-report.md`.
Independent review precedes reuse across the app. Return remaining glossary
terms for the root rather than editing shared docs.
