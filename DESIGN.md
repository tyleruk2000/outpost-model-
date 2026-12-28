---
name: Model lab
description: A local teaching app that shows how language models are trained, using the person's own data.
colors:
  surface-page: "#f7f6f3"
  surface-panel: "#ffffff"
  surface-selected: "#e4e7f7"
  ink-1: "#1b1b19"
  ink-2: "#57564f"
  ink-3: "#67655e"
  accent: "#3f4bc4"
  accent-ink: "#333da3"
  status-danger: "#d03a3b"
  series-1: "#2a78d6"
typography:
  title:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "1.375rem"
    fontWeight: 600
    lineHeight: 1.25
  body:
    fontFamily: "system-ui, -apple-system, Segoe UI, Roboto, Helvetica Neue, Arial, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  sm: "2px"
  md: "4px"
  lg: "6px"
spacing:
  "2": "4px"
  "3": "8px"
  "4": "12px"
  "5": "16px"
  "6": "24px"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.surface-panel}"
    rounded: "{rounded.md}"
    height: "32px"
  button-secondary:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.ink-1}"
    rounded: "{rounded.md}"
    height: "32px"
---

# Design System: Model lab

`web/src/app/tokens.css` is the source of truth. The values above are the light theme,
for tools that read this file; if they ever differ, the CSS wins. Both themes are
defined there, once each. Class names are given because the next person changing the
app needs them.

## Overview

A calm, neutral workbench that puts the picture and the person's real data first. The
interface is grey and ink; colour is spent on data, status and one accent per screen.
Dense like a tool (13px body), but every visual explains itself beside it. System fonts
only, nothing downloaded.

**The Neutral Frame Rule.** Colour is for data and status. The interface itself (panels,
headings, labels, borders) is neutral. The section accent marks where you are (page
title, menu, primary button), and nothing else. A chosen control inside a section takes
the shared accent, like links and keyboard focus: the selected surface is that accent's
tint, so one look reads as "chosen" on every screen (Buttons, On).

## Colors

- **Surfaces** run outwards: page `--surface-page`, panel `--surface-panel`, sunken
  wells `--surface-sunken`, hover `--surface-hover`, selected `--surface-selected`.
- **Inks**: `--ink-1` text, `--ink-2` secondary text and chart labels, `--ink-3` hints
  and placeholders. All three pass 4.5:1 on every surface, in both themes, including
  the selected and accent-wash surfaces.
- **Section accents** (`--section-datasets` ... `--section-recorder`) identify the six
  learning steps and the recorder; other screens use `--accent`. Each page's
  `--section-accent`, `--section-wash`, `--section-surface` and `--section-line` resolve
  from `data-section-accent`. A chosen control is never in the section accent; it takes
  `--accent`, `--accent-ink` and `--surface-selected` on every screen.
- **Status**: `--status-{ok,warn,danger,info}` for a dot or bar, `-ink` for text, `-wash`
  for a background. Always with a word; never colour alone.
- **Lines**: `--line-1` dividers, `--line-2` panel edges, `--line-control` control edges
  (3:1 on every surface).

Check every pair after a change with a contrast script (both themes); fix the token,
not the call site.

## Typography

System sans for everything, with `font-variant-numeric: tabular-nums` wherever numbers
line up. Monospace (`--font-mono`) only for code, paths, ids and token text, where
whitespace and exact characters matter.

Numbers are written in `en-GB` by `web/src/components/format.ts`: counts
(`formatCount`), numbers and percentages with the digits each screen names
(`formatNumber`, `formatPercent`), measured durations (`formatDuration`, from ns, ms or
s), sizes (`formatBytes`), probabilities, learning rates and dates. A screen names its
digits rather than writing its own formatter, so a loss or a probability keeps the
digits its lesson depends on.

Records are named by `web/src/components/recordNames.ts`: `runName`, `runLabel` and the
picker labels say what a run or tokeniser was made from, and `shortId(id, kind)` writes
the start of an id at one length per kind (`ID_LENGTHS`): 6 characters for runs,
datasets, tokenisers and count models, 8 for knowledge-base records and agents and
Thinking runs, 12 for digests, revisions and machines. Two kinds are not yet among
them and are still sliced where they are shown: the Hub lesson writes a Hugging Face
revision at 8 characters (`hubLesson/format.ts` `shortRevision`), and Embeddings writes
a saved corpus version as its last 8 characters in the comparison picker
(`Catalogue.tsx`) but as `pair_` and its first 12 after grades are imported
(`GradingEditor.tsx`).

| Role | Token | Size |
|---|---|---|
| Page title (once per screen) | `--text-title` | 22px |
| A screen's large heading, explanation title | `--text-xl` | 18px |
| Panel and section titles | `--text-lg` | 15px |
| Body and controls | `--text-md` | 13px |
| Labels, short lines, captions, legends | `--text-sm` | 12px |
| Chart ticks | `--text-xs` | 11px |

Headings are `--ink-1` and bold; only the page title takes the section accent. Headings
go in order (h1, h2, h3) with no skipped level. Prose keeps to `--measure` (68ch).

## Layout

A 4px grid (`--space-1` 2px to `--space-8` 48px). Header across the top, menu down the
left, the screen in a column of `--space-5` gaps. Below 48rem (a phone) the header and
menu stack above the screen and nothing may be wider than the window
(`e2e/wide-text.spec.ts` guards it with the widest system fonts). Wider than that the
header keeps to its one row while a run trains (`e2e/header-layout.spec.ts`): the run's
readout is two short lines over its bar, the computer and device stand one above the
other (up to 75rem, 1200 px at the usual size, or with a computer name longer than its
16rem, they fold behind the Device button and open over the page, the name whole; up to
59rem the hardware meter folds with them), and the theme switch's line is one "?" away,
as on a phone. The shell's widths are its own width in the page's text size (container
queries on `.shell-frame` in `web/src/app/Layout.css`), not the window's, so a wide
window with large text takes the layout of the width it holds in that text: at twice
the size a 1440 px window is 45rem wide and takes the phone's
(`e2e/header-text-range.spec.ts`).

Three shared breakpoints, named in `web/src/app/breakpoints.css` as custom media
queries: `--small` (40rem or narrower: rows and table cells stack), `--phone` (48rem or
narrower, the phone width above; `not (--phone)` is everything wider) and `--narrow`
(60rem or narrower: two columns become one). A stylesheet imports that file and writes
`@media (--phone)`. A width that only one layout needs stays written out in its own
stylesheet and is listed in `web/src/app/breakpoints.test.ts`. Scripts that need the
phone width use `useNarrowScreen` (`web/src/components/useNarrowScreen.ts`), whose
query the same test keeps equal to `--phone`.

## Elevation & Depth

Flat. Panels are separated by a 1px edge, not a shadow. `--shadow-raised` is only for
something that floats over the page (an open help panel in the header, a pop-over).

## Shapes

`--radius-md` (4px) for every container and control; `--radius-sm` for small marks
(token boxes, bars); `--radius-round` for dots and pills.

## Components

A piece more than one screen uses lives in `web/src/components/`, and never imports a
feature: a feature uses components, not the other way round (`docs/architecture.md`,
"The web app's layers", and `web/src/importBoundaries.test.ts`). A piece one feature
owns and another shows, such as a chat panel the microscope embeds, stays in its
feature and is imported from that feature's `index.ts`.

### Buttons
- **Secondary** `.button`: an outline on the panel. **Primary** `.button--primary`:
  filled with the section accent, one per form or task. `.button--small` for dense rows.
- One height, `--control-height` (32px; 44px on a phone).
- **On** (`aria-pressed`, `aria-current` page, true or step, `aria-selected` true):
  selected surface, accent edge, accent ink, bold. This is the only selected look;
  segmented choices and view switches are buttons in a row with this state. A chosen
  control, index link or list item that is not a `.button` adds `.selectable` for the
  same look (kept under the pointer); a chosen card or block of text adds
  `.selectable-card` for the surface and edge alone, so its text does not turn bold. A
  data table's chosen row is in Tables. `web/src/app/selectedStates.test.ts` lists the
  feature rules that keep a look of their own (the menu, tabs, marks in a drawing, the
  Tiny laboratory).
- Disabled: sunken surface, `--ink-3`.

### Cards / Containers
- **Panel**: `--surface-panel`, 1px `--line-2`, `--radius-md`, `--space-5` padding.
- **Highlighted card** (the page header, the learning guide, the explanation panel, a
  saved result to notice): `--section-surface` or `--section-wash`, 1px
  `--section-line`. **No coloured side stripe.**
- **Notice**: warning, refusal or failure as its status wash with a 1px status edge and
  a word that names it (`.note`, `.state--error`).
- **Confirmation** (`.confirm-block`, `app/controls.css`): the question asked before
  something is removed (`ConfirmDeletion`, cancelling or removing a download, a
  set-aside record, files over a saved-file limit), its title in `.confirm-block__title`:
  the danger wash with a 1px danger edge, as wide as `--measure`. A question whose
  answer removes nothing adds `.confirm-block--keeps` (sunken surface, neutral edge).
- A side rule survives only as a mark: a selected code line, a quotation, a ruler, a
  series marker.

### Inputs / Fields
Every field, with or without `.field__input`, gets the control edge, radius and height
(`base.css`, zero specificity, so a feature class can still adjust it). Labels sit
above in `--ink-2` `--text-sm` medium.

**The Explained Control Rule.** Every setting and every button that acts keeps its
registered explanation: the short line visible under or beside it in `--ink-2`
`--text-sm`, and the detail behind the round help button (`ControlHelp`), opening in
the page flow below. Never inside the label.

### Navigation
Menu links: `--ink-2`; current page in the section accent on its wash, bold, with a
2px bar. Tabs that change the URL are links with `aria-current="page"`.

### Tables
`.data-table`: header row `--ink-3` `--text-sm`, 1px row dividers, numbers right-aligned
in tabular sans (`.data-table__num`), ids and paths in mono. Wide tables scroll inside
`TableScroll`, never the page. A table with a visible caption adds `.teaching-table`.
A feature's own class on a table only adds to it (smaller type, fixed columns, a
selected row), never a second set of padding and dividers. Four tables are not data
tables and keep their own look: the Microscope's causal access matrix
(`.targets-table`), Explore's switch-off grid of buttons (`.switch-grid`), Markdown
tables in a guide (`.guide-markdown table`) and the Tiny laboratory's calculation grids
(`.tiny-lab table`). Every other table is a `.data-table`, and none shows the browser's
own table (`web/src/app/tables.test.ts`). The
shared column headings stay on one line, so a data table in fixed columns that are
narrow on a phone lets them wrap (`white-space: normal`, as the tokeniser lesson's byte
table does). A chosen, open or current row (`aria-selected`, `aria-current` or
`data-selected` true, or `.data-table__row--selected`) takes the selected surface from
`.data-table` itself, under the pointer too.

### Numbering the parts of a model
Layers, attention heads and neurons are numbered **from 0** on every screen: the first
layer is layer 0, as the saved weights name it (`blocks.0`), as the Microscope shows it,
and as interpretability tools write it (TransformerLens: `blocks.0.attn.hook_pattern`,
"Head 5 in Layer 5"; https://transformerlensorg.github.io/TransformerLens/generated/demos/Main_Demo.html,
read 6 December 2026). Token positions and the rows (windows) of a batch are also from
0. A count of things in order, not a stored part or an index into the model's input
(lesson 2 of 16, rule 1, question 1 of 4, reply 3), stays from 1. Decided 6 December 2026 (lab-06k).

The reason is the code, not a convention: the model keeps its blocks in a PyTorch
`nn.ModuleList` (`server/modellab/model/gpt.py`, `self.blocks`), so the saved weights
name the first block `blocks.0`, the forward pass enumerates `layer` from 0, and the
inspect routes take 0-based layer, head and position indexes (`Field(ge=0)` in
`server/modellab/inspect/model_prompt_types.py` and `model_debugger_frames.py`). Showing
the same index the file and the server use means a number read on screen can be found
in the saved weights and in a request without converting it.

Applied everywhere a person reads one of these numbers (6 December 2026). A screen
either prints the index unchanged or uses `web/src/components/partNumbers.ts`, and none
adds 1 itself: `partNumber` writes a layer, block, head, neuron,
token position or batch row (a window of a batch, `batch_row` in the requests) as its
index; `positionRange` writes the positions of a sequence as one range (`Token 2 of
0–2`, `Tokens 0–999 of 0–1,499`); `countNumber` writes a count of things in order from 1
(a reply's generated tokens, lessons, table rows, clusters), so its intent is named.
That covers Explore, the run page (Timeline, gradients by layer, the layer table's
parameter names, One step's windows and positions), Follow, the Tiny laboratory, the
learning path's training example, the Microscope (architecture map, operation panel,
stage example, prompt readout, debugger replay), the encoder study's heads, the
tokeniser's encoded tokens, the knowledge prompt evidence's input tokens, the training
form's layer diagram, and the server's display strings (the Microscope's tensor names,
`inspect/checkpoint_tensors.py`; the Reproduce programs' descriptions,
`snippets/templates.py`). The tokens of a chat reply are steps of generation and still
count from 1 (`token 1 of reply 1`). The agents lab's browser tab numbers its actions and
the clickable elements of a simulated page (`[3]`) from 1 too: they are steps taken in
order and labels the host gives the page's links and boxes in reading order
(`server/modellab/agents/browser.py`), not parts of a model or positions in its input.
The worked-steps exercise counts its models and seeds in order; a seed's own value is
printed unchanged.

Saved labels are not rewritten. The training loop writes `block 1` for `blocks.0` into
each run's saved step rows (`layer_gradient_norms` in
`server/modellab/training/loop.py`, every run since gradients by layer were added), so
old and new runs keep that label on disk and the screen converts it when it draws it
(`savedPartLabel`). A unit test (`web/src/components/partNumbers.sites.test.ts`) fails
when a screen writes one of these words beside a `+ 1` instead of using the helper.

### Long pages: one thing first, the rest one action away
A page that grows past a few screens is reorganised, not shortened: the first screen
says what the page is for and shows the one most important picture with the person's
own data; everything else is one deliberate action away and says what is inside before
it is opened. Nothing is removed; the long explanations become that one action.
- **Summary strip** (`components/SummaryStrip`): the few facts a page is about, in one
  row at its top, each a label, a value in `--text-lg` bold and a short `--ink-2` line
  saying what the value is. Every value is also on the page below, with its chart and
  explanation. Used by the run page (what was trained, on what, for how long, the first
  and latest loss beside ln V, held-back loss, status).
  On a phone-narrow window (`compact`), only the items marked `key` show, values only,
  side by side, with one disclosure button for every item and its line, so the page's
  first picture starts in the first screen (the run page's loss curve at 390 x 844,
  `e2e/first-screen.spec.ts`).
- **Small multiples that open in place** (`components/ChartTile`): a grid of closed
  tiles, each a heading button (`aria-expanded`) holding the measure's name, its one
  key number and one line on what is inside, with a `Sparkline` of the series in its
  full chart's series colour. Opening a tile spans it across the grid, in place, with
  the full chart and its teaching panel. `#<tile id>`, or an id the tile lists in
  `anchors`, opens it and moves focus there before paint, so old links into the page
  keep working. Used by the run page after its loss curve.
- **Panel index** (`features/explore/PanelIndex`, `features/microscope/ViewIndex`):
  when a page holds many separate tools, show one at a time and make the index the
  navigation. Group the choices under the question each answers, each a link to its
  own address with one `--text-xs` line on what it shows; the open one takes the
  button's on state with `aria-current="page"`. Arrow keys in the index show the
  neighbouring choice; links under the open one name the previous and next. Every
  address that named a part of the old long page still opens that part. On a phone
  the index folds into one button that names the open choice ("Panel 3 of 11: Tokens").
  Used by Explore (a sticky rail beside the panel) and the Model microscope's views.

### The front door and the first-steps strip
A learner starting from nothing meets one path, not three. While the lab holds no
dataset and no run, `/` opens the **start screen** (`features/start/StartScreen`,
`/start`): the next action first, as the screen's only primary button ("Take the guided
course", then "Continue: <lesson>, step n"), then the six steps as pictures
(`LearningFlow`), then the guided course's lessons marked Done, Next or Later (a word with
each mark, never colour alone; the next lesson takes the selected surface and accent
edge). Under each lesson, the first things it makes in the lab (dataset, tokeniser, first
training, the run, Explore, Chat) say done or not yet. Once the lab holds anything, `/`
opens Datasets as before.
- What the lab holds is worked out, not remembered: dataset, tokeniser and first
  training are done when the lab holds them; looking at the run, Explore and Chat are
  done once this browser opened them (`localStorage`, a per-viewer convenience). Course
  progress is the lab's own record (below).
- **First-steps strip** (`features/start/JourneyStrip`): one quiet panel-surface line
  at the top of every screen, "Guided course, lesson n of 6: <lesson>. Next: <link>", six
  dots (finished: status ok; next: accent wash), an "All lessons" link and a small "Hide
  steps" button. It appears only after the start screen or a lesson was opened, never on
  the start screen or a course screen, never takes focus, and wraps at 390 px.

### Courses: one step per screen
`features/courses`, content in `content/courses/` (`docs/superpowers/specs/2026-12-06-courses-design.md`).
Course → sections → lessons (5 to 10 steps) → steps. No points, streaks or timers: only
progress, kept by the lab in its data folder.
- **Lesson step** (`StepView`): the step marks in a row (`.course-marks`: a numbered
  circle each, done as ✓ on the status-ok wash, the current one with the accent edge and
  `aria-current="step"`, each a link named "Step n of N: <title>, done"), the position
  line, the step title (`--text-xl`, focused before paint when the step opens), one to
  three short paragraphs in `--text-lg` with glossary links at first use on the step, a
  picture or live widget, the exercise, then Back and Next. The step is in the address
  (`?step=n`, `?step=end` for the summary).
- **Exercise** (`.course-exercise`): the prompt in bold, the options as full-width
  buttons that stay pressed (`aria-pressed`, the button's on state; ○/◉ or ☐/☑ as a mark
  as well as the colour), arrow keys between them, one primary Check (Enter in a blank
  presses it), and Show a hint as a disclosure. Order uses ↑ and ↓ buttons beside each
  item; focus follows the item that moved. A do-it has its link to the screen that does
  it and Check my lab. A prediction becomes read-only once committed.
- **Feedback** (`.course-feedback`): a word and a mark that say right (✓, status ok
  wash), not quite (✗, status warn wash, never danger: a wrong answer is not a failure)
  or what happened (→, status info wash), then why for the answer given, then the way on
  ("Next step: <title>") inside it, so the next Tab after the feedback reaches it. It
  takes focus before paint each time it appears.
- **Progress** (`.course-card`, `.course-lesson-row`): counts in words and tabular
  numbers ("4 of 6 lessons finished · 33 of 35 steps done") with a native `progress` bar
  in the section accent; lessons as numbered rows marked Done, Next, Started or Later.
- **Live widgets** reuse the shared components (`TokenStrip`, `BarList`, `LearningFlow`,
  `LineChart`) small, each with a caption saying whose tokeniser or run it read and which
  saved step, or, for a recorded run, the machine and date. Next-token bars are drawn
  against the largest chance shown, with a scale line under them saying so and each true
  chance written beside its bar (a tiny model's chances are a few per cent each). A widget
  that runs a model on more than reading (One step) waits for a press. Sliders are native
  range inputs with their value written beside them; the widget states what each position
  means in words (tokens dropped, outside the window, read; the losses at that update).
  Results inside feedback are not focusable, so they do not stand between the feedback
  and the way on.
- **Lesson header on a phone**: below 48rem a lesson's app header keeps to one row (the
  lab's name and the theme switch, its line one "?" away; a training run's readout on its
  own row) and the lesson's title box is small, so a step and its exercise start in the
  first screen. The Menu button and the skip link are unchanged.
- **A build's do-it** says what counts under its task: only what is made for the build,
  after the lesson was first opened or in the hour before; a refusal says from when.

### The menu
Grouped for learning, each group a quiet `--text-xs` bold `--ink-2` title over its list
(`app/nav.ts` `navGroups`): Start (Start here, Courses, Learning path, Tiny laboratory, Guides);
Make a model, step by step (the six numbered steps, an ordered list); Look closer;
Build with models; Practise and reference; Lab. On a phone the groups stack inside the
folded menu. Menu Train opens the short training experiment; the Train tabs run in
learner order, the chat model's fine-tune (a download) last.

### A refusal says how to allow it
A disabled action or a refusal names what is missing and the next step: the exact
setting or command for this machine, how to restart, how the screen will show it
worked, and a link to the guide (`components/OllamaLocalOnly` for Ollama generation).

### Loading, empty, error
`Loading`, `Empty`, `ErrorState` in `components/StateViews.tsx`. Loading is a quiet line
with a pulse. Empty is a dashed outline on the panel surface, neutral ink, and the next
action as a button: an invitation, never red. Error is the danger notice with what
happened and what to do.

### Charts
Plain SVG components (`LineChart`, `Histogram`, `Heatmap`, `SignedBars`, `BarList`,
`TokenStrip`) with a text alternative and a keyboard read-out. No chart library.
`FunctionCurve` draws one formula with one measured point on it (the GELU check and
the loss worked from a prediction); its description is its text alternative.
`chart.ts` holds the tick and thinning arithmetic, and `useWidth` the container width
that LineChart, Histogram, the vocabulary map, the walkthrough's flow view and the Tiny
laboratory's function plot follow; they draw at that width, so their text stays at its
token size.
- **Colour by job.** Identity: `--series-1` ... `--series-8` in fixed order, never
  cycled or re-ranked; a measure keeps its slot across charts. Magnitude: the
  one-hue `--heat-0` ... `--heat-8` ramp (0 recedes into the surface). Sign: the
  `--diverge-*` scale, blue negative, grey zero, red positive. State: status tokens.
- **Validated.** The series palette passes the dataviz validator in both themes
  (lightness band, chroma, colour-blind separation of neighbours). Slots 3 to 5 are
  under 3:1 on white, so every series is named in a legend or label too.
- **Marks.** Lines `--chart-line` (2px); a faint companion line `--chart-line-faint`;
  points with a 2px surface ring. Gridlines `--chart-grid`, axis `--chart-axis`:
  recessive on purpose; ticks carry the numbers.
- **Text** in text inks only, never a series colour: ticks `--text-xs` `--ink-2`,
  read-outs `--text-sm` `--ink-1`, all tabular sans.
- **Legend** below the plot, left-aligned, with each series' latest value; a single
  series is named by its title.
- **Read-out** follows the pointer and the arrow keys, and is announced politely.

## Do's and Don'ts

### Do:
- **Do** use a token for every colour, size, space and radius; add one to
  `tokens.css` (both themes, contrast checked) before writing a literal.
- **Do** fix a shared component before overriding it on one screen.
- **Do** give every screen loading, empty and error states, visible focus and 44px
  targets on a phone (links in running text excepted).

### Don't:
- **Don't** put a coloured `border-left` stripe on a card, callout or alert.
- **Don't** colour headings, labels or panels with the accent.
- **Don't** invent a new selected or tab style; use the button's on state.
- **Don't** use monospace to make numbers look technical.
- **Don't** let colour alone carry meaning: a word, a label or a pattern goes with it.
