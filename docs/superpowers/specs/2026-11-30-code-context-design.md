# Explain the code in the application

The owner asked for application context around the teaching excerpts, useful
diagrams in the empty right-hand space, syntax colours, collapsible code and
more colour throughout the app. This is an authorised extension of the teaching
review. The owner has delegated routine design choices and asked that questions
be left until other work is finished; these are implementation choices, not a
claim of approval of a separately presented design.

## Approach

Keep readable prose, use the wider teaching panel for a responsive diagram, and
put optional source detail behind a clearly labelled disclosure. Stretching prose
across the whole card would make it harder to read. Merely renaming the source
heading would leave the application's behaviour unexplained.

For each source excerpt, explain the actual trigger, the part of the application
that runs it, its inputs, its output and the next consumer. Distinguish browser,
Python server, training worker, model calculation and disk. Trace real call paths;
do not imply every model operation is a separate browser request. A small worked
example should connect the prose to variable names and state whether numbers are
illustrative. State what does not happen where that prevents a specific confusion
(creating a dataset does not train a model). Include an application overview link.

Code is optional detail: native keyboard-accessible disclosure, collapsed by
default in explanatory panels, with line count and a meaningful title. Active
walkthrough lines remain visible and scroll only their code pane. Preserve exact
source text and copy behaviour. Syntax colouring is local, safe React text and
spans, never executed code or untrusted HTML. Guides and reproduction programs
should share the same colouring. Large guide blocks may collapse; short commands
remain easy to find.

Use a coherent richer palette across navigation, actions, teaching cards and
diagrams, with tokens for both themes and labels alongside colours. Retain the
meaning of status colours and quantitative chart scales. Readable text and focus
contrast, phone layout and reduced-motion behaviour take priority over decoration.
No font, code or diagram request goes to an external service.

## Verification

Verify source fidelity, safe highlighting, keyboard disclosure and active-line
behaviour in focused tests. Check all excerpt contexts against actual code. Inspect
real rendered dataset, tokeniser, training, chat and guide pages in light and dark
themes at desktop and 390 px. No page overflow, inaccessible controls or hidden
errors. Independently review before the shared full gates and preview update.
