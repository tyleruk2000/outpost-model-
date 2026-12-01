# Real embedding maps across saves — lab-g3c.9

Owner requirement 5, with real saved-frame playback requirements from 9. This
belongs to the current microscope batch. Read plan task 9, the exact checkpoint
reader and completed tensor/architecture contracts. Do not introduce an external
embedding service or restart the parked pretrained embedding/RAG integrations.

## Reuse after checking the guarantee

`inspect/service.py:pca_points` centres an actual embedding table, performs SVD,
fixes each axis sign and returns two coordinates plus a spread fraction. Its
`neighbours` uses full-space normalised rows and stable ID ordering for ties.
`inspect/timeline.py:align` aligns independently fitted 2D maps by rotation and
reflection. `timeline.vocab_map` reports source frame, fit, spread and shown IDs.
These are useful mathematical precedents, but their adapter and fallback paths
do not establish the microscope's exact-revision contract.

`web/src/features/explore/VocabMap.tsx` provides an existing scatter plot and
interaction conventions. `runs/TimelineMap.tsx` explicitly interpolates points
while playing. Do not reuse that interpolation in the new microscope: each
rendered numerical frame must correspond to an actual selected saved state.
Transitions may change selection or opacity, but must not manufacture intermediate
embedding coordinates or label them a real training step.

## Learner view

Explain first that every token ID selects a row of learned numbers. The map is
a reduced view of those real rows. Each point represents one saved token; a
Character vocabulary usually gives letters/characters, while a BPE vocabulary
can give bytes or joined pieces. Do not label arbitrary points as whole words or
invent cat/dog groupings. A learner can select known IDs and investigate whether
any relationship is actually present.

Provide both a 2D view and a rotatable, zoomable 3D view, searchable token selection,
user-selected groups and an accessible coordinate table. Allow keyboard rotation,
zoom/reset, point selection through search/table, expanded view with Escape and
focus return, and both themes at desktop and narrow widths. Reuse design tokens.
State the meaning of the axes and that screen distance loses information.

A selected point opens its actual full embedding row and full-space nearest
neighbours using cosine similarity. Link to that exact saved tensor row. Cosine
zero means perpendicular numerical directions, not proof that concepts are
unrelated. A zero-norm vector has no defined cosine direction; label it rather
than silently present a fabricated meaningful score. Show tie ordering and the
neighbour count scope. Preserve whitespace, unknown and partial-byte labels.

## Coordinate contract before coding

Choose and document one coherent approach, then test it numerically:

- A fixed reference PCA basis/centre applied to every selected checkpoint, with
  the visible spread measured for each projected frame under that same basis; or
- Independently fitted PCA frames aligned to one fixed saved reference by an
  appropriate rotation/reflection, with residual fit and limitations displayed.

Both approaches are allowed by the owner. A sign convention alone cannot stabilise
nearly tied principal directions. Never silently change the reference because a
new final save appears or the chosen reference disappears. Recompute only through
an explicit reference selection, and retain the exact reference revision. Use
one shared range for compared frames; do not independently rescale a narrowing
cloud to make it look unchanged. Keep 2D and 3D scope explicit.

Handle constant and rank-deficient arrays, repeated singular values, non-finite
input, fewer points/dimensions than the requested projection, zero spread and
unavailable references. A spread fraction requires a defined nonzero denominator;
explain no-spread cases directly. An alignment score is a geometric fit, not a
measure of semantic learning. Describe any rotation/reflection, selected rows,
aggregation or deterministic sampling beside the chart.

## Exact source, bounds and lifetime

Use the shared selected run/step/revision/consent. Bind every result and every
cache entry to the exact model and frozen tokeniser, selected token inventory,
reference revision, projection method and dimensionality. Final revision/privacy
rechecks apply to cached output too. A stale or unavailable frame stays missing;
no implicit latest-reference or latest-weight substitution. Keep selected IDs
consistent across checkpoints and distinguish actual zero from earliest saved.

Read CPU tensors through the reviewed bounded observation. Limit table/work/output
sizes and concurrent calculations before expensive work. Start expensive analysis
explicitly, away from the training loop; provide progress/cancellation and evict
bounded cache entries. Do not retain live adapters or entire GPU models. Source
reads must preserve archive/named/offline/reset semantics. Measure real memory/time
scope; do not call a calculation harmless to training merely because it runs on
another thread. Reuse the existing small UI libraries unless a new plotting
runtime has a demonstrated benefit and is pinned/reviewed.

The whole vocabulary can be analysed while fewer points are drawn only if the
computation actually did that. Otherwise label the projection's fitted sample as
well as its drawn sample. Selection must work for a token outside an initial
visible subset without relabelling the subset as all tokens. Projection metadata
and raw coordinates should be inspectable/exportable with source identity.

## Verification and handoff

Independent numerical fixtures compare raw rows, actual projection coordinates,
variance/fit and cosine neighbours with the declared recipe, including zero rows,
constants, low rank, ties and different saved states. Test reference replacement,
privacy revocation, cache invalidation, cancellation, work caps and no GPU/RNG/live
training mutation. Check actual-frame playback makes no interpolated point calls.

A real authored CPU run saves 0, intermediate and final checkpoints. Browser both
2D and 3D, search a known vocabulary item, compare its saved rows and neighbours,
rotate/reset by keyboard, move between real frames and inspect source labels.
Capture 1440/390 screenshots in both themes and a complete numeric receipt. The
manual guide must explain where projection code runs and include tested terminal
commands. Update glossary/README/Beads and pass independent review plus appropriate
full gates. This ticket does not establish that a tiny model learned useful
semantic relationships merely because its projected points moved.
