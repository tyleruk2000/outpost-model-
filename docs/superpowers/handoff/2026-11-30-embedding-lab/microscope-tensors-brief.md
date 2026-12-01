# Actual model tensors — lab-g3c.4

Read this first. It is the task requirements, refining task 4 of
`docs/superpowers/plans/2026-12-01-model-microscope.md` under the owner's
17-part visualiser design. Current main is authorised. The foundation and
shared workspace must be independently reviewed before this task builds on them.
No commits, subagents, deployment, owner-data mutation or Outpost access.
Root owns README, glossary, guide catalogue, Beads and integration.

## Learner outcome

A learner opens the selected saved model and sees what its parameters actually
are: named arrays of real numbers. They can choose an array, examine a small
matrix section, read exact values, see its distribution, compare the same
coordinates between two saved states, and export a bounded selection. Before
training is an actual saved zero, never a reconstructed historical file.

Start with a short explanation and an annotated grid: a tensor is an array;
a row/column coordinate locates one number; colours encode sign and magnitude,
not good/bad or facts. Use negative blue, neutral zero, positive red through the
existing diverging tokens. A text/table alternative must give the same values.
Weights are lasting learned numbers; activations and gradients are different
values. Comparing saved checkpoints shows their displacement, not necessarily
one optimiser update. Saving a model serialises arrays; it is not a text database.

## Exact server contract

Use the reviewed inspect/checkpoint.py observation/admission/session contract.
Never re-open a checkpoint by an unverified path or use the old adapter cache.
Add immutable enumeration and bounded calculation methods to Observation so
routes do not reach into private `_weights`. Catalogue entries contain native
parameter name, shape, dtype, element count, actual payload bytes and aliases.
Count shared/tied storage once in totals; do not hide aliases or double-count
an output matrix tied to token embeddings. Model role labels must come from
known GPT names/build, not guesses about arbitrary models. Supported GPT variants
include all current optional switches. Scratch remains explicitly unsupported
unless its numerical schema receives separately scoped support.

The callback can return bounded values, distributions and statistics; models
expire after observation. All requests carry exact run/step/revision and private
consent. Two-state observations authorise each source independently and recheck
both before publishing. Source replacement/missing/unavailable must preserve the
reader's error meanings. No route may take arbitrary paths or tensors from an
upload. Keep private source paths, text and RNG data out of responses/logs.

Define and document strict request/response models before UI work. Use a single
response for catalogue plus manifest to avoid redundant loads. Windows select
actual row and column offsets for rank-2 parameters; rank-1/scalar handling is
explicit. Every returned matrix has at most1,024 cells; test dimensions, negative
indices, oversized products and unsafe coercions. Include exact coordinates,
shape, flattened order, source identity and scope. Do not return a detached
slice without its identity. The existing reader limits remain in force.

Statistics and histograms must state whether they cover the full selected tensor,
the displayed window, or a deterministic sample. Prefer exact full-tensor stats
within the existing32MiB total-parameter cap, using bounded allocations. Define
population standard deviation, bin edges/counts and treatment of nonfinite values.
No NaN/Infinity in JSON. A constant tensor must render without division by zero.
Do not silently omit nonfinite cells as if finite statistics covered everything.

Differences use B−A at identical tensor coordinates. Before claiming the same
parameter across runs, verify supported build, shape, name and frozen vocabulary
identity appropriate to the tensor. Choose a conservative compatible-build policy
and explain a refusal. Use the pair observation, not two independent HTTP reads.
The UI must keep a common signed scale for paired heatmaps and a separately
labelled difference scale. Raw A, B and delta values are inspectable.

## Raw metadata and optimiser state

Show safe frozen model/config/tokeniser identity, native format, actual file bytes,
unique parameter count, tensor dimensions/dtypes and selected checkpoint details.
Do not label the HTTP manifest's safe subset as the complete raw checkpoint.
Avoid JS integer rounding for large seeds: preserve exact original JSON text or
safe string representation, using the shared workspace's established approach.

Where genuinely available, offer bounded inspection of AdamW counters and moment
arrays. A full checkpoint's structural state is not proof it can resume. Establish
mapping from saved parameter groups/IDs to verified model names using the actual
lab optimiser construction. Validate group membership, tensor shapes and types
before attaching names to moments. Step0 can have empty moment state; snapshots
omit it. Unknown/malformed mapping means optimiser inspection unavailable with a
reason, while valid weight inspection remains possible. Do not expose arbitrary
checkpoint dictionaries or generator buffers. No clone training is done here.
If mapping requires a distinct public reader extension, pause only that subpart
and report the exact design needed to root; implement the weight path first.

## Export

Export only the user's selected bounded numerical window, with explicit scope
and provenance. Support JSON, CSV and a NumPy-friendly archive that retains the
array plus non-object metadata (for example NPZ loaded with allow_pickle=False).
If plain NPY is used, provide a clearly linked metadata sidecar; never pretend
NPY carries provenance. CSV needs source/revision/coordinate columns or a defined
companion metadata file. Decide names/shape/types consistently. Compare export
values to the same response independently after reopening each format.

A private export uses explicit consent and normal download handling. It must not
contain private paths, prompts, source text or RNG. Avoid oversized inline base64
copies. An export is a new verified observation pinned to the displayed revision;
if the saved state changes, refuse instead of exporting different weights.

## Frontend integration

Plug into the reviewed shared microscope selection/context. Mount only when this
view is opened. Each request uses its exact revision; changing model, saved step,
comparison or consent clears old results immediately and aborts pending work.
Do not fire concurrent requests against the single observation slot. Reuse
Heatmap, Histogram and TableScroll where they preserve exact values/accessibility.
Keep histogram and matrix scales labelled. Make cell values available on keyboard
focus as well as hover. Large catalogues have search and bounded display; windows
have clear row/column navigation. A fullscreen view needs proper Escape/focus
return and a normal-size equivalent. Desktop1440px is primary;390px and both
themes must retain meaning without page overflow. Colour is never the only cue.

Use short what/why/input/output explanations, with deeper arithmetic, code
locations and actual command workflow collapsed. Link learning-path/parameter
lessons. UI shows loading, empty, unavailable, stale, unsupported, private and
error states. Do not offer a working-looking optimiser/export action before its
real operation exists. Root may sequence server, weight UI and advanced controls
as reviewed subcommits, but parent task stays open until all requirements are met
or a precise independently actionable follow-up is recorded.

## Verification and handoff

Tests first against independently loaded authored native CPU checkpoint tensors:
initial/intermediate/final; tied/untied, disabled components;1D/2D; constant,
nonfinite, bounds; shape/name/vocabulary mismatches; actual signed deltas and
populationstats/histograms; export round trips; pair replacement and independent
privacy; lifecycle cleanup/noGPU/no training RNG mutation. Prove stale UI data
cannot appear under a new selection. Browser one actual private authored small
run, exact cell values and two-state changes, keyboard,1440/390/both themes.
No screenshots or experiments on owner data.

Read relevant repository Python/React/testing skills. Use explicit checkout
PYTHONPATH for server commands (the editable environment points elsewhere).
Return `/private/tmp/modellab-microscope-tensors-report.md`: owned paths, exact
patch/hash, commands/results, numerical fixtures, screenshots, new glossary terms,
measured output/work limits, remaining gaps. Independent review precedes release.
