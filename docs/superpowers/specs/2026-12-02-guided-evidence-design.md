# Guided model and retrieval evidence

2 December 2026. Baseline and live release: main `7707fb6`.

## Agreed scope and teaching correction

The owner accepted the proposed order with “Yeah do 1 2 3”: animated real reply
explorer (`lab-sf8.5`), connected microscope (`lab-sf8.4`), changed-note RAG
experiment (`lab-djc.5`). They then tested Tiny and supplied screenshots showing
the central problem: names, numbers and heatmaps do not explain what is happening.
Their next screenshots specify attention connections with percentages, a labelled
causal matrix, and an 8-to-32-to-8 feed-forward diagram with visible nodes.
These are refinements of the approved scope, not a separate permission request.

The desired lesson is a concrete cause-and-effect story: actual text -> expected
next piece -> prediction -> error -> stored-number update -> repeated prediction.
A viewer must answer what the current number does in that story. The user's
existing background is not assumed. Explain plain meaning first, mathematical
terms second, with exact numbers and runnable code accessible on demand.

## Approach and reuse

Extend existing recorded Chat/Explore, microscope readers, Tiny captures and
Knowledge immutable receipts. Do not build another model executor or duplicate
viewer. A stand-alone simulated teaching animation would lose the selected model
and real evidence; replacing the microscope wholesale would discard reviewed
readers. The chosen approach keeps those readers and connects their explanations,
selection and diagrams. Coordinator choices below implement the owner's accepted
outcomes. They do not authorise external services, downloads or Outpost changes.

Every diagram names its input, operation, output, next use, identity and lifetime.
Each asks a concrete question. Colour is supported by labels and selected rows.
Signs are not importance or correctness. Feature dimensions do not have invented
English meanings. Attention is one calculation, not a transcript of reasoning.

## 1. Recorded reply playback

Add playback inside existing receipt-bound Explore and an entry from Explain
this reply. Keep the full original prompt and reply visible. For each recorded
generated token, show discrete input/retained IDs -> lookup -> Transformer/cache
work -> scores/chances -> recorded draw -> append -> next decision. This is paced
explanation of evidence, not measured execution timing. Play, pause, stop, previous,
next, speed and a static/reduced-motion mode operate only on existing events.
Manual selection pauses playback. Stop does not erase the receipt. No looping or
new generation by navigation. Never animate imaginary intermediate values.

Retain the selected token through Explore -> microscope -> Back using the existing
opaque key, immutable transcript, original expiry and current access generation.
Updating a cursor must not extend expiry or bypass consent. Raw text/IDs do not go
in URLs or persistent browser storage. Imported evidence retains its unverified
label. Missing, replaced and expired model evidence leaves original reply visible
where current receipt access permits, with unavailable reconstruction.

A lookup or hidden calculation uses an explicit action on the selected event,
with required revision and retained IDs. Abort/ignore late responses for another
receipt/event. Reconstructed uncached calculations are labelled separately from
the original generation's recorded cache counters. Use existing inspection and
trace tables, never infer old cached tensors that were not captured.

Probability plots distinguish full-model base probability from the distribution
after temperature/filtering. Candidate values already rounded remain labelled.
Add two optional bounded omitted-mass scalars to newly recorded inspected native
events, computed from the full distributions over the displayed candidate IDs.
Preserve old receipt compatibility; unavailable historical mass is not fabricated.
Never renormalise the few displayed candidates and imply they are the vocabulary.
Byte-pair pieces may be incomplete UTF-8: keep original server-decoded output
unchanged, display IDs/pieces as pieces and retain cumulative prefixes if the native
stream provides them. Playback must not concatenate fragments as faithful text.

## 2. Connected microscope, including Tiny's missing teaching layer

Normal microscope gains one bounded, tab-memory inspection trail. Retain current
stage/block, actual computed input identity/IDs, selected position/head/key and
tensor coordinate when moving among existing panels. Scope all retained numerical
evidence to the exact run/primary/comparison revisions and private consent; clear
on expiry (15 minutes), access revocation or incompatible source/input change.
Do not weaken the separate recorded-Chat receipt route. Navigation itself makes
no expensive calculation. Show when a new calculation is needed rather than
relabeling an old embedding or activation as another token's value.

The persistent model map has a compact input/operation/output/next-consumer table
with actual or configured shapes and provenance. Architecture actions enter the
existing Prompt or Saved tensors panel within the same source scope. Tensor
before/after/difference views and raw tables share a selected coordinate. Attention
matrix, token labels, connection graph and exact table share query/key selection;
hover is a preview, while click/Enter establishes selection. Existing checkpoint
comparisons and projection viewers remain in place, with no claimed equivalence
between unrelated model coordinates. Initial and missing saves remain explicit.

Tiny presents a guided ribbon above advanced inspection: actual captured source
pieces, expected next piece, highest predicted piece and target chance before,
selected-position loss (all positions contributed to the update), an actual
changed stored cell and the same-input prediction after. Step 0 explains allocated
initial weights and has no fabricated forward pass. Checkpoint-only saves explain
which temporary values were not retained. A stored cell is an example of a changed
parameter, not the sole cause of a prediction. Prefer the selected token embedding
cell and identify before/after/source revision.

The Tiny activation selector has a concrete question and actual shape/axis meanings
for every supported array, its input and next consumer. Token position and spelling
must accompany a selected cell. For QKV, visibly split 24 columns into three groups
of 8 using actual width. Explain queries as comparison inputs, keys as matching
inputs and values as information to mix. Show a chosen output cell's actual input
vector times its BEFORE-update projection-weight row, any captured bias, browser
products/sum and recorded float32 output. Mark reconstruction rounding explicitly.

Add attention connections with actual token labels and probabilities, a causal
matrix with visible percentages/blocked crosses and a shared exact-value table.
Where a window is necessary, label which positions are shown and keep the full
row probabilities and denominator unchanged. The selected query includes itself
and earlier positions according to the recorded mask. Tiny has one head and no
dropout; other microscope captures must state pre/post-dropout distinctions.

Add a real feed-forward node diagram: input width -> expansion width -> output
width, derived from capture shapes. Tiny's default is 8 -> 32 -> 8. Select a
middle or output node to inspect actual incoming operands/weights, products,
bias, pre/post-GELU value and recorded output. Draw structural lines neutrally;
if magnitude/sign is encoded, give its exact basis and legend. Do not draw node
values as stored weights or assign semantic concepts to neurons.

At the run controls, explain completed learning rounds and remaining planned
updates. Clamp an old too-large Continue count to the actual remaining count and
announce why; reject a newly typed invalid value with a local explanation. Capture
performs one real update and keeps the intermediate evidence; Continue performs
the chosen updates without those captures; replay reads a save and makes zero
updates; repeat prediction performs inference without updating weights. The
selected position carries into the repeat-prediction reading. No owner run is
advanced as part of development.

For faithful prepared text, add an optional real tokeniser-decoded input+target
field to new Tiny captures. Old captures show retained pieces with the limitation,
never reconstruct a false joined byte-pair string.

## 3. Changed-note RAG experiment

A guided Knowledge subpage reuses ordinary dataset import, preview, prepare,
search, prompt-preview and compare jobs. Authored default: Falcon has 3 servers;
then Falcon has 5 servers; a neutral unrelated note is present in both. Offer
manual imported editions through existing dataset controls. No synchronisation,
new training, downloads or modifications to Outpost.

Stages: publish original snapshot -> choose/pin an existing saved native GPT or
installed local Ollama -> save baseline answer/search -> edit or select the new
edition -> deliberately query the old snapshot -> explicitly publish the new
snapshot -> retrieve and answer again with the same pinned model/settings ->
compare exact sources, model inputs and actual outputs. Show whether weights,
documents, index and temporary context changed in each arm. Actual answers may
fail. Learner guesses/judgements are separate from measured outcomes.

Reuse immutable snapshots/receipts; keep the last completed snapshot active while
prepare is pending or failed. Only promote a fetched matching completed receipt.
Historical viewing is GET-only and never silently reruns a model. Freeze question,
retrieval policy, top-k, model identity/digest, generation settings and context
policy for controlled comparisons. Changing a factor starts a labelled new
comparison. Never repin changed weights behind the learner's back. Existing
with/without comparisons may produce a repeated no-passages control; show that
honestly and explain the extra generation rather than pretending it is the old
answer. Bounds and privacy confirmations remain those of Knowledge APIs.

Check actual model input: a too-short context, unknown digit or omitted changed
passage must be visible. Never claim that a model received the changed fact merely
because it exists in an assembled prompt. Native tests use a suitable authored
long-context fixture. An incompatible owner Tiny save gets a helpful explanation,
not silent training or replacement. Ollama retains provider-input limitations and
requires existing local-only connection/identity checks.

Source comparison uses known stable note keys/content hashes, not globally new
chunk IDs as proof every document changed. Without trustworthy rename identity,
show removed/added. A deletion edition removes Falcon from the NEW draft only;
old source snapshots, training weights and saved conversations remain. Empty
retrieval is a measured result; any model-only answer is a separate deliberate
action. A conflict edition, if supported by the current form, shows both source
claims and actual selected context without asserting automatic conflict resolution.

A tab lesson may retain its bounded pending draft and receipt references, but no
private content in browser storage/URLs. Durable evidence remains in the ordinary
Knowledge history even after the guided tab closes. Reopen controls select existing
verified receipts; missing associations remain unavailable. Record genuine job
completion/comparison times; do not invent snapshot creation timestamps.

## Verification and release

Use real disposable native fixtures, actual local Ollama where available, numeric
comparisons, fake-clock playback tests, privacy/expiry/late-response tests and no
unintended execution assertions. Test added/changed/deleted/ambiguous source
records, failed publication retaining the old snapshot, original evidence hashes,
model revision replacement, short input windows and empty retrieval.

Use desktop-first figures, keyboard, reduced motion, both themes and 390 px scoped
scrolling with readable axes. Reuse existing chart/graph components and installed
libraries. Plain SVG is appropriate for small exact scientific diagrams. Update
Guides, glossary and README with screenshots from actual fixtures; independently
review every subsystem and the integrated state boundaries before release.

Keep the currently running committed snapshot available while the owner tests.
Use isolated test data. After verification, commit explicit paths, push authorised
main and deploy only after checking the live app is idle and preserving all owner
data. If the owner is actively training, leave the new build ready without stopping
that work. Record detailed deferred gaps rather than silently expanding scope.
