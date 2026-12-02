# Connected teaching batch

Status: approved by the owner, 2 December 2026. The owner subsequently
requested parallel implementation of the four areas and an additional coding
laboratory using existing editor/debugger libraries. Review dependencies still
apply; independent areas may be built concurrently. Existing approved teaching and RAG designs remain
the foundation. Main at c262c47 is the released baseline.

## Intent and delivery order

Teach someone starting from zero to explain where a model's numbers come from,
how training changes them, how retrieval supplies external information, and how
a particular reply was generated. Understanding is the acceptance target.

Present the learning sequence in the owner's order (independent implementation is parallel):

1. Follow one real example through the model: lab-sf8.9, with scoped prerequisites
   from lab-sf8.1/.2/.4/.5.
2. Tiny model laboratory: lab-sf8.10.
3. Deeper RAG and vector search: lab-djc.2.1; reuse the reviewed base MiniLM reader
   without requiring the separate encoder-adaptation programme to be finished.
4. Explain a real chat reply: lab-qp8 and inference measurements lab-3cn.

Each increment must work independently and have an independent technical review,
real numerical acceptance and desktop browser verification before the next
depends on it. Do not close the whole educational-audit epic on these four alone.

## Approaches and chosen direction

- Add explanations to every existing inspector: low disruption, but leaves the
  learner moving between screens and reselecting examples.
- Build a separate illustrative simulator: easy to follow, but would not explain
  the person's actual model and would duplicate calculations.
- Connect existing evidence in a guided workspace: selected approach. Reuse real
  readers and rendering components; add only missing observations and lifecycle
  operations. Preserve existing advanced inspectors as destinations and return
  to the same lesson position.

The owner has already specified actual evidence, connected explanations and
visual learning. React, TypeScript, Python, PyTorch and the existing SVG design
system remain. No new chart framework or paid service is required.

## Shared teaching contract

Every stage starts with a short plain-English answer to what, why and how. Show
the actual input, its origin, the operation, actual output and next consumer.
Explain which values are stored and which are temporary, and distinguish before
training, training, validation and inference. Introduce terminology after its
plain meaning. Add new terms to the glossary and link the relevant guide.

Default layout: a persistent compact example strip; a clickable journey map;
one active stage with a labelled diagram and matching small table; Next/Back;
an optional explanation and exercise. Avoid a wall of eighteen open panels.

Beginner is the default. Technical reveals real coordinates, dimensions,
calculations and complete or paginated values. Developer reveals source,
request/response and executable terminal instructions, including where to run
them and what files/results they produce. Changing depth never loses selection.

Every graph has an interpretation, legend, axes/units and accessible numerical
alternative. Highlighting a token, vector row, matrix cell or head also selects
the corresponding explanation and table. Colour never supplies the only label.
Desktop first at 1440px; usable at 390px with scoped table scrolling, keyboard
controls, both themes and reduced motion. Animation illustrates a recorded
operation and is optional; it is not another execution or elapsed-time evidence.

## 1. Follow one example

Add a discoverable guided lesson beneath Learning path, linked from dataset,
tokeniser, Train, Runs and Model microscope. Reuse the existing ProcessDiagram,
TargetReadout, tensor/architecture readouts, Walkthrough calculations,
CapturedReplay and SavedPlayback rather than copying their arithmetic.

The journey has eighteen stations: original source; preparation; vocabulary
construction; tokenisation; inputs and targets; architecture and initialisation;
embedding lookup; position information; Transformer blocks; attention and
feed-forward; logits; probabilities; loss; gradients; AdamW; changed weights;
prediction after the update; inference/generation.

One bounded lesson context lives in tab memory above its views. It records source
and prepared split identities, frozen vocabulary digest, model/save revision,
exact input/target IDs, token position, layer/head, selected tensor coordinate,
depth and current stage. Captured records are immutable and keyed separately
from reconstructed inference observations. At most one active lesson and one
comparison are retained. Use the existing 15-minute private handoff conventions,
an explicit Clear action, and revocation on access/privacy changes. No source
text, token IDs or model values in URLs, localStorage or browser history state.
Reload explains that this temporary lesson ended; saved checkpoints remain.

Provide two explicitly different input routes:

- Reproduce the next saved training batch, selecting a real row/position. Bind
  its stream digest and batch generator state. This is the default exact route.
- Choose a window from the same recorded training split, with current bytes and
  token IDs verified against its saved digests. Changed or different datasets
  require a new lesson. Bind source/split digest
  and stream offset. Inspection is an experiment on that window. A deliberate
  captured update on it is labelled a chosen-example experiment, never the
  historical batch or the run's scheduled next update.

The server derives all IDs and targets from verified stored sources. Never
accept unverified browser-supplied tensors as historical training evidence.
For chosen-window captures, use an explicitly versioned request/record variant
and isolated one-row batch; preserve original checkpoint/settings and disclose
the experimental batch override. This requires a supported full nonterminal
CPU checkpoint and uses its next scheduled learning rate. Terminal saves and
weights-only snapshots support forward inspection, with updates unavailable.
Do not weaken existing CaptureStart checks.

Show raw versus prepared text only where the retained provenance proves the
connection. Missing original files or historical vocabulary-fit records remain
unavailable. The saved vocabulary and merge rules can still be inspected. A
newly fitted demonstration is labelled new, not a replay of unavailable history.

For loss and updates use an actual bounded CPU capture, not an evaluation trace
relabeled as training. Extend the existing capture contract additively for
selected Q/K/V, scaling, mask, weighted sum, MLP neuron and matrix-product terms
where needed. Keep old records readable. All displayed sums reference the same
captured token/head/coordinate and show rounding separately from stored values.
AdamW includes moments, bias correction, clipping, decay and learning rate.

Existing debugger limits remain the starting bounds: 262,144 parameters,
512 vocabulary entries, four batch rows, 64 input positions, four layers/heads,
width 128 and 8x8 parameter windows. Additional trace output is independently
bounded to 1 MiB, with selected-position values and pagination rather than
whole-model activations. A capture fixes its probe. Selecting another probe
requires an explicit new isolated capture from the same pinned before-state,
batch and random state; label it a new capture and retain the previous record
until accepted replacement. Never imply a discarded capture can be queried for
uncaptured observations. Unsupported models get a specific reason and a link
to the tiny lesson; no automatic substitute model or synthetic values.

Changing source, checkpoint or input invalidates dependent observations at once.
Changing a selected head or cell requests only that evidence after explicit
interaction. Serialise the lesson's reads; cancel delivery and retain stale
response guards. Re-entry never applies an optimiser update or generates text.
Capture completion may preserve the bounded record in the lesson while server
job claims still respect their existing 120-second availability window.

Station 17 shows the captured post-update prediction before the temporary
weights are discarded. Station 18 uses an explicitly named saved checkpoint
(source or chosen comparison) with the same input IDs. Label that transition:
it cannot generate a longer reply from discarded post-update weights. The tiny
lab in part 2 supplies a durable after-update checkpoint for that complete path.

## 2. Tiny model laboratory

Use the native hand-written GPT with one layer, one head, width 8, context 16,
batch size 1, float32 on CPU, dropout 0, tied input/output weights and AdamW.
Use an authored small-text recipe with a character vocabulary and clearly show
why characters are tokens here. Also accept the person's ready dataset and
matching tokeniser within the lesson's 128-entry vocabulary bound. Do not
silently replace or truncate their vocabulary; ordinary Train remains available
for larger models. Minimum split lengths come from actual native validation.

Initialise is a real worker-owned action: prepare inputs, construct parameters
and optimiser, publish a full step-0 checkpoint, then finish without a forward
training pass, gradient or update. Explain zero/one initialisers as well as
random values. Record planned training length separately from completed updates.

The tiny lesson owns a new ordinary run; it never overwrites a selected existing
run. Add a typed internal worker stop boundary for initialisation and for exactly
one update, not a browser timer racing Pause. A settled lesson run uses the
existing stopped/resumable lifecycle with a clear teaching reason. Continuing
starts from its latest full saved state, including optimiser and RNG state.

Controls: Initialise; inspect; Run one update and capture; replay; compare; repeat
prediction; Continue a chosen number of steps; Stop. Capture and the published
next state must come from the same actual operation. Reuse the capture arithmetic
and checkpoint writer; do not execute an independent replay and claim it is the
published update. Tiny captures retain all parameter/gradient/moment arrays and the bounded full
forward activations from that actual update (maximum 1 MiB). Selecting another
tiny cell/head/position slices this same record, with zero execution; anything
not captured stays unavailable. Step/capture publication carries source and result revisions
and explicit partial failure status. Captures are durable alongside lesson-owned
checkpoints and reopen after browser/server restart. Publish an operation journal
before execution, immutable artifacts, then a completion manifest binding their
revisions/digests. Request IDs resolve to the recorded outcome across restart,
not merely in-memory deduplication. If a checkpoint publishes but the trace fails,
recover the advanced step and explicitly mark missing trace evidence; do not
repeat the update. Uncertain partial publication blocks further advance pending
reconciliation. Replay/selection/navigation do zero updates.

Choose an immutable total training horizon before initialising: default 32,
allowed 1–128 updates. Continue selects a count within the remaining horizon.
The total controls the learning-rate schedule and is never silently extended.
At the final step, label the experiment complete; use ordinary Train for a
larger new experiment. Save each actual tiny step with no silent pruning, reserve storage before
admission and cap each lesson run
(checkpoints, captures, journals and temporary publication included) at 64 MiB.
Storage shows the aggregate across runs; do not silently delete another lesson
to make room. Explain bounds and send
larger work to ordinary Train. Full tiny tensors are available as paginated
tables/heatmaps, without sampling. Show weight bytes separately from optimiser,
temporary activations, runtime overhead and on-disk checkpoint size.

Keep first-part guided evidence and this second-part durable progression distinct:
an isolated capture in the first part does not become a saved training branch.
The tiny lab is the explicit place to advance and retain that branch.

## 3. Deeper RAG and vector search

Extend the released Knowledge-base lab in place. Compare the same immutable
document snapshot/question/top-k using BM25, a selected scratch encoder and a
verified local base MiniLM encoder. Keep retrieval and answer-model settings
independent and label every changed variable. No encoder fine-tuning in this
increment and no changes to offline Ollama-only Outpost.

Reuse the reviewed isolated MiniLM reader and its pinned local asset format.
Inference runs in a bounded child outside the core server dependency environment,
loads once per job and is cancelled/reaped on stop or deadline. Verify existing
local assets before use. Missing assets show an explicit setup/download action;
no page load fetches weights or packages. Downloads, if needed, require the
person's deliberate action and show source, licence, size and destination.

MiniLM gets its own versioned evidence variant: exact asset/tokeniser/policy
identities, WordPiece pieces/IDs, masks, stretches, pooling, norm and actual 384D
vector. Scratch remains explicitly 32D with its 64-character prefix policy.
Keep old receipt hashes unchanged. Empty content is unranked. Preflight the
cumulative input and output budgets: at most 512 passages, 2,048 total stretches,
256 IDs per stretch, 32 passages per batch, 180 seconds and 32 MiB saved search
evidence. Reject over-budget work with a useful explanation before model loading.

Link source span -> chunk -> encoder input -> vector -> score/rank -> chosen
context -> answer/citation. Show real cosine products and norms, negative scores
and ties; scores are not confidence percentages. Add authored relevance grades
and held-back question evaluation with counts and unknown judgements visible.

Reuse actual 2D PCA and add optional rotatable/zoomable 3D, numerical coordinate
table and explained variance. Fit on passage vectors and project the question
in that basis. Insufficient rank means a missing axis, not invented movement.
Different encoder dimensions/spaces get separate maps; compare their ranks and
relevance by stable chunk ID, not apparent distances across different maps.

The execution view separates preparation from question-time retrieval and answer
generation. Show measured duration/status and unavailable measurements at each
link. Explain why ordinary search may suffice, why retrieval can help, and why
good search does not guarantee a faithful answer. Include the manual changed-note
experiment. SQLite is only needed if indexing/storage demands justify it; the
bounded immutable store is sufficient here. PostgreSQL, sync, hybrid reranking
and a drag-and-drop pipeline builder remain separate later tickets.

## 4. Explain a real chat reply

Unify Explore and microscope navigation on the existing secure Chat receipt.
Keep the full original prompt/reply with exact whitespace visible beside the
selected generated token. Connect retained input, chosen token, candidates,
probabilities and sampling draw to diagrams and tables. Ordinary prompt-only
Explore remains a new inspection, not an invented historical reply.

Every reconstructed request verifies the recorded checkpoint revision and current
consent; do not route a verified receipt into an unpinned live cache. If the file
is missing/replaced, retain the original reply and mark reconstruction unavailable.
Back restores reply/token/focus. Navigation never generates again. Preserve
stopped/partial streams and explicitly distinguish recorded versus recalculated
values. New streams retain a server-decoded cumulative generated prefix from
actual generated IDs, with explicit incomplete-UTF-8 behaviour; the displayed
text and captured prefix agree even on Stop. Do not concatenate separately
decoded byte-pair fragments and call that exact decoded output. Existing partial
receipts preserve their original displayed text unchanged and label canonical
decode evidence unavailable. Attention is not a direct transcript of reasoning.

Keep temporary receipts tab-scoped with the existing expiry/revocation rules.
Add explicit bounded JSON export/import for deliberate reopening after reload:
schema/version/size checks, plain text rendering, fresh privacy acknowledgement,
and no model execution or path access on import. Imported output is labelled an
imported record, not authenticated historical server evidence; reconstruction
requires current revision verification. Maximum one imported receipt, 2 MiB.
Do not silently persist private chat history.

Add opt-in inference measurements for native Chat, off by default. Show model
load/cache, token preparation, first-token and later generation wall timings;
process CPU-time delta; baseline and sampled peak RSS; exact token counts and
sampling cadence. Use at most 10 samples/second and 600 retained samples per
reply; longer traces aggregate with labels. Explain why weights and temporary
calculations use RAM. Identify concurrent work and process scope; these readings
are not exclusive per-reply allocation. Do not call token-compute sum total
wall time. Native Chat is CPU; GPU metrics are inapplicable, not zero. Old replies
and cancelled streams may lack final samples. Ollama-reported counters remain
separate from lab process measurements and unavailable internal operations.

## Data preservation and release

No resets, destructive migrations, Outpost changes or automatic network work.
Version new receipts additively. Test against disposable data. Before any home
restart, make a private rollback copy of owner data including temporary uploads;
inventory startup expiry separately and prevent the preservation check from
mistaking expired staging for unchanged files. Keep access-token preference off.

Each part updates Guides, glossary, reproducible local commands, architecture/API
notes and README screenshots from actual fixtures. Preserve existing manual paths.
Use explicit-path green commits on authorised main, push and safe deployment.

## Acceptance and open choices

Test a real tiny run from zero updates through one captured update, continuation
and inference. Compare displayed vectors, products, loss, AdamW and changed
weights to independent CPU calculations. Verify every Next/Back/depth/inspector
return retains identity and makes no unintended update or generation.

Test actual local MiniLM/scratch/BM25 on the same authored notes, save/reload
unchanged evidence, projection limits, missing judgements and unchanged answer
weights. Test real Chat output across receipt navigation/export/import, stale
weights, privacy revocation, cancellation and cold/warm measurements.

Run repository server/web/typecheck/build gates and real browser checks at
1440/390px, both themes and keyboard. A novice should be able to explain where
one prediction and one update came from; automated checks alone do not prove
this. Invite owner feedback on a working stage before claiming comprehension.

Builder choices: exact component splitting, chart geometry, stable error names,
test fixture wording and scheduling within each part. They may refine resource
bounds only with measured reasons documented in the implementation plan. The
owner's four-part order and what/why/how teaching depth are fixed requirements.

## Builder-check resolutions

A fresh second engineer reviewed the design against current code. Material
questions were resolved as documented builder decisions: one-probe recapture
versus complete retained tiny evidence; immutable training horizon; same-split
nonterminal manual-update eligibility; durable request outcomes and per-run
quota; named saved weights for final generation after a disposable capture;
and new canonical stopped-stream prefix evidence without rewriting old replies.
These choices preserve the requested learning sequence and real-data constraints.
No product code or running service was changed during this design pass.

## Owner-directed visual refinement, 2 December

Before release the owner asked for substantially more heatmaps, detailed network
and process diagrams, charts and numerical tables across the app, not only Tiny.
This refines the approved teaching presentation; it does not authorise fabricated
model data or larger parked integrations. Default to a visual and one short
explanation, with deeper prose and mathematics available on demand.

- Tiny: show actual native topology and tensor shapes, selectable parameter maps,
  matched before/after maps, signed differences and gradients, recorded attention
  and activation matrices, and probability comparisons. Starting checkpoints show
  real initial weights and clearly unavailable forward/update evidence.
- Follow: connect token blocks, vocabulary tables, the actual configured architecture,
  tensor operations and numerical output. Preserve one selected example and existing
  consent, source identity and capture boundaries.
- Existing dataset, tokeniser, Train and Runs pages: use existing visual components,
  add missing process/comparison/recorded-evidence tables, and disclose long prose.
  Inspect every main route for meaningful gaps; avoid decorative charts where a
  concise labelled table already explains a settings or storage operation.
- Chat and RAG: retain the original response and actual retrieval vectors/ranks;
  preserve the recent plotted measurements and shared evidence scopes. Reuse the
  existing libraries/components instead of introducing parallel chart frameworks.

Root integrates shared files and docs. Three parallel agents own Tiny visual
readouts, Follow presentation, and the existing core-page audit respectively.
Independent review, numerical interaction tests, real browser checks at desktop
and 390 px in both themes, and fresh README screenshots apply to these refinements.
