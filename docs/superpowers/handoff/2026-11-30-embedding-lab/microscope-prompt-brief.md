# Follow an actual prediction — lab-g3c.10

This is the current teaching batch, covering the owner's attention, activation
and prediction requirements. The same evidence contract must later support the
exact Chat handoff in lab-g3c.13. Read task 10 in the microscope plan and the
completed exact-reader and shared-workspace reports. No external models, RAG
integration or network service is part of this task.

## Starting question and useful first screen

Start with “What happened when this saved model read my text?” Show the actual
token pieces and IDs, selected prediction position, saved step and revision.
Give the learner a compact path: numbered pieces → lookup rows → mixing with
earlier pieces → scores for every possible next piece → chances. Every stage
needs what, why, inputs, outputs, what changes during training and what happens
during inference. Explain new terms where they appear, with optional numerical
depth and links to the guide. Do not start with a wall of formulas.

The input is entered explicitly. Opening a tab or help icon must not start an
expensive calculation. Retain submitted text/IDs in tab memory only. A Chat
handoff uses retained IDs directly; decoding and re-encoding is not equivalent
for all BPE sequences. A changed prompt is a new observation, not a continuation
of the old one. A longer context must be either rejected with a clear reason or
explicitly cropped with exact retained positions; never silently shorten it.

## Reuse after checking identity

Existing `inspect/service.py` defines the five Explore parts, resolves a prompt,
collects embedding/attention/residual values and presents next-token scores.
Its ordinary path loads through the adapter registry and rounds response floats
to four decimal places. That path is useful teaching precedent, not the new
microscope's exact version guarantee or a raw numerical export.

`model/gpt.py` already captures native embedding, attention and residual values.
`GPTAdapter.forward` and the scoped hook helpers in `kinds/gpt_kind.py` expose
actual intermediate values. Inspect their operation and allocation scope before
reuse. Do not construct another attention or transformer engine for a diagram.
Use the exact-reader callback and a narrowly scoped read-only native forward
entry point, with actual CPU weights, eval mode and no gradients. Release the
model after bounded results are copied. Public results cannot expose an adapter
or retain its live cache. Agree on the necessary reader extension before editing
shared files; the debugger owns those files until its review completes.

The same explicitly retained IDs and position apply to both selected saved
states. Verify compatible architecture and frozen vocabulary before comparing.
Run, step, revision, consent and tokeniser identity are required on every read.
If B is unavailable, do not silently publish an A-only comparison. Missing
values remain missing. Recheck both sources before publication. Preserve named,
archived, offline and reset behaviour. Source receipts are evidence of specific
files, not proof that arbitrary external edits are a transactional snapshot.

## Attention: two coordinated views

Provide a matrix and token-to-token connections for a selected layer and head.
Rows mean the querying token; columns mean the token being read. Show exact raw
scores on hover and keyboard focus, with an accessible numeric table. Connection
width/opacity encodes the same scores, never an invented importance measure.
Show a selected query clearly and make its row sum inspectable. If drawing only
the strongest connections, label the omitted count/mass and retain the full
bounded row in the table. Do not draw omitted entries as measured zero.

Show the actual causal mask, including honest absence when the experimental
model has masking disabled. In inference dropout is inactive; distinguish
normalised attention probabilities from training-time dropout-scaled values.
Layer/head controls and an A/B view should make it possible to compare one
query's pattern at two exact saves. Attention is one mechanism in the forward
calculation. Its high value is not proof of a cause, a fact, or the model's
reasoning. Link causal experiments separately if the existing ablation tools are
offered; do not relabel those older tools as this pinned observation.

## Activations: follow one token through the layers

Show the selected token's actual embedding and residual representation through
the active blocks, with labelled pre/post-normalisation or MLP locations.
Weights are stored learned numbers. Activations are temporary numbers calculated
from this input and these weights. An activation can change when the prompt
changes even if no model parameter is updated.

Provide heatmaps, a distribution histogram, exact dimensions, and raw values.
For a selected MLP layer show actual neuron activation strengths, identifying
whether values are before or after GELU. Optional/disabled MLP, positions,
normalisation and residual connections must follow the actual build. A dormant
stored parameter is not evidence that an operation ran. Signed values use the
existing colour tokens; scope statistics to the actual captured array or window.
Large arrays use bounded paging/sampling with explicit offsets and coverage.

## Predictions: scores, probabilities and a chosen piece

Show raw logits and probabilities normalised over the complete actual vocabulary
before taking a displayed subset. Horizontal bars use those probabilities; their
visible sum need not equal one. Give the omitted probability mass. The numerical
view preserves unrounded source floats; visual text may format them for reading.
Stable sorting and ties must be specified, not left to chart order.

Separate the model's unmodified chances from temperature/top-k adjusted chances.
Greedy selection and a seeded random draw are distinct choices. Show an actual
selected token only after a real explicit generation step, or from retained Chat
evidence. Ordinary prompt inspection by itself has not chosen or generated a
reply. Subsequent generation uses the exact accumulated IDs and clearly shows
any rolling context window. Prefer the existing sampling/generation engine with
exact-source checks, rather than a new independent sampler.

For A/B comparison use one shared set of candidate IDs and show the probability
of every displayed candidate in both states. A candidate outside one state's
top list can still have a nonzero probability. Do not teach a missing top-list
entry as zero. An untrained model can be biased by random initialisation; do not
fabricate a uniform initial distribution. Same-input changes show a measured
behaviour difference, not proof of improved factual answers.

## Bounds, lifecycle and verification

Before implementation, propose explicit limits for prompt bytes/IDs, supported
model sizes, captured layers/heads/windows, operation count, response bytes and
concurrent work. Inspect native capture allocations as well as serialized output.
A tiny response does not bound a full attention tensor or all-layer activation
capture. Heavy work must run away from the training loop with cancellation and
well-defined cache expiry if cached. Use exact revision/IDs/settings/window keys,
reauthorise cached results and discard stale evidence on selection changes.
No GPU model is needed for these observations. Record measured time/memory scope;
do not infer no performance impact merely from using another thread.

Tests must independently compare actual forward values, whole-vocabulary softmax,
mask rows, raw activations and selected choices against a real authored CPU
model at step 0 and a later save. Cover optional architecture flags, Unicode/BPE
retained IDs, non-finite/refused arrays, invalid windows, changed/deleted saves,
consent removal, incompatible A/B, cancellation and no live model/RNG mutation.
Use real browser fixtures for matrix/connection agreement, layer/head selection,
selected-token trace, probability bars, raw tables, checkpoint switching and
explicit generation. Check keyboard, 1440 px and 390 px, both themes, focus return
and no page overflow. Capture actual screenshots and a numerical receipt.

The manual guide must explain where the code runs, how to start the local
server, submit the same explicit request from a terminal and inspect the exact
returned numbers. Root owns the guide, glossary, README and release bookkeeping.
Deliver implementation, actual checks and independent review incrementally:
shared bounded prompt observation first, then attention, activations and
prediction/generation views. Each increment needs its own complete usable
entry point. All requirements remain open until verified, including the later
exact Chat handoff and shared timeline.
