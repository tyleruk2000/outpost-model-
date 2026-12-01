# Captured training-step debugger — lab-g3c.7

Owner requirement17. Implement only after root confirms reviewed foundations for
exact saved state, actual targets/batches and tensor inspection. This is an opt-in
small-model experiment. It must never become a second training control for the
live run. Read plan task7 and the actual training/one_step.py and loop.py paths.
The existing One step view is a numerical starting point, not immutable replay.

## Core distinction

**Capture** performs one real training iteration on an isolated copy, using the
saved starting weights, validated training state and a verified actual batch.
It creates an immutable bounded record. **Replay** only changes which part of
that record the browser shows. Back, forward, pause and replay execute no forward
pass, gradient calculation or optimiser update. A fresh experiment is a separately
labelled explicit action. Never silently recapture after changing a display tab.

The result must identify the source run/step/revision, frozen tokeniser, batch
mode and input identity, exact retained IDs, model/build, random-state policy,
learning rate/schedule, optimiser and captured tensor-window scope. A selected
snapshot lacks training history: refuse an exact-resume capture or offer a
separately named weights-only fresh-optimiser experiment, never silently substitute
it. Choose the simpler refusal initially if needed. Missing or malformed saved
optimiser/RNG/input state means unavailable, not reconstructed historical evidence.

## Captured sequence

1. Preparation: actual input text where retained, decoded stream where not,
   token IDs, X/Y tensors and the one-position target shift. Reuse task6 evidence.
2. Embedding lookup: selected actual table rows and positional contributions.
3. Forward pass: selected actual intermediate values from the *training* forward
   pass. Capture hooks or direct instrumentation may record bounded windows;
   do not substitute a second eval pass and present it as the operation used to
   calculate loss. Dropout, residual, mask, norm and MLP switches must be honoured.
4. Prediction: actual logits, probabilities and target at selected positions.
   No token is sampled as part of ordinary teacher-forced loss unless code does so.
5. Loss: per-position negative log target probability, actual mean and contributing
   position count. Connect the plain explanation to cross-entropy's precise units.
6. Backpropagation: actual gradient windows from backward, with before/after clipping
   distinction. Explain sign as sensitivity to loss, not a command to always add
   or subtract that value directly.
7. Optimisation: real AdamW step using current learning rate, moments, bias correction,
   epsilon and weight decay. Show a selected coordinate's actual calculation and
   state; do not teach a plain SGD update while executing AdamW.
8. Weight comparison: matching before/after/delta cells and change summaries. This
   capture measures one actual isolated update; arbitrary checkpoint differences
   elsewhere may span many updates.
9. Same-input check: explicitly labelled eval/inference pass with the updated
   weights, without another backward or optimiser call. Explain dropout differences
   from the captured training pass; an apples-to-apples before/after evaluation
   comparison needs separately captured evaluation passes with the same policy.

For each stage show what/why, inputs/outputs, which values persist, and where this
happens in a Python training script. Animation is a presentation of recorded
operations, not a measurement of their real elapsed timing. Raw arrays, shapes,
selected coordinates and calculation details remain available in a disclosure.
Keep main view visual and short, with a clear Next stage action and progress.

## Isolation, bounds and lifecycle

Reuse real training functions; do not create an approximation engine. Capture
must leave saved files, live adapters/model/optimiser, batch generators and global
training RNG unchanged. PyTorch dropout draws from RNG: isolate that state using
a proven existing lock/fork policy or a separate process, and independently test
interleaving with real training. Measure capture overhead and lock duration before
claiming it does not affect training. If safe capture must wait for an idle run,
say so and queue/refuse explicitly instead of pausing training invisibly.

Set explicit supported model, batch/context, tensor-window and total capture-byte
budgets before work begins. Expensive work occurs outside the training loop and
is started by the user. Provide progress/cancellation without publishing partial
frames as complete. Do not retain whole weight copies beyond their needed phase.
Records have a bounded process-memory lifetime and unguessable opaque identifier;
no private prompt/IDs in URLs, logs or disk caches. Session reset and consent
changes revoke access. Define eviction and recovery messages. A later source
revision change must never cause an old capture to be silently relabelled as a
new checkpoint. State whether the immutable recorded experiment remains viewable
or is revoked; apply privacy rules consistently.

Replay buttons must operate locally over captured frames. Test with a spy/counter
that repeated replay and navigation make zero optimiser calls and no additional
model execution. Record checksum before and after replay. Keep 'capture another
step' separate from 'next stage'. Do not promise reverse training or make a live
model step backwards.

## Verification

Independently run a real tiny CPU step from an identical saved checkpoint and
batch; compare actual training logits/loss, gradient windows, clipping, moments,
parameter before/after/delta and evaluation-after predictions. Include actual
step0 empty moments and mature moments, nonzero dropout, optional model switches,
learning-rate warm-up and weight-decay/nondecay groups. Cover input evidence and
checkpoint replacement, private consent, snapshots, malformed state, limits,
cancellation, failure cleanup, record expiry and interleaved training RNG.

Browser a real authored private run, all nine captured stages, raw numbers and
back/forward/pause/replay with immutable checksum. Keyboard and focus,1440/390px,
both themes, no page overflow. Use the shared selection's source identity and
make an explicit selected-checkpoint change end or separately label the capture.
No owner data, model downloads, Outpost changes, commits or subagents. Root owns
integration/docs/Beads and an independent reviewer gates completion. Return exact
patch/hash, actual numerical fixture, scope/overhead measurements, test commands,
screenshots and glossary terms in
`/private/tmp/modellab-microscope-debugger-report.md`.
