# Read measured training progress — lab-g3c.12

This is the current teaching batch. Reuse the existing Runs charts, hardware
records and timing explanations; do not replace functioning evidence with an
unrelated dashboard. Read task 12 of the microscope plan and audit the current
writer before implementing. The owner needs to connect each metric to what the
model actually did, including what it means before the first update.

## Existing evidence and gaps to verify

`training/loop.py` emits each ordinary GPT step's loss, learning rate, gradient
norm and tokens per second. Its throughput uses the configured batch size times
context divided by measured step seconds. `RunCharts.tsx` already presents loss,
speed and gradient data. `RunHeader.tsx` distinguishes an active run's current
speed. `hardware.py` records process and machine measurements, supports NVIDIA
and Apple memory probes where available, and thins records while preserving
specified extrema. Read these implementations and their tests before changing
definitions or deriving new numbers.

Do not invent missing historical metrics. A saved checkpoint at zero is evidence
of initial weights; it is not evidence that a baseline loss, GPU utilisation or
update magnitude was measured. An absent field gets an explanation and a path to
collect it on a later run where supported. A failed hardware probe is unavailable,
not zero usage. MPS memory counters can overlap and Apple GPU utilisation is not
provided by the current PyTorch probe. Process RSS covers more than model weights.

## Learner view and exact association

Keep one shared run/checkpoint selection. Put the selected actual saved step on
the existing step-based charts, retaining the distinction between the checkpoint
and nearby measurements. Never move a point to the checkpoint's step to make
it line up. A save between evaluation events has no exact evaluation at that
step. Offer a labelled nearest or surrounding observation only when the UI says
which step was actually measured.

Provide an overview of prediction quality, learning controls and resource cost,
then optional raw rows and equations. Each chart needs its unit, measurement
scope, what a useful change can mean and what it cannot prove. Keyboard users
must inspect the same point values as pointer users. Use existing colour/type
tokens and text alternatives; make shared checkpoint markers distinct from data
points and from unsupported/missing values.

Loss explanations distinguish the actual training batch from separately sampled
training/validation evaluation. Validation measures predictions without changing
weights. Lower loss does not establish factual correctness. Perplexity is
`exp(mean cross-entropy in nats per token)` for the compatible GPT loss only.
Explain it as a prediction-uncertainty measure, with limits: changing the
tokeniser changes the units, so two unlike tokenisations are not automatically
comparable. It is not the number of words the model knows. Encoder contrastive
loss must not be labelled GPT perplexity. Overflow and non-finite input produce
an unavailable value rather than a fabricated finite cap.

Explain learning rate, clipping and the recorded gradient norm together. A large
norm or clipping event alone is not proof of exploding gradients. A small norm
does not prove vanishing gradients without suitable context. Suggestions quote
the actual window, values and threshold used, state limitations and link to
controls; avoid claiming a diagnosis from one point. Overfitting guidance can
describe a sustained widening gap between comparable held-back and training
measurements. Missing or incompatible evaluation scopes cannot support that hint.

Tokens processed count actual update work, including repeated windows; they are
not unique corpus tokens or the model's knowledge. Random windows and epoch
sampling need different explanations. Resumed or interrupted runs need the
writer's actual recorded history rather than naive step multiplication when
configuration/history makes that multiplication wrong. An ETA must say which
recent measured rate and remaining work it uses. Paused, queued, stalled or
missing rates have no running completion estimate. Check whether evaluation and
save time are included before calling it a total completion estimate.

## True update magnitude is a separate measurement

A difference between two checkpoints is cumulative displacement between saves.
It is not a per-step update or the sum of update magnitudes. The debugger's
selected-cell delta is one actual update on its isolated model; it is not a
recorded update of the live run.

If adding live weight-update measurements, first propose an explicitly enabled,
backward-compatible setting. Define the metric mathematically (for example
global L2 norm of actual after-minus-before parameters, counting tied storage
once), exactly which tensors it covers, frequency and whether it is full or
sampled. Dormant/no-gradient parameters and weight decay follow the actual
optimiser. Report a sampled window as a sample, not a full-model norm.

Budget the retained before values and extra arithmetic before admitting the run.
Avoid an unmeasured full GPU-to-CPU copy each step. Measure CPU cost and supported
accelerator overhead separately before enabling broadly; unsupported devices
must explain the restriction. Missing old runs remain missing. Native update
ordering, clipping, random state, interruption and checkpoint semantics must
remain unchanged. Default existing runs should pay no new tensor-copy cost.

## Implementation and verification sequence

1. Inventory actual fields, units, timing and missing states in current records.
   Write a short field-to-chart contract with the source code and schema for each.
2. Add derived values and exact checkpoint correlation to existing charts, with
   point-of-use help and raw rows. Do this separately from writer changes.
3. Design and test the opt-in update measurement, then surface its real recorded
   history and measured overhead. Preserve old records and normal defaults.
4. Verify authored initial/intermediate/final observations, resumed and paused
   history, zero/non-finite/overflow cases, no invented hardware data, tied-array
   arithmetic, actual numerical update against an independent native operation,
   accessible charts and both themes at 1440/390 px.

Root owns guide/glossary/README and release bookkeeping. The manual procedure
must show where metric records live, how to read their actual rows in a terminal
and how to calculate one derived value without the browser. Include a screenshot
and receipt from an authored real run. Independent review and appropriate full
gates are required before release. Keep this ticket open if any requested metric
has neither implemented support nor a detailed, explicit unsupported scope.
