# Training data and target explorer — lab-g3c.6

Refines owner requirement16 and task6 in the microscope plan. Root must confirm
foundation/initial-state/shared-workspace review clearance before implementation.
Use actual saved data only. No owner-data experiments, Outpost changes, services,
commits or subagents. Root integrates and owns shared docs/Beads.

## Main lesson

Training software gets its expected answers from the original token sequence.
For a window of T+1 actual IDs, inputs are positions0..T−1 and targets are1..T.
The model receives the input sequence and predicts a next token at every position.
When enabled in this actual build, the causal mask prevents each position from
reading future input positions during its prediction. A deliberately disabled
mask must be shown as disabled, including the resulting future-token access. Multiple windows form a B×T batch. No person or second model
labels these next-token targets. Tokens may be characters, bytes or learned
pieces; never force illustrative word boundaries onto the actual tokeniser.

Use aligned coloured input/target blocks with connectors, a selected prediction
position, visible-prefix highlighting, a clearly marked expected next piece and
an expandable matrix of causal access. Every colour has a text/shape equivalent.
Step through prediction positions by keyboard. Add a batch view and raw IDs/shape
alternative. Explain padding/truncation only if this actual loader uses them.
Do not draw a padding token the GPT loader never emits.

## Two distinct evidence modes

1. **Selected text example.** Use an actual retained dataset excerpt, explicitly
   encoded for this lesson with the chosen saved tokeniser. Show prepared text
   unless raw source is retained. Label current-dataset identity and whether it
   matches the run's recorded input hash. This is not a claim that training used
   precisely this excerpt or these boundaries. BPE boundaries may differ from
   encoding the whole source document.
2. **Verified training stream.** Read actual encoded/sharded token IDs whose
   tokeniser and input identity match the saved run. Show an explicitly selected
   stream window or a reproduced next batch using saved batch state when that is
   genuinely available and validated. Label which it is. An old run did not
   universally save historical batch offsets; never call a newly selected window
   the batch previously used at an arbitrary historical step.

Source-to-token offsets are not universally retained. Display document coordinates
only when verified sidecar/origin evidence supports them. Otherwise distinguish
'decoded token stream' from the original source text and explain what is unavailable.
Document separators, character unknowns and split boundaries must remain visible.
Validation windows do not update weights. Inference has inputs but no required
training target; optional scoring is separate from generating a response.

## Server and state requirements

Reuse actual TokenSource/shards/batch implementations and immutable saved reader.
Do not invent a second tokenisation or batching algorithm. Pin run/step/revision
and consent; validate input identity before reading. Work must be bounded before
encoding/reading/allocating, with explicit visible row/window limits. Show selected
rows as a sample if the real batch is bigger. Preserve actual saved batch_size and
block_size; a teaching-size window is not the full batch just because it fits UI.

If showing the exact next batch, clone validated generator/sampler state and use
the real sampling policy, including epochs and rollover; never advance the live
training generator. A weights-only snapshot may offer stream windows but cannot
claim saved training-generator continuity. Fresh state reconstruction must be a
separate explicit experiment, never an alleged saved historical batch.

Prepare a strict typed contract including evidence mode, split, source identity,
retained/decoded-text distinction, IDs, X/Y, shapes, selected row offsets and
whether actual next-batch reproduction was possible. Private data never enters
URLs, persistent browser storage, logs or public screenshots. Switching shared
model/step/consent clears old results and aborts pending reads. Handle deleted or
mismatched datasets, disconnected named storage, missing shards and legacy input
evidence without silently building a new corpus on page load.

## Acceptance evidence

Compare returned X/Y independently against native get_batch on authored real
character and BPE streams. Check final target, one-position shift, causal mask,
selected prefix, short/Unicode/unknown/separator cases, random and epoch policies,
rollover, bounds, missing/mismatched input identity, privacy before reads, exact
revision changes and unchanged training RNG. Include a BPE excerpt-boundary case
that proves selected-text and training-stream modes are not interchangeable.

Browser real authored private data through actual0/intermediate/final selection;
no simulated numerical fixtures used as release screenshots.1440/390/light/dark,
keyboard position/batch controls, loading/empty/error/unavailable, numeric-table
alternative and no page overflow. Use progressive explanations covering what,
why, before/during/after training, input/output and how to run the actual operation
by hand. Link training lesson and self-supervised explanation. Return exact
ownedfiles/patch/hash, commands/results, independent numerical examples, screenshots,
new glossary terms and limitations to /private/tmp/modellab-microscope-targets-report.md.
