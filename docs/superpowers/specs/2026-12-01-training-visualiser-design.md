# Connected Training Visualiser

Owner request,1December: interactive visual teaching using actual source data,
saved vocabularies and checkpoint values. Five required views are pipeline,
tokeniser, embedding map, next-token probabilities and checkpoint playback.
The owner authorises filling missing features within the existing app and has
delegated implementation choices. This extends the teaching-first batch;
large pretrained/RAG integrations remain parked.

## Reuse and connect

Existing Tokeniser explorer and Explore already show actual IDs/embedding rows,
next-token scores and forward calculations. Runs Timeline already provides
checkpoint slider/playback, PCA token maps aligned to a fixed reference,
attention and per-token Surprise. The new experience must connect these assets
rather than create duplicate mathematical engines. Use an obvious Training
Visualiser entry from a saved run, preserving the existing Timeline deep link.

Pipeline: raw source→saved training split→saved tokeniser→IDs→embedding rows→
blocks→predictions→loss→gradients→update. Each stage has what/why/how, actual
run-linked evidence or explicit unavailable status, and a deeper direct link.
Do not display the current dataset as the exact original fitting text unless
saved evidence proves identity. Distinguish diagrams of process from measured
values. The setup example can remain explicitly illustrative; saved-run values
in this experience must be real.

The fixed prompt uses the run's own tokeniser; retain IDs across selected saved
steps. Allow selecting a checkpoint, inspecting numerical probabilities and
comparing initial/intermediate/final saved states. Earliest saved is not initial
unless step0exists; missing/deleted/unreadable states stay labelled, no invented
interpolation or replacement. Chart probabilities for the same candidate IDs
across saved steps. Default display is bounded (e.g.top choices at selected
step) and does not imply omitted candidates have zero probability. Scores
normalise over the actual whole vocabulary before slicing.

Use existing2D PCA mapping: real embedding rows projected per checkpoint and
aligned by rotation/reflection to a fixed reference, shared view bounds. Explain
variance retained, distortion and changing PCA axes; map motion alone is not
proof of a semantic relationship or a full-dimensional distance. Numerical
rows/full-space neighbours remain inspectable. For requested saved-data playback
show only actual saved frames, not generated intermediate point coordinates.
The expanded owner specification below requires both2D and3D. Use PCA for both; UMAP/t-SNE are alternatives, not mandatory dependencies. A3D view must provide rotation/zoom and the same numerical/source caveats.

## Actual model weights

A separate discoverable weights view opens the exact selected saved step.
Catalogue unique named parameter tensors, roles, shape,dtype,element count,
bytes and tied aliases. Read a bounded selected matrix/vector window; render
the same values as a signed heatmap and accessible numeric table. Histogram
and summary explicitly describe the displayed window unless full-tensor
statistics were actually computed. Row/column meaning follows parameter role.
Weights are learned stored numbers; activations are calculated for the prompt.
No interpreting an individual coordinate as a named fact or concept.

Reuse exact saved-step loading/verification and existing private/archive rules,
read-only CPU inspection, bounded output and no arbitrary file paths. Training
memory/deployment size work is described in contextual learning help Task7.

## Verification

Authored tiny real training run saving step0/intermediate/final; compare API
values against actual tensors and softmax, existing tokeniser and PCA routines.
Changing checkpoints must preserve prompt/IDs and clearly scope observations.
No checkpoint0label on a later first-save. Keyboard playback, reduced motion,
empty/error/missing/private states,1440/390both themes, exact guide links and
README real-fixture screenshots. Independent review plus repository gates.

## Expanded owner specification: neural-network microscope

The owner explicitly expanded this on1December to cover all the following,
including the same depth from Chat. Treat these as requirements to audit and
implement incrementally, not as suggestions that can silently be dropped.

1. Every pipeline stage is clickable/expandable: purpose, why, input/output,
   actual underlying data and whether fixed or changed during training.
2. Tokeniser: coloured arbitrary-input pieces andIDs, complete searchable
   vocabulary, actual dataset token frequencies, efficiency, construction and
   same-input tokeniser comparison. IDs are arbitrary labels, not meaning.
3. Dynamic actual architecture: embeddings/positions, blocks/heads/MLP/norm/
   output and connections; zoom/pan/collapse; each component's input/output
   dimensions, parameter count, shapes, learned tensors and payload bytes.
4. Weights: signed blue-negative/red-positive heatmap, exact hover/focus values,
   numeric-table alternative, histograms/min/max/mean/std, bounded windows,
   checkpoint difference magnitude/direction and explicit sampling scope.
5. Both2D and3D token embeddings with PCA (other algorithms optional), search,
   raw vectors, full-space cosine neighbours, selectable token groups and
   before/after/checkpoint comparisons. Stable projection or documented
   alignment, no semantic claims unsupported by data.
6. Attention matrix and weighted token-connection diagram, head/layer selection
   and checkpoint comparison, actual scores, row/column meanings. Attention
   alone is not a direct explanation of reasoning.
7. Activations/hidden states/residual/neuron strengths, heatmaps/distributions,
   selected-token trace across layers. Distinguish temporary input-dependent
   activations from stored learned parameters.
8. Next-token predictions: logits/probability bars, tokenised input, actual
   chosen output and following steps; same-input checkpoint comparison.
9. Central shared model/checkpoint selector updates every associated view;
   side-by-side any two saved checkpoints. Save configurable true initial,
   periodic and final states; storage limits/retention, no fabricated frames.
10. Real-time/history metrics: train/validation loss, perplexity,learningrate,
    gradientnorm, update magnitude, epochs/steps/tokens/throughput,CPU/GPU
    utilisation/memory, scoped ETA and checkpoint correlation. Only supported
    evidence can motivate overfitting/gradient/instability hints.
11. Raw inspector: actual config/tokeniser/vocab/metadata/namedtensors/shapes/
    dtype/weights/checkpointmetadata/optimiser if present/counts/filebytes.
    Export selected bounded data as JSON/CSV/NumPy where appropriate. Support
    current actual formats/capabilities, not arbitrary unsafe pickle uploads.
12. Every view has optional what/why/before/during/inference/how-to-interpret
    explanation, plain first, mathematical depth expandable and linked.
13. Existing design tokens, progressive disclosure, shared selection,
    fullscreen where useful, keyboard/narrow-screen and desktop usability.
14. Actual data, CPU inspection, bounded output/sampling, asynchronous expensive
    analysis outside training loop and bounded projection caching; report
    sampled/aggregated/missing/unsupported states clearly.
15. Audit existing code before each missing slice, prioritised implementation
    plan, individual Beads/dependencies/acceptance and independently reviewed
    functional increments. Update README with real authored-fixture screenshots.

## Initial state is a first-class observation

Owner additionally emphasised seeing a model before training and how data gets
into it. A newly initialised network contains random parameters (some biases/
norm defaults follow actual constructors); no-model-yet is a different state.
A fitted tokeniser may already have read training text while model weights
have never received an update. Show exact IDs→random embedding rows→initial
prediction→target loss→gradient→first change using saved step0 and actual
training evidence. Text is not copied into parameters as documents. General
GPT initial-saving support must be audited separately from the existing
fixed24-step lesson which already saves0. Legacy runs without0must not pretend
the earliest later state is random initialisation.

## 16. Training data and target explorer

Select real training text and inspect its source/prepared-text identity, actual
token pieces/IDs and input/target tensors. Show x=tokens[:-1],y=tokens[1:]
with colour-coded rows and arrows; each visible prefix predicts the following
actual piece. Targets come from the text, not human labels or another model.
Make the causal mask's permitted positions inspectable; do not imply a
noncausal experimental model uses that mask. Show actual window boundaries
and grouping into batches. Do not represent word-level illustration as the
selected character/BPE tokenisation. If extraction/raw bytes were not retained,
say prepared text is available rather than fabricating original raw material.

## 17. Captured single training-step debugger

Extend actual isolated One step machinery where possible: source/IDs/x/y→
embedding lookup→forward activations→logits/probabilities→per-target and
mean cross-entropy→backprop signed gradients→optimiser/lr→before/after
weights→same-input updated prediction. Show raw arrays/maths progressively.
Forward/back/pause/replay traverse a captured operation sequence and must
never apply another optimiser update. A new calculated experiment is explicit
and isolated from live weights/checkpoints. Lightweight bounded small-model
mode; asynchronous work/CPU memory bounds, cancellation and clear limits.
Separate training (updates) from validation/inference (fixed weights). Display
actual optimiser behaviour; do not teach a simple learning-rate-times-gradient
formula as if it described AdamW's complete update. Capture limitations, model
identity, provenance and whether evidence is reconstructed must remain visible.
