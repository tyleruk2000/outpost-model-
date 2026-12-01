# Neural-network microscope implementation plan

Owner-authorised teaching batch, 1 December 2026. Read the full17-part design
and source audit before implementing. Existing datasets/vocabulary help,
memory estimates/disk-backed inputs and access-token option are separate
reviewed/in-review increments; do not duplicate them. Bigger MiniLM/RAG/tuning
projects remain parked.

## Priorities and method

Save realinitial state and establish exact checkpoint/consent/budget access
first. Then deliver sharedworkspace, weights and actualdata/targets, followed
by capturedstep debugger. Architecture/promptpanels/projections build on those
foundations; Chat uses identical identity. Metrics/retention remain independent
reviewable increments. Every newterm gets glossary; everyview needs what/why/
inputs/outputs/fixed-or-trained/inference/depth. No simulated measureddata.

Use scoped subagents at appropriate cost, meaningful tests first and independent
review. Root integrates exact paths, fullgates and actualbrowser privatefixtures
then updates Mac/LAN while preserving ownerdata. No push/PR or Outpost edits.

## 1. Verified checkpoint inspection foundation — lab-g3c.1

Dependencies: existing reviewed application.

Build the common immutable observation contract before exposing new raw/model views. Existing server/modellab/kinds/registry.py read_step and training/runs.py RunStore.open_step pin placement; gpt_kind.load_verified_gpt, chat/inspector.py revisions and inspect/training_lesson.py paired rechecks offer patterns. Existing path-only two-adapter cache is not sufficient proof of a version.

Implement a bounded CPU inspection session/reader that binds run, exact step, full/snapshot format, descriptor revision, model/tokeniser identity, explicit private confirmation and supported kind. Preserve named/archive/offline/reset policies. Preflight file/model/work/output sizes before expensive decode; cap concurrency, cancel/evict safely and avoid mutating training state. Recheck versions before publication and on every cached result. Never fall back to latest for an explicit missing/replaced reference. Do not introduce arbitrary path or pickle upload endpoints. Support GPT first and explicit scratch capabilities; unsupported optional MiniLM stays parked.

Next: define typed request/response/error and reader lifetime in a scoped brief; test race/refusal before adding panels. Acceptance: same-step replacement/full-vs-snapshot promotion/delete/rewind/archive races, tokeniser mismatch, private refusal before read, CPU/no mutation, bounded decode/output/concurrency, old missing evidence labelled, exact fresh-process values. Reuse established errors and avoid copying strict Tiny-only lesson constraints to all architectures.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed implementation checkpoint: `2df3f14`. Full core2,865passed/9skipped;
see microscope-foundation-report/review/gates in the current handoff. It was deployed with the shared workspace in `e61b91b`; the subsequent tensor
release is `31af53f`.

## 2. Save and teach the real model before its first update — lab-g3c.2

Dependencies: existing reviewed application.

First user-visible priority: ordinary GPT currently omits step0 while strict24-step lesson and scratch encoder already save it. Extend training/loop.py fresh-run path with an explicit persisted initial-save policy, before update1 and only for a genuinely new run (resume_step is None). Preserve legacy configs and genuine legacy missing0; do not regenerate a supposed historical initial state. Prefer a full initial checkpoint so Continue is real; empty AdamW moments at0 differ from mature full state. General dropout CPU RNG save/restore needs verified exact initial continuation, separate accelerator limits.

Update kinds/gpt_kind.py count/disk estimate and worker admission/reservation including named storage. Retain atomic publication/recovery/events and strict lesson semantics. UI explains queued/preparing vs model initialised vs trained, fixed already-fitted tokeniser versus random embedding/linear weights and constant biases/norm defaults. Use exact saved rows and a fixed probe to compare0/intermediate/final; no fabricated baseline loss if none recorded.

Next: inspect prepare_gpt_state/train_gpt/save paths and existing training-lesson tests, design backward-compatible configuration then test0 publication/Continue. Acceptance: actual tensors match seeded pre-update state; first update after resume agrees including dropout where supported; stop/cancel/disk-full before/after0, duplicate prevention, local/named/archive flow, exact saved counts/size estimates, UI never calls first later save initial. Existing lesson/scratch tests unchanged.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and released as `dd7534b` on 1 December. Ordinary initial-state CPU
continuation, actual browser fixture and full release gates are recorded in
`../handoff/2026-11-30-embedding-lab/initial-state-release-gates.md`.

## 3. Shared microscope workspace and checkpoint selection — lab-g3c.3

Dependencies: lab-g3c.1, lab-g3c.2.

Create one discoverable workspace from Train/Run/checkpoints/Explore with shared selected run, exact checkpoint, optional second checkpoint, token/prompt/position and evidence state. Preserve Timeline and Explore deep links. Avoid mounting all expensive views at once. Compose clickable data→tokeniser→IDs→embeddings→blocks→predictions→loss→backprop→updates with each stage's what/why/input/output/fixed-or-trained and links to actual evidence.

Existing ExploreView/Pipeline/FlowView, Runs Timeline/Scrubber, TrainingLessonEvidence and Dataset/Tokeniser origin UI are reusable. Use earliest/initial/intermediate/final labels only where proven. Prompt/private IDs must not leak into URLs/persistent browser cache; reuse opaque in-memory handoffs. Show no-model, preparing, initial0, working run, unsupported kind, unavailable/offline/private states.

Next: define typed shared selection and route contract on foundation APIs; add a lightweight shell and one real end-to-end initial→later flow. Acceptance: every opened panel uses same checkpoint revision and retained IDs; switching invalidates stale results/cancels requests; absent0honest; no eager GPU/full analyses; keyboard/back-forward/fullscreen focus; authored real run and stable deep links; source/CLI details reachable.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and deployed as `e61b91b`, including actual public and private CPU
browser proofs, full1,261webtests and38browserchecks. See the workspace
report/review/gates in the current handoff.

## 4. Actual tensors, distributions, differences and raw exports — lab-g3c.4

Dependencies: lab-g3c.1.

Add bounded named-parameter catalogue and numeric slice API from actual saved GPT, plus deliberately supported scratch schemas. Reuse Heatmap/Histogram; list roles/names/shapes/dtypes/numel/exactpayloadbytes and tied aliases counted once. Heatmap negativeblue/neutralzero/positivered with numeric-table alternative and hover/focus exact values; row/column offsets/pagination. Stats min/max/mean/populationstd and bins must state exact full tensor vs displayed window vs deterministic sample.

Compare two exact compatible states B−A at matching coordinates, with stable signed scales and direction/magnitude; never call checkpoint displacement a single update. Raw inspector shows safe saved config/tokeniser config/vocab/metadata/format/actual descriptor filebytes. Full checkpoints may expose bounded AdamW moments/counters by validated saved parameter mapping; step0 moments empty, snapshots unavailable. Export selected bounded arrays JSON/CSV/NumPy with source IDs/revisions/index/dtype/scope; never dump private paths/corpus/RNG by accident. No arbitrary unsafe files or implicit MiniLM integration.

Next: catalogue/slice contract and tests against independently opened tensors, then UI; optimiser/difference/export can be sequential subcommits. Acceptance: ties,optionalcomponents,nonfinite/constantvalues, bounds and workbudgets, JSON/CSV/npy reopen equality, shape/dtype mismatch refusal, A/B replacement races/private/archive, CPU-only no training mutation, actual numerical browser fixture.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and released as `31af53f`. The actual numerical export, manual
workflow and correction evidence are in microscope-tensors-report/review/gates
in the current handoff. Full web 1,267; browser 39 passed with 3 optional skips;
server 2,899 passed with 9 skips; documentation and guide checks 23 passed.

## 5. Dynamic architecture and component inspector — lab-g3c.5

Dependencies: lab-g3c.1, lab-g3c.3, lab-g3c.4.

Generate the architecture graph from actual loaded model modules/configuration, not a decorative hardcoded Tiny model. Include input/position/token tables, real blocks/attention heads/projections/MLP/norm/output and residual connections; show disabled/identity/untied variants honestly. Each node gives purpose, exact dimensions, parameters/ties, bytes and links to actual weight slices and input-dependent activation evidence. Reuse TrainingDiagrams teaching and VocabMap zoom/keyboard controls without presenting proposed settings as a saved build.

Next: define deterministic graph/role mapping per supported kind from foundation manifest; accessible expand/collapse tree first then pan/zoom/fullscreen graphical view. Acceptance: Tiny/custom/optionalflags/tieduntied/encoderunsupported or supportedexact graph matches instantiated modules; parameter totals count ties once; node-to-tensor mapping exact; keyboardallactions, zoomreset/focusescape, rawdata alternative, both themes/desktop/narrow. Memory means component tensorpayload, not total runtime RAM.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and deployed as `2e3334c` on 1 December. See the task report/review
and combined microscope-inputs-architecture-gates in the current handoff. Full
2,927 server passed/9 skipped, 1,290 web, types/build, 43 normal Chromium
passed/3 optional-runtime skipped and 23 final documentation/guide checks.
Both terminal guides ran verbatim against the frozen release.

## 6. Training text, shifted targets and actual batch explorer — lab-g3c.6

Dependencies: lab-g3c.1, lab-g3c.2, lab-g3c.3.

Owner requirement16. Show raw source only if retained, prepared text otherwise labelled; real token blocks/IDs, aligned x and one-position-shifted y, each visible prefix/target, causal-mask cells and actual B×T batch tensors. Self-supervised answers come directly from text, not human labels/another AI. Existing datasets data/origin, TokenSource readers and batch construction reusable.

Two truthful modes: a selected real excerpt encoded as a labelled teaching example; and a verified actual training-stream window/batch. They are not interchangeable for BPE boundaries. Shards do not universally retain token-to-source positional sidecars and ordinary historical batch offsets were not saved; do not claim reconstructed excerpt was the historical training batch. Bind current dataset to recorded split hash or label it current; preserve document separators/window offsets/unknown tokens.

Next: inspect encoded/shards batch reader and One step batch construction; define exact stream provenance and boundary fields before UI. Acceptance: x/y equal independently drawn actual tensors for multiple windows/short/Unicode/BPE; last target and mask strict; selected token visibleprefix exact; no source fabrication, missinginputs/private/offline handled; input/target numeric tables and per-token connections, real fixture browser and checkpoint0 links.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and deployed as `2e3334c` on 1 December. See the task report/review
and combined microscope-inputs-architecture-gates in the current handoff. Full
2,927 server passed/9 skipped, 1,290 web, types/build, 43 normal Chromium
passed/3 optional-runtime skipped and 23 final documentation/guide checks.
Both terminal guides ran verbatim against the frozen release.

## 7. Captured single-step training debugger — lab-g3c.7

Dependencies: lab-g3c.1, lab-g3c.2, lab-g3c.4, lab-g3c.6.

Owner requirement17, highest teaching priority after exact initial/data foundations. Existing training/one_step.py computes isolated clone updates and returns final probe, ≤4 observed rows, per-position CE, norms and one AdamW coordinate. It can recalculate while navigating and is NOT an immutable captured-operation replay.

Implement an explicitly started bounded smallmodel CPU capture of actual inputpreparation→embedding→forwardactivations→logits/probs→per-target/meanCE→backpropgradients→AdamWLR/moments→beforeafterweights→sameinputafterprediction. Capture the real training forward/backward (including dropout semantics) rather than substitute a second inference pass; label evaluation-after separately. Store immutable frames with run/step/revision/IDs/seed/config/tensor window scope and bounded lifetime. Back/forward/pause/replay only navigate frames and execute zero model/optimiser work. New calculations are explicit; never mutate live adapter/checkpoint/training model.

Next: design capture hook/lifetime/budget on clone and numerical acceptance before animation. Acceptance: before/loss/gradient/moment/update/after match independently run real step; full raw selectedarrays, AdamW explanation not plainSGD, replay checksumunchanged/no optimiser calls, cancellation/repeatedrequests/private/versionfailure, dropout/seed, missingoptimiser/snapshot refusal or labelled weights-only mode; actual small fixture with all9stages.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and deployed as `7e50119` on 1 December. The combined debugger/
comparison gate record contains 3,031 server passes/9 skips, 1,300 web tests,
types/build, 46 normal browser passes/3 optional skips and 23 documentation
checks. Both guides ran verbatim on the frozen source.

## 8. Saved-tokeniser comparison and measured token frequencies — lab-g3c.8

Dependencies: lab-g3c.1, lab-g3c.3.

Reuse existing EncodeBox,VocabTable,VocabularyOverview,TokeniserOrigin and tokeniser/lesson API. Add side-by-side chosen saved tokenisers on identical UTF-8 text with coloured pieces, IDs, codepoint/byte/token counts, unknowns, decode differences and efficiency ratios. A vocabularyentry count or historical BPE join count is NOT dataset token occurrence frequency. IDs are arbitrary identifiers addressing modelrows.

Add explicit cancellable background counting of actual token IDs over selected verified train/validation stream, or clearly scoped deterministic sample. Prefer exact prepared shards with matching tokeniser/input identity; never silently re-encode full corpus on page load. Treat BPE excerpt boundary differences correctly. Display top/rare tokens, searchable counts, denominator/scope/cache revision/progress/error. Original-fitting-input identity remains separate lab-jz6 when not recorded.

Next: compare submitted text first, then background histogram with explicit work choice. Acceptance: samebytesbothencoders,Unicode/unknown/whitespace,exact countsagainst independentstream, cancellation/resume/cacheinvalidation, no work on openinghelp, private/unknownhistory labels, keyboard/narrow/full-table search.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and deployed as `fec300d` on1December. Full numerical, browser,
manual and release evidence is in microscope-frequency-projection-gates.

## 9. Real 2D and 3D embeddings across checkpoints — lab-g3c.9

Dependencies: lab-g3c.1, lab-g3c.3, lab-g3c.4.

Reuse inspect/timeline.py PCA alignment, service.pca_points, VocabMap and TimelineMap. Existing maps2Dwith interpolated playback and max2000points; owner now requires2DAND3D and actualframesonly. Use PCA3D with real coordinates, rotation/zoom/pan/search, selectedgroup highlighting and exact rawrows/cosineneighbours. Keep fullspace distances separate from2D/3D projection.

Use shared-reference projection or explicitly documented rotation/reflection alignment and consistent view bounds. Cache bounded analyses by exact revisions, selectedtokeninventory and projectionconfig; async/cancellable if expensive. Every sample/firstIDs/variance retained/alignment limitation labelled. Remove synthetic intermediate point positions from microscope playback; discrete savedframes. Fixed tokeniser inventory across comparisons; do not imply meaningful animalconcept groups if tokens are bytes/chars or model lacks learnedrelationship.

Next: extract reusable projection contract and strictactualframe playback; then3Dcomponent with accessible coordinate/numeric alternative (dependency choice justified). Acceptance: known numerical projections/rawvectors/cosineneighbours, stableA/Borientation/sign handling, constant/lowrankvectors, missingreplacedreference, selectedtoken persists, cachebounded/cancellation, noGPUallocation; 3Dkeyboardrotation/reset/fullscreen and actual realrun comparison.

- [x] Scoped design/API brief checked against source.
- [x] Meaningful tests and actual numerical fixture.
- [x] Implementation and manual workflow/educational copy.
- [x] Independent review corrected and verified.
- [x] Release evidence, README/screenshots and Bead status.

Reviewed and deployed as `fec300d` on1December. Full numerical, browser,
manual and release evidence is in microscope-frequency-projection-gates.

## 10. Attention, activation and prediction evidence panels — lab-g3c.10

Dependencies: lab-g3c.1, lab-g3c.3, lab-g3c.4.

Reuse Explore AttentionPanel/LayersPanel/OddsPanel/Walkthrough/Neurons and inspect trace/service. Extend exactprompt capture with matrix AND weighted token-to-token attention connections, layer/head selection/side-by-sidecheckpoint; percellactualscores/prefixmask. Attention is not reasoningproof. Add selected-token hidden/residual/activation heatmaps and histograms with rawdims/values, neuronstrength and cross-layertrace; distinguish weightsfromtemporaryactivations.

Prediction shows fullvocab-normalised actual logits/probabilities then bounded candidate bars, actual selectedchoice/sampling and subsequentgeneration. Compare SAMEretainedIDs/position across exactsavedstates and sharedcandidateIDs over timeline; missingnotzero. Frozenprompttokeniseridentity required. Reconstructionvsrecorded values explicit. No engine duplication; use foundationrevision on every read.

Next: typed bounded prompt capture shape, then independent attention/activation/prediction UI increments. Acceptance: numericalequalto actualforward and softmax, causalandnoncausal/optionalMLP/norm/residual variants, checkpointselection coherent, fixedvschangedinput, boundsconcurrency/private/stale; rawtable alternatives and browser hoverkeyboardconnection focus.

- [x] Scoped design/API brief checked against source.
- [ ] Meaningful tests and actual numerical fixture.
- [ ] Implementation and manual workflow/educational copy.
- [ ] Independent review corrected and verified.
- [ ] Release evidence, README/screenshots and Bead status.

## 11. Checkpoint playback, storage limits and retention — lab-g3c.11

Dependencies: lab-g3c.1, lab-g3c.2, lab-g3c.3.

Existing Timeline/Scrubber and manual checkpoint/snapshot cadence already exist. Make shared timeline select actualinitial/intermediate/final and anytwo savedstates, updating everyactive associatedview; no interpolatedvalues. Existing max60thinnedframes is pacing, not onlystatesavailable. Show no0, missing/corrupt/offline and snapshotvsfullContinue distinction.

Add explicitly configured savedmodel storage limit/retention policy as separate opt-in storage work; preserve current keepall default. Define latestusablefull, requestedinitial/final and in-use/selected references protected; budgets are estimates beforewrites, filebytes after. Use RunStore/placement/idlelocks/atomicpublication; never delete arbitraryunownedfiles or live checkpoints while read. Advertise when policy cannot meetlimit due protectedstates. Snapshotfrequency is not memoryoffload.

Next: finish actualframe sharedplayback then design retainedset arithmetic/reservations before mutations. Acceptance: real0/mid/finalslider, continuedrun/rewind/paused/activecapture, diskfull/offline/named/archive, protectedsetretention deterministic, interruptedcleanup/recovery, budgets/accounting, cache/Chat invalidation after deletion, no unexpected deletion underlegacyconfig.

- [ ] Scoped design/API brief checked against source.
- [ ] Meaningful tests and actual numerical fixture.
- [ ] Implementation and manual workflow/educational copy.
- [ ] Independent review corrected and verified.
- [ ] Release evidence, README/screenshots and Bead status.

## 12. Measured metrics correlated with checkpoints — lab-g3c.12

Dependencies: lab-g3c.1, lab-g3c.2, lab-g3c.3.

Reuse RunCharts/RunHeader/Hardware/WhereTimeGoes/LayerStats and actual recordedmetrics; do not replace workingcharts. Add clear sharedcheckpointmarkers and matchingunits: batchtraining vs sampledevaluationloss, finiteGPTperplexity=exp(nats/tokenloss), LR/gradientnorm, steps/epochs/tokens/throughput, CPU/GPUmemory and measuredrate-basedETA. Encoder contrastive loss is notGPTperplexity.

True per-update weightmagnitude requires optional bounded instrumentation pre/post actualupdate; a checkpointdifference is a different measurement. Budget/measure extraGPUtransfer/runtime before enabling; missinglegacy staysunavailable. Issuehints quote actual evidence and limits (wideningheldbackgap, nonfinite, clipping etc), not diagnoses from onepoint. MPSsharedcounters overlap, processRSS not permodel.

Next: inventory chart metrics/contracts and add missingderivedmetrics with scopes; design opt-in updateinstrumentation separately. Acceptance: exact calculatedvalues onfixedrecords, NaN/overflow/missing/pausedETA, no inventedperformanceprecision, samecheckpointmarkerdata, measuredaddedoverhead onsmallmodel, numericalupdateagainsttorch; keyboardchart details/rawtable.

- [ ] Scoped design/API brief checked against source.
- [ ] Meaningful tests and actual numerical fixture.
- [ ] Implementation and manual workflow/educational copy.
- [ ] Independent review corrected and verified.
- [ ] Release evidence, README/screenshots and Bead status.

## 13. Chat handoff to the same exact model microscope — lab-g3c.13

Dependencies: lab-g3c.1, lab-g3c.3, lab-g3c.4, lab-g3c.10.

Owner wants all microscope depth while chatting. Reuse chat/inspector.py exactrevision/decisionWindow, ReplyWalkthrough/RecordedDraw/ChatPointLink and in-memoryopaque Explorehandoff. CurrentExplore prechecks then independentreads can race revision; allnewpanels must consume expectedrevision/consent on everyrequest.

At an actual chosenoutputtoken, carry exactrun/step/revision, retained pre-choiceIDs, selectedposition, recordedchoice/probability/settings/draw and context into architecture/weights/embeddings/attention/activations/predictions. Display recordedgeneration evidence separately from bounded reconstruction; cached arithmetic may differ in rounding. Compareanothercheckpoint only as explicitnewcounterfactual, never rewrite originalreply. Missingoldstep/replacedfile should retain saveddecision evidence but markreconstructionunavailable. No prompt/IDs inURL/logs/persistentcache.

Next: update sharedrequestcontract with Chatrevision and exacthandoff; add direct actions beside selectedreplypiece. Acceptance: selectedpiecepre-choicewindow matches realstream inclcontextrollover/newline, privateack, deleted/replacedstep refusal, no forcednewgeneration, modelkindunsupported states, real authoredChat→allviews journey, keyboardfocusandbacknavigation.

- [ ] Scoped design/API brief checked against source.
- [ ] Meaningful tests and actual numerical fixture.
- [ ] Implementation and manual workflow/educational copy.
- [ ] Independent review corrected and verified.
- [ ] Release evidence, README/screenshots and Bead status.

