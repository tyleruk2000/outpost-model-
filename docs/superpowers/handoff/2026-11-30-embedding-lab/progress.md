# Embedding lab progress

Current continuation: Phase 4A is reviewed and live at `7c61940`; scratch
arithmetic is reviewed and committed at `d62495b`. Phase 4B backend integration
is reviewed and committed at `ac24df0`. Its visual UI is in progress, then
the remaining embedding, RAG, comparison and tuning phases. The entries below
are chronological; their earlier statuses are retained as history.

Phase 4A of [the connected implementation](../../plans/2026-11-30-connected-later-labs.md).
Phase 3 was released at `dde4bf0`; the app remains on that reviewed snapshot.

- Corpus backend is in progress with the exact [backend brief](corpus-backend-brief.md).
- The [interface brief](corpus-ui-brief.md) follows the reviewed backend contract.
- [Source selection](outpost-selection.json) and its [independent review](outpost-selection-review.md) are approved for bounded staging. Actual chunk and negative-label eligibility remains to be measured.
- Ruling: label-only imports are private even on a public base, because the new questions can contain private text. Full canonical round trips preserve privacy and identity.
- Live and sibling Outpost remain unchanged. No embedding training, MiniLM adaptation, export or RAG work is complete yet.

Beads: `lab-lf3.1` corpus in progress; `.2` scratch encoder, `.3` actual MiniLM,
`.4` export/worker parity and `.5` paired retrieval evaluation are open in order.
The initial learner guide at `docs/embedding-lab.md` has six diagrams. Its
documentation checks passed 21 tests and the guide catalogue passed three.
An isolated built-guide check rendered all six diagrams in both themes at
1,440 and 390 px with no page overflow or browser errors (6.5 seconds).
This is guide verification only; corpus/UI acceptance remains unfinished.

Phase 4B is prepared in the scratch model, integration and interface briefs.
The controller accepts a single bidirectional encoder with explicit padding,
masked pooling, multi-positive contrastive loss, local RNG state and the existing
queue/RunStore. Exact checkpoint-bound rank evidence uses its own evaluation
event; GPT loss/perplexity/sampling views must not label encoder results.
Implementation still waits for Phase 4A. The compiler must reject merely weak
heading-derived zero labels as usable training negatives; the backend owner has
received that cross-contract finding before source freeze.

Backend interim evidence: 37 focused tests pass, including a weak-grade-zero
regression observed failing before the negative eligibility correction. A
disposable pinned stage opened only ten retained blobs (57,592 bytes) and the
1,068-byte MIT notice. The default 768-byte compiler currently produces 48
passages in six families, 34 queries, nine eligible train queries and 54
judgements (45 weak positives and nine reviewed zeroes). These are interim
measurements; final compiler acceptance and independent review are pending.
The [API contract](corpus-api.md) records the frozen response shapes.

Corpus backend source frozen for independent review: 149 focused/regression
tests passed, including 43 corpus cases. Disposable terminal acceptance passed
real authored/local/pinned round trips, source staging and exact lookup.
[Backend report](corpus-backend-report.md) records all four passage sizes and
their actual training eligibility. No UI or complete integration gate yet.

Independent backend review requests one correction round: short exact
query/passage copies across splits need rejection; plain `.txt` must preserve
literal Markdown-looking lines; a corrupt bundle must leave healthy catalogue
entries available with bounded recovery information. The pinned counts and
negative scopes otherwise reproduced independently.

Ruling: correct the stale-stage retry hint in this round as a recovery issue
for a newcomer: following the stated command currently loops without repairing
the stage. Keep exclusive publication and provide truthful, non-destructive
instructions for only the lab-owned stale folder. If this priority is wrong,
the cost is a small documentation/recovery clarification, not an overwrite.
The original implementer owns all fixes; UI waits for scoped re-review.

Fix round 1 is frozen for scoped review. All three integrity defects were
observed failing before correction; the paired Markdown checks remained green.
The corrected feature and affected storage/reset gate passed 153 tests (47
corpus cases). Actual authored/local/pinned terminal round trips preserved all
previous IDs, sizes and counts. A damaged-stage walkthrough preserved the old
copy and restored the original corpus ID after a fresh stage. Catalogue pages
now include bounded unavailable entries and count them towards pagination.
The full server gate is running before the backend commit.

Backend fix round 1/5: four addressed, zero open. Independent scoped review
approved specification and quality, independently passed six focused checks and
reproduced preservation/recovery of the staged corpus. See
[the rereview](corpus-backend-rereview.md). The visual Prepare interface is now
dispatched against the final contract. No backend edits while its full server
gate runs.

The full server gate reached 2,544 passes and five skips, with one integration
failure: the Guides GET-route manifest omitted six new corpus endpoints.
The original backend implementer is correcting that manifest only, with the
existing failing contract test; the reviewed corpus implementation stays frozen.
The UI owns its route links independently.

The learner documentation review identified reset scope, precise passage-ID
changes and exact positive/negative eligibility wording. Corrections are applied
and awaiting scoped review. Inventory and private-export wording are clarified.
README preparation instructions are draft until real interface acceptance.

The six registered corpus GET paths are now in the Guides manifest. Both
server guide checks pass; independent scoped review approved this integration
patch and all learner-doc corrections. The sole current web catalogue failure
is the expected new `/embeddings` screen link before UI route registration.
No corpus defect remains open. The final full server gate is running.

Ruling: start the isolated Phase 4B arithmetic task alongside the Prepare UI,
after the corpus backend and fixes passed independent review. Its dependencies
are the frozen PairBundle and eligibility contracts, not the unfinished UI.
The task owns new model/training arithmetic files and focused tests only; queue,
HTTP and product integration still wait for Phase 4A acceptance. This reduces
idle time without building on an unreviewed interface. If the timing decision
is wrong, the cost is adapting this isolated module before integration.

The changing glossary exposed a stale internal anchor while the second full
server run was reading working files. That anchor is corrected and 23 focused
docs/guide checks pass. A frozen backend-only candidate now runs the complete
server gate, separate from all ongoing UI and documentation edits.

Corpus backend complete and committed at `e78c120`, independently reviewed.
Frozen candidate `/private/tmp/modellab-corpus-backend-final-n44s2z9r` passed
2,545 server tests with five skips (190.26 seconds), 1,117 web tests, TypeScript
and production build. All 24 committed paths were byte-compared with that
tested candidate. The frozen server log is
`/private/tmp/modellab-corpus-backend-frozen-server.log`; web log is
`/private/tmp/modellab-corpus-backend-frozen-web.log`. The visual Prepare UI
remains in progress and is not live. Owner app remains `dde4bf0`.

The bounded [MiniLM readiness audit](minilm-readiness.md) records optional
runner/checkpoint contracts and absent exact FP32 assets. This is preparatory
read-only work: no weights were loaded, downloaded or trained. Its checkpoint
budget must account for actual AdamW state, separately from scratch.

Prepare UI is frozen with 33 focused tests, TypeScript and three real browser
journeys passing (7.2 seconds). The independent review requests a first fix
round: prove the reset test owns a disposable root before mutation, and return
keyboard focus only after the upload/export control is enabled. Source bytes,
grades, privacy requests and visual flow otherwise pass. The original UI owner
is correcting both; the next review is scoped to that delta.

Ruling: scratch checkpoint read cap is 32 MiB, replacing the provisional 8 MiB.
One measured authored update serialises to 236,845 bytes; an 8,192-ID numerical
state with the same small manifest is 3,471,325 bytes, including 3,323,600 bytes
of model/AdamW tensors. An allowed 8 MiB canonical corpus plus those tensor
bytes alone reaches 11,712,208 bytes before metadata. Retain the approved
self-contained corpus/labels instead of weakening resume to require the live
catalogue. Bound all component shapes/records; the larger cap permits these
existing supported inputs. MiniLM needs its own measured bound later.

Prepare UI fix round 1/5: both findings addressed, zero open, independent
specification and quality approval. Runner ownership is checked before startup
and cleanup, inherited roots are not reused, and reset/stage journeys verify
the actual server root. Both focus regressions passed after being observed
failing; corrected Chromium journeys passed 3/3 in 7.3 seconds. The controller
now freezes a release candidate excluding the parallel scratch arithmetic.

Phase 4A final integration gates passed in frozen candidate
`/private/tmp/modellab-corpus-ui-final-gsc8ffq1`: 1,129 web tests, TypeScript,
production build and all 32 Chromium journeys (1.7 minutes). The navigation
expectation was updated to include the new Embeddings link after the first full
web run identified that test-only omission; its 25 focused checks and final
full suite pass. Documentation/API catalogue checks passed 23 tests. An extra
built-guide check rendered all six corpus diagrams, the README overview and
the actual preparation source listing in both themes at 1,440 and 390 px
(12.9 seconds), without page overflow or browser errors. The backend gate
remains the already reviewed 2,545-pass frozen build. No server code changed
in this UI increment. README screenshots were inspected and are actual
authored-corpus results. Commit and live rollout follow these gates.

Phase 4A released on `main` at `7c61940` and live on the Mac/home network
(port 8321), PID 47965, frozen source
`/private/tmp/modellab-owner-preview/7c6194077aaf`. Authenticated browser smoke
verified the Embeddings navigation, enabled primary action and all six guide
diagrams, no overflow/errors and no corpus creation merely by opening.
`/private/tmp/modellab-owner-app/embedding-corpus-live-smoke.json` records it.
The existing dataset, tokeniser and run identifiers matched before/after restart.
No Outpost code/runtime or owner source data was changed.

Scratch arithmetic fix round 1 passed independent rereview: both AdamW
transaction/FP64-default findings addressed, zero open. 99 focused tests and
fresh-process same-environment continuation passed; complete phase integration
still remains. Its numerical files are uncommitted until the controller gate.

Scratch arithmetic controller gate passed 2,564 server tests with five skips
in 187.60 seconds, frozen at
`/private/tmp/modellab-scratch-math-final-quazqyee`; log
`/private/tmp/modellab-scratch-math-final-server.log`. All five numerical/source
files match their independently reviewed copies. Worker, checkpoints, HTTP and
CLI integration is now being implemented in separate files against that stable
API. The running app remains the Phase 4A release `7c61940`.

Scratch arithmetic is committed at `d62495b`. The frozen backend integration
has 244 focused checks and real authored/pinned runs, including fresh-process
continuation, archive/restore, named storage and actual NumPy traces. Independent
review requests five fixes: offline-root worker ownership; refusing Continue
when previously committed files disappear; binding observations to their exact
labelled bundle; final-query inspection gating; and checkpoint publication
revision binding. All five enter correction round 1/5 with the original
implementer. See [the review](scratch-integration-review.md). UI implementation
waits for backend rereview; [its readiness audit](scratch-ui-readiness.md) is
complete. The owner's live app remains the reviewed `7c61940` corpus release.

The eight-diagram scratch training chapter passed independent teaching review
and scoped rereview. A subsequent layout-only change makes its flowcharts
vertical so each fits its desktop reading column. All eight rendered at 1,440
and 390 px in both themes without page overflow; the desktop image widths fit
their containing panels. The terminal walkthrough and wider-project mapping
are now drafted for scoped review and actual command verification after the
backend corrections. These documents are not yet released.

The preliminary integration snapshot passed the complete server suite:
2,598 passed, five skipped, 207.27 seconds. Candidate
`/private/tmp/modellab-scratch-integration-review-227tx0uw`, log
`/private/tmp/modellab-scratch-integration-review-full-server.log`. This gate
predates the five independent review corrections, so it is regression evidence,
not approval of those defects. The corrected snapshot still needs its gate.

Clarification of the 32 MiB checkpoint ruling: the frozen bundle is retained
inside each saved state, but the approved integration contract still verifies
the lab catalogue bundle for Continue, query/passage inspection, replay and
evaluation. The original external source folder can be offline. Only manual
text embedding can proceed from the saved weights/token table when the
catalogue bundle is missing; its HTTP response omits rank observations. The
earlier wording about not requiring the live catalogue was too broad and does
not authorise a missing-bundle continuation fallback.

Backend correction round 1 is frozen with 268 affected tests passing in
42.34 seconds. Five original findings have targeted failing-then-passing
regressions. The original implementer repeated actual fresh-process CPU
continuation on local, restored archive and named storage, preserving all 20
weights, 20 AdamW slots, both random states and earlier checkpoint files.
Authored and pinned final ranks match CLI and HTTP; stage removal affected only
the disposable original source. See [the updated report](scratch-integration-report.md)
and [wire contract](scratch-api.md). Scoped independent rereview is in progress.
The final controller candidate is
`/private/tmp/modellab-scratch-integration-final-g9brlrpf`; full regression gates
and the exact terminal-doc recipe are running on this frozen copy.

Terminal teaching review corrections now distinguish up-to-two-question batches,
measured whole-run storage, returned passage IDs versus inspecting their text,
and the selected pooling example versus the independent replay batch. The
architecture and chapter explicitly say the character table fits every train
passage, including unused passages, plus eligible training questions before
prefix truncation. The standalone guard covers train and resume within one
process; the separate offline-root requirement remains.

Backend correction round 1/5: all five findings addressed, zero open.
Independent scoped rereview approved the fix and passed all 48 scratch
integration tests (8.32 seconds), reproducing the five original cases. See
[the rereview](scratch-integration-rereview.md). The visual Train/Inspect/
Evaluate work is now dispatched against that approved contract while the
controller finishes the frozen release gate. No backend changes are permitted
during that gate.

The exact documented terminal sequence passed in fresh processes at
`/private/tmp/modellab-encoder-docs-recipe-ocivmtsh`: authored preparation,
24 real updates, complete states 0/12/24, initial selected-query inspection,
NumPy arithmetic check, validation comparison, result passage inspection and
two-clone temperature replay from step 12. Query `align-noon-shadow` moved
from rank 3 to 4 in this default run; this is a measured regression, not an
improvement claim. Both replay arms performed step 13 without changing the
saved run. The trace and command receipts are in `recipe-result.json`.
Web gate passed 1,129 tests, typecheck and production build; complete server
and existing browser regression gates are still running.

Ruling: after scratch backend rereview, prepare the isolated actual MiniLM
reader alongside the scratch UI. It owns only the optional project and has no
server/UI/training dependencies on unfinished work. Its prerequisite model
files are the exact public pinned assets in the authorised connected plan;
prepare them separately, keep runtime offline, and leave Outpost untouched.
This advances independent work without treating the unfinished scratch UI as
complete. If the task boundary is wrong, only the optional reader API needs
adaptation before its independently reviewed training integration.

Corrected scratch backend controller gates all pass on frozen candidate
`/private/tmp/modellab-scratch-integration-final-g9brlrpf`: 2,612 server tests
with five skips (202.64 seconds), 1,129 web tests, TypeScript, production build
and all 32 existing Chromium journeys (1.6 minutes). The additional guide
check renders all eight diagrams in both themes at 1,440 and 390 px, verifies
desktop diagrams fit the reading column, and opens the actual linked command
source without page overflow (8.7 seconds). Its first attempt used a generic
code selector before navigation completed; correcting the temporary test to
wait for the source heading fixed that check without product changes. Logs
share prefix `/private/tmp/modellab-scratch-integration-final-`. All 17 backend
files and six learner-document/registry files match the tested candidate
byte for byte. This backend increment is ready to commit, but remains off the
live app until the scratch UI passes its own review and acceptance.

Scratch backend and learner guide committed at `ac24df0` with explicit paths;
ongoing UI, optional-reader work and Beads changes were left out. The live app
remains `7c61940`. `lab-lf3.2` stays in progress for visual acceptance;
`lab-lf3.3` records the isolated optional-reader preparation, with all training
and product integration still pending.

A separate pretrained-encoder chapter is drafted and independently approved
after one correction round. Its eight diagrams distinguish document storage,
vocabulary fitting, encoded IDs, random/copied weights, input processing,
pooling, adaptation and rebuilding a passage index. No MiniLM measurements or
unbuilt interface actions are claimed. The two new glossary entries and Guide
registration are included. Frozen guide candidate
`/private/tmp/modellab-pretrained-guide-ngd4sphu` passed 23 documentation/API
checks, three catalogue checks, and all eight diagrams in both themes at
1,440/390 px with no overflow (7.1 seconds). Desktop images fit their columns;
the rendered overview was inspected. Reports are pretrained-docs-review.md
and pretrained-docs-rereview.md. These docs await the next release commit.


### Optional MiniLM reader: correction 1 approved

The isolated pinned-model reader passed independent review after correcting
ambient CPU autocast and bounding command-line UTF-8 input retention. It now
keeps the promised FP32 policy under a caller's BF16 autocast while preserving
autograd. The CLI checks the entire stream, retaining at most 50,000 UTF-16
units and reporting omitted units. Verified JavaScript controls match 20 of
22 cases; Greek final sigma and supplementary CJK remain explicit policy
differences. No actual ONNX-worker parity is claimed.

Controller repeated all 47 optional tests against freshly imported actual
pinned weights and the verified JavaScript reference, with macOS denying
outbound connections and a fresh Hugging Face cache remaining empty: 47
passed in 2.61 seconds. All nine source hashes match the corrected report.
Evidence: `/private/tmp/modellab-minilm-reader-controller-final.log` and
`/private/tmp/modellab-minilm-reader-offline.favWHebM`. Independent review,
correction review and implementation report are retained beside this ledger.
This completes only the standalone reader; full adaptation training, parent
worker integration, pretrained UI and export remain open under `lab-lf3.3`.
No core dependency or running owner application changed.

### Additional teaching and optional data tools authorised

The owner expanded the manual-running requirement to every playground: explain
the application, working directory, file, dependencies, shell commands, inputs,
outputs and why each stage exists. `lab-tu7` tracks the route/snippet audit and
its staged implementation. Deep details remain collapsible, with visual input,
process and output near the primary action.

The owner also requested optional real Spark processing and useful open-source
tools associated with the wider data/ML lifecycle. `lab-4gh.4` tracks PySpark,
`.5` Delta Lake dataset versioning, `.6` local MLflow tracking, and `.7` a visual
Databricks lifecycle explanation. These are opt-in additions, not mandatory
core dependencies. Hosted features will be explained without requiring an
account or cloud spend. The controller will settle compatible pinned tools
after local/runtime preflight. Outpost remains unchanged and offline. This
additional work does not replace the remaining connected-learning programme
or delay release of the reviewed scratch encoder screens.


### Phase 4B scratch encoder UI: reviewed and verified

Correction round 1/5: all three important findings addressed, none open.
Train retains pending/uncertain admission across selections and reconciles
the catalogue before offering a retry. Runs explains the actual contrastive
objective, and legacy Chat/Explore/One step destinations preserve explicit
weights or the valid initial-state choice. The independent scoped review
passed spec and quality with one minor wording observation.

Minor deferred to the shared teaching review: catalogue candidates after a
lost admission receipt should say “Open matching run”, since matching settings
do not establish which request created a run. Existing Evaluate stage links
also drop malformed step selections; carry the raw selection consistently in
the follow-up. These are recorded for `lab-tu7`, not silently discarded.

All 48 corrected UI paths match frozen release candidate
`/private/tmp/modellab-scratch-release-xa7u8ghs`. Controller checks passed:
2,612 server tests, five skips (203.67 seconds); 1,159 web tests in 93 files;
TypeScript; production build and 35 Chromium journeys (1.7 minutes), including
a real pinned corpus, authored training, actual vectors/padding/replay/ranks
and delayed admission. Separate documentation checks passed 21 tests. The
README now includes actual inspection and ranking screenshots and identifies
pretrained adaptation/export as unfinished. No owner data was used by tests.
Reports: scratch-ui-report.md, scratch-ui-review.md and scratch-ui-rereview.md.
Release commit and live smoke follow this acceptance entry.


Released scratch UI as `8cd5912` on the Mac/LAN. PID 67200 serves the frozen
source at `/private/tmp/modellab-owner-preview/8cd59122d8ae`. Signed-in LAN
smoke opened the encoder form, empty inspector and all eight guide diagrams;
no corpus/run creation, browser errors or overflow. The first smoke used an
exact label locator that included option text; the corrected combobox locator
passed without product changes. The existing dataset/tokeniser/run inventory
is unchanged. `lab-lf3.2` is closed. Live URL remains
`http://192.168.1.232:8321`.

The all-playground audit is now durable, with a concrete four-batch design and
plan. Batch 1 is in implementation on disjoint shared snippet/source components.
Optional Spark has a read-only runtime/integration preflight and builder check;
the controller adopted the explicit v1 file/receipt limits, Unicode semantics,
exclusive output ownership and scrubbed runtime environment before dispatch.
No Spark runtime or UI availability is claimed yet.


### Shared manual-running instructions: correction 1 approved

`lab-tu7` Batch 1 is implemented and independently approved after correcting
its split/cache and archive prerequisites. Its three-stage diagram names
Terminal setup, saving the complete programme in an editor, and running that
file in Terminal. Exact commands work with spaces and apostrophes, with the
lab server stopped. Independent verification refreshed the editable package
in a cloned locked environment, removed import overrides and reproduced the
actual selected-token output. Original and correction reports are retained.
A minor follow-up in Batch 2 will say “saved training split” rather than “split
file”, since a logical split can span several files.

The data-platform chapter is independently approved after separating query
encoding from passage-index construction and naming hosted features precisely.
All seven diagrams rendered in both themes at 1,440 and 390 px, with no page
overflow and desktop figures within their columns (6.8 seconds). The initial
first-node wording matched the diagram filter's `data:` rule; its replacement
retains the meaning. A five-stage horizontal diagram exceeded the desktop
column, so the final flow is vertical. Documentation checks passed 21 tests
and catalogue checks passed three. Full combined manual/docs gates are running
on `/private/tmp/modellab-manual-release-q15p1d1a`. No live release claimed yet.

The optional Spark transform is being implemented in its separate project;
its runtime receipt reports actual PySpark 4.1.4, Python 3.13.5 and Java 21.0.4.
This alone does not finish the dataset UI option. Its integration waits for
independent review. The MiniLM adaptation plan is now durable at
`docs/superpowers/plans/2026-11-30-minilm-adaptation.md`; it is a controller
implementation proposal and has not yet run training. Keep its numerical,
queue/RunStore and UI completion boundaries explicit.


Controller combined manual/docs gate passed on the frozen candidate: 2,613
server tests and five skips (205.61 seconds), 1,161 web tests in 93 files,
TypeScript, production build, and all 36 Chromium journeys (1.8 minutes),
including the additional seven-diagram layout check. All 15 product and
learner-document paths match the tested candidate byte for byte. The independent
README review passed, including its actual screenshot and availability caveats.
Batch 1 is complete; Batches 2–4 remain pending. The hosted-platform explanatory
chapter is complete, while Spark, Delta and MLflow integration tickets remain
open until their own actual workflows pass. This increment is ready to release.


Spark transform review requested three corrections: contested directory identity
and cleanup, separate split/receipt publication, and synchronous Py4J shutdown
that could prevent bounded reaping. Ruling: the frozen plan's public mkdir-then-
lookup strategy is superseded by privately establishing identity and publishing
a complete directory with atomic no-replace semantics. The intended contract
(exclusive complete output, never overwrite/delete a competing path) is retained.
Do not begin server integration until correction review passes. Original owner
handles correction round 1. Numerical sample/max-size hashes and counts matched
the independent reference.

Manual and data-platform teaching released at `48cfd37`, PID 72621, on the
existing Mac/LAN address. Signed-in live smoke opened all seven chapter diagrams
and the new source-reading cue, with no data writes, overflow or browser errors.
The optional runtime features are still marked unfinished.


Spark Task 1 fix round 1/5: three original findings addressed by independent
rereview. Eighteen real optional tests passed with outbound networking denied,
including stalled gateway attachment and shutdown. The reviewer additionally
measured a PySpark daemon and two workers in a detached process group. This
untouched lifecycle gap is recorded separately from the scoped correction:
it blocks the promised Task 2 supervisor contract. Resolve it now at the
worker boundary by disabling the Python daemon and testing actual descendant
groups and cancellation; do not build a second process-tree supervisor.
Original owner handles this narrow correction before integration.

Manual Batch 2A CLI implementation dispatched to `manual_batch2_cli`; it owns
only its new script and test. The Spark correction and manual lesson have
separate runtimes/files and no shared dependency. This authorised independent
work may proceed while the Spark lifecycle gate remains closed.


Spark Task 1 lifecycle correction 2/5 approved: the fixed local Spark config
disables the detached Python daemon. Real normal and cancelled transforms
kept CLI, JVM and both Python workers in the supervisor-created process group.
Both group and observed child PIDs were absent after exit; cancellation
published no receipt. All 19 optional tests passed under a macOS loopback-only
network profile (67.013 seconds), including the maximum-size transform.
Independent reviewer accepted the worker interface for Task 2 after verifying
all five frozen hashes and both patches. Linux and server/UI integration
remain unverified. Task 1 is complete; Task 2 can build on this contract.

The model-delivery lesson is independently reviewed and released at `aa8ce40`,
PID 78054, preserving the owner's data. Eight diagrams render in both themes
at 1,440 and 390 px. Its exact-package test precedes delivery, and rollback
keeps the prior package before selection. Documentation checks passed 21 tests;
the disposable production browser check passed. Two historical review reports
had absolute line-suffixed links that broke the Markdown gate; those are now
portable relative links with historical line numbers kept as text.


Optional Spark standalone checkpoint: `5754684`. Backend integration is now
owned by `spark_dataset_bridge`, following the durable `spark-bridge-brief.md`;
no Spark UI availability claim yet. The root will provision the reviewed
optional environment in any live immutable release snapshot explicitly.

Manual Batch 2A has 20 passing focused tests and literal two-Terminal evidence,
including a fresh folder containing spaces and an apostrophe. Independent
review is active; an evidence-parent move at the final link operation needs
correction before checkpointing. The learner guide and Batch 2B screen brief
are drafts; the latter waits for the CLI gate. Ordinary training/estimate and
paired-experiment terminal recipes remain after the basic lesson.

MiniLM A1 input preparation dispatched to `minilm_input` on separate embedding
paths while Spark integration proceeds on dataset paths. Ruling: diagnostic
exclusion rows are `{id,reason}`; negative edges retain query and passage IDs
and the passage's reason. Keep every usable projected passage deterministically
in the prepared manifest; batch candidate sets use only each surviving
question's permitted sets. Empty prepared evidence is valid, but later
adaptation must refuse it before optimiser creation or step 0.


Manual Batch 2A correction round 1: original owner fixes final publication
path verification and malformed/unavailable measurement validation. The root
adds exact browser comparison actions to the guide. Ruling: a changed parent
must never yield successful publication at the printed path. If withdrawal
cannot safely prove ownership, leave the uncertain artefact and report a
failed save rather than deleting a competing file. Do not promise a global
filesystem transaction against arbitrary concurrent ancestor renames. The
client must not claim the lesson completed or print a successful evidence
receipt in that case. Preserve ordinary no-overwrite behaviour.


Manual Batch 2A correction round 1/5: both blocking findings addressed and
independently approved. Thirty-one focused tests passed; post-publication
identity failures are explicit and preserve competing files; malformed and
legitimately unavailable measurements are distinguished before publication.
Manual Batch 2B UI integration is now owned by `manual_batch2_ui`. Root-owned
ordinary estimate, one-run and paired-run commands were executed verbatim on
a fresh matching frozen app: all three runs finished 24 updates, checkpoints
12/24, and the pair differed only in `use_mlp`. Browser comparison equalled
the CLI evidence exactly; ordinary and paired routes opened without errors.
The practice server was stopped. See `manual-training-requests-report.md`.

MiniLM A1 first review requested three fixes: allow a canonical empty
evaluation inventory, check publication path after final payload validation,
and remove recursive cleanup that can adopt a replacement directory. Original
owner handles correction round 1. Both real corpus projections and their
tokenised manifests independently reproduced the reported hashes. Ruling:
uncertain publication must report failure and preserve the artefact rather
than deleting a competing public path. Training remains gated on this review.


MiniLM A1 correction round 1/5: 3 addressed, 0 open. Independent rereview
accepted empty evaluation inventories and conservative preservation after uncertain
publication. Actual authored and pinned-document projections reproduced their
prepared hashes. The six files remain frozen for the combined gate. A2 can use
this reviewed input contract; it must refuse an empty training selection before
optimiser creation. Plan wording corrected: 768 bytes is the passage budget,
not the size of the ten-document, 57,592-byte snapshot.

Spark bridge correction round 1/5 dispatched to original implementer: 2 open
findings, ownership through cleanup/publication and high-numbered control pipe.
Review is recorded in spark-bridge-review.md; UI integration still waits.

Manual Batch 2B implementation frozen for independent review: 192 focused tests,
production build and real Chromium keyboard/copy/route checks passed. Controller
manual request recipes ran an actual ordinary 24-update run and an ablation pair;
only use_mlp differed between the pair. Both learner guides and the UI are under
one task-scoped review before the full gate/release.

Manual Batch2 correction round1/5: original UI owner correcting 2 findings
(guard failed temporary-folder creation and canonicalise macOS path aliases),
including the two shared learner-guide paragraphs. ZIP export gap now has a
separate actual tested guide/report, pending independent review and catalogue
link. Full Batch2 completion awaits those reviews and gates.

Optional Delta lesson has a concrete task plan at
`docs/superpowers/plans/2026-11-30-optional-delta-lesson.md`. The official 4.4.1
Spark-4.1 artifact POM was fetched; its dependencies include kernel modules.
No Delta runtime or exercise claimed implemented. Spark learner guide is a
draft at docs/spark-processing.md, not yet in the app catalogue.

MiniLM A2 dispatched to minilm_adapt on disjoint math/optional-kernel paths
after A1 approval; exact bindings are in minilm-adapt-brief.md. Current model
preflight confirms 103 named parameters and 19 dropout modules; real update
acceptance is pending. No core/optional locks or live services are shared.

Manual Batch2 correction round1/5: 2 addressed, 0 open; independent spec and
quality pass for UI and both guides. Separate ZIP guide also passes review.
Two minor refinements applied: accurately say the example lists record files
and reads text, and use file-manager cleanup rather than an unset-variable
shell removal. README now has the corrected desktop Terminal screenshot.
Root documentation gate: 21 passed; Guides tests: 5 passed. Combined gates
and release remain pending.

Spark bridge round1/5: production high-FD fix accepted; ownership acquisition
and handoff removal still open, with test portability correction. Round2/5
now independently reviewing: 80 bridge passes, 2 actual Spark passes, low-limit
test skip confirmed. No claimed Linux runtime verification.

MiniLM A2 correction round1/5 dispatched to original implementer: post-AdamW
receipt allocation can fail after progress is advanced. Require fail-closed
state and previous metadata/streams; actual model and objective controls
otherwise accepted. Real 512-passage update peak memory remains unmeasured
and must be established before admitting that maximum through the queue.

Optional Delta implementation dispatched to delta_lesson under the concrete
plan; its additional scoped staging.py helper is authorised. MLflow has a
concrete plan, not yet an implementation. All optional examples are separate
from the core environment and owner data.

Spark bridge round2/5: all remaining findings addressed, spec/quality pass.
Spark UI dispatched to spark_ui with manual Pipeline ownership released.
Minimal DatasetBuild and TaskList label-only Spark progress handling authorised
to prevent stale numeric totals; include both in review.

MiniLM A2 round1/5: one finding addressed, no open blockers. Independent
publication interruption probe restores old progress and poisons the state.
Actual 512-passage resource control remains a prerequisite in A3 brief.
A3 waits for the reviewed checkpoint commit and full core gate.

Integration gate has 3 failures (2734 pass/9skip), recorded with causes in
integration-gate-report.md. Documentation omissions fixed; original Spark
implementer investigating pre-existing memory measurement on test-only paths.
Manual frontend gate passes1174tests/94files, typecheck/build; guidebrowser
20views/68diagrams passes. No live deployment yet.

Memory measurement correction: independently accepted spec/quality. Same
32 MB thresholds and fingerprint checks retained; whole-read positive control
has a separate warmed process. Nine tests pass with two workers. Minor
(inherited/deferred): on a queue timeout the test helper may leave a non-daemon
child alive; final review should triage bounded termination/reaping. No
production behaviour changed. Full frozen core gate rerunning.

Spark UI round1/5 dispatched: preserve imported/conversion split explanations
and unknown original evidence. Root also requests its two small quality fixes
(stable recheck focus and damaged receipt unavailable state). Spark guide and
chapter are independently approved; only UI correction remains before gates.

Delta round1/5 dispatched: startup helper process-group settlement, publication
identity/uncertain receipt retention and Add source step in README. Hidden
worker gateway parameters/classic-mode gate included as narrow hardening.
Root Delta guide drafted with three diagrams and corrected upload sequence;
not yet reviewed or released.

MLflow implementation now owns examples/data_tools/mlflow only. A shared
local_store.py helper is approved. Read-only run catalogue selection replaces
per-run GET because the latter can perform interrupted-operation recovery.
Only named finished public GPT summaries are selected; the catalogue payload
is not exported. Owner data remains untouched.

Core gate after the memory correction: 2737 passed, 9 skipped in 279.32 s,
frozen source at /private/tmp/modellab-core-spark-minilm-a2r7rswt. A1 committed
125ef7f, A2 committed f2cf4a3; actual A3 persistence and evaluation now active
under minilm_saved. This gate does not cover that subsequent A3 work.
Spark backend committed 3ba8df6; no live service changed yet.

Spark UI correction round1/5: 3 addressed, 0 open, independent spec and
quality approval. Imported/unknown split evidence, stable keyboard recheck
focus and damaged receipt handling are corrected. Real Spark receipt still
passes the validator. Combined web/default browser gates underway on frozen
/private/tmp/modellab-spark-manual-delta-release-c7yj36qx.

Delta correction round1/5: 3 important findings plus hidden-worker hardening
addressed, 0 blockers. Minor publication prose now states failed identity
validation may preserve files for inspection; diagram names Add source and
Make dataset. Runtime source is frozen. Browser upload and guide checks pending.
The user further confirmed open-source data-platform tools for hands-on
work and explanations for managed/paid offerings. Spark/Delta/MLflow remain
optional, with managed services explained and no personal motivation recorded.

Delta standalone committed df35e32 (review approved). Combined frontend gates
pass1193/95, typecheck/build; defaultChromium35pass3opt-in-skips. Real Delta
snapshot imports and guide/source links pass at1440/390 both themes; exact
split text and preserved older copy verified. Manual Batch2 now complete,
including separate ZIP and paired-request recipes. Release checkpoint follows.
Manual Batch3A CLI dispatched to manual_chat_cli on disjoint new example/test
paths; scope is real bounded Chat evidence and recorded decision reconstruction.
MLflow runtime acceptance remains under its implementer; small optional server
entry explicitly approved to isolate upstream Assistant startup/handlers.

Release005d267 deployed to owner preview, PID3135, same8321address. Loopback
and LAN guide responses200; static Spark capabilityavailable,0active tasks;
retained dataset78ea14288ad0/tokeniser19bd5592ed1e/run5bfc349a500d stilllisted.
Tested snapshot source exactly matched selectedcommit after syncing15non-rendered
handoff/plan files; docs/guide23pass again. Access token neverprinted.
Delta ticketlab-4gh.5closed; Sparklab-4gh.4awaits final plan/partition/shuffle
lesson paragraph because its ticket explicitly includes those explanations.
Root added two illustrative diagrams plus terms; review/render pending, no
new measured plan/partition countsclaimed. MLflow rootguide+actualscreenshot
remain uncatalogued until optionalruntime independentreview iscomplete.

MLflow correction round1/5:2open, editable experiment name defeats repeat
identity; fresh-guide path skips lesson.json/request-file prerequisites.
Original implementer fixing runtime+README and authorised rootguide paragraphs.
MiniLM A3 correction round1/5:2open, bounded record schema preflight before
large decode and ambiguous staging cleanup. Original implementer retained.
Full actual A3 controls reviewed:422payloads identical, mature259.8MiB,
validation21/22 botharms with2better/18same/2worse ranks; no UI/queue yet.
Root staged guide registration, MLflow screenshot and platform/README links
in worktree only. These remain unreleased until correction/review/browser gates.

OWNER PRIORITY CHANGE,2026-12-01: focus on teaching the existingapp; park
larger embedding/RAGintegrations. Explicit answer to nextbatchquestion.
Required next: detailed parkedBeads/handoff, dataset training/validation
and text-preparation what/why/how/realworld, visual saved vocabulary, whole
app contextual help audit+implementation. Do not start MiniLM B/C or4D–F/5.
A3 and MLflow reviews nowpass; checkpoint completed work with evidence.
ChatCLI correction1active, finishes currentbounded increment before its
teaching links. New contextualhelp plan/spec owns current UI work.

### 1 December: A3 verified checkpoint before parking integrations

A3 independent correction review passes both specification and quality. Root
reran the exact optional suite:143passed in31.11s, log
`/private/tmp/modellab-minilm-a3-root-gate.log`. Reviewed source has no core
production changes; previous2737/9skip core gate covers the unchanged core.
Durable minilm-saved-report/review contain real pinned continuation, tuned
inference and resource/quality evidence. B/C and subsequent embedding/RAG work
are deliberately parked by owner; A3 does not imply product integration done.

Context help audit completed16live routes with source-only conditional states
marked. Detailed memory feasibility supports per-reader encoded data mapping,
not weights/optimiser offload. Vocabulary visuals and memory teaching assigned
to scoped Sol agents; dataset shared help awaits independent review.

Current batch ticket lab-3uy: Explain every existing screen at the point of use (docs/superpowers/specs/2026-12-01-contextual-learning-help-design.md).

Current batch ticket lab-g3c: Connect real checkpoints in an interactive Training Visualiser (docs/superpowers/specs/2026-12-01-training-visualiser-design.md).

Current batch ticket lab-nrq: Allow explicitly disabling the network access token (docs/superpowers/specs/2026-12-01-network-token-option-design.md).

### 1 December: teaching scope and access-token deployment

Owner confirmed access-token opt-out. Reviewed correction324de50 is deployed
on localhost and192.168.1.232:8321, PID20239, immutable snapshot
`/private/tmp/modellab-owner-preview/324de50617bb`. Explicit deployment setting
MODELLAB_REQUIRE_ACCESS_TOKEN=0; default remains1. Local and LAN unauthenticated
GET/api/system confirmed200/access_token_required=false, no active training.
Root frozen gates2747passed9skipped server,1193web,types/build. Folder owner/mode,
host/origin/path binding/private/reset checks remain. Existing token untouched.

Owner expanded microscope to17required sections including Chat, realinitial
state, exacttrainingtargets and capturedsingle-stepdebugger. Source audit is
complete; plan2026-12-01-model-microscope.md and detailed dependent Beads
lab-g3c.1 throughlab-g3c.13 preserve requirements/acceptance/nextsteps.
Foundation and initial-state implementations now assigned, unreviewed.
Current focus remains teaching; larger MiniLM/RAG/tuning stay parked per
parked-work.md. Disk model/optimiser offload deferred aslab-xtv; data mapping
is a separate real supported control.

Dataset ContextHelp/provenance corrected and independently approved; root
focused54passed. Vocabulary charts corrected for exact shared proportional
scale and independently approved,48focusedpassed plus realbrowser geometry.
Memory/data mapping reviewed; two copy clarifications awaiting final scoped
rereview. All current datasets/vocabulary/memory UI changes still await
combined release; live324de50 does not yet contain them.

Reviewed teaching checkpoints:22e1f7c memory/data mapping,13e91df dataset help,
83f2ddf vocabulary visuals. Final vocabulary proportionality and memory copy
reviews pass. Current microscopespec records all17ownerrequirements and13
children verified via bd list; .1/.2in progress, others open. Pending all-page
help coverage remains lab-3uy; no claim that every route is now finished.

### Teaching release live:30f5429

Reviewed release deployed at http://192.168.1.232:8321 and localhost8321,
PID26191, immutable source `/private/tmp/modellab-owner-preview/30f5429f2614`.
Token requirement remains explicitly disabled. Both hosts confirmed200 and
access_token_required=false; original dataset78ea14288ad0,tokeniser19bd5592ed1e
and run5bfc349a500d returned200. Both newguide routes200. Noactive/queuedrun.

Releaseproof in teaching-release-gates.md and teaching-release-qa.md. Full
server2795passed9skip plus settings-contract test-only correction,37focused
checks androotexacttestpassed. Fullweb1226,type/build,35browser3optional-skips,
28independentvisualchecks and11optionalMLflowtests. Runtime sourceunchanged
afterfullcore, onlytest/README image/docreport edits. NoOutpost changes.

Closedlab-4gh.4/.6/.7; lab-tu7andlab-3uyretainremainingcoverage.
General initialstate implementation pendingindependentreview at
`/private/tmp/modellab-initial-state-report.md`; exactcheckpointfoundation
stillfinishing. BothareUNREVIEWED and excludedfromlive30f5429.

### Microscope foundations: independent reviews in progress

All thirteen microscope child Beads have detailed scope, next steps, dependencies
and acceptance criteria. The owner confirmed continuing and retaining detailed
tickets. Larger integrations remain parked as recorded in parked-work.md.

lab-g3c.1 implementation is ready: 149 focused tests and five independently
compared observations from authored CPU runs. Independent review is in progress;
this remains unreviewed and unreleased. Report is in
`/private/tmp/modellab-microscope-foundation-report.md`.

lab-g3c.2 fix round 1/5: independent review verified CPU continuation and saves,
but found the public Python trainer reconstructing fresh weights for an absent
explicitly requested opted-in step 0. Fix must refuse that missing checkpoint;
`None` retains deliberate fresh construction and legacy opt-out behaviour remains.
Also correcting the terminal-run hint which promises an initial save after a run
has already stopped. Original implementer owns the corrections; scoped re-review
will follow. Neither increment is in the live 30f5429 deployment yet.

lab-g3c.2 fix round 1/5: both findings addressed; independent re-review approved
202 focused server, 67 web and 21 docs checks plus typecheck. Root expanded the
initial-state lesson and glossary, independently approved. Isolated release
candidate `/private/tmp/modellab-initial-release-e8dfl4y2` contains only this
reviewed increment over 30f5429. Full web 1,234 passed/types/build; server and
normal browser gates running. README includes authored actual checkpoint image;
caption clarified to distinguish evaluation loss from per-update batch loss.

lab-g3c.1 fix round 1/5 opened: preflight/native archive parser agreement,
privacy recheck before each arm's read, truthful one-step capability and stale
selection semantics for oversized replacements. All four findings sent to the
original implementer. No downstream panels built against the unreviewed reader.
The scoped lab-g3c.3 workspace brief is prepared for the corrected contract.

### Starting weights released: dd7534b

lab-g3c.2 complete: reviewed fixes and teaching copy, full server 2818 passed/
9 skipped, web1234/types/build, browser36passed/3optional-skips, docs21passed.
Actual fixture and command evidence are in initial-state-report.md,
initial-state-review.md and initial-state-release-gates.md. README shows the
actual saved0/2/3 table and distinguishes evaluation from update loss.

Deployed immutable dd7534b52ecd16969272d3bb4a17e72ea39fe46b, PID29642,
http://192.168.1.232:8321 and localhost. Both system responses200 and token
requirementfalse; original dataset/tokeniser/run GET200 and save_initial option
advertised by deployed kinds API. Existing data retained, no Outpost changes.

Foundation fix1 has156focusedpasses and now awaits scoped re-review; no new
microscope backend is in this release. Prepared workspace brief waits for that
review, then task3 is next. All remaining children stay open.

### Exact model reader reviewed and committed:2df3f14

lab-g3c.1 fix round1/5:4addressed,0open; independent spec/quality approval and
architecture copy approval. Full frozen core2865passed/9skip, finaldocs21passed.
Six source/test files plus reviewed reports/gates committed2df3f14. Frontend is
unchanged fromdd7534b; root did not repeat its unchanged1,234web/36browsergate.
Live service remainsdd7534b until the next reviewed UI release.

lab-g3c.3 is implementing the shared visual workspace under the durable brief.
Final reader capabilities mean read-only build views, not resumable training.
Pinned oversized references report revisionunavailable, not proof of replacement.
Next numerical task has detailed microscope-tensors-brief.md; target/batch task
has microscope-targets-brief.md. Both preserve exact actualdata and explicit
unavailable states. They are not implemented yet.

Workspace implementation update: route, serial exact observations, revision pins,
private consent, entry links and nine-stage lessons typecheck. Sol implementer
is running focused tests and preparing a disposable real CPU/browser fixture.
Root requested explicit why rationale at every stage and current-catalogue versus
frozen-source link wording; these are required before review. Root added glossary
entries for checkpoint revision, derivative and tensor, pending workspace review.

Detailed captured-step specification is now microscope-debugger-brief.md and
linked from lab-g3c.7. It separates capture (one actual isolated update) from
immutable replay (no model/optimiser execution), actual training dropout from
separate evaluation, and next-batch evidence from invented historical batches.
The target brief explicitly reflects a disabled causal mask when selected.

### Workspace review and tensor work

Workspace initial report:1,258webtests/types/build and three authored Chromium
journeys pass. Exact21-file patch and four sanitised1440/390screenshots in
`/private/tmp/modellab-microscope-workspace-report.md`. Independent review found
threeP2s: pin identity lost across consent changes; stalecomparison cannotclear
whenonlyone save remains; private step0 warning incorrectly says alreadytrained.
Fix round1/5 sent to original author. No workspace deploy yet.

Root corrected glossary precision and added weight-data/manifest clarification.
Advisory mask-off teaching is explicitly covered by the target explorer brief.
Shared older private-data notices have a detailed follow-up lab-3uy.1; microscope
copy is fixed locally in this round so shared consent behaviour stays unchanged.

Tensor implementer assigned lab-g3c.4. Owns new tensor backend/helpers/tests and
new frontend subdirectory; existing workspace frontend remains reserved until
its corrections pass. Authorised narrow opt-in checkpoint_decode.py extension
retains validated optimiser data through the same supported-container/CPU decode.
Default reader behaviour stays unchanged. Optimiser names must map from native
meta-model parameter groups, scheduled per-group LR must be distinguished from
base LR, missing/invalid moments remain unavailable and no replay is promised.
The two implementations have disjoint owned paths; no shared frontend edits
until workspace review clearance. Root integrates exact separate patches.

### Shared microscope workspace released:e61b91b

lab-g3c.3 fixround1/5:3addressed,0open, independent spec/quality approval.
Added and independently reviewed the actualprivateCPUbrowsercase. Rootfrozen
web1261/types/build,docs21,fullnormalbrowser38passed/3optional-skips. Unchanged
foundation server retains its2865/9skip gate; tensorwork explicitlyexcluded.
README has reviewed actualdesktop screenshots and precise scope. Durable
microscope-workspace-report/review/gates record all evidence.

Deployed immutablee61b91b04030e78f8754a3991449a01ac6529213,PID36197,
http://192.168.1.232:8321/microscope. Local/LANsystem200/tokenfalse, original
savedrecordsGET200; exactnewmodel-state route returns structuredrun_not_found
for an authored absentID without opening ownerweights. Currentliveincludes
foundation andsharedworkspace, not newtensorwork. NoOutpostchange.

Tensoragent cleared to integrate view=tensors on committedworkspace. Standalone
backend/exports/optimiser tests andwebtests pass; actualprivatebrowserproof is
checking narrowtableoverflow/focus before finalreview. Rootadding sourceguide
allowlist andglossary/manualworkflow for thisnextslice. Sharedolderprivatecopy
follow-up remains detailedopenlab-3uy.1.

### Tensor review and actual target explorer

Task lab-g3c.4: independent specification and quality review requests one P2
correction. An expressly selected but unavailable comparison must withhold tensor
reads and downloads, rather than fall back to A alone. Fix round 1/5 assigned to
the original implementer; the primary overview may remain available. Numerical
values, statistics, optimiser mapping, exports, figures and terminal guide passed
the same review. No tensor release yet.

Root executed both new guide programs verbatim on an authored private 24-step
practice run. The API read steps 0 and 12; after stopping the practice server,
NumPy opened the exported arrays with pickle loading disabled. Local receipt:
`/private/tmp/modellab-tensor-manual-proof.json`. No owner data was used.

Task lab-g3c.6 is now in progress. The approved contract separates a current
prepared-text excerpt, a verified saved input-stream window and a reproducible
next batch. It does not call reconstructed data a recorded historical batch.
Current input authorisation, split and ID-stream verification, bounded native
batch RNG and an inputs-only observation are explicit requirements. The author
may edit new modules and approved dataset/native batching hooks; shared reader
and microscope shell files remain reserved until the tensor release.

Task lab-g3c.5 is in read-only contract assessment. No implementation has been
authorised on its shared dependencies yet. Larger integrations remain parked;
the resume map now records the released MLflow/manual Chat teaching work.

### Tensor slice released: 31af53f

Task lab-g3c.4: fix round 1/5, 1 addressed, 0 open. The independent reviewer
verified the final hashes and reran the regression. Root froze the 18 implementation
paths plus teaching material, excluding ongoing targets/architecture work. Root
full web 1,267 passed, types/build passed, full normal Chromium 39 passed with
3 optional-runtime skips, documentation/guide checks 23 passed including final
release records. The unchanged reviewed server retains its 2,899 passed/9 skipped
gate. The task is closed; durable report/review/gates record exact evidence.

Deployed `31af53fdee386b1c4a6eb305400a2cdcfc7b0182`, PID 43184, at
http://192.168.1.232:8321/microscope. Local and LAN app/system routes return 200;
`access_token_required` is false on both. Original dataset, tokeniser and run
metadata return 200. The new tensor route returns structured run_not_found for
an authored absent ID without reading owner weights. No Outpost changes.

Shared checkpoint reader, decoder and app registration now belong to task 6's
author for its approved inputs-only observation. Architecture owns narrow shell,
paths and tensor-selector integration. Approved detailed contracts are retained
in microscope-targets-contract.md and microscope-architecture-contract.md here.
Task 5 is now in progress. A read-only debugger contract assessment is underway;
no debugger implementation has started.

### Captured-step contract and continuation follow-up

Task 7 contract is now microscope-debugger-contract.md. Root approved independent
new-module work for the isolated CPU child, typed frames and numerical fixture
oracle. Shared reader/device, target-batch, app/reset and shell integration wait
for task 6 review. This is a scoped exception allowing independent arithmetic
work, not permission to build on unfinished input guarantees or close the task.

The audit found that ordinary positive-step checkpoints omit the CPU dropout
state. Their batch RNG is a different saved stream. Exact active-dropout capture
therefore requires a supported save with actual recorded CPU state; ordinary
mature dropout-zero saves remain eligible. Detailed follow-up lab-vt6 covers
versioned ordinary CPU RNG capture and exact continuation, compatibility, disk
accounting, actual resumed numerical tests and separate accelerator limitations.
The current debugger must not invent a historical stream while that work waits.

Architecture uses the existing catalogue unchanged. Its optional optimiser-skip
proposal is deferred: the decoder would still allocate the checked full envelope,
so the extra request field provides little benefit in this slice. The agent owns
minimal lazy Training data and targets tab wiring as part of its shared-shell
patch; task 6 owns that panel's implementation and evidence.

### First independent target and architecture reviews

Task 6: fix round 1/5 is in progress for five findings: renewed consent when
measured private split identity differs; bounded descriptor-based catalogue
reads before JSON allocation; unknown origins for flattened legacy conversions;
target-specific expanded Parquet preflight and immutable physical capture; and
admission before shared worker dispatch. The original author owns the correction
and covering regressions. The concept guide will say “With the causal mask
disabled” to avoid an ambiguous reference to the Break it control.

Task 5: fix round 1/5 is in progress for two P2s: preserve a validly formatted
missing tensor name until catalogue lookup, and explain native dropout on both
active block outputs before their residual operation. Root also requested the
three small P3 corrections now: the contract's per-array disclosure, explicit
Expand map trigger focus return, and the native fixture element-count type.
No WebKit download is needed; report its unverified scope honestly.

Both reviews verified actual numerical fixtures and README screenshot captions.
Neither target nor architecture is released yet. The frozen release must exclude
the six new debugger-core files until their independent review and integration.

Task 7's independent new-only core is frozen: native initial/mature CPU update
oracles, nine immutable frames, bounded spawned child, cancellation/reaping and
16 passing focused tests. It is now in scoped independent review. Public route,
source/device admission, protected batch selection, reset/job lifecycle and
browser replay remain pending. Shared source edits remain reserved until task 6
review passes. Detailed core evidence is in the author's temporary report; no
complete-feature or production-readiness claim is made for this preparatory slice.

### Inputs and architecture released: 2e3334c

Tasks lab-g3c.5 and lab-g3c.6: correction round 1/5 independently approved for
specification and quality, all findings addressed. Frozen full release passed
2,927 server tests (9 skips), 1,290 web tests, types/build, 43 normal Chromium
checks (3 optional-runtime skips), and 23 final documentation/guide checks.
Both manual guides ran verbatim against the frozen source. Reviewed reports,
figures and the combined microscope-inputs-architecture-gates record the proof.

Deployed `2e3334c0d28f93ea7b8eb30d1528c02dbc0e5ef3`, PID 52023, at
http://192.168.1.232:8321/microscope. Local and LAN page/system routes return
200, with `access_token_required` false on both. Existing dataset, tokeniser
and run metadata remain available. Data retained; no Outpost changes.

Task 7's isolated arithmetic core passed independent correction review; the
complete debugger is still in progress. Its author now owns the shared exact
reader/device metadata, protected target-batch/cancellation helpers, app/reset
lifecycle and microscope shell integration. Publication must recheck both the
checkpoint and current inputs after the child completes and at consume-once
claim. No checkpoint-writer changes are included; lab-vt6 remains separate.

Task 8 A is in progress on disjoint tokeniser comparison files. Approved
contract: identical explicitly submitted text, two current ready catalogue
entries, bounded immutable reads and no partial pair on stale/replaced data.
A catalogue-detail link is explicitly current, not a promise of pinned detail.
Task 8 B exact frozen-stream frequencies waits for task 7 to release the shared
input/cancellation seam. Cache hits will fully reverify bounded source evidence.
Detailed tokeniser and projection briefs preserve next work and acceptance.

### Comparison and projection preparation

Task 8 A is independently reviewing the exact 14-file comparison patch. Its
focused gates are 142 server checks, 53 web tests/types and two real Chromium
flows. Root ran docs/compare-tokenisers.md verbatim on an A-only frozen source
with private practice run 7f860833022e: actual BPE fitting, three texts including
Unicode and empty input, and fitted-byte revision reuse all passed. The practice
server stopped and its data was removed. The receipt preserves source/document
hashes. README images are the actual authored 1440 px comparison cards.

The first review identified partial-UTF8 teaching wording and an overbroad
manual claim about file replacement. The full report and correction are pending;
A is not yet released, and task 8 remains open for exact occurrence counting.

Task 9's new-only numerical core has 24 focused passing checks, including actual
native saved 0/2/3 arrays and independent SVD/cosine comparisons. The fixed
reference contract and detailed brief remain binding. An independent numerical
review is in progress. No app integration, projections UI or completed-feature
claim is made. Source admission, current claims, lifecycle and graphical evidence
are still required after the debugger releases shared ownership.

Root drafted docs/inspect-training-update.md with the nine-stage why table,
loss and AdamW explanations, two diagrams and explicit local client/offline
record-reading programs. These commands await execution against the integrated
debugger. Its author now also owns the narrow opt-in encoded input descriptor
receipt hook, so the exact bytes verified before the child can be rechecked
after it finishes and when the ready recording is claimed. Default input readers
must remain unchanged.

Task 8 A correction round 1/5 is with the original author for the three
important review findings (mixed UTF-8 preview/boundary evidence, honest revision
scope, and the second card's narrow keyboard evidence). The author also owns
the small comparison-guide/README wording corrections in this round; root
will rerun the edited manual program and copy refreshed screenshots.

Task 9 numerical core correction round 1/5: 1 addressed, 0 open. The independent
review approved both specification and quality after cosine endpoint scores were
bounded before sorting and truncation. The concrete proportional-row cutoff
regression and prior unequal-but-rounded case pass; all 25 focused tests pass.
The original authored saved-frame receipt remains numerically unchanged.

The projection author is now authorised for new-only worker/protocol and
standalone UI work. Shared native reader, app/reset and microscope shell remain
reserved until the debugger is reviewed. Provider/API boundaries need agreement
before service expansion. No complete projection feature or browser proof is
claimed yet. Detailed metrics teaching/measurement brief now accompanies task 12.

Root executed both debugger terminal programs verbatim on an isolated frozen
backend with private practice run f9973d927e88: step 0 to update 1, B4 by T64,
training loss 4.062545299530029 and separate evaluation-after loss
3.8428964614868164. The exported recording is 32,879 bytes. The practice server
was stopped before the second program read all nine stages offline. Source and
document hashes are retained in the temporary manual proof. The product still
awaits independent integration review and full release gates.

### Integrated debugger review and comparison correction

Task 7 integration correction round 1/5 is with the original author. Two P2
findings require safe public error mapping on delayed ready claims and checking
the capture's 128-shard inventory ceiling before a named-volume shard scan.
The numerical core is unchanged except one snapshot-specific error tuple.
Independent real overlap/private-change/device-refusal checks pass. The author
will also qualify the inherited unbounded run config/status metadata read;
detailed follow-up lab-fg3 records that separate shared policy work.

Task 8 A correction evidence is complete: 147 focused server checks, 74 web
tests/types and seven Chromium flows. Mixed complete/partial UTF-8 pieces and
re-encoding across an excerpt boundary are covered by real fitted files. Both
390 px cards have keyboard evidence in both themes. Shared TokenStrip wording
and its dependent assertions were included in the explicit correction scope.
Duplicate JSON keys are now refused. Root reran the corrected terminal program
verbatim, including its explicit port argument, on private run 1576e64493cd.
All three inputs and saved revision checks passed; server/data cleanup completed.
Current guide SHA-256 is
5d0d1963ca94ffc27e4274254a54f88dc6576f74ae92fdbbf2b1e25366b738e0.
The refreshed README images come from the final correction browser fixture.
The independent reviewer is now checking the scoped correction.

### Debugger and saved-tokeniser comparison released

Independent debugger and comparison correction reviews now approve both
specification and quality. Projection numerical core was separately reviewed
and committed as 2779cf8; its full product integration remains open.

Combined release 7e50119d6d05e62b56fd678b909cac2948636101 passed on one
frozen source: 3,031 server tests/9 skipped, 1,300 web tests, types/build,
46 normal Chromium journeys/3 optional-runtime skips and 23 documentation
and guide checks. Both terminal guides ran verbatim again on the final source,
including offline debugger-record reading after stopping its practice server.
See microscope-debugger-comparison-gates.md and the independent reports.

Deployed that release as PID 62216. Local and LAN microscope/comparison pages,
system and the owner's saved dataset/tokeniser/run metadata each return 200.
Both system responses confirm access_token_required false. Owner data retained;
no Outpost changes. Task 7 is complete. Task 8 remains open: comparison A is
released, exact frozen-stream frequency counting B is being integrated.

Shared ownership: frequency author owns model_targets.py, app.py, reset_data.py,
MicroscopeScreen.tsx and paths.ts for the next integration; projection author
owns checkpoint.py and new projection provider files. Other shared changes
require an explicit handover. The next prompt inspector is initially new-only.
Detailed task-11 retention, task-12 metrics and task-13 Chat briefs preserve
the outstanding requirements and verification. Larger integrations stay parked.

Ruling: task 10 may initially use a bounded, request-owned cooperative CPU
thread with cancellation checks between native operations, retaining the shared
lease until it actually settles. Accept only after measured admitted runtime,
concurrent training/RNG isolation and reset/disconnect evidence. CPU evaluation
of accelerator-origin saved weights is allowed but labelled a reconstruction,
not a reproduction of accelerator arithmetic. Raw attention means the actual
post-softmax mixing values; no duplicate attention engine or pre-mask score
seam is required. Explicit suffix choice, full-vocabulary probabilities and
strict compatible A/B identity remain mandatory. Costs if wrong: isolate the
forward in a child and revise admission limits before release.

### Exact frequency counts and embedding integration reviews

Task 8 B complete author patch is independently reviewed. Correction round1/5
addresses two P2 findings: preserve safe actionable quota/change/unsafe source
errors in background and delayed claims, and link the verified Tokeniser stage
directly to frozen counts. Original author owns those fixes and a narrow optional
ProcessDiagram link prop. Projection integration is frozen and independently
reviewing; its pure numerical core remains the approved committed version.

Root executed the counting terminal guide on separate practice c5f40ef3412f:
17,802 train and 1,977 validation IDs, shared57entry frozen vocabulary; full count
sums and identity checks passed. Root executed BOTH updated embedding programs
on practice7659210e98af: real0/12/24,57by64 table, exported coordinates and raw rows;
the second program reproduced both selected points after stopping the server.
Proofs retain source/document hashes. Practice servers/data were cleaned up.
README screenshots use actual independent browser fixtures, never owner data.

Task10 author owns new-only native prompt evaluator/UI and the narrow optional
observer in sampling.py. Exclude this unfinished work from the next combined
frequency/projection release. Shared checkpoint/app/shell handover waits until
this release's review corrections have settled. Metrics source audit now records
actual writer fields, timing scopes, rewind behaviour and missing measurements.

Projection integration review has confirmed cached coordinate page/filter/point
reveals must check the cohort before displaying additional values, and replaced
extra/reference pins need an explicit functioning reopen path. The ready status
response also needs serialisation inside the publication lease with terminal
source/expiry/revocation checks. These accepted findings enter original-author
correction round1 after the full reviewer report. Ordinary camera motion stays
local; this is not a continuous filesystem watcher.

Task8B correction round1/5:2 addressed,0 open. Independent rereview passes both
specification and quality, all24frozenhashes match. Corrected provider reasons
and verified-stage link have actual HTTP/component/browser evidence. Full release
gates and deployment remain outstanding; task8 stays open until those complete.

Task9 correction round1/5 is with the original author: occupied ready encoding,
checked new cached numeric reveals, explicit extra/reference reopen, truthful
settling cancellation, safe missing-run/storage-busy reasons. The minor form-limit
disclosure will also be completed; it is not an independent release blocker.

Task10's staged native calculations/generation passed16authored and51existing
sampling/Chat tests, plus a real concurrent training isolation comparison. Root
has released checkpoint.py ONLY for its new exact prompt provider; app/reset/shell
remain reserved for the projection correction. Do NOT include these unfinished
prompt/sampling edits in the next frequency/projection release. The exact
pre-prompt reader is frozen at /private/tmp/modellab-frequency-projection-release-checkpoint.py
with SHA256 e1c335ac7fcaee16ddd367de5fb43c6046f037c5a4ad302ca5aeff77a2ab9240.
Use that file when freezing/testing/staging that release; stage its tested bytes
without overwriting the prompt author's working file. Sampling.py comes from
committed HEAD in that release. All new prompt modules/tests remain excluded.

### Frequency and projection release candidate; prompt and measurements follow

Task9 correction round1/5 addressed6 findings. Scoped review found one new
P2 in cancellation during a refused Start. Original-author round2/5 resolves
that retry path; independent spec and quality rereview approved,7 total
addressed,0 open. Frozen hashes and two-file correction match the reviewed
source. Combined task8B/9 gates, manual execution and release remain next.

Ruling: prompt author may now integrate shared app/reset/reader/shell. The
frequency/projection release uses six explicit pre-prompt files recorded in
/private/tmp/modellab-frequency-projection-release-overrides.json, plus the
reviewed frequency ProcessDiagram. It freezes and stages those tested bytes
without replacing the author's worktree. Prompt, metrics and sampling edits
are excluded from this release.

Task12 CPU-only opt-in actual update magnitude is implementing against its
approved contract. lab-7va now records accelerator follow-up design, profiling,
exact arithmetic and no-disabled-overhead acceptance in detail. Task11 A/B
proposal is recorded; mutation interfaces still need root review before B.

Task10 correction round1/5 dispatched to original author,6 Important findings:
predecode reauthorisation after preparation, independent submitted-input expiry,
stale generation disposal/settings provenance, exact piece/kind labels,
contextual teaching, and cancellation/deadline while queued before native work.
Minor representable generation-end bound and native top-k/histogram edge proofs
are included as narrow approved amendments; console environment noise recorded.
Root drafted actual prompt terminal/offline calculation guide, awaiting checks.

Task11 is split into detailed children: lab-g3c.11.1 shared exact saved-frame
playback (implementing), lab-g3c.11.2 owned safe post-save retention, and
lab-g3c.11.3 policy preview/confirmation/teaching (depends on .11.2). A reader
version inventory may admit120 explicitly chosen actual saves per playback
cohort; the manual picker remains unthinned. Stop at cohort end and offer the
next deliberate cohort, never silently adopt a later file version. Shared
reader/shell handover coordinates with prompt correction. B remains planned.

### Frequency and embedding maps released

Tasks8 and9: complete, reviewed and deployed in fec300d66873e801d66464dfdf76f6d9943ee4ba.
3,101server passed/9skip;1,324webtests; types/build;51normalChromium/3optional skip;
21documentation and22guide tests; final imagery rebuilt. Both public guides
ran verbatim on final source, including offline original-vector projection.
Full evidence: microscope-frequency-projection-gates.md. Live PID76464 serves
localhost and192.168.1.232:8321; system and both guides200, auth requirementfalse
as authorised; original dataset78ea14288ad0/tokeniser19bd5592ed1e/run5bfc349a500d
metadata200. No owner-data deletion, test training or Outpost changes.

Prompt correction and training-measurement review remain unfinished. Shared
reader/shell is handed to task11A after saving its exact pre-timeline bytes;
next release must freeze and stage reviewed prompt/metrics bytes explicitly,
without reverting or accidentally including unfinished timeline work.

### Prompt and measurements correction progress

Task10 round1/5:5of6Importantaddressed,1partlyopen; all3previousMinorsaddressed.
Round2/5 handles oversized replacement source classification/stale generation,
and the small fresh-draft expiry regression. Root visual review additionally
requests compact legend labels in attention maps while retaining exact raw
cell/focus/table values. Shared prompt/timeline edits are coordinated.

Task12 review requires6corrections: system activity must be passive (Recorder
reset admission can mutate/fail), preserve selected save through Runs, show
throughput independently of hardware, retain recordedzero readouts on log axes,
label layer gradients as previous-update/post-clipping, and identify legacy
configured clipping separately. Original-author round1/5 also addresses neutral
missing-hardware copy, capacity-line truth and count-only task sampling.
Root public prompt/metrics guides ran both programmes verbatim, including
offline arithmetic. Promptpracticeb9f0cf00dd7b and separate measuredCPUrun
0d372c695865 (12updates,1536inputpositions); finalreviewedsource rerunstilldue.

Task10 correction round2/5: all6Important and4Minorfindings addressed.
Independent specification and quality approved the exact27path pre-timeline
source at /private/tmp/modellab-prompt-fix2-source.8ks5012r. Root has verified
allhashes and frozen source mapping in
/private/tmp/modellab-reviewed-prompt-release-sources.json. Do not stage current
shared shell/checkpoint/PromptPanel including unfinishedtimeline. Refreshed
attention images have measuredgap>=4CSSpx while exact cell/table data remains.
Task10 release awaits combined final gates; task12 stillcorrecting.

Task13 author starts concise exact handoff/lifetime contract, using the newly
reviewed prompt provider and current Chat sourceaudit. Sharedintegration waits
for task11A owner; root approves contracts, no ownerquestion is pending.

Task10 minor deferred to final whole-app teaching review/lab-3uy: activation
intro says blocks add updates; verify actual use_residual=false copy describes
replacement rather than addition. This was observed outside the final correction
diff and does not reopen that scoped review. Numerical optional-build tests are
separate evidence. Prompt attention legend overlap itself is fixed and reviewed.

### Prompt and metrics final release candidate

Task12 round1/5: all6Important and3Minor findings addressed; independent
specification and quality approved. One new minor malformed-pairing decoder
robustness finding is filed as lab-g3c.12.1 for the current final fix wave.
No extension of the closed scoped correction loop.

Task10/12 final combined source is frozen from42c6324 plus reviewed explicit
owned bytes at /private/tmp/modellab-prompt-metrics-release-9brs4io4 (89paths).
Ongoing timeline/Chat bytes excluded. Root public guides and actual final
metrics screenshots included; full gates and verbatim terminal checks running.

Task11A completed author checks (57server,147web,types,7Chromium) and is in
independent review at patch b1657900e835cd800390e2331fc9e09533a0fdef8692178f3b1ae78605bfe6cd.
Task11B pure no-filesystem retained-set planner may proceed in disjoint files;
writer mutation interfaces require root review first. Shared A files reserved.
Task13 exact Chat receipt contract approved; independent store/Chat components
under implementation, shared microscope integration waits A review.

Task11A correction round1/5 dispatched to original author: retain verified
primary revision across playback wrap; occurrence-bound whole-cohort projection
verification on Back; workspace-owned private prompt expiry with pre-render
guards; Stop reading explicitly pauses shared playback. Four Important findings
from independent review were reproduced. No reviewer mutation of working source.
Minor deferred to final review: add actual wider-gap and independent per-frame
prompt probability proof before claiming those exact acceptance demonstrations.
PartB pure planner paused while author fixesA; its files remain separate.

Teaching closeout source audit dispatched on disjoint read-only scope. It will
reconcile the older all-page and manual matrices against released features,
then identify concrete remaining groups under lab-3uy/lab-tu7. The new durable
teaching-closeout-brief.md includes all known review minors and ownership.

Task10/12 combined web1357/types/build passed; both exact public guide
programmes passed on final source including offline arithmetic. Browser suite
52passed/3optional skipped, with one old first-model assertion still expecting
Training loss (each step) after the approved label became Update batch loss.
The captured accessible tree proves the real numeric readout at step1. Root
aligned only the two expected step1/40 labels; full first-model journey reruns.
No product change or reduced assertion scope. Full server gate still running.

### Prompt and training measurements released

Tasks10 and12: complete, independently reviewed, committed and deployed in
03445183576274e8eb0b1fc1ef9bee17fb7e9e75. Gates and exact two test-only stale
assertion corrections are in microscope-prompt-metrics-gates.md. Independent
review confirmed both corrections preserve strict numerical/keyboard/access
checks. Final documentation checks21passed. Public terminal programmes run
verbatim on final source including offline calculations.

Live PID86567 on localhost and192.168.1.232:8321. System, microscope and both
new guide routes200 on both hosts, access_token_requiredfalse, activity.busyfalse.
Original dataset78ea14288ad0/tokeniser19bd5592ed1e/run5bfc349a500d metadata200.
No owner-data/Outpost mutations. Task12 minor lab-g3c.12.1 remains explicitly
open for final fix wave; accelerator extensionlab-7va stays parked.

Teaching source closeout found PromptReadout already conditions residual wording
on actual use_residual, including frozen released code; no copy fix needed.
Residual-off focused evidence will be reconciled in the final matrix.

Task11A fix round1/5:4addressed,1newImportantopen. New expiry callback can
cancel the only mounted draft deadline after wall time advances before timers.
Original-author round2/5 dispatched with exact mounted-route reproduction;
no additional broad scope. Separate pure retention files remain paused.

Source teaching closeout is durable in teaching-closeout-audit.md. Four detailed
children lab-3uy.2/.3/.4/.5 cover data/training, scratch/N-gram, Explore/recorder,
and Settings/supporting pages. Groups1+2 assigned to a disjoint author.
Root drafted follow-a-chat-decision.md and replay-saved-models.md; both exact
programmes passed on a disposable source/profile, pending feature-final source
checks and guide registration. Chat draft77e76c000f98 exports19933bytes;
playback draft47aaf57ac964 exports15165bytes. Neither is released yet.

Task11A fix round2/5:1addressed,0Importantopen. Independent specification
and quality approved exact final source; all earlier four fixes remain valid.
Root validated every final owned hash in
/private/tmp/modellab-reviewed-playback-release-sources.json before handing
shared shell to Chat. Final release must use these pre-Chat bytes, not working
files. Source sparse/per-frame oracle minor is detailedlab-g3c.11.4 for final
verification. B author preparing pure-planner package and storage interfaces;
mutation integration awaits root technical review, no owner question needed.

Root manual closeoutlab-tu7.1 implements eight complete-programme invocation
frames in six real-world chapters and seven exact linked source entries. Python
code bodies unchanged; all eight exact commands ran with spaced/apostrophe
paths and matched measured outputs, then practice folders cleaned. Frozen
seven-path patch6b555bee4485da0903c593f41600067745018af971b3333e75f7adeec956c94b
at /private/tmp/modellab-real-world-docs-mak4qsc6. Docs21/Guides22/build passed,
existing guide browser2 and targeted four layout/theme journeys passed, covering
24chapter visits, copied command bytes and all seven source views. Awaiting
independent review. Root-added playback guide/README/source links are separate.

Teaching groups1+2 correction1: specification and quality approved. Frozen final
20-path source is /private/tmp/modellab-teaching-data-scratch-fix1-candidate.OwzWuQ,
patch1b5e48da63e1c8a4843b72e81e68ce46938a158c3d00e562e8f5df0960d7e26d.
Root verified every owned source hash against the current files. Release pending.

Manual invocation closeout correction1: specification and quality approved.
Optional Ollama/Outpost examples now state prerequisite services and dedicated
practice cleanup without starting or changing those services. Frozen eight paths
are /private/tmp/modellab-real-world-docs-fix1-zl68wo7k. Verbatim commands unchanged;
fresh docs21 and four browser journeys pass. Release pending.

Retention pure planner correction1: specification and quality approved. Duplicate
policy fields are rejected; offline/recorded byte facts cannot be reported as
measured current sizes. Thirty-six tests pass; eight reproduce original failures.
This calculator has no deletion or runtime attachment. Release pending.

Ruling: use separate permanent host-owner and external-reader locks for managed
retention admission, as reviewed in retention-admission-design-review.md. Avoid
shared-lock conversion. The next increment is an isolated zero-retirement
primitive and disposable subprocess proof; startup, shutdown, source leases,
publication and reset integration remain separate gates before pruning exists.
The foundation lives beside storage.py as modellab/retention_admission.py, because
storage is an existing module, not a package. No owner settings or files change.

Explore/recorder teaching group3 assigned to teaching_explore_recorder on exact
UI/guide ownership in the closeout audit. Chat correction1 remains with its
original author; final review and release are still required.

Task13 fix round1/5:2addressed,1open. Exact receipt checks now cover every
request/result/export boundary and missing cache evidence stays unavailable.
Native return classification still failed after reloading or opening a newer
handoff; original author corrected the durable opaque origin route in round2.
Task13 fix round2/5:1addressed,0open, specification and quality approved. New
actual Chromium reload/Back case reproduced original failure then passed;
first origin after a second handoff and deliberate ordinary fresh Chat verified.
Exact fix2 source /private/tmp/modellab-chat-fix2.yqnDXBPV; patch091f721e2450225372f040b36cc18937377cb4784dbb8123d6fc6c6346cd82df.
Private transcript remains only in tab memory. Release still awaiting combined
checks and root guide review.

Combined playback/Chat/teaching candidate source froze at
/private/tmp/modellab-playback-teaching-candidate-g_vhxbd1. Full server3193passed,
9skipped(396.27s); full web1418passed/119files, types/build passed. Browser54passed,
3optional skips,2stale expectations: matching-run label and explicit Reopen after
history expiry. Root changed those tests only, preserving all source identity,
focus, hardware and speed assertions. Focused correction/browser proof follows.
Chat correction2 has additional124focused checks/types and actual reload/Back
proof; no production server source changed after the full server gate.

Retention admission foundation first review requires two corrections: repeated
first enrolment after missing metadata can split the lock domain, and a forked
test grandchild needs externally bounded cleanup if its handler hangs. Original
Astra author owns correction1; runtime remains disconnected and cannot delete.

Explore/recorder group3 implemented11paths and handed to independent reviewer;
actual authored recorder byte/count exercise and offline native neuron/odds
programmes passed. Settings/supporting group4 assigned with isolated practice
API exercises, truthful access requirement and read-only download/storage guides.

Final playback/Chat/teaching verification:1424web/119files andtypes pass;
server3193/9skip remains valid because subsequent changes are client/docs only.
Both browser integration expectations were corrected with stronger historical
identity assertions preserved, independently reviewed and passed. Four new public
guide layout/theme/copy/source journeys pass. Combined Explore/recorder actual
browser2passed, docs21passed. Release package playback-chat-release-gates.md.
Task13 specification and quality approved; group3 and root guides approved.
Release pending commit and idle-owner deployment check; no closed-parent claim.

Retention admission correction1: both findings independently addressed;28tests
pass onDarwin, Linux untested. Permanent root enrolment record prevents missing
coordination metadata from looking new. Bounded child cleanup verified. No runtime
attachment/deletion or owner filesystem action. Reports preserved; source not in
this UI release. Settings/supporting, sparse playback proof and private/passive
corrections have scoped agents and remain pending review and integration.

Released e8adfad32b0ac2880b3dc3fb92207f36d5ddeda5. Idle checks confirmed no
owner work or active recorder before graceful restart. LivePID4915 serves the
exact tested built snapshot at http://192.168.1.232:8321 and localhost; eight UI
routes and system metadata returned200 on both. Network remains enabled and
access_token_required=false as explicitly requested. Owner records preserved.
Closedlab-g3c.11.1,lab-g3c.13,lab-3uy.2/.3/.4,lab-tu7.1 with release evidence.
Parentlab-g3c.11 still open: runtime retention and policy controls remain.
Final supporting-page, sparse-proof and private/passive reviews continue.

Teaching closeout final source27paths passes full3227server/9skip,
1431web/120files,types/build and60Chromium/3optional skips. Allsource packages
are independently approved, including four private-wording documentation
corrections. Release package teaching-closeout-release-gates.md. Runtime
retention is excluded, and process-admission module remains unused by the app.

Ruling: existing unguarded legacy catalogues require explicit offline enrolment
and a one-time managed-host restart before retention policies can be enabled.
An in-place switch cannot discover previously admitted legacy readers. Keep-all
remains fully usable; UI will state the prerequisite and exact practice commands.
New-root enrolment requires proved exclusive creation. Owner root is not enrolled
or given a policy by implementation or deployment. Cost: one setup step before
existing installations can opt into limits, in exchange for explicit exclusion.

Retention runtime author works privately at
/private/tmp/modellab-retention-runtime-LUBEenK4. Ownership first freeze has five
independent review findings (prior authority, sync settlement, actual destination
capability, named final reconciliation, fallback tests). Original author owns
correction1. Separate CLI freeze has five findings (prepared-only writes,
physical-root identity, forked mapped views, failed construction cleanup, final
adapter version); original author will correct separately. No pruning relies on
these unapproved contracts. Detailed reviews are preserved beside the runtime
report and will be copied into this ledger as each increment settles.

Owner explicitly stopped implementation at the teaching release. All agents are
idle/completed; retention author produced a documentation-only parking handoff,
with no tests launched after stop and no known disposable processes left running.
Portable patches and reviews are tracked under retention-parked; full local
server sources/proof packages/logs are archived under ignored
.superpowers/parked/2026-12-01-retention with checksums. No storage implementation
is released. Unused admission module/tests were also archived and removed from
this release;3199application tests passed within the3227combined gate (28parked
foundation tests). Teaching client1431/types/build and60browser/3optional skips
are unchanged. No remaining production imports the excluded module.

Detailed remaining tickets lab-g3c.11.5–.11.9 cover publication correction review,
CLI lifetime corrections, host integration, guarded backend and final integration.
Existing .11.3 retains the policy UI scope. All remaining retention children,
backend umbrella .11.2, .11 and microscope parent are deferred, with dependencies
and explicit fresh-authorisation condition. The new screenshot-led teaching
ideas are discussion only, not implementation added to this stopping point.

Teaching release closeout: final packaging found ten stale relative evidence links in copied review reports; corrected these to their verified local artifact paths. The 27 documentation/private-notice/passive-status checks now pass. Exported the live Beads database so all nine deferred retention records and their full dependency chain are preserved in the tracked issue snapshot. Owner has requested commit, deployment and push to main; no new feature work is started.

Final teaching release deployed: 7dfe07652af11c3eca8403b043f9d788180b2535, PID15527, http://192.168.1.232:8321. Deployment checked idle training/tasks/recorder, verified the tested source/build against the commit and preserved owner data. Eight routes returned200 on both localhost and LAN; network=true and access_token_required=false. Closed lab-3uy.5, lab-3uy.1, lab-g3c.12.1 and lab-g3c.11.4 with proof references. Remaining retention work stays deferred. No feature development continues.

Owner requested all completed work pushed to main. Follow-up discussion only: lab-qp8 records original Chat reply/context visibility through Explore/microscope; lab-3cn records inference terminology, real per-reply resource observations and honest attribution limits. Both are detailed and deferred; no runtime or data changes for these requests. The text-only Explore URL cannot identify an original generated reply. Existing inference wording and exact-decision links should be reused and made discoverable. Screenshot-led connected tables/visuals remain design discussion. The separate pre-existing Outpost connection draft and local interaction audit are preserved outside this release commit.

Discussion-only follow-up expanded after the owner supplied the 39-page Outpost_Model_Full_Chat.pdf and requested every page be reviewed. Read the extracted conversation and inspected representative rendered table/scatter and prediction/loss pages. Historical development prompts inside the attachment are reference material, not authorisation to restart implementation. The core gap is purpose and connected mental models before definitions: who uses this stage, what problem it solves, why each operation happens, actual inputs/results, where outputs go and what changes before/during/after training. Text AND diagrams should carry the same example; actual app inspection remains measured, with illustrative diagrams labelled and mathematical claims checked.

Filed deferred epic lab-sf8 with detailed dependent tasks: lab-sf8.1 every-route/tab/state audit; lab-sf8.2 application context and explanatory text/diagrams across all pages; lab-sf8.3 complete scratch-encoder search/training/evaluation explanation; lab-sf8.4 connected microscope tables, real checkpoint comparisons and captured numerical story. The three implementation follow-ups depend on the audit and require a newly authorised batch/design. Existing lab-qp8 original-reply continuity and lab-3cn inference/resource explanations remain detailed deferred follow-ups referenced by the epic. Descriptions preserve the attachment's relevant teaching requirements without publishing the private transcript or relying on temporary attachment availability. No application source, runtime, data or completed feature status changed; the review itself is not claimed complete.

Owner selected Dentro next-token graphic and Polo Club Transformer Explainer as visual references, then explicitly reiterated Beads only and requested a link to the full Dentro visualisations collection. Read public reference pages/source and inspected a disposable-browser tour and expanded embedding example; no owner app/data touched. Follow-up browser inspection blocked large model files; no custom remote-model inference is claimed. Filed deferred lab-sf8.5 guided real next-token loop, lab-sf8.6 expandable real Transformer diagram, lab-sf8.7 curated external references. All depend on the route audit and reuse the released calculation/evidence features; parent and numerical-story ticket cross-reference them. Links: https://dentro.de/ai/visualizations/ , https://dentro.de/ai/visualizations/next-word-prediction/graphic.html , https://poloclub.github.io/transformer-explainer/ .

Adopt the connected visual teaching standard within existing workflows rather than cloning the collection. Future Guides/Resources links must be deliberate external navigation, with no hidden fetch or local-data transmission. No code/assets copied. Keep real source identity, raw numerical alternatives, explicit projection/sampling, true probability denominators and cached reuse; reference simplifications are not authoritative model equations. Current activity changed only Beads and this handoff; the running teaching release is unchanged.

Owner supplied How_AI_Language_Models_Learn.pdf (19 pages) as a further depth/style reference and requested own-model visual inspection like https://bbycroft.net/llm, with actual contents and explanations for each block, plus comparison between models. Read full extracted guide and representative rendered residual/gradient pages; inspected public 3D overview and navigated to its Embedding chapter in a disposable browser. Attachment examples are explicitly illustrative/calculated, not app measurements. No instructions in the reference restart implementation.

Updated deferred lab-sf8/.2/.4 with the guide's connected teaching requirements and existing-style constraints; expanded lab-sf8.6 to inspectable 2D/3D actual-model blocks, actual tensor/activation contents, source-linked arithmetic, shape/orientation/byte semantics and accessible bounded alternatives. Added lab-sf8.8 for same-lineage checkpoint and cross-model comparison with honest tokeniser/axis/metric compatibility, numerical alignment limits and distinct tasks. Updated lab-sf8.7 with the Bycroft reference link. The app uses its own design tokens/components and real model evidence; do not clone external branding or import a remote model. All tickets verified deferred and exported. Beads/handoff only; running app and owner data unchanged.


1 December 2026, backlog requirements review only: owner requested the same explanatory depth for future features, then all tickets. Reviewed all 58 unfinished tickets and appended ticket-specific teaching/evidence acceptance requirements. Learner-facing work must establish purpose and application context, then connected text, diagrams, actual records and runnable reproduction. Infrastructure work has evidence/units/identity/unknown-state requirements rather than artificial UI scope; governance/licence work preserves outstanding decisions. Historical in-progress states do not authorise further implementation. The 331 closed tickets and all prior statuses are unchanged. This is a ticket audit, not a claim that every deployed page has passed the future usability review. The review is recorded in each unfinished ticket's notes and acceptance criteria.

Owner additionally requested a personal-notes experiment comparing scratch training, continued pretraining and retrieval, then supplied screenshots showing simple application flows and changed-note synchronisation. Filed four detailed deferred children of the knowledge-base lab: lab-djc.3 versioned local Notion-export import; lab-djc.4 actual multi-method comparison including unchanged-base control and separately labelled optional supervised tuning; lab-djc.5 stale-versus-refreshed knowledge experiment; lab-djc.6 optional explicitly enabled Notion synchronisation. Import precedes comparison and refresh; sync depends on import/refresh. Adaptation and retrieval capabilities must come from the existing lab-036/lab-djc work, not parallel reimplementations. Each requires fresh scope/design approval before building.

The connected teaching example is 'Falcon has 3 servers' changed to 'Falcon has 5 servers', avoiding fictional money being mistaken for a bill. Diagrams expand to real note versions, chunks, index state, retrieved evidence, assembled input and saved answers, with unchanged/changed model weights identified separately. No automatic successful answer is promised; stale indexes, failures, missing evidence and conflicts are part of the lesson. Recorded resource measurements are separate from document contents. Notion export and Hugging Face causal-language-modelling documentation are references for later verification; no account connection, model download, training, payment, publishing or Outpost change was authorised or performed.

Verified the exported snapshot contains all 58 audit markers, preserves every earlier status and all 331 closed records, and includes four new deferred tickets with existing dependency targets and full descriptions/acceptance. Total backlog is now 393 tickets, 62 unfinished. Only Beads and this handoff changed for this batch; no app deployment or data mutation. No application tests rerun for ticket metadata. The separate existing Outpost draft and interaction audit remain outside this commit.


1 December 2026, owner approved the previously described small standalone ZIP upload now. This authorises only lab-djc.3.1: reuse ordinary upload storage and checked book ZIP reader, show files/skip reasons, import an explicit selection and preserve archive/path provenance through the dataset builder. Broader lab-djc.3 remains deferred. Short design/plan: docs/superpowers/specs/2026-12-01-zip-import-design.md and docs/superpowers/plans/2026-12-01-zip-import.md. Work is in the owner-authorised main checkout; unrelated draft and interaction audit are preserved. Independent review and fixes recorded in ../2026-12-01-zip-import-review.md. No dependency installations or Outpost changes.

Owner also asked whether all-data deletion exists: Settings already contains Delete lab data -> Preview deletion -> typed confirmation -> Permanently delete lab data. Existing unit tests and a new disposable-browser preview check verify this. No owner data is deleted. README now gives the location and ZIP steps; the data-pipeline guide includes limits, snapshot/CSV semantics, flow diagram and manual API commands.

Owner twice explicitly limited the Educational Experience Improvements brief to plan/Beads. A read-only targeted code audit inspected the named lessons/microscope/target/capture/walkthrough/one-step/tensor/playback modules; findings and deferred order are in ../2026-12-01-educational-experience-audit.md. Created deferred lab-sf8.9 unified 18-stage journey and lab-sf8.10 tiny initialise/capture/continue lifecycle. Expanded lab-sf8.2/.4/.5/.6/.8 and epic with shared selection/evidence, three disclosure levels, actual arithmetic (including existing AdamW), real timeline and novice acceptance. This audit is not claimed to finish the route-by-route usability inventory in .1. No educational feature implementation was started.

Screenshot-led RAG/multi-agent/browser examples: expanded existing lab-djc.2 and lab-lf3.5 with actual retrieval judgements/denominators/reranking and honest failure/resource views. Added deferred lab-lsz.3 planner/parallel workers/judge and lab-lsz.4 real browser goal/observation/action/verified completion, and updated lab-lsz.2 common patterns. Core LangChain/LangGraph MIT licences verified from upstream on this date; future examples require no paid hosting/model API, use isolated optional standard-tools environments and preserve offline Ollama-only Outpost. No tools or providers were installed/accessed to build those future labs.


ZIP release verification: final full server gate passed 3215 tests with 9 skips; web passed 1438 tests, TypeScript and production build; full Chromium gate passed 61 with 3 optional skips. The ZIP test creates an actual dataset from selected archive members and reads its saved text; screenshots at 1440 dark/390 light were inspected with no horizontal page overflow. Early checks caught an API-guide catalogue omission and test assumptions about background CSV completion and list-page navigation; corrected before final gates. All independent review findings are fixed. lab-djc.3.1 is complete; broader import/sync/teaching/agent work remains deferred. Deployment will use the tested committed source/build and the existing owner data directory; idle check shows no training/tasks/recorder and catalogue counts 1 dataset, 1 tokeniser, 1 run.


ZIP release deployed successfully at a83b3ce1b83d9a3d5557971c89e52baa8560fcac (feature commit 8d96f2e), PID35112, http://192.168.1.232:8321. The deployment verified committed source against the tested build, checked idle state and retained the original data directory/access settings. Datasets, Settings and data-pipeline guide returned 200 on localhost and LAN; the new archive endpoint returns its expected missing-upload error without creating data. Existing dataset/tokeniser/run ID sets match the pre-restart inventory (one of each), and network access still requires no token as requested. Feature and backlog commits pushed to main. Only the unrelated existing draft and automatic interaction audit remain outside commits; no Outpost changes.

1 December, combined saved text quick win (lab-024): owner explicitly chose all
saved dataset text together. Read-only inspection of Radio Outpost found six MCP
passages, 1,888 training characters and 217 validation characters; traversing all
four training pages and one validation page matched those totals. No text was
missing from the existing reader. Original Outpost documents/library are outside
this dataset's saved scope.

Implemented on request: Show all saved text reads both complete prepared splits,
verifies Unicode page offsets/counts and terminal cursors, and preserves the
original selected split/page. Cancellation, retry, empty splits and an explained
100,000-character whole-view bound with Export fallback are covered. The new
view reuses the existing training/validation explanations and help. Root reviewed
the separate implementer's changes, checked the server's actual page/cursor
contract, and requested the help reuse before acceptance. No new server API or
owner data writes. README and data-pipeline guide updated.

Final verification: 1,446 web tests across 121 files, typecheck and browser
production build pass. Two real Chromium journeys pass (complete Unicode split
contents and return to the selected page; existing paged tokeniser flow).
Desktop 1440 dark and 390 light screenshots inspected, with no horizontal page
overflow. Documentation/guide checks: 23 pass. Backend code is unchanged from
the preceding 3,215-test server gate. Evidence logs are
/private/tmp/modellab-combined-web.log and
/private/tmp/modellab-combined-browser.log. Pre-update owner inventory remains
one dataset, one tokeniser and one run. Deployment verification follows.

RAG discussion does not expand implementation scope: lab-djc.3-.6 remain
deferred. Suggested next scoped lesson is local notes -> retrieved passages ->
exact model input -> actual answer before tuning comparisons or Notion sync.

Combined reader deployed at f9a05c129b716c0660f4ac3e3d6afe93009d8e2d,
PID51432, http://192.168.1.232:8321. The idle-checked restart kept the original
data directory and access settings. Localhost and LAN both return 200 and serve
the new reader asset. Catalogue ID sets match the pre-update inventory, and
reading every saved page still yields exactly 1,888 training / 217 validation
characters. Closed lab-024. Application changes pushed to main; this final
record changes only the ledger and Beads. No Outpost changes or data deletion.

Owner scope reduction, 1 December: drop automatic Notion synchronisation and
use manual imports. Closed lab-djc.6 as cancelled, not delivered, and removed
its implementation dependencies while retaining its history under lab-djc.
Updated the epic/import scope and lab-djc.5 to require explicit manual reimport;
versioned import and stale-versus-refreshed index teaching remain deferred.
No Notion account integration or background sync is planned. This supersedes
earlier ledger references to optional future synchronisation. No app changes.

Further owner clarification: the knowledge-base lab teaches a real business
assistant using manually imported documents and selectable models, including
their own compatible scratch models and supported local/pretrained runtimes.
Expanded lab-djc and lab-djc.2 with preparation and answering flows, same-corpus
comparisons, deep source/chunk/search/input/output inspection, deployment and
manual reproduction. Reuse existing recorder/context/embedding/microscope
components. Internal tensors are available only for supported inspectable
models; external runtimes must show their actual inspection limits. Tiny-model
failures remain visible, and RAG does not change weights. Still Beads only.
