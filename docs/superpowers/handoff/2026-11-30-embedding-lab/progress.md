# Embedding corpus progress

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
