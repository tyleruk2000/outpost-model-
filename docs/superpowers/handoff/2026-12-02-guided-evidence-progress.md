# Guided evidence execution ledger

Baseline main/live7707fb6. Owner approved1/2/3 and supplied Tiny screenshots as
active teaching correction. Detailed design and implementation plan are recorded.
Read-only audits completed by connected_visuals, tiny_visuals and coding_review.
Owner is testing the previous live snapshot; it remains unchanged while the current batch is verified.

Ruling: reuse existing reviewed readers and receipts, add connected explanation,
not a parallel model implementation. Existing owner acceptance covers the three
short feature designs; concrete internal choices are coordinator decisions. Tiny
teaching repairs are part of the connected microscope outcome. The optional
continued-training branch of the changed-note lesson remains deferred; this lesson
holds model weights fixed to explain RAG clearly.

Root owns Tiny and shared integration. Fresh implementers own reply playback,
normal microscope and changed-note Knowledge. Independent review required before
release. All numerical tests use disposable data. No Outpost changes.


## Implementation and independent review

Reply playback is implemented by sol/high, normal microscope and changed-note
experiment by separate astra/high agents, and Tiny teaching by the coordinator.
The second-agent reviews found and corrected native-only claims for unknown
receipts, a privacy refusal boundary, unbounded hidden input-table rendering,
a retained-count rerender problem, missing historical-data labels and selected-row
arithmetic. Post-download tensor expiry was corrected and independently reviewed.

Tiny now follows one selected real text position through six learning stages,
provides labelled attention connections and percentage/mask tables, reconstructs
weighted sums and projections from pre-update operands, and exposes an actual
feed-forward connection diagram. Continue counts explain remaining updates and
announce adjustments. Fresh captures decode their source excerpt using the saved
tokeniser; older captures do not fabricate decoded text. Exact source revisions
and missing data are shown.

Initial focused checks: Tiny 17 web tests and 12 server tests; normal microscope
149 tests; Chat/Explore 314 tests. Full web reached 1543 passing tests before the
last small review corrections. Full server and integrated browser gates are in
progress. A sandboxed initial server attempt could not bind temporary local
listeners; the authorised local-worker run is the applicable full result.

No owner datasets, models, live application or Outpost service were changed by
these checks. All training and RAG test operations use disposable datasets.

## Final verification

- Full web suite: 1,550 tests passed; TypeScript and production build passed.
- Full server suite: 3,402 passed, 15 skipped, one documentation screenshot-size
  failure. Reduced the actual feed-forward screenshot to 720 pixels wide (560,767
  bytes), visually checked it, then all 21 documentation tests passed. No server
  product code changed after that full run. The earlier full run's missing receipt
  field was caused by editing an imported module during that run; the stable-tree
  full run passed the native receipt test.
- Browser suite: 64 passed, four skipped, four failed initially. Two failures were
  locator updates, one was a changed keyboard-selection assertion, and one revealed
  a real prompt-transfer regression. Targeted reruns also found and fixed the normal
  saved-step dropdown. All affected journeys subsequently passed: Tiny, recorded
  reply playback, changed-note, model prompt and both saved-playback cases. Across
  the full run and corrections, 68 scenarios passed and four optional scenarios
  remained skipped. This is combined evidence, not a claimed single green full run.
- Skips: optional Spark and MiniLM environments and staged Outpost. The changed-note
  native model experiment was exercised end to end; live Ollama generation was not
  newly exercised in this batch.
- Normal microscope and reply changes received reciprocal independent review.
  The coordinator reviewed changed-note implementation and integration. All review
  findings were resolved before release preparation.

## New owner steering after implementation

The owner supplied a separate comprehensive learning-first redesign: Learn,
Explore and Inspect, preserving one example and all existing inspection. They
also selected Run and Debug in the main app, with Python executing on the Mac.
These are being audited and designed separately; neither is claimed implemented
by this guided-evidence release. The new visual teaching requirement applies
across every page, not only Tiny and not merely a sequence of tasks. Its durable
acceptance rules are in CONTRIBUTING.md. Every visual must explain its object,
source data, representation, operation, purpose, interpretation, important
observations and limitations, connected to selected real values.

Proposed designs have received independent review with no outstanding blockers:
`2026-12-02-learning-first-design.md` (Bead `lab-sf8.12`) and
`2026-12-02-main-page-coding-runner-design.md` (Bead `lab-51z`, dependent on
runner ownership recovery `lab-218`). The owner selected main-page browser
controls with execution on the Mac; confirmation of the concrete implementation
designs is pending. Whole-app visual audit `lab-sf8.1` remains open in scope.
Do not confuse the recorded requirements with a completed redesign.
