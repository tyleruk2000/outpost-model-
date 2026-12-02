# Connected teaching execution ledger

Baseline: main `38629b0`; live release `c262c47` remains running unchanged.

2 December 2026: owner approved the concrete four-part design, then explicitly requested parallel work and coding laboratory in parallel. Branches permitted, integrate tested work back to main. Root coordinates shared checkout; agents own disjoint modules. Do not change branches underneath another agent.

- Root: Follow one example and Chat; plan `../plans/2026-12-02-follow-one-example.md`.
- `/root/tiny_laboratory` (astra/high): durable native Tiny laboratory.
- `/root/deeper_rag` (sol/high): MiniLM, comparisons and deeper retrieval visuals.
- `/root/coding_laboratory` (astra/high): real editor/debugger and execution isolation design then implementation.

Ruling: existing main authorisation persists; parallel agents do not each switch the shared checkout. Root owns shared route/navigation, docs catalogue, glossary, README and final commits. No deployment or data mutation until integration is reviewed and checked.

Ruling: user explicitly confirmed real editable Python/run/breakpoints/tensor inspection using existing libraries; coding lab is additional scope. Preserve MIT if compatible dependencies suffice. Arbitrary code must not run on the unprotected LAN app host; design an explicit isolated execution boundary.

All new product tasks are currently unreviewed. Full release gates will run once focused tests pass. Existing release tests are baseline evidence, not verification of this batch.

## Implementation and independent review checkpoint

- Follow one example is implemented across eighteen stages with existing readouts,
  actual captured Q/K/V and feed-forward arithmetic, chosen-window support and
  temporary shared lesson context. A real browser run passed captured attention,
  AdamW, inference, keyboard clearing and 390 px overflow checks. Review identified
  partial-row inference, consent/admission races, missing probe controls and terminal
  capture offers. Root has fixed these and added focused regressions; final integrated
  browser and review verification remain pending.
- Tiny is implemented with durable native checkpoints and captured operations.
  Independent review reproduced orphaned admission and unreadable earlier evidence
  after an uncertain update. The reviewer is implementing fixes and restart tests.
- Deeper RAG is implemented and independently reviewed. Scoring identities now appear
  in the comparison. Real pinned MiniLM tests verified 384-dimensional vectors and
  all three retrieval methods. Final browser integration remains pending.
- Coding lab is implemented using CodeMirror and pdb in a bounded offline container.
  Real desktop/mobile browser checks passed. Independent security review identified
  inherited Docker proxy configuration, uncertain container cleanup, file import
  races and numerical/wire bounds. Reviewer is fixing these with regressions.
- Chat implementation now belongs to `/root/rag_review_chat`; focused backend and
  frontend tests pass. Original reply, exact-ID exploration, portable receipts and
  opt-in process CPU/RSS readings are implemented. Real browser integration and
  independent final review are pending.

All work remains uncommitted in the shared main checkout. The earlier live release
is unchanged. Do not describe this batch as released until reviews, repository
checks, explicit commits and the preservation-aware deployment are complete.


## Integrated implementation and visual refinement

The five authorised features are implemented. Independent reviews and fixes are
recorded in the Tiny/Follow, Coding, final Coding, Chat, Tiny visuals, Follow/Chat
visuals and core visuals review reports in this folder. The later reports supersede
the pending-review wording above. No source or live Outpost code changed.

The owner requested diagrams, heatmaps and tables across the existing teaching
screens. Tiny now connects its actual one-block topology to weights, differences,
gradients, attention, activations and predictions. Follow connects token evidence,
configured architecture, actual arithmetic and numerical tables. Chat graphs its
retained server-process memory samples. Dataset splits, tokeniser methods, training
roles and run evaluations now have compact diagrams or linked tables. A source
inventory covers all twenty navigation destinations; it is not a claim that every
route has been redesigned or that human comprehension has been established.

Remaining per-route work is specified in `2026-12-02-visual-audit-report.md` and
appended to lab-sf8.1, lab-sf8.2, lab-sf8.4 and lab-tu7. The broader teaching parent
stays open/deferred. Coding cleanup after forced helper termination is lab-218.

Verification so far:

- Full server gate: 3395 passed, 14 skipped; two documentation registration checks
  failed and were corrected. A subsequent docs/guide/Coding run passed 35, including
  12 real isolated Docker cases. After final Tiny vocabulary and guide updates,
  docs/guide/Follow/Tiny passed 39. No numerical server failure remained.
- Final web suite: 1512 passed in 133 files; TypeScript passed.
- Coding standalone browser: four real edited-code/breakpoint/tensor flows across
  1440/390 and both themes passed. It uses the separate authenticated local runner.
- Follow/Tiny normal browser entry: both passed with real CPU learning, replay,
  read-only Follow inference and saved-run reopening. Every Follow stage and all
  five Tiny evidence views fit at 390 px in both themes. This exposed a shared
  exact-number legend overflow; wrapping preserves the precise endpoints and
  accessible description. Independent review approved that final layout fix.
- Full integrated browser suite is being rerun after the shared visual changes;
  final totals and deployment evidence follow below.

Screenshots use authored disposable examples. Owner data has not been used for
training or changed by these tests. Release commit/push/deployment remain pending
until the final normal-entry checks finish.


## Release verification

The final full browser suite passed **67 tests**, with three deliberate skips
(two optional Spark-environment flows and one optional staged Outpost corpus).
It exercised real MiniLM and native learning, both themes, desktop and narrow
layouts, private source consent and saved-model identity. The standalone Coding
runner checks remain separate because arbitrary code never executes on the main
LAN server. Final Follow screenshots hide only the sticky page-header overlay
in the exported image; charts and values come from the real captured fixture.

The seven completed batch tickets are closed: lab-sf8.9, lab-sf8.10,
lab-djc.2.1, lab-qp8, lab-3cn, lab-uiq and lab-sf8.11. Parent teaching and larger
integration tickets stay unfinished. GPU inference metrics were not invented:
the implemented native Chat reader runs on CPU and reports process scope.

Release procedure after this source snapshot: explicit-path commit on authorised
main, push and verify origin, verify a full copy and SHA-256 inventory of the
owner data, then use the reviewed built-snapshot launcher. It checks idle work,
known process ownership, exact committed sources and preserves the existing data
folder and token-off network preference; startup failure restores the old app.
The committed revision, running PID and previous launch receipt live in the
private `/private/tmp/modellab-owner-app/` operator records. No user content or
local authentication keys belong in the repository.
