# Connected learning journey implementation plan

> **For agentic workers:** Use subagent-driven-development for the assigned independent work; execute and verify each increment before proceeding to the next learning stage.

**Goal:** Teach a newcomer enough to follow real text preparation, tokenisation, training, generation, retrieval, comparison and tuning, with reproducible experiments and a route to standard tools outside Model lab.

**Architecture:** Extend the existing real APIs and measured visualisations. Use small explicit experiments with visible inputs, operations, reasons and results. Keep basic definitions beside controls and link to deeper guides. Never substitute invented outputs for model or training evidence.

**Tech stack:** Existing React/TypeScript app and Python/PyTorch service; reuse the repository's supported model and storage infrastructure. No new framework.

**Scope authority:** Owner's 30 November instruction to implement recommendations 1, 2, 3, 4, 5 in order, with updated README/screenshots and explanations from zero assumed knowledge. Earlier instructions permit routine implementation decisions and require live Outpost to remain unchanged. The embedding design and later-lab plan are inputs, not evidence of completed work.

## Constraints

- Work on authorised main; preserve unrelated staged Beads and the untracked Outpost design.
- Real calculations and training. Clearly distinguish illustrative arithmetic, recorded measurements and reconstructed results.
- Explicit user actions initiate network transfers. Do not change live or sibling Outpost.
- Use short labelled visual steps, keyboard access, desktop-first layout, 390px fallback and both themes. Deeper teaching remains available.
- New technical terms need glossary entries; concepts link to real lab controls and standard-tools guides.
- Isolated temporary data for tests; preserve the owner's datasets, tokenisers and models.
- Ask only for genuinely missing choices or authorisations; complete independent work first.

## Ordered deliverables

- [x] 1. Tokeniser lesson: follow a small editable corpus through real fitting, counts and rules, vocabulary, encoding and decoding; compare spelling changes and Character/BPE on matching source text. Explain building versus using a tokeniser. Acceptance: the learner can account for a selected output piece and predict how changing the text or fitting data changes the result.
- [x] Foundation alongside 1: explain parameters directly in Train's estimate, distinguish learned numbers from chosen settings, show labelled arithmetic, and link to a deeper parameter lesson and actual neuron calculations.
- [x] 2. Guided Chat experiments: connect the chosen tokeniser and checkpoint to retained input, candidate scores, sampling and repeat; let the learner predict, change one setting and compare actual outputs. Reuse the revision-checked explorer rather than duplicating it.
- [x] 3. Connected training experiment: fix the corpus/tokeniser, inspect initial and later saved weights, compare measured training/validation loss and samples. Explain what changed, what stayed fixed and what the evidence cannot show.
- [ ] 4. Embedding then knowledge-base lab: implement the existing detailed embedding design in reviewed increments, then connect chunking/search/context/citations to measured retrieval and answer evaluation in isolated Outpost-compatible fixtures.
- [ ] 5. Comparison then tuning: fixed questions and evidence across compatible local models, followed by real supported fine-tuning/export and matched base-versus-tuned evaluation. Hardware, model licences/downloads and irreversible live adoption remain explicit boundaries.

## Verification and review

For each deliverable: write down its concrete architecture/files and acceptance checks; implement meaningful tests; review independently; run affected tests and repository gates; inspect real browser interaction and readability. Refresh README and screenshots when their flow changes. Keep tickets and this ledger accurate about completed and remaining work. A working page alone is not acceptance: its experiment must make the causal connection understandable.

## Status

Implementation is in progress on authorised main, based on `8a0fc2a`.

- Parameter foundation is implemented and independently reviewed: a visible definition beside the estimate, a worked arithmetic diagram, distinctions from settings and links to actual saved-weight calculations. Focused checks: 55 web tests, 23 documentation checks and keyboard/browser checks at 1280 and 390 px. Integrated foundation gates passed as recorded below; awaiting the phase 1 source-origin interface before release.
- Phase 1's real tokeniser backend has independent approval: 57 tests plus a separate 450-case Unicode/count/ancestry oracle and request-bound checks. The normal BPE trainer reports its actual rounds through an optional observer; the lesson does not save catalogue entries. Its interface and browser acceptance are still in progress.
- Phase 2 architecture uses two fresh real Chat requests, immutable common inputs and a recorded checkpoint/context equality check. Implementation follows phase 1's interface review.
- Phase 3 is undergoing inspection of the actual initial checkpoint, metrics and comparison contracts.
- Phases 4 and 5 have a detailed implementation plan in `2026-11-30-connected-later-labs.md`; that file is a plan, not completion evidence. Local artifact inventory found the previously approved Qwen3 Ollama model, but pretrained training/export prerequisites still require verification.

The existing local/LAN service remains on the last reviewed release. No owner datasets or live Outpost have been changed by this batch. Beads: `lab-tre` tracks the programme; `.1`, `.2`, `.3` track its first stages; existing later-lab tickets remain open.

### Phase 1 independent interface review

The default keyboard/browser journey passed with real counts and decoding, but
review identified two valid edited-input cases: a 120-character repeated-letter
corpus learns a 64-character token that needs wrapping at 390 px; literal U+FFFD
characters need explicit validity evidence rather than the shared strip’s default
partial-byte label. Both are assigned to the original implementer, with scoped
review after the fix. No dependent phase starts while these findings remain open.

Root’s documentation review fixes distinguish ephemeral ordered rules from saved
catalogue files, make changed rules a possible rather than guaranteed result of
edited practice data, and remove invented comma separators from the corpus diagram.

### Reviewed foundation checkpoint

Both scoped interface findings are fixed and independently approved. Verification
of the foundation: 2,422 server tests passed (five skips), 1,065 web tests passed,
type checking and production build passed; all 25 real browser journeys passed.
Twelve new lesson/guide route-size checks reported no browser errors or page
overflow, with rendered guide diagrams required. Logs are in
`/private/tmp/modellab-connected-phase1-*`; browser evidence is
`/private/tmp/modellab-model-assets-browser-hcwysiwm`; guide checks are in
`/private/tmp/modellab-desktop-connected-guides-final-dSC0z2`.
An initial restricted server run could not open loopback test servers; the complete
successful rerun used the existing authorised temporary-server test path.

The owner has since expanded phase 1: the key unresolved teaching need is the
relationship between a token and the underlying document/data. Therefore phase 1
remains in progress, with `2026-11-30-tokeniser-visual-origin.md` and
`2026-11-30-tokeniser-source-origin.md` covering exact source highlights, recorded
fitting graphs, token ancestry and the saved dataset connection. The earlier
working lesson is a reviewed foundation, not completion of this stronger request.
Phases 2–5 remain in order after this work. No live rollout yet.

### Expanded phase 1 complete; phase 2 started

The recorded lesson and saved-source inspector are independently reviewed, with
exact source spans, real fitting charts, selectable ancestry and revision-matched
new text. The final gate passed 1,077 web tests, type checking/build and 21 docs
checks; 27 full browser journeys passed, followed by two affected journeys after
the final review fixes. The unchanged backend passed 2,441 tests, five skips.
README/screenshots and the source relationship guide are updated. Details and
privacy boundary are in the two tokeniser plans. Phase 2 is now in progress under
`2026-11-30-guided-chat-experiment.md`; phases 3–5 remain outstanding.

Release: phase 1 committed as `cc57011` and deployed as a frozen snapshot on the
Mac. Live local HTTP returned 200; signed-in LAN verification opened existing
tokeniser `19bd5592ed1e`, ran the stateless practice lesson, found three graphs and
reported no horizontal overflow or browser errors. Existing saved data and live
Outpost were untouched. The check initially tested sign-in before its asynchronous
access screen appeared; waiting for the screen corrected the smoke script, with
no product change. `lab-tre.1` is closed and `lab-tre.2` is in progress.

### Phase 2 complete; phase 3 started

Guided Chat is independently reviewed, with 1,099 web tests, type checking/build,
all 27 browser journeys and 21 documentation checks passing. It captures two
actual requests with only temperature changed and verifies recorded initial
conditions before comparing. Screenshots, guide and README are updated.
`2026-11-30-guided-chat-experiment.md` records the scoped corrections and evidence.
Phase 3 backend admission and actual step-0/12/24 checkpoint work has started;
comparison, UI and real training journey follow. Phases 4 and 5 remain pending.

Follow-up `lab-jz6` records immutable fitting-input identity for future saved
tokenisers. The released source UI remains explicit about current-source evidence;
that follow-up is scheduled after this connected programme.

Release: phase 2 committed as `465213e` and deployed as a frozen snapshot on the
Mac. Signed-in LAN verification opened the experiment, found its input and start
control, confirmed opening it sent no Chat generation request, and reported no
page overflow or browser errors. User data and live Outpost remain unchanged.

### Phase 3 comparison backend reviewed

The actual initial checkpoint and matched-checkpoint comparison are implemented
and independently approved. Task 1 passed 357 targeted regressions; Task 2 passed
192, including 41 comparison cases. The comparison verifies both saved revisions,
uses identical retained IDs and reports real probabilities and weight changes.
The visual Train/Run lesson and full browser journey are in progress. Training
guide diagrams and definitions now distinguish fixed token IDs from changing
weights, saved initial models from reconstructions, and matched loss from accuracy.

### Phase 3 complete; phase 4 next

The visual training experiment is independently reviewed after one correction
round. It starts one real CPU run with actual saved states at 0/12/24 and
compares identical retained IDs, full-distribution odds, a measured weight,
matched losses and recorded samples. The final gate passed 2,498 server tests
(five skips), 1,117 web tests, type checking/build, 21 docs checks and all 29
browser journeys. An additional guide check rendered all new diagrams at
desktop/390 px in both themes and opened the actual source. Screenshots and
README are updated. The phase plan records recovery and long-BPE corrections.

Phase 4A preparation has a concrete immutable-corpus brief and an independently
reviewed pinned Outpost selection. It reads only ten eligible documentation
blobs and the original MIT notice; actual chunk/negative eligibility is still
to be measured. No live or sibling Outpost changes are authorised. Embedding
training, RAG, comparison and tuning remain unfinished.

Release: phase 3 committed as `dde4bf0` and deployed as its frozen snapshot.
Signed-in LAN verification opened saved tokeniser `19bd5592ed1e`, followed its
training-lesson link, verified both saved inputs selected and Start available,
and confirmed opening sent no training admission. No overflow or browser errors.
`lab-tre.3` is closed. Phase 4A corpus implementation now begins; later neural
encoder, RAG, comparison and tuning steps remain open.

Phase 4A backend checkpoint: `e78c120` contains reviewed immutable corpus
preparation, exact source ranges, question grades and bounded local/pinned
imports. Frozen full checks passed (2,545 server, five skips; 1,117 web, typecheck
and build). Prepare UI is in progress; Phase 4A is not complete or live yet.
The isolated Phase 4B arithmetic task runs in parallel against that reviewed
contract; application integration waits for the corpus UI milestone.

Phase 4A preparation is independently reviewed and has passed final UI/browser
gates: 1,129 web tests, typecheck, build, 32 browser journeys, 23 docs checks
and the extra diagram/source check. Scratch arithmetic has passed its first
review correction; its application integration remains next. Phase 4 and 5
overall remain unfinished.

### Phase 4B released; additional teaching and optional tools

Scratch encoder training, inspection, replay and saved-rank comparison are
reviewed and live at `8cd5912`. Full checks passed 2,612 server tests (five
skips), 1,159 web tests, typecheck/build and 35 browser journeys. README and
actual screenshots are updated. The LAN check opened the encoder form, empty
inspector and all eight guide diagrams without creating a corpus/run, overflow
or browser errors. The owner's dataset/tokeniser/run inventory is unchanged.

The standalone actual MiniLM reader is reviewed at `5a21207`, with 47 offline
checks using pinned weights. It does not yet complete adaptation or its UI.
Phases 4C–F and 5 remain pending in the connected-later-labs plan.

The owner additionally authorised complete manual instructions and visual
explanations across every playground. [The four-batch plan](2026-11-30-playground-reproduction.md)
tracks `lab-tu7`; its shared saved-file instructions are being implemented.
[Optional Spark processing](2026-11-30-optional-spark-processing.md) and the
[open-source data-tools design](../specs/2026-11-30-optional-data-tools-design.md)
track `lab-4gh.4`–`.7`: Spark, Delta Lake, local MLflow and a hosted-platform
explanation. These additions remain optional and preserve the existing flow.
They do not replace the outstanding connected programme. No Outpost changes.
