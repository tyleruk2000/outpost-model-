# Tiny network visibility and whole-word tokens

The owner explicitly asked to see the network immediately after opening starting
weights, without training or hunting for Lesson 10, and approved a real whole-word
option for new Tiny models. This implements those requests within the approved
learning-first design. Existing models and data remain unchanged.

- [x] Reuse the feed-forward connection diagram with dimensions from saved
  projection tensors when no activations exist. Explain dots, connections,
  weights versus temporary values, and show selected saved coefficients.
  Render it immediately for starting weights and checkpoint-only evidence.
  Add a direct action to the captured feed-forward lesson.
- [x] Implement a saved whole-word tokeniser, training-only fitting, explicit
  unknown pieces, exact known-text round trips, inspection and model loading.
  Add a backwards-compatible Tiny recipe choice; retain vocabulary limits.
- [x] Add UI choices and an honest same-text comparison. Keep punctuation and
  whitespace explicit and explain unseen words. Existing runs keep their IDs.
- [x] Verify checkpoint-only/initial/captured entry by keyboard and real browser;
  test actual word-model initialisation, capture and reload. Run repository
  gates and independent review; update docs, Beads and the idle local deployment.

Use existing React/SVG readers and Python tokeniser interfaces. Do not simulate
activations for a weights-only save. Whole-word segmentation is a teaching option,
not a claim that all production models use words or that unknown text is lossless.
Source and capture privacy checks remain in force. No Outpost changes.

The owner expanded the review to every page during this batch. Results and
remaining acceptance checks are in
`docs/superpowers/handoff/2026-12-02-first-use-all-pages-review.md` and linked
Beads. Current implementation, independent review, verification and deployment
are recorded in `docs/superpowers/handoff/2026-12-02-tiny-network-and-word-tokens/release.md`.
