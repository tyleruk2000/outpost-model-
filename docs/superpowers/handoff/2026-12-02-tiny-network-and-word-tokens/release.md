# Tiny first-use corrections and whole-word tokens

The owner's real sequence was Initialise → Begin with starting weights → Run
one update and capture. The old interface hid the connection graph and lesson
selector for checkpoints, then required another action to read a capture. This
release corrects that sequence rather than asking the learner to know the UI.

## Behaviour

- Starting weights and every weights-only checkpoint open in Learn. The saved
  feed-forward projection dimensions produce the visible connection graph without
  a training update. Selected coefficient tables use actual saved weights; no
  input values or activations are invented. All twenty lesson explanations remain
  accessible, and missing historical calculations are explained.
- Capturing an update opens only the matching completed receipt, under the same
  revision/privacy checks. Continue still saves checkpoints without recordings.
  View network connections opens the captured feed-forward lesson directly.
- Graph keyboard navigation uses one Tab stop and arrow keys between features.
  Checkpoint inspection opens weights, and a checkpoint diagram cannot pin an
  unrelated parameter. Narrow layouts contain long model names and tables.
- Whole-word is a real saved tokeniser and new Tiny recipe choice. Character and
  Whole-word use the same authored source, with punctuation/whitespace preserved
  as separate pieces and unknown pieces represented explicitly. Existing runs
  keep their original vocabulary. Details: [server handoff](server-report.md).
- Learning path gives a new learner a direct Tiny starting point. Compare runs
  distinguishes the ordinary evaluation setup from other recorded measurements,
  and no longer treats a training/validation gap as proof of memorisation.

## Review and evidence

Independent backend/UI reviews covered splitting, original spans, bounded
fitting, saved identity/loading, Tiny request idempotency and access checks.
Independent graph review found keyboard traversal, a wrong Inspect destination,
an unrelated pin and checkpoint copy that implied learning required a capture.
Those findings have regression checks and fixes. The real browser caught narrow
overflow; the corrected starting, captured and completed checkpoint flows pass.

- Web: 1,600 tests passed, TypeScript and production build passed.
- Browser: Follow, public/private microscope and both Tiny recipes passed (five
  journeys). The extended whole-word journey also opened its saved tokeniser,
  verified `the spacecraft` as three tokens with one unknown, and passed.
- Actual Tiny word training/capture/reload and unchanged character evidence are
  covered by focused server tests; native consumers had 147 integration passes.
- README screenshots use disposable examples. The starting graph was visually
  checked, including the screenshot header overlay correction.
- Full server run with local fixture connections enabled: 3,426 passed,
  17 skipped, one documentation check failed because the new screenshot was
  created before its README reference during the run. After that reference was
  added, all 23 server documentation/Guides tests and all three web catalogue
  tests passed. No backend integration failure remained. The earlier restricted
  run could not open local fixture sockets and was not used as release evidence.
- Deployment: code commit `1405cecf168f2f102cde07301f2691754240fd17` is installed
  from a frozen source snapshot at `http://192.168.1.232:8321` (PID 64581).
  Fresh backup and post-restart verification confirmed all 316 pre-existing data
  files were unchanged. A read-only live browser check verified the Whole-word
  choice and comparison, opened an existing public step-zero checkpoint, and
  confirmed Learn, the graph and Lesson 10 without running training. The coding
  runner is healthy; its separate private execution key was refreshed only in
  the existing private local file. Viewing remains access-token-free. Live
  Outpost was not changed. This final record is documentation only and does not
  require another restart.

The separate [first-use browser audit](../2026-12-02-first-use-all-pages-review.md)
covers every routed screen family and records what was actually exercised and
what was not. Its remaining work is tracked in `lab-sf8.1`, `lab-sf8.12`,
`lab-tre` and the existing knowledge/guide tickets; this release does not claim
those broader teaching improvements are complete.
