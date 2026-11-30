# Guided Chat experiment implementation plan

> **For agentic workers:** Execute after phase 1 is independently reviewed. Use the existing chat protocol and independent review before release.

**Goal:** Let a newcomer change one generation setting and compare actual decisions, while keeping the message, saved weights, tokeniser, seed and budget fixed.

**Architecture:** An optional lesson within Chat, using the existing streamed `/api/chat` requests and reply inspection components. Two explicit fresh requests share the same frozen inputs; no hidden conversation history, changed weights or artificial responses. Keep replies and prompt data in tab memory and clear or mark them stale when the selected model changes.

**Tech stack:** Existing React, TypeScript and chat service; no new backend dependency.

**Spec:** Phase 2 of the [connected learning journey](2026-11-30-connected-learning-journey.md).

## Files and interfaces

| File | Responsibility |
| --- | --- |
| `web/src/features/chat/streamReply.ts` | Create a pending `Reply` and map the existing `chat()` stream into its updates. |
| `web/src/features/chat/useConversation.ts` | Reuse the stream mapping while keeping the ordinary conversation's message history, seed progression, retry, stop and clear behaviour. |
| `web/src/features/chat/temperatureExperiment.ts` | Build the two exact requests and decide whether two recorded first decisions support a controlled comparison. |
| `web/src/features/chat/TemperatureExperiment.tsx` and `temperatureExperiment.css` | Render the form, sequential stream lifecycle, both results and one selected walkthrough. |
| `web/src/features/chat/ChatView.tsx` | Put the optional experiment below the conversation and pass the selected saved checkpoint and existing private-model choice. |
| `web/src/features/chat/ReplyWalkthrough.tsx` | Add optional scoped focus and setup copy if needed when mounted inside the experiment. Keep revision-checked calculation and existing Chat behaviour. |
| `web/src/features/chat/{temperatureExperiment.test.ts,Chat.test.tsx}` | Cover comparison decisions and exercise both real UI entry points through the existing route and stream test setup. |
| `e2e/learning-journey.spec.ts` | Add the actual paired generation step to the existing journey that already trains an isolated model. |
| `docs/chat-and-generation.md`, `README.md`, `docs/screenshots/chat-temperature.png`, `docs/screenshots/chat-temperature-phone.png` | Explain the result and show a real comparison in both layouts. |

```ts
type ReplyChange = (reply: Reply) => Reply;

function pendingReply(request: ChatRequest): Reply;
function streamReply(request: ChatRequest, signal: AbortSignal,
  patch: (change: ReplyChange) => void): Promise<ReplyStatus>;

type PositiveTemperature = 0.5 | 1 | 1.5;
type ExperimentInput = {
  runId: string; checkpoint: number; message: string;
  temperature: PositiveTemperature; confirmed: boolean;
};
function experimentRequests(input: ExperimentInput): [ChatRequest, ChatRequest];
type ComparisonState = "verified" | "missing_evidence" | "different_conditions";
function compareFirstDecisions(requests: [ChatRequest, ChatRequest],
  replies: [Reply, Reply]): ComparisonState;

type TemperatureExperimentProps = {
  runId: string; checkpoint: number;
  consent: { scope: string; blocked: boolean; confirmed: boolean };
};
```

Use the existing `ChatRequest`, `Reply`, `ReplyStatus`, `chat()`, `decisionWindow()`
and generation events. A request passed to `pendingReply` or `streamReply` has an
explicit seed and generation budget. Reuse the existing `ApiError` for a stream
that ends without a done event. Preserve its recorded partial steps and mark it
failed. A cancelled stream returns `stopped` and keeps recorded steps when the
learner used **Stop**.

## Experiment and lifecycle

- Begin with the question “Will changing how the next piece is chosen change the
  first piece of the reply?” Show a prediction prompt before the run button.
  Explain that temperature adjusts the chances after the saved model scores each
  piece. At zero the highest scoring piece is chosen. At a positive temperature
  several pieces can have a chance. Generation reads the saved parameter values.
- Accept one message up to 160 Unicode code points, including significant spaces.
  Reject whitespace-only messages. The form starts with the draft empty and
  positive temperature 1. Show the fixed seed `0`, all candidates (`top_k: null`),
  the chosen saved checkpoint, and 24 new pieces per reply. The server can stop
  earlier at a newline. The form uses its own small budget independently of
  normal Chat controls. Changing the draft or opening the lesson sends nothing.
- On **Run both replies**, capture one immutable pair. The body always carries
  exactly one `{ role: "you", text: message }`, `run_id`, `step`, `seed: 0`,
  `top_k: null`, `max_new_tokens: 24`, `use_cache: true`, and `inspect_reply: true`.
  Include `confirm_private: true` only when the existing choice is confirmed.
  The first request uses `temperature: 0`. The second uses the selected positive
  temperature. There are no forced choices.
- Start the zero-temperature stream first. On completion or ordinary stream
  failure, start the other if the same pair is active and its signal is live.
  Each card keeps whatever events it received. An aborted or never-started arm
  has its own visible state. An error in one arm remains visible when the other
  finishes. A fresh run replaces the previous pair only on deliberate submit.
- Hold the active `AbortController` in a ref. Claim it synchronously before
  starting the first stream, so a fast double submit starts only one pair. Both
  stream arms receive that signal. Check controller identity before queued state
  updates, before starting arm two and when clearing the active ref. After a
  learner presses **Stop**, abort both arms and retain evidence already received.
  Mark the unfinished arms immediately, reject late prompt/step/done patches and
  allow a new pair without waiting for a late completion.
- Mount `TemperatureExperiment` with a key derived from `consent.scope` and
  checkpoint. Abort in layout cleanup on unmount or model/checkpoint replacement.
  A false-to-true `consent.blocked` transition aborts and clears the pair before
  paint. Hide any private results while blocked and disable submission until
  confirmation. Late events from a revoked, stopped or replaced request cannot
  appear in a new pair. Keep the ordinary conversation separate.
- Keep all drafts and results in component memory. Use the current standard
  Chat and Explore handoff for an inspected token. That handoff uses an opaque
  key for the in-memory evidence. Keep message text and token IDs out of URLs,
  storage and network requests other than the explicit local Chat and inspection
  requests that need them.

## Evidence shown to the learner

Show each reply's captured temperature, first chosen piece and ID, and expected
seed and budget from that request. Label the latter as request settings when
the server did not record them. Preserve the actual displayed reply and recorded
stop reason (`newline` or `token_limit`). Distinguish stopped or failed streams
from a completed reply with missing stop metadata. A newline as the first
output can yield an empty reply and still supplies a real decision.

Compare first decisions only after both have a recorded step with index `0`.
Check the run, checkpoint, effective seed, temperature, top-k, budget and cache
setting against each request. Require a 64-character hexadecimal revision and
an empty recorded forced-choice map in each arm. Also require equal recorded
revisions across arms, equal context-window sizes, and equal non-empty arrays returned by
`decisionWindow(reply, 0)`. A known mismatch gets **Different starting conditions**.
Missing legacy metadata gets **Comparison unavailable**. Both states retain the
individual recorded evidence. Exact matching first inputs can support a first
decision comparison even if either stream later stopped or failed. Limit what is
said about whole replies to the recorded portions.

Show `sampling_evidence.base_prob` and `sampling_evidence.prob` beside each
chosen piece. These are that piece's own chances before and after settings. If the
two pieces differ, label them separately. Check whether the first choices match
by ID. Equal choices are a valid result. If only a later token differs, explain
that the differing piece enters each reply's next input when generation continues.
After that point the probabilities can reflect both the changed choice setting
and the changed input. Display no number where legacy evidence is absent. Keep
**Explain this reply** available with a recorded step, and mount at most one
`ReplyWalkthrough`, starting at its first decision. Use that walkthrough's
existing **Calculate this token’s path** action and revision check.

## Test and review sequence

- [x] Write a paired request test that diffs both bodies and expects temperature
  to be the only changed field. Include a message with leading/trailing spaces
  and a private run. Write comparison tests for matching and different first
  tokens, mismatched revision or retained IDs, absent legacy records, and real
  first steps followed by a stopped or failed reply. Confirm that the new tests
  fail before implementation.
- [x] Implement the pure request/evidence helpers and shared `streamReply`.
  Run `cd web && pnpm exec vitest run src/features/chat/temperatureExperiment.test.ts src/features/chat/Chat.test.tsx`.
  The ordinary Chat tests must still pass, including retained partial streams,
  saved-token history, private choice, retry and checkpoint changes.
- [x] Add UI tests in `Chat.test.tsx` for keyboard submit, no request on mount or
  draft changes, one request at a time, fixed request inputs, positive-arm start
  after a partial failure, Stop before arm two, stale events after a new pair,
  late events on permission revocation, and cancellation on checkpoint change
  or unmount. Assert that private requests are blocked until confirmed and neither
  draft text nor exact token IDs enter the URL. Exercise empty reply, same first
  choice, differing first choice and legacy metadata as visible result states.
- [x] Implement and integrate the UI. Run all Chat tests and web type checking.
  Verify a normal conversation can send, use its own settings and inspect a reply
  after the experiment.
- [x] In the existing browser journey, run the experiment on its real saved
  checkpoint. Capture both requests and match all fields other than temperature.
  Compare the first captured stream events with displayed token IDs, original and
  adjusted chances and final stop reasons. Use the keyboard to open a real token
  walkthrough and verify its calculation. Include 1280 px light and 390 px dark,
  no horizontal page overflow, no outside-lab traffic, and no app errors. Both
  results may agree. Never require a different token just to pass the test.
- [x] Update the guide and README from the actual flow, capture screenshots of a
  real run, and run `pnpm --dir web test`, `pnpm --dir web typecheck`,
  `pnpm --dir web build`, the browser journey and the repository server gates.
  Independently review streamed identity, privacy and the interpretation of the
  chances before phase 3 begins. Commit explicit paths only if authorised.

## Implementation and review ledger

The paired experiment is implemented; its helper is named
`temperatureExperimentModel.ts` to avoid a case-only filename collision with
`TemperatureExperiment.tsx` on macOS. The first 45 focused checks and type checking
passed. A real built-app Chromium journey passed with both layout widths and
actual recorded decisions, then opened each reply’s reconstructed calculation.

Independent review approved the paired requests, recorded evidence comparison,
per-piece probabilities, divergence explanation, cancellation and private-consent
handling. Corrections in progress: the shared message label must not claim an
unstarted second request was sent, and keyboard Stop must focus the input if the
edited draft disables Run. Treat loss of keyboard focus as an accessibility fix.
Root review also requests concise explanation of a displayed replacement glyph
without falsely identifying it as an unknown or partial byte, and a visible reason
for this experiment’s separate 24-piece work limit. These are scoped teaching and
accessibility corrections before release.

### Completed and independently reviewed

The scoped review approved both corrections and the additional teaching notes.
Final verification: 1,099 web tests passed, type checking and production build
passed, all 27 built-app browser journeys passed, 21 final documentation checks
and three guide-catalogue checks passed. The backend was unchanged in this
frontend increment; its existing 2,441-pass/five-skip gate remains applicable.
The real journey checked exact paired bodies, captured first choices/chances,
stop reasons, both reconstructed decision paths and ordinary Chat afterwards.
No outside-lab browser traffic or page overflow at either tested width.

Evidence: `/private/tmp/modellab-guided-chat-report.md`, independent review
`/private/tmp/modellab-guided-chat-review.md`, full browser log
`/private/tmp/modellab-guided-chat-combined-browser.log`. README and guide use
actual screenshots from the measured run. Phase 3 may proceed.
