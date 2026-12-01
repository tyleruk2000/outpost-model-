# Exact Chat handoff: current source audit

Task lab-g3c.13, teaching batch. This records reuse and limitations before
implementation; it does not claim the handoff exists. Read the task brief and
final prompt-inspection contract first. No live Outpost changes or downloads.

## Retained evidence already available

- `web/src/features/chat/conversation.ts:decisionWindow` builds the input before
  the selected output token, from `reply.promptIds` and earlier actual generated
  IDs. It accounts for context rollover. `idsUpTo` instead includes the chosen
  output and is suitable for continuing afterwards, not explaining that choice.
- `ReplyGeneration` in API types records actual run/step/revision and effective
  seed, temperature, top-k, cache, limit and forced choices. `PromptContext`
  supplies window/total/dropped and script segments. `GenStep` retains selected
  piece, candidates, computation/cache counts and optional sampling evidence.
  Some older/unsupported replies lack parts of this evidence; absence is not
  permission to infer a saved revision or rebuild IDs from visible text.
- `server/modellab/chat/inspector.py:revision` hashes the actual adapter file
  version together with frozen tokeniser JSON. The microscope reader deliberately
  shares this identity convention. `generation_record` uses the actual loaded
  adapter step, not simply the requested catalogue choice.
- The old Chat calculation checks revision through `_verified_input` and then
  uses its own cached adapter trace. New microscope reads must use the exact
  protected prompt provider and expected revision on each request. A one-time
  successful `/api/chat/check-point` is not a lifetime guarantee for later reads.

## Navigation and lifetime gaps to implement deliberately

- `ChatPointLink.tsx` places a random opaque key in an Explore URL and stores
  the point in `features/explore/chatPoint.ts`. That module holds only the last
  point and has no time-based expiry. It records input and source but not the
  selected generation event/settings. Preserve old Explore behaviour or migrate
  it explicitly with tests; do not describe it as the new complete contract.
- `useConversation.ts` stores turns in mounted component state. Navigating away
  unmounts it and aborts any stream; returning normally starts empty. Meeting
  this task's Back requirement needs an explicit bounded, transient handoff
  return receipt or equivalent deliberate session ownership. Do not put turns,
  IDs or consent in browser history or local storage. No auto-resuming a stream.
- `ChatView.tsx` separately owns sampling settings, selected token and display
  state. The handoff return must restore the relevant reply and selected piece,
  and useful keyboard focus. Start again, checkpoint/model change, consent
  withdrawal, reset/logout and expiry must revoke retained private state.
- `ChatScreen.tsx` ordinarily selects a current available generator and save.
  A historical return whose save disappeared must not substitute the newest
  model and call it the source of that reply. Keep historical recorded choice
  evidence readable, with reconstruction and further generation disabled or
  explicitly separated when the original source cannot be reopened.
- Task11A now adds exact per-history-entry microscope identities and playback
  readiness. Integrate with its final interfaces rather than installing another
  run/step-only cache. The recorded origin remains immutable when a user chooses
  a different comparison save or deliberately changes the primary observation.

## Next implementation contract

Before editing shared shell/prompt/selection, define the immutable handoff shape,
maximum retained text/IDs/turns/bytes, expiry, single-tab return ownership and
revocation interfaces. Reuse the actual selected `GenStep`; do not generate a
new draw to fill missing evidence. A request supplied with IDs must also carry
the verified source tokeniser digest; that digest can come from the checked
manifest when it matches the recorded source revision. Do not silently retokenise.

Keep the recorded choice banner outside the optional reconstructed-view loading
and failure branch. The opening action is explicit, but no view may implicitly
train or generate. Prompt inspection requires an explicit calculation using
those retained IDs. Compatible B comparisons are labelled new counterfactuals.

Use the task brief's real private streamed proof matrix: first/later/newline/
rolling/BPE decisions, exact native reconstruction, greedy and seeded sampling,
missing/replaced source before/during read, missing in-memory key, consent and
late work, Back and keyboard at1440/390in both themes. Keep original recorded
values unchanged when reconstruction fails. Root owns the terminal guide,
README/screenshots, review and release; all actual tests use disposable data.
