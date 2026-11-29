### Task 29: Context, made visible (done before Task 28)

**Files:** Modify `server/modellab/chat/routes.py` (the `prompt` event), `web/src/features/chat/*`; create `web/src/features/chat/ContextBar.tsx`, `context.ts`, `docs/concepts/context.md`; explain topic `context`; tests.

**Interfaces — produces:**
- The chat stream's `prompt` event gains `"segments": [{"kind": "you" | "model" | "cue", "turn": int, "tokens": int, "start": int}]` (token offsets into the prompt ids it already carries), `"window": int` (the model's context length), `"total": int`, and `"dropped": int` (how many tokens at the front the model will not see on its first step: `max(0, total − window)`, and note that generation slides further as it writes).
- `context.ts` (pure): `layout(segments, window, total) -> {visible: Segment[], dropped: Segment[], fill: number}` splitting a segment that straddles the cut.
- `ContextBar`: a bar the length of the window with the visible segments drawn to scale and labelled (turn number and who), the dropped part shown struck through to its left with its token count, the percentage full, and a readout per segment on hover and focus; below it one sentence in plain words ("The model can see 128 tokens. This conversation is 171, so the first 43, all of your first message, are no longer visible to it."). It sits beside the existing "exact text sent to the model" toggle, and updates as the reply streams (each generated token adds to the last segment and can push more off the front).
- `docs/concepts/context.md` and the `context` explain topic as the spec's section P describes, each claim checked against the code (`model/sampling.py` for the sliding window; `chat/routes.py` for what is re-sent).

- [ ] **Step 1: Failing tests:** the `prompt` event's segments tile the prompt exactly (their token counts sum to `total`) and `dropped` is right at, below and above the window; `layout` splits a straddling segment and reports fill; the bar shows the dropped count and the sentence names what was lost; a short conversation shows nothing dropped; the bar grows with streamed tokens; states.
- [ ] **Step 2:** Run, fail, implement, pass; web tests, typecheck, build; browser check with a conversation long enough to overflow a Tiny model's context. Commit.

