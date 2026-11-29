# Task 29 report: Context, made visible

**Status:** DONE

Commits (branch `claude/friendly-edison-ja2seg`):
- `896df1b` Chat's prompt event says what the model reads: its parts, the window and what is dropped
- `4f08b13` Chat: the context made visible, with a guide to what context is

## What I implemented

### Server (`896df1b`)
- `server/modellab/chat/routes.py`
  - `Segment` (TypedDict `{kind, turn, tokens, start}`). Kinds are `you`, `model`, `cue` and `system`. `system` is used only by the `/v1` route's system lines. `turn` is the index among the messages sent; the cue's is one past the last message, and a system line's is its index among the system texts.
  - `chat_prompt_ids` now also returns the segments. It records one segment per line, as it encodes each line, then the cue `Model:`. It is marked as the new excerpt `chat_context`.
  - `prepare_chat` returns `(adapter, prompt, ids, segments)`. Each system line is encoded on its own (the docstring already said this gives the same ids as encoding them together), so they become segments, and the conversation's segments are shifted after them.
  - `context(segments, window)` returns `{segments, window, total, dropped}` with `dropped = max(0, total − window)`. Its docstring says this is for the first token of the reply, and that each written token slides the window further.
  - The `prompt` event is now `{prompt, ids, segments, window, total, dropped}`, with `window = describe()["block_size"]`.
- `server/modellab/openai/routes.py`: unpacks the four values. `usage.prompt_tokens` is now `total − dropped` from the same `context` rule. The number is unchanged (it was `min(len(ids), block_size)`); it now comes from one shared definition.
- `server/modellab/source/excerpts.py`: added the `chat_context` title (one line). `web/src/api/types.ts` `ExcerptName` gets the matching name.
- Chat with parts switched off: `/api/chat` has no ablation field (only `/api/generate` does), so it was not touched.

### Web (`4f08b13`)
- `features/chat/context.ts` (pure):
  - `layout(segments, window, total)` returns `{visible, dropped, fill}` and splits the segment that straddles the cut.
  - `withWritten` adds the written tokens to the last segment.
  - `contextOf(reply)` gives the context as it stands now: the prompt plus the steps so far.
  - `partNames` maps the server's message index to the on-screen turn through the new `conversation.ts` `sentTurns`. `messagesBefore` now uses `sentTurns`, so the two always agree.
  - `contextSentence` builds the plain sentence, e.g. "The model can see 64 tokens. This conversation is 190, so the first 126, all of turns 1 to 5 and the first of the 27 tokens of reply 3, are no longer visible to it. It cannot know they were ever said."
- `ContextBar.tsx`:
  - A bar the length of the window. The visible parts are drawn to scale and labelled with turn and who ("6 Model"). The window is outlined, its right edge thicker as the limit, with "the window's start" and "limit: N" marked.
  - The dropped parts sit to the left, greyed with a dotted top and struck through, with "N dropped". They are drawn at most half the window's length; when more than that is dropped the label adds "(drawn shorter)".
  - Shows the caption with the figures and percentage full, the sentence, and a table of every part with its tokens and what the model sees (the text alternative).
  - A readout line, which keeps its height, follows hover and focus. Keyboard: one Tab stop, arrows/Home/End move between parts, and each part has its full description as screen-reader text.
  - It grows live as the reply streams.
  - Not colour-only: labels, a dashed top for the cue, dotted top and strike for dropped parts, and the table.
- `ContextTokens.tsx`: "Show the tokens the model read" opens two `TokenStrip`s, dropped and in the window. They show the prompt ids plus the reply's tokens (marked generated). The id texts come from `GET /api/runs/{id}/vocab` through a new `chatVocabQuery` (key `["chat","vocab",…]`), with loading and error states.
- `ContinuationNotice.tsx`: a new "What the model reads: its context" panel sits above the existing toggle row, and the tokens toggle sits beside the "exact text" toggle. It has these states:
  - empty: nothing sent yet;
  - loading: waiting for the first event;
  - error: failed before the first event;
  - older server: the prompt has no parts.

  There is a new details panel, "What context is, and what is in it", that holds the `context` explain topic. `ChatView` now passes the shown turn index.
- `queries.ts` and `useConversation.ts`: `Reply.context` is filled from the prompt event. It is null when the server is older.
- Teaching: explain topic `context` in `content/explain/chat.ts` (excerpt `chat_context`). The new guide `docs/concepts/context.md` covers:
  - the idea and the arithmetic;
  - an "In large models" section, labelled as a description of other systems, not something the lab does. It speaks of hundreds of thousands of tokens without naming figures that will date, and covers the system prompt, tools and their results, retrieved documents, earlier turns, cost and speed, dropping versus summarising, and context engineering;
  - the later context inspector, explicitly marked as not built yet;
  - See it / Read it / misunderstandings sections.

  Also: guide 9 in the concepts index, a README link, glossary entries "Context engineering" and "System prompt", the alias "context window" on Context length, and `"context"` added to `CONCEPTS` in `server/tests/test_docs.py`.
- Claims checked against the code: `_next_logits` cuts to `sequence[-block_size:]` and drops the cache when `len(sequence) > block_size`. Presets are 64/128/256 (`model/gpt.py`); the setting's range is 8–1024. Replies go back as ids only when finished.

## Tests and results

TDD evidence:
- **RED, server:** `uv run pytest tests/test_generate_api.py --basetemp=<private>` gave 7 failed, 20 passed. The new tests failed with `KeyError: 'segments'` (the field did not exist yet) and `ImportError` of `context`.
- **RED, web:** `pnpm exec vitest run src/features/chat/context.test.ts` failed with `Failed to resolve import "./context"`.
- **GREEN, server:** `uv run pytest tests/test_generate_api.py tests/test_openai_api.py tests/test_docs.py tests/test_source.py tests/test_sources.py --basetemp=<private>` gave **195 passed in 12.6 s**.

New server tests, in `tests/test_generate_api.py`, next to the existing chat tests so they reuse that module's trained run rather than training another (no `test_chat*.py` exists):
- segments tile the prompt in order;
- each segment's ids equal its encoded line;
- a reply given as ids is one segment;
- `dropped` at, below and above the window (−1, 0, +1, +30);
- system lines are segments of their own and blank ones are left out.

In `tests/test_openai_api.py`: `usage.prompt_tokens` equals the chat prompt event's `total − dropped` below, at and past the context.

Web results:
- `pnpm test` gave **643 passed** (57 files).
- `pnpm typecheck` was clean.
- `pnpm build` was clean (main chunk 444.6 kB, unchanged; the chat text stays in the lazy chunk).

New web tests:
- `context.test.ts`: `layout` (fits, straddle split, exact cut), `withWritten`, `contextOf` growing and pushing tokens off, `partNames` (including a skipped failed reply and system lines), and `contextSentence` (fits, exact, whole, cut, many turns, singular).
- `Chat.test.tsx` "Chat's context":
  - empty and waiting states;
  - a short conversation shows nothing dropped and grows with streamed tokens until one token falls off;
  - overflow shows the dropped count, the sentence and the table rows;
  - keyboard focus and arrows drive the readout;
  - the tokens view splits dropped from in-window;
  - an older server gets its note;
  - a failure before the first event gets its note.

Full server suite: run in a clean `git worktree` of `4f08b13`. **1151 passed, 1 failed, 15 deselected in 179 s** (185 s wall time).
- The one failure was `test_downloads.py::test_checking_a_large_file_leaves_a_training_thread_its_speed`, a timing assertion ("1270 steps a second while hashing, 35452 alone").
- It passed when rerun alone in the same worktree (1.2 s). It sits in the downloads area that another agent is working on, and it is load-sensitive: other agents were running tests at the same time.

## Browser check

Setup: a clean worktree of `4f08b13`, `PORT=8471`, its own `MODELLAB_DATA`, Playwright Chromium.

What I did:
1. Trained a Tiny run (block_size 64, character tokeniser, 300 steps).
2. Chatted with max new tokens 20, in both themes:
   - after 1 message: 37 tokens, "all of it is visible to it, with room for 27 more";
   - after 3 messages: 151 tokens, 87 dropped;
   - after 4 messages: 190 tokens, 126 dropped, "all of turns 1 to 5 and the first of the 27 tokens of reply 3".
3. Moved through the parts with the keyboard; the readout followed.
4. Opened the tokens: "Dropped: the first 126 tokens…" and "In the window: 64 tokens of 64".
5. At 390 px: `scrollWidth` 390 = `clientWidth`, so no sideways page scroll.

Screenshots, all at deviceScaleFactor 2, in this directory:
- `task-29-context.png`
- `task-29-context-full.png` (over the limit, with the table and tokens open)
- `task-29-context-full-dark.png`
- `task-29-context-390.png`

Clean-up: the server was stopped and `ps` showed none left; the worktree and data folder were removed.

## Self-review and concerns
- At 390 px the dropped parts are narrow, so their labels clip to "1 Y…". The track label "126 dropped (d…" also clips next to "← the window's start". Every figure is still in the readout, the sentence and the table.
- The test file is `test_generate_api.py`, not `test_chat*.py`, as explained above.
- Shared files hold only my own hunks: `excerpts.py` (1 line), `types.ts`, `explain.ts` (1 line), `test_docs.py` (1 line), `README.md`, `docs/glossary.md`, `docs/concepts/README.md`. The other agents' uncommitted downloads/datasets files were left out of my commits.
- The bar's caption ("What the model reads for reply N…") partly repeats the panel title; I left it because the caption also names the reply and the figures.

---

# Fix round 1

Commits: `ee511b3` (Chat's context, review fixes: the bar shows what the latest step read; truncation told as it is), `bf30367` (Chat's context bar: labels that fit at phone width).

## Important 1: the bar counted the last written token as read (fixed)

`context.ts` `contextOf` now reports what the latest step read:
- `total = script + max(0, written − 1)`.
- `seen` is the latest step's own `computed_positions + reused_positions` when it gives one, and `min(total, window)` otherwise.
- `dropped = total − seen`. `readWritten` and `unread` (the latest token, 0 before any is written) are new fields.
- The layout's cut uses `seen`, and `fill` is `seen / window`.

The token the latest step wrote is shown as written but not read, apart from the window, in every view:
- **Bar:** a dashed box labelled "+1" to the right of the window. On wide screens the track above it reads "unread"; below 40rem that label is hidden.
- **Caption:** "…; 1 written, not read".
- **Readout and box name:** "the latest token written, not read yet: the next step reads it", or "never read: the reply ended with it".
- **Sentence:** a closing clause, "That counts what its latest step read; the token that step wrote is not read yet…", or "…the reply's last, was written but never read".
- **Table:** a row "Written, not read: the reply's latest token | 1 | none yet / none, ever".
- **Tokens view:** a third strip, "Written, never read: the reply's last token" (or "not read yet").

Fixing this also turned up a real bug: the unread piece was being drawn inside the window too. It is fixed, and the tests caught it.

Tests changed and added:
- **`context.test.ts`:** contextOf counts what the latest step read (total 66, seen 64, dropped 2, unread 1). New tests: nothing written yet; a reply that ends exactly at the limit (total 16, window 16, nothing dropped, unread 1); the step's own count is preferred (it read 12, so 4 dropped); the unread clause in the sentence.
- **`Chat.test.tsx`:** the steps now carry realistic position counts (`stepReading`), and the streaming test now asserts:
  - step 0 is unread;
  - step 2 reads exactly 16, the window full with nothing dropped;
  - step 3 drops 1.

  The overflow test is now 33 read, 13 dropped, "the first 5 of the 8 tokens of reply 1", with the unread table row. The keyboard test checks the accessible names, including the unread box reached with End. The tokens view now shows 5 dropped, 10 in the window and "↵" unread.

Checked by hand in the browser (Tiny model, window 64, 20 max new tokens), against the server's own per-step counts read from the stream:
- **Reply 1:** script 17. The server's step 20 read 36. The bar says the conversation is 36, with room for 28.
- **Reply 3:** script 131 plus 19 written is 150, so 86 dropped. The bar says the same.
- **Reply 4:** a single step that read 189 (the script), with "↵" never read. The bar shows 125 dropped, which is 11 + 27 + 26 + 27 + 34, "all of turns 1 to 5". `M` of reply 3 is now inside the window, where the earlier screenshot had wrongly shown it as dropped.

## Important 2: truncation described accurately (fixed)
- `docs/concepts/context.md` and the explain topic now say that this lab simply cuts the oldest tokens, wherever that falls.
- They say applications usually drop whole oldest turns while keeping the system prompt, or summarise them, and that hosted model services typically refuse an over-long request rather than cut it silently, leaving the choice to the application.
- They add that in this lab and its `/v1` route the system lines sit at the front and so go first, whereas real applications protect the system prompt.

## Byte-pair encoding and system lines (verified, no change to the encoding needed)
Merges are learned within chunks, and a newline is always a chunk of its own (`tokenisers/bpe.py` `CHUNK_PATTERN = " ?\S+|\s"`), so no merge can cross a line's end. Two new tests check this:
- `test_generate_api.py::test_system_lines_encoded_one_at_a_time_are_the_preamble_encoded_whole` runs `prepare_chat` on the byte-pair run with three system texts, one of them multi-line. It asserts the ids equal `tokeniser.encode(whole preamble) + tokeniser.encode(script)`, computed from the tokeniser directly.
- `test_openai_api.py::test_a_multi_line_system_preamble_on_a_byte_pair_model_counts_as_encoded_whole` checks `/v1` `usage.prompt_tokens` against the same whole-preamble encoding, capped at the window. This run's window is only 16, so the ids test above is the strong check.

## Minors
- Window sizes now read "from thousands to hundreds of thousands of tokens or more, depending on the model" (doc and topic).
- The cost paragraph now says: in a plain transformer, reading a whole prompt takes attention work that grows with the square of its length; with a key-value cache each new token's work grows in proportion to the context; some models use other attention schemes. "Every token sent is read at every step" is gone.
- "the name now often given" is now "often called" in the doc and the glossary.
- Bar boxes are `role="img"` with `aria-label` set to the full description. The tests assert the accessible names with `toHaveAccessibleName` and `getByRole("img", { name })`.
- **390 px:**
  - the readout reserves 5 lines below 40rem, so the sentence no longer moves;
  - labels on dropped parts are hidden there, not clipped;
  - "(drawn shorter)" and "the window's" are dropped from the track labels, so "← start" and "limit: 64" fit;
  - `scrollWidth` is 390, equal to `clientWidth`.

  The doc's "See it" section mentions the unread token.
- **Snapshot model:** `test_generate_api.py::test_a_snapshot_step_reports_its_context_too` trains by hand with `snapshot_interval=1`, chats at step 1 (a snapshot, not a checkpoint), and gets `window = block_size`, `total = len(ids)` and `dropped = 0`. The bar needs nothing more than that event.

## Gates
- **Server:** `uv run pytest tests/test_generate_api.py tests/test_openai_api.py tests/test_docs.py --basetemp=<private>` gave **89 passed in 8.8 s**.
- **Web:** run in the shared checkout, which passed. `pnpm test` gave **647 passed**, and `pnpm typecheck` and `pnpm build` were clean.

## Browser check
Run from a clean worktree of `ee511b3`, with the CSS and label fix of `bf30367` copied in and rebuilt, on `PORT=8471` with its own data folder. I retook, at deviceScaleFactor 2:
- `task-29-context.png`
- `task-29-context-full.png`
- `task-29-context-full-dark.png`
- `task-29-context-390.png`

I stopped the server and confirmed with `ps` that none was left, then removed the worktree and data folder.
