# Tokeniser visual origin workbench implementation plan

**Authority:** The owner’s latest instruction expands connected journey phase 1:
show in deep visual detail where tokens come from, especially their relationship
to the underlying source data, while assuming no AI knowledge. Continue the
five-stage programme after this strengthened first stage. Routine design choices
are delegated to the builder; use the existing design system and real measured
outputs, not a generated picture of invented results.

## The learning question

A token is a piece of text given a number. Where did that piece come from, why
was it chosen, and how does that number relate to the documents I supplied?
Make the distinction visible: documents supply fitting examples; fitting creates
a reusable vocabulary and rules; using those rules splits new input. A token ID
is a vocabulary lookup label, not a source-document address, a word meaning or a
frequency count. BPE’s starting byte IDs exist before fitting; Character’s entries
are collected from fitting text; BPE’s additional entries are learned joins.

## Task 1 — Exact source spans for the real lesson

- [x] Extend the existing bounded stateless lesson response with source occurrence
  spans from the trainer’s actual `CHUNK_PATTERN.finditer(corpus)`. Each occurrence
  names its grouped row and half-open character/code-point and UTF-8 byte ranges.
  Map by the initial byte tuple, without replaying a different tokeniser algorithm.
- [x] Include the actual final grouped token IDs after fitting, including the
  six-merge cap. Preserve current rounds/merges/encoding contracts. The sequence
  of each group’s states consists of recorded pre-merge rounds and actual final
  IDs, without duplicating the natural-stop final frame.
- [x] Verify group membership, each occurrence’s exact source bytes, repeated
  groups, leading and repeated whitespace, newline, combining accents, emoji,
  literal U+FFFD, overlapping pairs, natural stop and merge-limit termination.
  Assert concatenated token bytes equal the source span at every shown frame.

### Response contract

`source_occurrences` holds `{group_index, char_start, char_end, byte_start,
byte_end}` in original source order. Offsets are zero-based, half-open Python
Unicode-code-point and UTF-8 byte ranges. Group indices address each recorded
round’s stable group order. `final_chunks` has `{ids, occurrences}` in that same
order. There are `merges.length + 1` actual frames: recorded rounds already
include the final natural-stop frame; append final chunks only at the merge cap.

## Task 2 — A visual path from the source to one token

- [x] Put the raw editable practice text and its recorded grouping directly beside
  the current count/merge view on desktop. Highlight the exact source occurrences
  that contribute to a selected candidate pair. Connect their contributions to a
  ranked bar chart. Selecting a lower-count pair must not imply it was learned.
- [x] Use an explicit step slider and Previous/Next controls for recorded fitting.
  Show the current group before and after its actual join with labelled connecting
  lines. A shrinking token-count chart uses actual per-frame counts; an increasing
  vocabulary chart distinguishes 256 starting bytes from new learned entries.
  Label axes and values, including the distinction between vocabulary size and
  number of pieces in this text. No automatic or looping animation.
- [x] Add a selectable token ancestry diagram: a final selected piece connects
  through its learned joins to its original byte leaves and highlighted source
  characters. Duplicate rule applications occupy separate byte intervals. Show
  the allocation explicitly: e.g. a starting byte ID versus the next free ID
  `256 + merge index`. Draw one selected lineage at a time; do not make a huge
  illegible whole-vocabulary graph. A text equivalent preserves exact arithmetic.
- [x] A selected source character has a small expandable numeric bridge:
  character → Unicode code point → UTF-8 bytes (decimal and eight-bit binary)
  → starting BPE IDs. Explain that UTF-8 is a storage convention, not something
  fitting invents. Contrast this with the Character tokeniser’s sorted-list
  ID on the same input, so two different IDs for one letter are understandable.
- [x] Show the Character branch too: each distinct source character → its sorted
  vocabulary row → repeated occurrences with the same ID. An unseen character
  selects unknown ID 0 and cannot be recovered by decoding. Do not infer partial
  UTF-8 from the displayed replacement glyph alone.
- [x] On new-text encoding, separate the frozen vocabulary/rules from the new
  input. Clicking a piece highlights its actual new-input byte span and rule
  tree. The practice-source view explains what established the rule; the new-input
  view explains where this occurrence was cut. No claim that inference retrieves
  its text from a training document.
- [x] Reuse D3 scales for count charts, existing colour/type tokens, and explicit
  SVG/HTML connectors for lineage. Use selectable accessible HTML controls with
  graphical equivalents and a labelled textual reading order. Honour reduced
  motion, keyboard focus, 390 px contained graph scrolling or wrapping, and both
  themes. Each stage has its short visible Why and a deeper labelled explanation.

## Task 3 — Connect the saved tokeniser to its real dataset

Follow `2026-11-30-tokeniser-source-origin.md` after its contract review. The
saved page must show source records, prepared training text, the saved vocabulary,
and current new-text encoding. Distinguish recorded historical fitting evidence
from a current dataset inspection, and clearly state when original source records
or fitting snapshots are unavailable. Never invent a document origin from a token
ID or a mere text substring match.

## Acceptance and documentation

- [x] A newcomer can select `hello` and trace its full bytes → joins → ID history,
  then select `hel` in `heloo` and see why the other joins did not apply there.
- [x] The user can explain why changing only the prompt leaves the rules fixed,
  why changing fitting text may change them, and why the same token ID repeats
  in different documents. Include an accent/emoji example without hiding bytes.
- [x] Actual API parity tests, meaningful graph/selection tests and real browser
  journeys on both the small lesson and saved dataset path. Use isolated data.
- [x] Independent review, full repository gates, README screenshots and deeper
  guide updates. Preserve the user’s running data and live Outpost throughout.

### Reviewed lesson visual increment

Tasks 1 and 2 are implemented and independently approved. The saved-tokeniser
connection in Task 3 remains in progress. The lesson’s 15 focused checks and four
real browser journeys passed, including exact source-byte highlights, Unicode,
repeat joins, cap termination, stage navigation, both themes and 390 px layouts.
A scoped review caught a selected nonwinning pair carrying into the join stage;
the action now selects the winning pair and occurrence on every entry, with a
regression test and review approval. The final-frame copy distinguishes unavailable
post-cap counts from a natural stop.

Combined lesson frontend gate: 1,067 tests passed, type checking and production
build passed. Full backend gate: 2,441 passed, five skips. README now shows the
actual counts/joins and source ancestry screens; 21 documentation checks passed.
Logs: `/private/tmp/modellab-token-origin-lesson-*` and
`/private/tmp/modellab-token-origin-docs.log`. The live app has not yet been updated.

### Phase 1 completion gate

The saved-source workbench is implemented and independently approved after one
fix round. Private previews no longer prefill the editor or its initial encode
request. Following a child rule labels the unchanged highlight as the original
selected piece. Final integrated frontend: 1,077 tests passed, type checking and
production build passed. All 27 combined browser journeys passed before these
two narrow fixes; both affected built-app journeys passed again afterwards.
The unchanged backend gate remains 2,441 passed, five skips. Final docs checks:
21 passed. README includes actual lesson and saved-source screenshots.

The source relationship is now available in both the bounded recorded lesson and
the saved dataset workbench. The latter explicitly distinguishes current source
locations from historical fitting evidence. Exact matches do not claim token
boundaries or prove a historical merge occurred there.
