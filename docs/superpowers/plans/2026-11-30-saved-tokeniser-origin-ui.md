# Saved tokeniser origin workbench brief

Frontend scope for Task 3 of the
[source-origin plan](2026-11-30-tokeniser-source-origin.md).
Keep one workbench on the existing saved tokeniser detail page.

## What the learner follows

**Dataset source → Prepared training text → Saved vocabulary → New text**

Name the linked dataset once. Show one exact current excerpt and its document,
then let the learner select an ID made by encoding that excerpt. The inspector
shows the character lookup or byte-pair rule for that ID. A separate editable
input uses those same rules. Selecting the same piece in another document or
in new text returns to the same dictionary entry. The document and position
belong to the occurrence. The ID belongs to the piece.

Use a compact labelled flow and a single inspector. Put optional vocabulary,
whole-rule replay and exact search details behind their existing controls or
disclosures. Omit a second dataset viewer, second editable encoder and second
overview. Reuse the main dataset screen for the full cleaning and source story.

## Component and request contracts

| Area | Owns |
| --- | --- |
| `TokeniserDetail.tsx` | Ready workbench, linked dataset status, one active selection, and the relationship between source and new input. |
| `DataViewer.tsx` | Existing toggle, split choice, signed page navigation and page read. Add an opt-in origin mode for saved tokeniser detail. The dataset route keeps its default mode. |
| `EncodeBox.tsx` | Existing editable input, debounced real encoding and exact current token selection. Add optional origin-selection callback and optional controlled text copy from the source excerpt. |
| `VocabTable.tsx` | Existing filter/table. In origin mode a real button on a row selects that dictionary entry with its revision. |
| `TokeniserOrigin.tsx` | One selected piece's lookup/rule evidence and its explicitly requested source occurrences. This component does not load the dataset page or encode the user's new text again. |
| Shared token origin visuals | Source characters, source/byte highlighting and token presentation. Accept data and selection callbacks. Keep dataset IDs, paging, requests, consent and occurrence confidence in the caller. |

- Add dedicated queries in `tokenisers/queries.ts` scoped by tokeniser ID
  and output shape. Origin requests send `with_revision=true` to the existing
  vocab, merges and encode routes. Consume `{revision,tokens}`,
  `{revision,merges}`, and `{revision,tokens,unknown}`, respectively.
  Retain the normal request shapes for callers outside this workbench.
  Store only one loaded rule snapshot per workbench and share it with replay
  if replay is open. Reuse vocab data already requested by the table.
- Shared origin selection carries `tokeniserId`, `revision`, `token`
  and `kind: source | newText | vocabulary`. An encoded pick also carries
  its exact submitted text, selected index, unknown flag, and source page
  identity when present. Forward it from existing token and row actions.
  Read the callback only when that answer matches the still-current input.
  Do not forward the old dimmed result while the debounced input changes.
- Key the workbench by tokeniser ID. Clear the affected selection,
  highlights and occurrence request on a changed input, split, page or
  vocabulary revision. Compare the revision from the triggering result
  with the vocabulary/rule snapshot before attaching ancestry. On mismatch
  show **The saved tokeniser changed. Read this piece again**, with an
  explicit reload that discards both stale responses. A late request from
  an earlier selection cannot attach itself to a new one. Pass
  `AbortSignal` to the client and release text-bearing results when closed.

## Read and select one source excerpt

- Keep **View dataset as tokens** as the active workbench's explicit source
  action. This adapts the existing `TokeniserDataViewer` and its page reader.
  In origin mode request `/api/datasets/{id}/data?split=train&with_origin=true`
  initially. Preserve previous/next, empty/errors and the validation option.
  A validation excerpt is labelled held back. Occurrence lookup always names
  the exact training split it searches.
- Within the returned 512-code-point page, render selectable document
  segments keyed by source and document indices, with labels from the saved
  metadata. `segments.start/end` are code points relative to the exact
  response text. Slice using code points. `document_start` is in the cleaned
  document. Duplicate names keep separate source and document identities.
  Inserted blank lines show their own label. A legacy segment gives the split
  and its page offset only.
- Keep the whole page as the default selection and preserve **Tokenise
  this page**. When a document segment is selected, label the same action
  **Tokenise this excerpt** and call the existing revision-aware encoder
  for that exact segment. Reuse the existing text and ID strips. A
  selected segment can also be copied into the one editable new-text box by
  an explicit action. Describe the result as encoding this slice on its own.
  Its first or last piece can differ from encoding the complete document.
- If drawing an exact highlight, verify that the concatenated BPE bytes
  equal the submitted UTF-8 first. Map character code-point or byte ranges
  from the same immutable response. A partial BPE piece highlights the
  byte range and its encompassing character with different labels.
  Preserve spaces and line breaks. Use the lesson's shared byte-validity
  helpers, including literal U+FFFD and U+FEFF. A Character unknown points
  to the original source character, displays unknown ID 0 and has no
  literal vocabulary search. A malformed span has no connected highlight.
- Opening a ready tokeniser does not fetch source passages automatically.
  Keep edited source text and search terms in this view's memory, never
  in the URL or a persistent client cache. A missing or offline dataset
  disables only its source branch. The saved lookup and new-text encoding
  continue to work.

## Inspect one saved entry

- Character shows its saved ID and exact lookup value. BPE displays the
  selected piece, bytes, and either its base-byte ID or the actual ordered
  left and right operands. Include the recorded rule number and fitting
  pair count. A pair seen twice can have been joined once if it overlaps.
- Build an index by `Merge.new.id` from the full saved response for the current
  revision. Each rule refers to lower IDs. Show one node and its two labelled
  edges, and let the learner inspect either child and return to the parent.
  If both operands use the same ID, show two arrows and one shared entry.
  Use a bounded visible path or an iterative one-node drill-down. All
  branches remain reachable. Do not send a saved tokeniser's thousands
  of rules through the small lesson's recursive `pieceAncestry` or build a
  full expanded tree. Keep ancestry and length work linear in saved rules.
- Show a preview of at most 64 bytes. Derive it by walking only the selected
  leaves up to the display budget, using saturated lengths where appropriate.
  Bound full verification to the known submitted input byte length. Avoid
  creating eager byte arrays for every saved ID in the new origin path.
  A large entry still shows its saved ID and immediate rules.
- Offer **Find this text in the current training split** for a strictly
  decodable known piece of 1–200 Unicode code points. For BPE, allow at
  most 800 bytes for that check and use strict UTF-8 with BOM retained.
  Preserve whitespace and case.
  Send `{query,split:"train",match_case:true}` and only the returned
  `exact_next` as `exact_cursor` for a requested next part. Keep the active
  part's result, document instance, modified-text/source state and position
  unit. Show whether more text remains. On a stale cursor provide a fresh
  start. Use no placeholder string for unknown or partial bytes.
- Beside source results say **Current saved training text** and **The
  tokeniser did not record the original fitting text**. This exact literal
  hit shows where the same text occurs now. It does not locate the historical
  join or establish that this token would be split that way in the document.
  Keep the saved fitting pair count beside the rule. Character used the
  full training split. BPE used up to its first 50 million characters.
  Search the current split without claiming this hit was within the BPE
  fitting prefix. The optional historical metadata is outside this slice.

## Acceptance checks

- [ ] Browser with a disposable lab and labelled uploaded documents.
  Begin at the saved tokeniser. Open the current source, select and tokenise
  a prepared training excerpt, inspect a learned rule with both operand
  paths, and find the literal piece in two source documents sharing a display
  name. Type a different spelling into Try it and select through the same
  inspector. The saved vocabulary revision stays fixed in both branches.
- [ ] Verify a held-back-only match is absent from the searched training
  part, a leading-space search is exact, legitimate Unicode survives, and
  partial bytes/unknown cannot issue a misleading search. Exercise stale
  cursor, changed tokeniser revision, page changes and the disconnected
  dataset. Keep the existing whole-page and validation encode journey.
- [ ] Check keyboard selection, confirmation through visible or announced
  state, retained/discarded focus through pagination, 390 px width, both
  themes and the long/repeated merge case. Use a bounded graph fixture with
  repeated children and many saved rules to prove rendering stays bounded.
- [ ] Update README and the token guide with this one coherent journey and
  use actual local data in screenshots. Verify affected web tests,
  typecheck/build and the built-app journey. Submit this slice for review.

## Review and verification ledger

Implementation reached its first review with 26 focused web tests, type checking,
the saved-source Chromium journey and the existing dataset-viewer journey passing.
The combined frontend gate passed 1,075 tests and a production build.

Review round 1 found that a private dataset preview could prefill and automatically
encode before the explicit source read. The fix uses the generic starter for private
sources and verifies that the private preview remains absent before opening it.

Ruling: treat the drilled-child source-label ambiguity as important teaching
correctness. The source highlight identifies the original selected piece while
the inspected rule can move to a child; label that distinction explicitly. An
unlabelled parent highlight could teach the wrong connection, which is the precise
learning problem this work is intended to solve. The fix preserves the verified
root span and identifies its original ID rather than inventing a child position.

Fix round 1/5: both findings addressed, independently approved. The two regression
tests reproduced the old behaviour and passed after the correction; 28 focused
checks and type checking passed. Existing dataset metadata still includes its
preview in browser memory: the boundary here is explicit source display and
full-text retrieval, not a claim that metadata is content-free.

Final combined web gate: 1,077 tests passed, type checking/build passed. Full
browser gate: 27 passed; affected saved-source and existing data-viewer journeys
rerun after fixes: 2 passed. Logs: `/private/tmp/modellab-token-origin-fixed-*`;
independent review: `/private/tmp/modellab-saved-origin-review.md`.
