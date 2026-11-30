# Follow a token's source implementation plan

Builder proposal for the owner’s follow-up to the
[guided tokeniser lesson](2026-11-30-connected-learning-journey.md).

**Goal.** Follow real text from a source into the part prepared for training,
then see how a character lookup or byte-pair rule produces an ID. Use the saved
tokeniser on new text and show that its IDs name vocabulary pieces.

**Approach.** Put an inspectable source-to-ID strip above the encoding box.
Reuse existing token strips, rules, dataset readers and keyboard controls.
Use solid visual connections for the selected text, its bytes and the known
rule inputs. Show the source location beside those connections. An occurrence
search has a separate result label. A text hit, a replay and a count saved
during fitting each answer a different question. Plain HTML and CSS can show
these few steps and the expandable rule branches without another library.

## What the stored records establish

- A saved `TokeniserInfo` records a dataset ID and vocabulary information.
  Older records do not fingerprint the text used to fit the tokeniser.
  `tokeniser.json` records the actual Character vocabulary or ordered BPE
  operands and pair counts. A BPE count measures adjacent pairs at the
  moment the rule was learned, including overlaps. It contains no offsets.
- `tokenisers/store.py` reads the full **training** split for Character.
  For BPE it reads up to `BPE_TRAIN_CHARS` (50,000,000 Unicode code points)
  from the start of the training split. Validation text is held back.
  Tokeniser IDs address entries in that tokeniser's own vocabulary. Dataset
  IDs, document indices, offsets and occurrence counts have separate meanings.
- For modern datasets, records have a source index, document index and
  cleaned-document character offset. Records from each document are joined
  in order, with the dataset's blank-line separator between documents.
  Legacy `train.txt` is flattened text. Its document offsets are unavailable
  unless actually recorded during conversion. A selected excerpt gives
  exact stored text. Separately encoding it can change pieces at a cut edge.

## Task 1 — Show the actual practice text in the small lesson

**Files** — `web/src/features/learn/TokeniserLesson{,Steps}.tsx`,
`web/src/features/learn/tokeniserLesson.css` and the focused lesson tests.

- [ ] After an explicit fit capture the exact submitted practice text with
  its result. Keep it visible in a compact source strip labelled **Practice
  dataset** and **Text used to build the tokenisers**. This small dataset
  contains one editable text and the experiment uses all of it. Beside it
  show what a saved dataset does with held-back text.
- [ ] For the selected fitting round, let the learner choose a counted group
  and highlight its original occurrences in the practice text. Use the
  existing tested BPE chunk pattern from `features/tokenisers/bpe.ts`, in
  original order, and apply the earlier saved rules to each whole chunk.
  Match the resulting IDs to the actual round data. Show how each source
  occurrence contributes to the current round's count. Keep the recorded
  server count authoritative. Distinguish overlapped counts from the
  number of completed joins. A repeated word and its leading-space form
  can be different groups.
- [ ] Keep the shared count/merge representations and selectable ancestry.
  Label the source and **New text to encode** separately. Changing new text
  keeps the fitted rules for the same practice corpus. A successful new fit
  replaces the displayed source, ID evidence and rules together. Test a
  repeated group, leading space, an overlapping pair, edited training text,
  and an unseen character. Preserve exact byte/unknown labelling and wrapping
  from the lesson's narrow-layout regressions.

## Task 2 — Carry source labels in the bounded dataset readers

**Files** — `server/modellab/datasets/{pages,search,routes}.py`,
`web/src/api/types.ts`, and the existing dataset page/search tests.

- [ ] Add an optional `with_origin=true` to the existing
  `GET /api/datasets/{id}/data?split=train`. Preserve its signed
  representation-aware cursors and existing 512-code-point page bound. Add
  `segments` only for the new opt-in. Each nonempty fragment covers an exact
  contiguous slice of that page, with `start` and `end` in page-relative
  code points and `kind: document | separator | legacy`. Document fragments
  also carry `source_index`, `doc_index`, display `document` and
  `document_start` in cleaned-document code points. A separator has no
  document or source position. Flattened legacy text names the split and
  has no document fields. Never derive a path from the displayed filename.
- [ ] Keep the existing file/row-group guards and child limits. Test pages
  ending beside a multibyte character, record contents across row groups,
  a page boundary inside a separator, duplicate displayed filenames,
  converted/legacy datasets, and changed/missing/offline sources. Require
  joining the annotated text slices to reconstruct the exact page without
  gaps, invented separators or altered whitespace.
- [ ] Extend `POST /api/datasets/{id}/search` with opt-in
  `match_case: true`. Use a literal case-sensitive scan and retain current
  default search behaviour. Accept selected text in the JSON body with no
  trimming or normalising. Keep the current one-row-group or 1,000,000-byte
  legacy page budget, maximum 200-code-point query and 20 contexts of up
  to 60 characters on either side. Add optional source/document indices for
  modern exact-mode matches. Keep legacy offsets labelled UTF-8 bytes.
  The origin view may use the first part and offer the next part on demand.
  If continuation is exposed, bind it to dataset, split, representation and
  the query, or restart on a changed source. Return per-part counts and
  coverage. Never show “absent from the dataset” on an incomplete search.
- [ ] Test mixed case, whitespace-only pieces, an overlapping hit, matching
  across row-group boundaries within a document, inability to match across
  different documents, partial results, source identity, and unchanged
  case-insensitive callers. Do not search a replacement glyph for a partial
  UTF-8 piece. These endpoints read the saved lab dataset and make no
  external requests.

## Task 3 — Connect a saved tokeniser to its dataset

**Files** — `web/src/features/tokenisers/{TokeniserDetail,EncodeBox,VocabTable}.tsx`,
`web/src/features/tokenisers/queries.ts`, new `TokeniserOrigin.tsx` and a
focused style/test file. If adding revision stamps, use
`server/modellab/tokenisers/routes.py`.
Reuse the plain-text and paging presentation from `features/datasets/DataViewer.tsx`.

- [ ] On a ready tokeniser put **Where its pieces come from** above Try it.
  Show the linked dataset, its source or document, and a chosen labelled
  segment from the current training split. Give separate labels for the
  source file, cleaned excerpt and viewport offsets. Load private passages
  only on the learner's explicit action. Keep excerpts and query terms out
  of URLs or persistent browser state. Cancel in-flight view requests on
  changed dataset, tokeniser, selected piece or unmount. Discard stale answers.
  Offer the existing dataset and pipeline views for cleaning and validation.
- [ ] Render the selected excerpt, its literal characters or UTF-8 starting
  bytes, and the real saved encoding from `POST /api/tokenisers/{id}/encode`.
  State that the encoder sees this excerpt as a separate input. If visualising
  exact text-to-token spans, use Character code-point positions and accumulated
  actual BPE byte lengths. Compare reconstructed bytes to the original and
  withhold highlights if the input or vocabulary revision changed. A token
  with only part of a character highlights the contributing bytes and their
  enclosing source character separately. Preserve visible spaces and lines.
  If combining independently read vocab/rules and encoding responses, use
  opt-in revision stamps from `read_ready_tokeniser` on those responses.
  Compare stamps before linking a selected ID to ancestry and preserve the
  original response shape for existing requests.
- [ ] Select an ID from the dataset encoding, existing Try it result or
  vocabulary table and keep its origin explanation in the same workbench.
  For Character show the saved exact lookup and distinguish unknown ID 0.
  For BPE use the full saved `/merges` response to make a map by `new.id`.
  Show the selected ID, actual UTF-8 bytes and either the base byte or its
  ordered left/right operands, rule index and recorded pair count. Expand
  branches one at a time to the base IDs. Cache shared IDs as a graph while
  showing two distinct edges when a rule joins the same ID twice. Bound
  visible nodes and byte previews. Keep all actual branches reachable by
  expansion; avoid materialising an unbounded expanded repeated tree just
  to draw one node. Keep selection scoped to the loaded tokeniser revision.
- [ ] Offer **Find this text in the training split** for a selected known
  character or strictly valid Unicode BPE piece of 1–200 code points.
  Search the exact underlying text including a leading space. A base byte
  may exist in the vocabulary without appearing in the training text.
  Strict decoding keeps a literal U+FFFD and initial U+FEFF. A partial
  UTF-8 sequence, unknown ID or longer piece still has its
  explanation; the literal lookup is unavailable. Report the exact
  document instance and position from the reader. Say that an exact text
  occurrence does not establish a token boundary or a fitting occurrence.
  The saved count retains its separate label.
- [ ] Show **Original fitting text was not recorded** for historical
  `TokeniserInfo` and **Example from the current saved training split**
  beside its excerpts and hits. Keep the saved vocabulary, rule ancestry
  and new-text encoding usable if the linked dataset is missing, changed,
  damaged or disconnected. Do not substitute a default prompt in the
  source display. Test ready/empty/loading/error/unavailable states and two
  same-name documents whose matches belong to different source records.
- [ ] Add a real browser exercise with a locally uploaded labelled document
  containing repeated and mixed-case text. Fit a tokeniser through the app,
  select a stored training passage, choose one actual learned ID, inspect
  both ancestry branches, find its literal occurrences, then encode a
  new spelling and inspect the numbers. Include a validation-only match,
  unknown Character ID and partial UTF-8 BPE piece. Check keyboard use, both
  themes and 390 px. Update README and the token guide to help a novice
  connect the two surfaces. Run the affected reader, tokeniser, web and
  browser tests and arrange the independent review.

## Evidence for future fits

The current workbench needs no migration or full-split rehash. It can
truthfully show current saved source text and the actual saved rules for
already existing tokenisers. Add this small capture if the lesson needs to
label a newly created example as **Verified text read during fitting**.
Do not derive that label from a dataset ID, catalogue fingerprint or file
name alone.

- Add optional `fit_opening` to `TokeniserInfo` with schema version,
  split, number of observed opening code points (up to 512), its UTF-8
  SHA-256 and the actual training scope. Hash the same prefix supplied to
  the BPE trainer and the first characters consumed by Character's existing
  streaming loop. Save only when the train result becomes ready via
  `_save_trained`; keep storage of the text itself unchanged. For BPE retain
  the actual prefix count carried to the child. For Character retain the
  total scanned count. Linked and prepared readers can be checked through
  the same once-observed digests.
- Compare the recorded count/digest to the same exact logical opening read
  by the current safe page reader. If they match, label only those checked
  characters as observed during fitting. Other passages stay current
  source examples, even with identical manifest metadata. Legacy rows
  without the marker never acquire historical provenance retroactively.
  Text equality does not prove historical filenames. Test an altered
  opening and an alteration outside it, and show the limited verification
  coverage in the UI.

## Implementation rulings and progress

- The small lesson’s Task 1 is implemented by the exact server provenance and
  visual workbench plan, not a new JavaScript replay algorithm. Source occurrence
  spans come from the real Python chunk pattern; actual recorded frames remain
  authoritative.
- The optional partial-prefix fitting fingerprint is deferred. It would verify
  only an opening, not a document’s historical identity. The current deliverable
  labels current source examples and saved fitting counts separately; do not add
  a misleading whole-dataset “verified” label.
- The 512-character page-origin reader is implemented and independently reviewed.
  It opt-in projects the stored source column and preserves the default API shape.
  Focused source reconstruction tests include a separator spanning pages, Unicode,
  multiple row groups, duplicate document names and legacy flattened splits.

### Exact-search continuation contract

Preserve existing case-insensitive request/response shapes without changes.
`match_case: true` uses `exact_cursor?: string` (at most 512 characters), rejects
an explicitly supplied legacy `cursor`, and returns `exact_next: string | null`
instead of a forgeable next `{file,group}`. Exact modern matches add `source_index`
and `doc_index`; legacy matches have no invented source positions. Counts are
per-part observations, not a promise of one immutable corpus-wide scan.

HMAC-sign compact `[file,group,next_file_version]` under a versioned exact-search
domain and canonical context containing dataset ID, split, literal query, format,
fingerprint and ordered shard path/size/row/hash metadata. Keep query text and
paths out of the token. Validate in the server parent; the bounded child reader
checks expected descriptor version before and after reading the continuation
file. Preserve that error as structured 409 with a restart action. On a shard
boundary use already guarded look-ahead evidence or one safe regular-file stat
of only the next shard. No full corpus rehash or unbounded file scan.
Use `split_source(..., stored=True)` for the validated representation and existing
record/page readers and child limits. Empty valid splits finish with zero hits.

Tests must cover query/split/dataset/representation swaps, tampering, same-size
next-file replacement, exact Unicode and whitespace, overlaps, row-group crossings
inside a document, no crossing between documents, partial coverage and unchanged
legacy callers. New route models reject mixing the two cursor contracts.

### Revision response contract (implemented and reviewed)

`GET /api/tokenisers/{id}/vocab?with_revision=true` returns
`{revision, tokens}`; `/merges?with_revision=true` returns `{revision, merges}`;
`POST /api/tokenisers/{id}/encode?with_revision=true` adds `revision` to its
normal `{tokens, unknown}` response. Each revision is the SHA-256 of the exact
saved tokeniser bytes used for that response. Default shapes are unchanged.
The interface must compare all revisions before joining encoding to vocabulary
or rule ancestry. A digest identifies the tokeniser content, not a historical
source document. Focused tokeniser suite: 62 passed, including the new response
identity check and normal Character/BPE/lesson cases. Independent review approved.

Page-origin verification: 9 tests passed. Independent review approved after adding
the optional source column to the shared Parquet projection. Tests first reproduced
the absent fields and then caught the missing projection; both are fixed.

### Backend integration gate

Exact search is implemented in `datasets/search.py` and independently approved.
Its 28 focused checks include source pages and existing search callers. The full
server suite on the frozen combined backend passed **2,441 tests, five skips**
in 178.13 seconds (`/private/tmp/modellab-token-origin-server.log`). This covers
the lesson’s exact occurrence spans/final frames, page origins, signed exact
search and revision-aware tokeniser responses. Saved-origin UI integration and
the completed lesson visual checks are separate pending deliverables.
