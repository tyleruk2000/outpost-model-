# Phase 4A interface brief — Embeddings / Prepare

Start when the Phase 3 gate is complete and the Phase 4A backend contract is
frozen. Backend document is `corpus-backend-brief.md`.
Own lazy route and nav registration in `web/src/app/{routes.tsx,nav.ts}`,
`web/src/features/embeddings/`, one relevant Learning path / Guide link and
the real-browser Prepare journey. Use existing theme tokens, StateViews, React
Query/fetch error handling and guide source links. No model creation or training.

## User flow and layout

- Register `/embeddings` and `/embeddings/:bundleId` under **Embeddings** in
  utility navigation. The first page is **Prepare a corpus**, with a short
  definition of what the later search will search. Existing bundles list
  label, origin and family/passage counts. Open a selection by ID. A fresh lab
  gives **Open the field-station example** as the primary, explicit action.
  The action builds the authored bundle and navigates to its actual ID.
- Start the example with one prediction. Show text such as “Which entries
  will an exact lookup for BRINE-410 return?” Provide keyboard buttons
  for that code and the nearby BRINE-401 example, and a labelled **Exact ID
  or passage ID** field. Run the real backend lookup only on submit. Render
  sampled source title/heading and exact matching text per result. Opening a
  match opens the same passage inspector used in the corpus browser. Compare
  the exact ID with a saved meaning question by using that question's text
  in the same ordinary lookup and showing a truthful empty result with its
  actual grades visible in the question view. From the authored jam question,
  looking up CHART-116 retrieves the chart slips while its recorded status
  remains no answer for the jam question. Keep the labels explicit.
  “Exact code lookup”, “Saved relevance grades”, “Semantic search comes
  after training”. Provide no invented score.
- The **Sources and passages** subview shows counts split into Train,
  Validation and Final, with actual source/family names and chunk previews.
  Use compact selectors and paged cards. On choosing one passage show a
  simple source → selected excerpt → stored passage strip. Highlight only
  the UTF-8 range(s) retained by the chunk. Slices are computed from the
  excerpt's original byte base with TextEncoder/TextDecoder (or server-emitted
  span segments); JavaScript string indices cannot stand in for byte offsets.
  Keep textual range labels, exact stable ID, extraction version and source
  revision/licence available under details. Render copied Markdown as text
  by default and avoid interpreting HTML or fetching image URLs. Reuse this
  inspector in exact lookup results and in a query's labelled passages.
- **Questions and grades** shows authored/weak/author-supplied provenance,
  inventory and split, judged count versus eligible count, coverage and
  recorded answer status. On question selection fetch that query only.
  Grades 0–3 have names. Show an absent grade as “Ungraded”, with no zero
  value or false no-answer. For an explicitly declared no-answer, show the
  declaration and its source even if there are no rows; for undetermined say
  “Answer not determined”. Expose both grade-3 positive answers to the
  brine question and its related BRINE-401 distractor. The short eligibility
  explanation should expose what the trainer may use next, at least one
  grade-2/3 positive and an explicitly unrelated grade-0 from another train
  family. Related, unresolved and held-back rows stay visually distinct.
- Import is explicit. Offer **Prepare a local folder**, **Prepare from Outpost
  documentation**, and **Import JSONL**. Show supported folder layout and
  use checked paths on the lab machine. Explain that source text is copied
  into lab storage. For Outpost only show the fixed pinned revision, licence,
  stage prerequisite and selection/exclusion counts. The web form takes no
  repository path and starts no Git command. Missing staging shows the exact
  terminal preparation instruction from the backend. The JSONL File input sends
  one explicitly selected file as raw NDJSON, bounded by the recorded size
  limit. A label-only file includes the base bundle and exact corpus ID.
- Local and pinned preparation require **Preview chunks** before **Save
  corpus**. Choose a supported byte limit and preview a few linked excerpts,
  families/splits and counts. If comparing with a previous bundle, use
  the server's retained/new passage counts and invalidated judgement count.
  Explicitly state the new version needs its own certified labels. Mask old
  preview/action lanes as soon as the root, byte limit or upstream choice
  changes. Keep the old bundle selectable. If the source changes between
  preview and save, show “Source changed. Preview it again” and disable Save
  until another successful preview. After save navigate to the returned new
  ID and show its actual absence or presence of labels.
- **Export JSONL** uses the explicit POST. For a private bundle only send
  acknowledgement after the person confirms that the file includes source
  text, questions and judgements. Use the backend attachment filename, release temporary Blob URLs,
  and include status and retry around failures. Private text, absolute local
  paths and prompts stay out of URLs, localStorage, logs and persistent
  query caches. A full refresh after the existing lab reset clears the
  page state. A stale bundle link shows the API recovery action.

Use two compact desktop columns only where the paired source and passage make
it easier to compare. Stack at 390 px. Long paths, tokens and SHA values wrap or
use a labelled contained copy area. No page-level horizontal overflow. All
selectors, rows, preview, save, import, export and disclosure controls use
native labelled controls or accessible equivalents. Announce important status
changes and focus the new view heading after navigation. Use links only for
actual working routes. Loading, empty, storage/permission error, cancelled
upload and busy states keep recovery close to the action. Use AbortSignal
or request generation to drop obsolete responses after edits, bundle switches,
route exit and app reset. Prevent rapid submits without cancelling a committed
server write. Explain that a cancelled upload may need a catalogue refresh to
show whether publication completed.

## Verification and handoff

- First red UI assertions target exact-ID lookup showing two BRINE-410 entries
  and no BRINE-401, and sparse coverage showing an ungraded row as ungraded.
  Use backend response shapes, no fake calculation. Add deferred response
  and keyboard tests for stale preview, changed save, private export and
  selection changes. Focused tests and TypeScript check before browser work.
- Extend the real Playwright suite against a clean, isolated lab data folder.
  Open the authored lesson, perform the exact lookup by keyboard, inspect
  original UTF-8 ranges and the two grade-3 passages, see the explicit
  no-answer example, export and import and verify same IDs. Exercise local
  preview then boundary change, show label invalidation, and check a
  stale save refuses. Check existing lab reset deletes its test corpus
  while the chosen input lives outside the reset inventory. Check desktop
  and a 390 px viewport in both themes. Exercise the missing pinned source
  state. Once the allowlist is staged in a disposable lab, witness real
  pinned counts/weak label provenance with no sibling service.
- Leave short Guide/Learning path prose for the finished slice, with the
  exact lookup and source ranges explained, a terminal link and glossary
  terms if required. The phase controller settles documentation scope,
  combined gates, independent review and commits. Record paths, screenshots,
  browser evidence, the API contract and any unverified environment in
  the handoff. The next phase owns scratch training and vector comparison.

## Controller visual and ownership refinements

Read the frozen API contract in `corpus-api.md` (temporary original at
`/private/tmp/modellab-embedding-corpus-backend-api.md`) and final backend review
report when dispatched. Root owns learner docs, glossary, README and the guide
catalogue/source asset list. The draft learner guide is `docs/embedding-lab.md`.
The UI owns `/embeddings` route resolution in Guides as part of its route work.

Use the actual split counts for a compact labelled passage-count bar chart,
with numbers and names alongside colour. Do not imply that passage counts
measure bytes, unique facts or model accuracy. Give the selected question a
visual grade ribbon or compact table/grid with a named 0/1/2/3/Ungraded legend
and a direct route to the actual source passage. Preserve multiple positives.
Keep source → exact retained excerpt → stored passage a visible sequence.
The primary action on a fresh catalogue is opening the authored example;
advanced file/JSONL and pinned setup should not crowd it. Define corpus, query
and grade at first use, keep a short Why at each stage, and link to the guide
for deeper discussion and the real terminal path. No fictitious embeddings or
search scores: this increment prepares data and performs exact lookup.

The independent backend correction adds bounded catalogue information about
unavailable stored bundles. Show those errors with recovery guidance while
keeping healthy entries available; an empty healthy list must not hide the
existence of damaged records. Read the final additive response contract.
