# Changed-note Knowledge experiment

Built for lab-djc.5 on the guided evidence plan. The public route is
`/knowledge/changed-note`. The coordinator owns its route and guide catalogue.
The learner guide is [Change a note, then ask again](../../changed-note-experiment.md).

The web lesson uses ordinary dataset creation, snapshot preview and prepare,
word search, saved native pinning or explicitly connected local Ollama,
prompt preview and comparison. There are no changes to the server runtime.
The default note editions and unrelated garden note are real text files in
`examples/changed_note/`. A ready imported dataset can replace any edition.
A user must explicitly check private-source and arm consent. No provider
connection, dataset creation, model run or generation is triggered by entering
the lesson or reopening historical evidence.

The question, model identity, BM25/top two search, native require-fit policy,
eight-token budget, temperature zero and seed zero are fixed after setup.
The original and deliberately stale arms use the same saved snapshot. A new
snapshot becomes active only after its completed job's result matches the
reviewed dataset, snapshot ID and digest. Failed and mismatched publications
preserve the old copy. Selecting the already active dataset cannot masquerade
as a refresh. The lesson retains one experiment in mounted component memory.
The ordinary Knowledge catalogue retains saved evidence when the lesson closes.
Selected historical pairs are read by ID and checked for source, search,
question and model associations and the lesson's fixed settings. No private
text is stored in the URL or local/session storage.

Each paired generation actually runs both the no-passages control and the
passage-conditioned input. The live results table and linked full receipts
show the actual outputs. Learner predictions stay with the in-tab arm. Native
input inspection uses the recorded first window and exact token IDs, with an
explicit UTF-8 byte-span check on the authored digit. Provider token windows
remain unknown for Ollama. Small native contexts may fail before generation;
the saved search can still be kept. Removing Falcon from the new edition
leaves Garden present and can produce zero eligible passages. A separate
model-only generation requires preview and a deliberate click. Nothing
re-trains or modifies an existing run or removes a historical source.

The source comparison matches unique source/document/split identities and
compares recorded content digests. Ambiguous identities, flattened sources and
renames do not receive guessed mappings. Imported conflicting passages can
both appear in a top-two result; the lesson makes no claim that the model
resolves a disagreement.

## Focused verification

- Web regressions: changed-note suite passed eight tests, including all live
  editions, a failed refresh, GET-only reopening, private confirmation reset,
  identical effective IDs, changed/added/removed/ambiguous source labels,
  and unknown or omitted digits. Regression-first runs failed on the missing
  implementation, unreported unknown digit and false refresh of an identical snapshot.
- Real local native fixture: `cd server && .venv/bin/pytest -q -n 0 -s tests/test_changed_note_experiment.py`
  passed (7.06 s). The original and stale searches supplied the 3 text, and
  the refreshed search supplied the 5 text to the native model's decoded
  first window. Its eight-token with-passages replies were the same in all
  three arms; correctness is not asserted. The empty deletion search left
  the old receipt intact and the saved checkpoint's SHA-256 unchanged.
- Focused typecheck passed before parallel Chat edits. The next check reported
  only a concurrent Chat test type error, communicated to the coordinator.
- Browser journey authored in `e2e/changed-note.spec.ts`. The coordinator
  owns its real browser execution, screenshots, integration gates and review.
- Testing used temporary data only. The focused run exercised an actual
  native GPT. A live installed Ollama model was not exercised by this worker;
  the existing connection, local-only attestation and digest checks are reused.

The optional continued-training comparison remains outside the approved lesson.
There is no automatic account connection or note synchronisation.

Final focused run after the adjacent changes: all 28 Knowledge web tests and
the full TypeScript check passed. The changed-note, Knowledge sources, native
generation and workflow server tests passed together (41 tests in 39.97 s).
The fixture checks and browser test do not require an owner run or documents.

Historical pairs also reject different chunk lengths/overlap or BM25
normalisation, k1 or b. Average document length can change with an edition's
contents. The added regression brought the Knowledge web total to 29 passing
tests, including nine changed-note tests; typecheck and the documentation
link/glossary gates passed on the latest tree.
