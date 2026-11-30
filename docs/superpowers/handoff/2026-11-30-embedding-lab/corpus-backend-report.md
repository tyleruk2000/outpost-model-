# Phase 4A backend handoff

Base `main` at `dde4bf0`. Implemented the prepared corpus, local JSONL storage,
authored teaching example, pinned documentation compiler and explicit CLI. The
backend API shapes are in `/private/tmp/modellab-embedding-corpus-backend-api.md`.
The controller owns independent review, the frontend, complete gates, commit
and rollout.

## Files and saved format

- `server/modellab/embeddings/corpus.py` contains strict frozen typed records,
  canonical hashing, a small byte-aware line-based reader, family overlap
  checks and derived training eligibility. Public Python readers are
  `load_pair_bundle(data_dir, bundle_id)` and
  `eligible_candidates(bundle, query_id)`. Their snapshots contain immutable
  tuples and frozen typed records.
- `authored.py` builds the original MIT field-station teaching lesson.
  `local.py` copies explicitly selected regular single-link UTF-8 Markdown and
  text. The conventional reader derives family IDs before extraction. A
  `sources.json` allowlist reads only the named logical paths, supports
  revision/licence and records overlap flags. Absolute selected roots are
  absent from bundle records and responses.
- `outpost_docs.py` and the byte-identical compiled
  `outpost-selection.json` enforce the reviewed source, licence, heading scope
  and directed negative rules. The Git control directory and config are
  isolated. Commands use fixed argv, disabled file/network protocols and
  replacement objects, a 10-second bound per command and bounded stdout. Tree
  verification for all 11 entries precedes any explicit blob request. Git
  receives exactly the ten retained document OIDs and the original MIT notice
  OID. The sibling working tree is never a document source. Existing local
  objects are required. Stage stores a new private directory atomically after
  verifying Git blob digests, SHA-256 and lengths. API preview reads the
  lab-owned stage only.
- `store.py` verifies JSONL, reproduces source/passage extraction and checks
  identity every time a stored snapshot opens. Files are written with mode
  0600 under `<data>/embedding_corpora/bundles/<pair-id>.jsonl`. Descriptor-safe,
  exclusive atomic rename converges for identical concurrent imports. The
  existing reset allowlist now includes `embedding_corpora` and no original
  sources. The route holds one app build slot through the POST body and work.
- `routes.py` and `views.py` provide summaries, bounded pages and original
  passage slices. All successful content responses use `Cache-Control:
  no-store`. `examples/embeddings/prepare.py` uses these same functions.
- Import/export uses UTF-8 compact sorted-key JSON with one typed record per
  line. Header first, then family/source/passage/near_match/query/judgement
  records sorted by their agreed identities. Full origin and integrity claims
  are verified before publication. A label-only header binds the exact base
  and corpus IDs, replaces grades on a new private bundle and requires new
  question versions for changed records. Public authored and pinned bundles
  are accepted only for their exact built-in labels. Local inputs, and all
  label-only imports even from public bases, are private and require explicit
  export confirmation.
- Storage caps are 32 sources, 64 KiB per source, 512 KiB original source
  bytes, 512 passages, 200 questions, 25,000 grades, 8 MiB canonical and
  uploaded JSONL, and 512 KiB per JSONL line. The direct local manifest cap
  is 64 KiB, or 4,096 scanned entries in conventional mode. Chunk choices
  are 512, 768, 1,024 and 1,536 bytes. Original excerpts are capped at
  4,096 bytes. Labels use a 2,048-byte maximum question. The whole exact ID
  request uses up to 128 UTF-8 bytes. API catalogue pages are limited to 50,
  with source passage and question pages limited to 20.

## Implementation rulings and evidence boundaries

- Explicit family flags, exact normalised text and overlapping word trigrams
  can catch copying across splits. Notes are required for known paraphrases.
  Known positives can include multiple answers. Grade-1, missing evidence,
  weak-heading zeros, other splits and families flagged with any known
  positive cannot serve as training negatives. A negative near-matching any
  known positive is also excluded.
- Markdown extraction removes the initial BOM/front matter for extraction,
  skips fences, quote lines and standalone images/HTML blocks, and keeps
  original bytes for the spans that survive. The byte-aware splitter packs
  whole paragraphs when they fit and splits long paragraphs at whitespace or
  a whole UTF-8 character. It flushes before combining source ranges whose
  original interval would exceed the excerpt cap. Source bytes remain
  unchanged in the record, even when omitted from the passage.
- The pinned plan reviews direct section bodies, including selected child
  sections with their own exact selector. It never expands a parent into
  descendants. Positive evidence is weak heading grade 2 and includes
  short-body/heading leakage checks, plus explicit omissions for unsupported
  fragments. Grade zero uses a separate direction and exact source-range
  approval. A new resulting candidate is ineligible without a reviewed range.
  The terrain print paragraph starts at byte 3840, outside every approved
  terrain negative. The paper binder question's reviewed unrelated match is
  specifically the route introduction at bytes 43–293. All counts of omitted
  candidates are per directed query/candidate-chunk pair.
- The pinned licence and documents are copied for this explicit local lab
  input. No source link was opened. Excluded paths, any sealed evaluations,
  working tree docs, live Outpost data and the owner's lab remain untouched.
  This is development evidence. An imported independent-human declaration
  remains a declaration recorded by the submitter.

## Real pinned counts and terminal evidence

Local revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. Reviewed compiled
selection SHA-256
`1c928beeab9b7a974ec0f6f1f3050c286d0e5e862c55217831c3806c99cca8d5`.
The pinned metadata inventory is 91 Markdown files, 1,289,315 bytes.
Ten retained documents contain 57,592 bytes and 34 selected direct heading
bodies. The stage includes the original 1,068-byte MIT notice. Four candidate
documents (25,162 bytes, 34 headings) were excluded whole. Another 77 Markdown
files (1,206,561 bytes) were excluded by name. There are 43 unselected headings
in retained source files. The source/family/heading breakdown by split is
train 4/3/9, validation 5/2/22 and final 1/1/3.

| Byte setting | Passages by split | Questions | Eligible train | Weak heading grade 2 | Reviewed grade 0 | Omitted negative candidates | Omitted weak positives |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 21 / 47 / 6 | 34 | 9 | 62 | 14 | 7 | 12 (11 unsupported fragments and one under 40 bytes) |
| 768 | 13 / 32 / 3 | 34 | 9 | 45 | 9 | 5 | 3 |
| 1,024 | 13 / 26 / 3 | 34 | 9 | 42 | 9 | 5 | 0 |
| 1,536 | 9 / 23 / 3 | 29 | 4 | 29 | 4 | 5 | 1 |

The 1,536-byte boundary puts the walking-range body and print paragraph in
one chunk. Five training queries consequently lack a permitted negative and
are left out of the query list. Published Validation and Final questions use
partial coverage. Selected passage duplicates dropped at all four boundaries
were zero. No semantic model was trained or scored during the corpus slice.

Authored exact lookup returned only `primer.md` and `checklist.md` for
`BRINE-410`. The 15 authored passages, seven families (3/2/2), eight questions,
120 authored grades and three eligible training examples exported to 50,310
bytes with canonical SHA identity via reimport. Authored bundle
`pair_7babd839245764c6fa2f41246e2b2d887073bd2942428b47a87436170b27164e`.
The default pinned bundle
`pair_3a53f65b2a1f1cd23c0e2db69e940765668bd22bea35a90b49b9710cad708659`
exported to 138,445 bytes, yielded the same bytes in a second disposable lab
without a staged folder, and performed an exact passage-ID lookup. The local
example exported to 5,257 bytes after private confirmation, reimported byte
identically and looked up `DRAIN-128`. A changed boundary produced four new
passages and removed three old IDs, and saving with the old preview ID failed.

Actual CLI outputs and IDs are in
`/private/tmp/modellab-embedding-corpus-cli-acceptance.log`. The acceptance
script there prints the disposable root and asserts the refusals, matching
IDs, byte equality and lookup results. The CLI was exercised using this
exact command from the current checkout.

```sh
PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  MODELLAB_THREADS=1 uv run --project server --offline --no-sync python \
  /private/tmp/modellab-embedding-corpus-cli-acceptance.py
```

The script calls the real terminal entry point with the same interpreter and
inherited offline environment. The review dump for the approved candidate
chunks across all four limits is at
`/private/tmp/modellab-embedding-pinned-chunk-review.txt`. It contains the
permitted original source excerpts and is intended as local review evidence.

## Server verification

Initial red expected missing routes and failed in the authored and local
cases. Further focused red checks exposed a multi-line HTML extraction gap,
weak-heading grade zero in the negative pool, and a grade zero from a family
flagged against an additional known positive. Each was corrected and rerun.

The focused gate exercises canonical import and provenance, stale boundary and
labels, private relabel/export, malformed rows, integer grade typing, explicit
no-answer with and without rows, partial/unknown grading, multiple positives,
negative filtering, exact identifier boundaries, Unicode CRLF/BOM/HTML ranges,
query/source/passage split overlaps, links, app build concurrency, canonical
size, failed publication and safe reset. Existing reset, storage, run-storage,
location and location-recovery regressions run in the same command.

```sh
cd server
PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  MODELLAB_THREADS=1 uv run --offline --no-sync pytest -n 0 \
  tests/test_embedding_corpus.py tests/test_reset_data.py tests/test_storage.py \
  tests/test_storage_runs.py tests/test_locations.py tests/test_location_recovery.py \
  -q --tb=short
```

The gate passed 149 tests in 12.46 seconds, including 43 embedding corpus
cases. Result log `/private/tmp/modellab-embedding-corpus-focused-tests.log`.
`git diff --check` also passed. Browser acceptance and the entire server suite
belong to the controller. The baseline CLI environment's installed editable
path is stale, so the commands explicitly selected the current checkout's
server package for verification. No additional dependencies were installed.

## Review fix 1

The three integrity findings reproduced on the original code. The short
normalised query/passage leak was accepted, the plain text corpus lost all
three literal markup-looking codes, and a damaged JSONL file caused the
catalogue to fail. The existing longer trigram leakage and Markdown cases
passed in the same red run. The red log records three failures and two passes
in `/private/tmp/modellab-embedding-corpus-fix1-red.log`.

- Label validation screens combined passage and query text for exact
  normalised cross-split matches before the trigram check. The short
  regression uses case differences, fullwidth characters and repeated
  whitespace to exercise normalisation.
- Plain text reads literal paragraphs, including quote-like lines, Markdown
  markers and HTML-looking content. Markdown retains its own filtering.
  The same UTF-8 byte reader tracks both formats. The paired test exercises
  code lookup, reconstructed source spans, retained original bytes and
  byte-identical canonical reimport for both formats. Extraction v1 remains
  the pre-release format. The fix applies before any owner bundles ship.
- Catalogue retrieval verifies each selected file and reports healthy
  summaries beside `unavailable` saved IDs with bounded recovery hints.
  Paging counts both groups together. A page containing only unavailable
  entries can still point to the next page. Specific detail and import
  checks continue to fail on damaged content. The original file is kept
  when a verified reimport attempts to reuse its damaged ID.
- An existing unverifiable Outpost stage now returns
  `embedding_outpost_stage_damaged` with instructions to move the lab-owned
  directory to a separate backup location before rerunning staging. The
  terminal walkthrough verified matching preview and restage refusals before
  the move, the preserved damaged bytes afterwards and the restored corpus
  ID after a fresh stage. The command did not overwrite the invalid stage.
  Recovery log is
  `/private/tmp/modellab-embedding-corpus-fix1-stage-recovery.log`.

The same focused server gate passed 153 tests in 12.44 seconds, including 47
embedding corpus tests and the existing reset, storage and location
regressions. Log is `/private/tmp/modellab-embedding-corpus-fix1-tests.log`.
The actual terminal acceptance ran again. All pinned counts, IDs, export
byte sizes and terminal evidence match the previous run. The complete output
is at `/private/tmp/modellab-embedding-corpus-fix1-cli.log`. Only the disposable
root name differs from the earlier output. The scoped patch checks cleanly
with `git apply --check --reverse`, and `git diff --check` passed.

The new source is frozen for independent rereview. Before and fix-only
patches are `/private/tmp/modellab-embedding-corpus-fix0.diff` and
`/private/tmp/modellab-embedding-corpus-fix1.diff`. The updated catalogue and
damaged-stage API responses are documented in the temporary API contract.
No live service, owner data or sibling working-tree content was changed.

## Guide API integration

The full server gate found one guide catalogue mismatch. Its log records
2,544 passing tests, five skips and the failing schema parity assertion.
The guide API manifest now includes exactly the six embedding corpus GET
paths returned by the application's OpenAPI schema. The route alias with
a trailing slash stays outside the schema as intended. The manifest was
the only project file edited in this follow-up.

`server/tests/test_guides.py` passed both tests in 0.43 seconds. The three
web Guides files ran 22 tests and passed 21. The remaining catalogue test
reports unavailable links to the Embeddings screen in the README and the
corpus API handoff in the architecture guide. The shared workspace did
not yet register the Embeddings screen, and the handoff file was absent
from the explicit guide assets. Those links belong to the concurrent UI
and documentation work. The controller has the locations. The manifest
diff passed `git diff --check`.

Results are in `/private/tmp/modellab-embedding-corpus-guide-server.log`
and `/private/tmp/modellab-embedding-corpus-guide-web.log`.
