# Phase 4A backend brief — prepare an immutable retrieval corpus

Start after the Phase 3 handoff. The inputs are the Phase 4A section of
`docs/superpowers/plans/2026-11-30-connected-later-labs.md` and the data and
increment 1 sections of `docs/superpowers/specs/2026-11-30-embedding-lab-design.md`.
Own `server/modellab/embeddings/{__init__,corpus,store,routes,authored,outpost_docs}.py`,
the app router registration, one reset collection, `examples/embeddings/prepare.py`,
its small readme and `server/tests/test_embedding_corpus.py`. Keep notes of exact
revision and runs. Phase 4B owns model kinds, tokenisers, training, job state and
checkpoint integration. This phase works without model or runtime downloads.

## 1. Define the frozen records and integrity rules

Use strict typed records, version 1. Expose `load_pair_bundle(data_dir: Path,
bundle_id: str) -> PairBundle` and a pure function returning eligible positive
and negative passage IDs for each query. Readers get a verified, read-only
snapshot. JSONL has a first header and one typed object per line.

| Row | Required record |
| --- | --- |
| `bundle` | `version:1, bundle_id, corpus_id, label, private, source_kind, source_namespace, source_revision, licence_notice, extraction, selection_policy`. Source kinds are `authored`, `local` and `outpost_docs`. Revision/notice can be null for local and must display as unrecorded. `extraction` has `version:1, max_chunk_bytes, overlap_bytes:0`. Selection policy records allowlist/review version, exclusion counts by reason and weak signal rule when applicable. |
| `family` | `id, split`. Split is `train`, `validation` or `final`. All source/passage/query rows derive split from their family. Label same-topic rewrites, sections, overlaps and paraphrases with the same family before any chunk is made. |
| `source` | `id, family_id, path, revision, licence, byte_sha256, text`. Logical POSIX relative path, strict UTF-8, original line endings, no NUL. `text` encodes back to the exact source bytes. Outpost rows also have `git_blob_oid`. |
| `passage` | `id, source_id, family_id, split, heading_path, ranges, text, text_sha256, exact_keys`. `ranges` is the ordered list of half-open original UTF-8 byte ranges copied into model text, joined with two LF characters where content was omitted. Span ends must be UTF-8 boundaries. Extraction is checked against source on import. |
| `query` | `id, version, corpus_id, family_id, split, text, inventory, inventory_sha256, coverage, answer_status, answer_source, use`. Query ID is a stable slug (logical identity), version starts at 1. At most one version of each ID per bundle. Changing its text/family/labels uses a new version for attached records. `inventory` is `all` or `split`; `inventory_sha256` hashes the sorted eligible passage IDs. |
| `judgement` | `query_id, query_version, passage_id, grade, source`. No duplicate pair. Source has `kind,label` and optional note. Kinds are `authored_teaching`, `weak_heading`, `reviewed` and `independent_human`. Preserve the submitter's declared provenance. The lab does not verify an imported independent-human claim. |
| `near_match` | `family_a, family_b, reason`. Explicit notes for potentially equivalent families. Non-identical IDs in sorted order and both must exist. A cross-split flagged pair is refused. Within a split neither may supply negatives for the other. |

Grades are exact integers `0=irrelevant, 1=related, 2=part of an answer,
3=direct answer`. Coverage `complete` requires every passage in that query's
inventory exactly once, `partial` requires some but fewer than all, and `unknown`
can have zero labels or incomplete rows, with no completeness claim. Inventory
must be nonempty. A recorded grade 2 or 3 requires `known_answer`; that status
requires at least one such grade. `declared_no_answer` requires explicit
`answer_source` for this snapshot and inventory and no grade 2 or 3. It works with
zero rows or a complete all-zero matrix. `undetermined` forbids grade ≥2 and
cannot count as no-answer. Absence of a row never implies grade 0.

Use full lowercase SHA-256 digests with prefixes `src_`, `pas_`, `cor_`,
`pair_` for IDs. Hash UTF-8 compact JSON with sorted keys, ordinary Unicode
(no ASCII escaping), finite primitives only and explicit version/type. Use
UTF-8 exact spelling for source, query, passage and IDs. Source ID hashes
namespace and logical path. Passage ID hashes source ID, extraction version,
ordered exact byte ranges and model text digest. An unchanged passage can retain
its ID if the rest of its source was edited. Changing its text or range changes
its ID. Corpus ID hashes header corpus settings/provenance, families, source
and passage records, and near-match flags, with arrays sorted by stable ID or
key. Bundle ID additionally hashes corpus ID, label, private flag, sorted
queries and judgements. Do not hash creation time, output path, absolute source
root, or import order. Verify and recompute all IDs and supplied digests on
full JSONL import and when opening the stored snapshot. Reject duplicate JSON
keys, unknown record types, nonfinite numbers, bad links and extra fields.
Reordered rows and JSON key order round trip to byte-identical canonical export.

## 2. Build, split and inspect original text

Cap at 32 sources, 64 KiB per source, 512 KiB source total, 512 passages,
200 queries, 25,000 judgement rows and 8 MiB of JSONL. Apply bounds during reads
and before expensive comparisons. Refuse publishing any canonical file larger
than the import/export cap. One build/JSONL import at a time per app.
Use shared `path_policy.confined_path` with the descriptor-relative
`downloads.safefs.Folder` readers, simple relative path components and regular
single-link files. Handle traversal, link swaps, unknown encodings and overlimit
with a bounded LabError and hint. Sources are read-only. New local bundles are
private. Plain text and Markdown are escaped when shown in the browser.

Support an explicit local root with `train/<family>/<file>`,
`validation/<family>/<file>`, `final/<family>/<file>` (one filename level, .md
or .txt), or root files as a single train family called `local`. Disallow mixed
layouts and the same named family assigned to separate splits. Optional
`sources.json` (bounded) can explicitly list only the eligible relative
paths, family/split, source namespace, revision/licence, and near-match notes.
Manifest mode never enumerates or opens unlisted files. In the conventional
layout show inferred assignments before saving, and leave absent splits empty
in an unlabelled corpus. A local folder build adds no guessed judgements.

Version-1 extraction is a small UTF-8 byte-aware, line-based reader. Identify
ATX headings outside fenced code and track their path. Skip the BOM and a
complete initial front matter block for extraction, fences, quote lines and
standalone images/HTML. Split safe paragraph content inside each section
greedily at whitespace under `max_chunk_bytes` (512, 768 default, 1024 or
1536), without overlap, with a UTF-8-safe boundary for a long uninterrupted
word. Trim outer whitespace through the ranges themselves. Do not stitch
across headings. Keep the exact range(s), raw excerpt and resulting model text.
Derive whole-token exact keys in model text with ASCII
`[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+` and identifier boundaries. Exact lookup
takes a whole typed code or a stable passage ID (after outer trim) and returns
all exact matches sorted by ID, with no semantic score.

Check source raw and normalised text hashes and passage normalised text hashes
across split assignments before deduplication. Normalise only for a duplicate
check (NFKC, case-fold, collapse whitespace). Cross-split duplicates or
explicit flags stop publication with the two family IDs and a merge/reassign
hint. Flag cross-split passage/query word trigram Jaccard ≥0.80 or containment
≥0.90 with at least eight trigrams in each, and refuse until grouped together.
Report the check's limitation on paraphrases. Within a split dedup exact
normalised passages by source path and range order before generating grades.
Retain counts. Query IDs for exact-normalised duplicates also get one canonical
entry before deriving labels; imported duplicate texts can fail with a
specific duplicate-query error so judgements are never silently moved.

Train eligibility is derived and never imported as a claim. For a training
query, a positive is a grade 2 or 3 training passage in the query family.
A negative is an explicit grade 0 training passage from a different,
unflagged family, with no duplicate or near match to a known positive.
Related, unjudged, additional positive, validation and final passages never
enter the negative pool. Reject any query submitted as a training example
with no positive or no usable negative. Represent the intent explicitly as
`use: train_example | evaluation` on query rows. Unlabelled, partial and
no-answer evaluation rows may be from any split and remain usable for review.

Preview captures a corpus ID, computed summaries and up to three sample
chunks, with optional `previous_bundle_id` for the retained/changed passage
counts and number of prior grade rows whose passage no longer exists. Save
rebuilds, comparing `expected_corpus_id` before publishing. A changed
selection returns `409 corpus_changed` and asks for a new preview. Old
bundles remain valid and inspectable. A new snapshot starts with its own
matching labels. No implicit label transfer, no-answer carry-over or grading
coverage inheritance. Unchanged IDs can be used in a new judgement file
explicitly bound to the new snapshot. A stale file gets a mismatch with the
actual corpus ID and instructions to re-grade changed passages.

## 3. Ship this original authored lesson

Record `source_revision: authored-1`, lab project MIT notice and
`source_namespace: modellab-field-station`. One short Markdown source per row,
under its assigned family. Use these original one-paragraph bodies. Each is a
single passage at the default boundary. Derive real passage IDs at build time.

| Split / family | Source slug | Passage |
| --- | --- | --- |
| Train / brine-pump | primer | BRINE-410: Close the drain, pour 200 ml of clean brine into the priming cup, then turn the handle twice before switching on. |
| Train / brine-pump | checklist | Before powering BRINE-410, shut the drain and add 200 ml of clean brine. Give the handle two turns by hand. |
| Train / brine-pump | rinse | BRINE-401 rinses the sample tray. Leave its drain open and rinse the lid with plain water. |
| Train / river-radio | reset | RIVER-208 stores unsent observations. After reconnecting, hold Send for three seconds to replay those kept readings. |
| Train / river-radio | queue | On a RIVER-208 panel, the square counter shows observations still waiting to be sent. |
| Train / roof-vent | frost | After the blue frost marker appears, close VENT-071 to the first latch and leave the lower grille open. |
| Train / roof-vent | hinge | The second latch on VENT-071 is for access when fitting a hinge. Its lower grille has a separate catch. |
| Validation / lens-board | noon | LENS-503 uses a short noon shadow to align its dial. Turn the wide mark until it meets the tip of the shadow. |
| Validation / lens-board | shade | Record LENS-503 readings after you remove the shade cover. Store that cover under the board. |
| Validation / chart-drawer | sleeve | Place damp CHART-116 slips in the loose sleeve before you close the shallow drawer. |
| Validation / chart-drawer | dry | CHART-116 paper dries in the open rack. Move it to the labelled drawer the next morning. |
| Final / deck-tally | register | Enter DECK-302 arrivals in the green register. Mark the line with a circle if the deck was wet. |
| Final / deck-tally | counter | The DECK-302 handheld counter measures morning arrivals. Its transfer sheet uses circles beside wet entries. |
| Final / filter-shelf | rack | FILTER-806 replacement pads wait on the upper shelf. Put used pads in the checked tray beside its lower rail. |
| Final / filter-shelf | stock | The FILTER-806 pad label shows stock and a shelf letter. Lower-rail trays have red labels. |

Ship seven known-answer queries below and one validation no-answer. Matrix
covers all 15 passages for each query. All cells not listed are explicit zero,
source `authored_teaching / Model lab field-station lesson v1`. Use the same
author source for the inventory-level no-answer. First three are train
examples and preserve both grade 3 priming answers.

| Query | Family | Nonzero grades by source slug |
| --- | --- | --- |
| How do I fill and prime the brine pump before powering it? | brine-pump | primer 3, checklist 3, rinse 1 |
| How does the field radio replay stored observations? | river-radio | reset 3, queue 1 |
| How should the roof vent be latched when frost appears? | roof-vent | frost 3, hinge 1 |
| Where should the noon shadow meet the dial mark? | lens-board | noon 3, shade 1 |
| Where do I put damp chart slips before shutting the drawer? | chart-drawer | sleeve 3, dry 1 |
| How do I mark arrivals when the deck was wet? | deck-tally | register 3, counter 2 |
| Where do new and used filter pads go? | filter-shelf | rack 3, stock 2 |
| What colour lamp warns about a jam in CHART-116? | chart-drawer | none, declared no answer |

Expected authored counts are 15 passages, 7 families (3/2/2), 8 queries and 120
grades. `BRINE-410` finds the two correct passages and skips `BRINE-401`.
A paraphrase query gives an empty exact lookup while its saved relevance grades
are still inspectable. No authored fixture is described as independent evaluation.

## 4. Stage the narrow pinned Outpost documentation input

The local object exists at `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`. A metadata-only
inventory reports 91 tracked .md files and 1,289,315 bytes under `docs/`. The
MIT licence expressly covers the software and associated documentation. Its
`LICENSE` blob is `c02b0d0c04f3a1fa4643d630c44995f3517389a4`, 1,068 bytes.
Copy that notice to stage. This is an original-document weak supervision input.

The committed selection manifest may consider only these exact paths under
`docs/`. The table is a maximum path set of 14 files (82,754 bytes), grouped
before section extraction. No glob is eligible.

| Split / family | Exact eligible path candidates within docs/ |
| --- | --- |
| Train / maps | map-getting-around.md, map-styles.md |
| Train / reading | epub.md, ocr.md |
| Train / weather | weather.md |
| Train / household-records | household-papers.md |
| Validation / maintenance | downloads-and-tasks.md, storage.md, updating.md |
| Validation / orientation | tools-compass.md, tools-solar-clock.md |
| Final / messages | contacts.md, messages.md |
| Final / garden | garden.md |

Before freezing the implementation, review only these bounded pinned blobs.
If a blob itself contains protected or uncertain embedded material, exclude the
whole blob from stage and export since source records retain the original bytes.
Record each retained ATX heading path (and occurrence index when repeated),
family, blob OID, byte size, and a subsection exclusion note for uncertain
embedded material. Reject the entire section if its origin or role is unclear.
The initial planning scan checked these path identities and headings only.
Exclude every other path with count, in particular search and evaluation
write-ups, development notes, tests, prompts, question suites, scores, images,
books, and any unlisted or suspected embedded content. Never open sealed
evaluations, compare text to a sealed set, load the working tree docs, or run a
sibling service. The manifest and chosen section scope must be independently
reviewed before using the result. Report actual selected/excluded files,
sections, chunks, families, queries and eligible training counts after the run.

Only the local terminal `stage-outpost --repo <trusted-local-checkout>` invokes Git.
Resolve the pin's tree metadata and intersect exact allowlisted regular .md
paths before opening any blob. Use argv (no shell), fixed pin, local environment
without inherited Git settings, no hooks, no replacement objects, no optional
locks/lazy fetch or network protocols. Use a bounded timeout and length check.
For each selected OID, verify byte count, Git object digest and SHA-256.
Store selected bytes, notice and recorded manifest atomically under
`<data>/embedding_corpora/staged/outpost-docs`, separate from the repository. API
only opens this staged snapshot, checks it against the compiled path/section
policy, and reads no external Git state. If the pin or staging is unavailable,
report the exact local preparation command. Never fetch a missing object.

Derive one weak query from each approved heading, versioned `weak-heading-v1`,
and appropriate positive section-body chunks. Remove heading lines and a
repeated standalone normalised document title/heading. Omit a weak positive if
the full heading phrase survives in its body or if the body is too short
(<40 bytes after trimming). Known equivalent sections stay in the same family.
Multiple usable related chunks of the same heading remain known positives.
Grade the weak heading positives 2 with `weak_heading`; train negatives require
an explicit reviewed family-pair table and per-query rejection of candidates
that answer the heading, overlap, or carry unresolved third-party context.
Start from explicitly reviewed unrelated family pairs such as maps ↔ reading
and weather ↔ household records. Record reviewed-zero provenance, skip
ambiguous items and decline weak training rows with no usable negative.
Use the separate validation/final passage inventories with partial coverage,
and keep headings without a supported positive out of the scored query list.
Report exclusions as actual counts, without making relevance claims for
ungraded passages.

## 5. Serve the same objects through local storage, API and CLI

Use `<data>/embedding_corpora/bundles/<pair-id>.jsonl`, type-check IDs before
path use; private mode, existing descriptor safe named writes, atomic
publish/reuse. Failed validation or write leaves no new visible bundle.
Identical concurrent imports converge on one ID. Protect lab-owned collection
from links and add only `embedding_corpora` to reset allowlist. Synchronous
requests remain in the existing reset gate. No new background worker, task
queue, app configuration, reset UI branch, source or archive deletion.

All routes under `/api/embeddings/bundles`; follow existing LabError responses
and use `Cache-Control: no-store` for content. Use named responses in the report.

- `GET /` lists summary cards (limit ≤50 with stable continuation). `GET /{id}`
  adds selected origin, extraction, split/source/passage/query/training-eligibility
  counts, coverage and exclusion summaries. Return only allowed display labels.
- `POST /authored` creates or reuses the default authored lesson.
  `POST /preview` and `POST /prepare` accept strict discriminated body
  `{kind: local, root, max_chunk_bytes, previous_bundle_id?}` or
  `{kind: outpost_docs, max_chunk_bytes, previous_bundle_id?}`.
  Prepare also requires `expected_corpus_id`. Return prospective summary or the
  saved bundle summary with its ID, respectively.
- `GET /{id}/passages?split=&source_id=&after=&limit=` (≤20) lists rows with
  stable ID/heading and a short preview. `GET /{id}/passages/{passage_id}` returns
  the selected full chunk, exact byte ranges and a bounded original excerpt with
  absolute source-file byte base. `GET /{id}/queries?split=&after=&limit=` lists the
  queries. `GET /{id}/queries/{query_id}` adds exact declared answer/coverage,
  judgement sources, sparse grade rows and eligible candidate IDs.
- `POST /{id}/exact-lookup` takes `{text, split?}` (128 UTF-8 bytes) with
  selected scope. It returns `{bundle_id, mode: "exact_id", matches:[passage rows]}`.
  Cap rows to max passage count and keep tokens/query text out of URLs.
- `POST /import-jsonl` streams and bounds raw NDJSON (8 MiB total, strict UTF-8).
  Full format is above. In label-only format header
  `{type:"labels",version:1,base_bundle_id,corpus_id}` and query/judgement rows
  replace the labels onto the exact copied corpus. Every new label-only bundle
  has `private:true`, including a bundle based on the public authored corpus.
  Question text and judgement labels or notes can contain private material.
  The base keeps its privacy setting, and label-only import cannot declassify it.
  A verified full canonical export/import round trip preserves its recorded
  privacy flag and ID. Canonical export always produces full format.
  `POST /{id}/export` accepts `{confirm_private:false}`. For private bundles
  require explicit true before returning an attachment containing copied
  sources, questions and judgement records. Full imports claiming authored
  or pinned provenance must match the built-in authored corpus or compiled
  pinned source/section policy. Local imports must retain `private:true`.
  A rejected provenance claim never changes the hashes.
- Terminal `examples/embeddings/prepare.py --data-dir <path>` subcommands
  `authored`, `preview-local`, `prepare-local`, `stage-outpost`,
  `preview-outpost`, `prepare-outpost`, `import-jsonl <file>`,
  `export <id> <file>` and `lookup <id> <code>`. Reuse the exact backend
  functions, require `--expected-corpus-id` after mutable previews and
  `--confirm-private` for private export. JSON summaries to stdout, useful error
  to stderr, nonzero exit on refusals. Select output paths explicitly, refuse
  replacing existing exports. No server, training, network or extra manifests.

## First red and acceptance

1. First red pure/API test creates the authored fixture in an empty lab and
   expects 15 passages, eight queries, 120 grades, two exact matches for
   BRINE-410 and disjoint family splits. Round-trip to a second empty lab via
   reordered rows and require the same corpus/bundle/passage IDs and canonical
   bytes. Copy local Markdown, preview, change a boundary and confirm an old
   preview cannot publish or attach stale grades.
2. Require test coverage for UTF-8 ranges with BOM, CRLF and multibyte text,
   malformed JSONL/grades/foreign keys/duplicates, identical opposing splits,
   flagged overlaps/paraphrases, near and grade-1 negative rejection, multiple
   positives, no usable negative, explicit query-only no-answer, all-zero
   complete and incomplete/unknown round trips. Test a relabel with stable
   corpus ID and new bundle ID. Verify that a label-only import based on the
   public authored corpus is private, requires export confirmation and retains
   privacy and ID on a full round trip. Check bounded links/imports and reset
   retaining source files. Verify no partial bundle after failure.
3. Simulated Git fixture records all requested OIDs and fails if any unallowed
   blob is read. Exercise real pinned CLI staging with permitted inputs after
   review and a disposable data root, record actual counts and stop before
   any model training. Separately exercise authored and local import, exact
   lookup, export and reimport in two disposable roots; compare canonical bytes.
4. Run focused pytest and existing reset/storage regressions. Use explicit
   current-checkout PYTHONPATH and the provided locked offline environment.
   Report cases, outcomes, stored schema, measured limits/counts, actual CLI
   outputs and any excluded evidence in the handoff. The Phase 4 controller
   owns full gates, docs, commit and release decisions.
