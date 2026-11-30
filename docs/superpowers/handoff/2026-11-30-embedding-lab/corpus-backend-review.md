# Phase 4A backend independent review

Reviewed the frozen backend against `dde4bf0`, the Phase 4A backend brief
and independent pinned-source approval. The reported regression gate passed
149 tests, including 43 corpus cases, in 12.46 seconds. I read the tests and
ran only the small disposable probes below. No live service or Outpost path
was used.

## Findings

- **[P2] Detect short exact question/passage leakage across splits.**
  `server/modellab/embeddings/corpus.py:587–591,627` compares exact texts
  among questions, then checks the combined question/passage records only
  through a minimum-eight-trigram heuristic. A validation question equal to
  the train passage `Short copied sentence.` passed label-only import in
  a real disposable API probe. This is byte-for-byte leakage, within scope
  even for short topics or labels. Apply the existing exact-normalised
  split guard to the combined question/passage records before the heuristic.
  Add a short reproduction alongside the existing longer overlap case.
- **[P2] Preserve literal markup-looking lines in plain text.**
  `server/modellab/embeddings/local.py:215–217` calls the Markdown
  extractor for both .md and .txt. In a disposable real API probe a plain
  text file containing literal `> PRINT-122 ...` and
  `# PRINT-566 ...` status lines silently lost both codes from the
  resulting passages. The first line was treated as a quotation and the
  second as an empty heading. Select a literal byte-aware paragraph reader
  for .txt, retaining these and HTML-like text as source content. Keep .md
  filtering. Exercise exact lookup, reconstructable UTF-8 byte spans,
  original source bytes and round-trip identity for both extensions.
- **[P2] A corrupt bundle hides healthy catalogue entries.**
  `server/modellab/embeddings/store.py:309–322` and
  `server/modellab/embeddings/routes.py:115–117` load each listed bundle
  inside a catalogue response. One damaged JSONL raises to the route,
  so the entire list returned 400, even though a healthy bundle's
  detail returned 200. Preserve healthy entries and expose bounded
  per-ID unavailable/corrupt information with recovery, following the
  existing catalogue conventions. Keep identity checks on direct detail,
  import and publication. Do not overwrite a corrupt immutable file.
- **[P3] Point to usable recovery for an existing broken Outpost stage.**
  `server/modellab/embeddings/outpost_docs.py:50–54,205–209` tells the
  person to stage again after a blob mismatch, but exclusive publication
  validates and retains the same broken stage on every retry. A
  single-byte change in a disposable staged file produced the same 409 on
  preview and on restage with verified original bytes. Keep non-destructive
  exclusive publication. Return a structured hint that explains how to
  move aside the lab-owned stale stage and rerun staging, or supply an
  equivalently safe explicit repair. This operation must never touch its
  Outpost source.

## Scoped evidence and checks

- Strict UTF-8 NDJSON rejects duplicate keys, unexpected typed fields,
  nonfinite numbers, incorrect version/types and mismatched identities.
  A full import reproduces the expected source/extraction corpus before
  attaching checked labels. Label-only imports bind to the precise old
  bundle and corpus and require newer query versions for changed
  content/grades. Preview/save rebuilds the exact corpus and detects changed
  passage boundaries. Local and relabelled bundles remain private.
  Public origin claims require the exact authored or pinned binding and
  labels. Unverified imported provenance is a declaration. Private export
  checks explicit confirmation before producing source/question/grade bytes.
- Exact inventory, grade and answer-state consistency are enforced. Missing
  grade is distinct from zero. Query-only explicit no-answer and complete
  all-zero examples remain representable. Negative eligibility excludes
  weak-heading zeros, grade 1, unjudged rows, other splits, same-family
  material and near matches or flags against any known positive. The
  authored scenario preserves both valid priming answers.
- Selected local source paths use confined roots and descriptor-relative
  folder/file opens. Individual files reject symbolic links, hard links and
  unsafe identity changes; uploads and canonical writes are bounded. The
  one app build slot includes the body read. Exclusive publication makes
  identical writes converge, and the reset allowlist names the lab-owned
  collection only. Valid .md passages retain original half-open byte spans.
- The compiled selection checksum matches the independently reviewed
  selection. Git gets only the ten retained blobs and MIT after exact tree
  preflight, with isolated Git control and bounded local commands. The app
  reads only verified lab copies. The pinned grading compiler uses exact
  approved chunk ranges, actual overlap checks and explicit omission of
  unsupported positive fragments. It does not promote whole families or
  entire candidate sections into negatives. At 1,536 bytes the terrain
  passage includes a print paragraph, leaving five train questions without an
  eligible negative. The compiler omits those queries.
- I independently reopened the isolated stored pinned outputs and checked
  all saved grade-zero ranges against the approved byte ranges. At 512,
  768, 1,024 and 1,536 bytes respectively, the stored results are 74, 48,
  42 and 35 passages, 34, 34, 34 and 29 questions, and 9, 9, 9 and 4
  train-eligible queries. Grade 0/2 counts are 14/62, 9/45, 9/42 and 4/29.
  These are measured corpus outcomes with weak/agent-reviewed development
  labels. They establish no trained ranking result.

**Specification verdict** • Changes requested for exact split integrity and
plain-text extraction.

**Quality verdict** • Changes requested for catalogue isolation and staged
recovery as well. The core immutable identity, provenance, pinned lab-only
scope, eligibility and passage byte evidence otherwise passed review.
