# Phase 4A pinned Outpost selection review

**Verdict** • Approved for the bounded source-selection and staging contract.
The nine negative candidates are approved as directed candidates for review
after chunking. Final relevance and training-eligibility counts remain to be
measured.

Inspected `outpost-selection.json` and its
companion report against section 4 of the backend brief. Manifest SHA-256 is
`1c928beeab9b7a974ec0f6f1f3050c286d0e5e862c55217831c3806c99cca8d5`.
An independent read-only check at commit
`2ff2e7f16f9c621bedce2c154d15fdc171b2ce92` checked tree entries, Git blob
digests, byte lengths and SHA-256 for the 14 named candidates and original
1,068-byte MIT notice. Tree metadata confirms 91 pinned Markdown paths and
1,289,315 bytes. The approved candidate set is exactly the brief's 14 paths
(82,754 bytes). No unlisted blob, external link, working-tree document or
sealed evaluation input was opened.

- The retained paths are regular files and match their original family and
  split assignments. Four whole-blob exclusions account for 25,162 bytes.
  Their retained-byte policy would otherwise export lines with quoted or
  uncertain embedded third-party material. The remaining 77 pinned Markdown
  paths were excluded by name before opening.
- The ten retained paths account for 57,592 original bytes and 34 selected
  headings. An independent, fence-aware ATX scan checked each exact heading
  path, line and one-based occurrence, including all 43 unselected headings
  in those paths. The split counts match the manifest. Train has four files,
  three families and nine headings. Validation has five files, two families
  and 22 headings. Final has one file, one family and three headings.
- The nine candidate edges each name an exact selected query section and a
  selected section in a different training family. The candidate bodies are
  limited to EPUB readability, an introduction to trip planning, and walking
  range over terrain. The narrow scope matters for the paper-binder query.
  Its reviewed route introduction ends before any child heading. The terrain
  section contains a print paragraph outside that candidate edge. Mere
  co-membership in maps, reading or household records cannot assign a grade.
- Keep full case-sensitive heading paths and direct-body boundaries when
  implementing the compiler. Staging opens only the ten retained document
  blobs plus the licence. Recheck positive support, title overlap, duplicate
  families, and each proposed negative on the actual chunk text and ranges.
  Record only surviving reviewed zeroes and omit ambiguous chunks or train
  queries left without a usable negative. If a new chunk boundary changes a
  candidate, it needs its own eligibility check. Mark agent review as
  development evidence, and compute coverage from the frozen inventory and
  its actual labels. The final split stays out of model and setting selection.

The verified quantities here are source bytes, file identities, section
selectors and directed candidate scopes. Chunk totals, accepted labels,
coverage and train-eligible query counts require the implemented run. No
staging, product code, tests, runtime, network or Outpost writes were involved.
