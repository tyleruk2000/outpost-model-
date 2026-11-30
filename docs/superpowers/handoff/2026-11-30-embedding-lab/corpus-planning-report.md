# Phase 4A corpus planning report

The implementation briefs are
[backend](corpus-backend-brief.md) and
[interface](corpus-ui-brief.md). They apply the
approved Phase 4A and embedding design. Product implementation follows the
Phase 3 gates.

| Approved requirement | Ruling used in the briefs |
| --- | --- |
| Immutable corpus and labels | Canonical typed NDJSON. Source identity follows logical path and namespace. Passage identity follows exact source byte ranges and model text. Corpus and labelled bundle IDs distinguish source revisions from new judgement records. Changed previews refuse publication; changed boundaries cannot inherit labels. Query-only and all-zero no-answer cases round trip explicitly. |
| Imported question privacy | Label-only import creates a private bundle even on a public base. Private export requires confirmation for copied sources, questions and judgement records. Full canonical round trips preserve privacy and identity. Imported provenance, including an independent-human claim, is recorded as declared by the submitter. |
| Splits and training eligibility | Families receive assignments before extraction. Exact-normalised and bounded lexical near-match checks supplement explicit family flags. Eligible train rows have at least one grade-2/3 in-family positive and one explicit grade-0 unrelated train-family negative. Untested neighbours and other positives stay out of the negative pool. |
| Authored lesson | Supplies exact original text, eight query rows, three train examples, multiple valid answers, a confusing adjacent code and one explicit no-answer. The expected 15 passages and 120 grades are fixture requirements. Actual measurements wait for implementation. |
| Pinned Outpost docs | The staged local object at `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92` was available for bounded path and heading checks. Current metadata reproduces 91 Markdown files and 1,289,315 bytes; the MIT notice is 1,068 bytes. The plan pins a 14-file maximum across eight families, 82,754 bytes. Implementers review precise section entries before staging and report measured retained/excluded counts. CLI reads only the fixed tree and approved blobs. The app reads copied, verified stage. |
| User entry points | Explicit authored/local/pinned/JSONL actions, source-byte preview, saved grades and exact code/ID lookup. CLI and app share code. Registry and queue remain phase 4B. Reset deletes only the new lab-owned collection; existing active-request and reload paths cover it. |
| Verification | Includes meaningful first-red cases, terminal round trips and real browser use on a disposable lab, with 390 px and keyboard checks. Authored/local paths have no artifact prerequisites. Pinned verification needs the reviewed manifest and offline local Git objects already observed. |

Read-only planning accessed the pinned licence and bounded human-facing
documentation candidates for headings. No sealed evaluations or sibling service
were opened. No product files, tests, builds, data or runtime were changed.
