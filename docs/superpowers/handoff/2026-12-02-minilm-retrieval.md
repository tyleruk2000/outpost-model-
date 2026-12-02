# Phase 4E development retrieval evidence

Lab-lf3.5 compares exhaustive passage cosine and the unchanged Outpost hybrid
route. Every arm has the same frozen questions, inventory and grades within
its experiment. These results describe public development fixtures.

## Frozen inputs and model evidence

- Source receipt `491722a2d32d66a705c12edffd07ccf956046ae69a230dece2777080605610ae`
  and protocol `2932b5c58db014b66c8f24a15ba28f5be91c834d21bafdd217e12a09cab00efd`
  were set before model measurements. A source-only repeat reproduced all
  four input hashes and the private stage exactly.
- The documentation validation has 22 queries, 32 passages, 29 known
  grades across 704 candidate pairs and zero declared no-answer queries.
  The authored validation has three questions, four passages and all 12
  grades. One question declares no answer. Both exclude final rows.
- Outpost commit `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92` supplied 174
  mixed rows. Exact tags removed 20 historical held-out and eight retired
  blind rows before staging. The two separately sealed sets were unopened.
  Among the 146 ordinary queries, 137 have patterns, 129 have a positive
  fixed ideal and 127 have a known grade of at least 2. Four explicitly
  declare no answer. Four separate rows expect no meaning-only result for
  nonsense text.
- All eight Outpost processes had the same ordered current chunk identity
  `274a0043e3366f3243360ce428510b3181451ca17fd22cafa32cc81046587d40` for
  237 non-empty chunks in 83 own entities. The unchanged pinned app ran
  against native SQLite 3.54.1 with Node 26.13.1 ABI 147, Darwin arm64.
  The application and package-closure receipt is
  `6236a8dcd7f57f472d4d1fa2491b4ba39f4ffa053f5a6eb25598c0d29c8002c0`.
- The scratch run `b40d42a02317` trained on the authored training split
  with seed 7 for 24 updates. The FP32 tuned model uses A3 lineage
  `6706de1b136aade3fc9288b89b8e6f241f0e00482e71d4c579b0dd745b2f927f`.
  The unchanged worker reopened the original passing per-channel 4D
  candidate `minilm-onnx-4f387c37375252c740bfb7b573deaa3d1e1bdfaa04bb5c4654f2272964baeab3`
  with compatibility report
  `a7aca0804242646847af1da4629e1b4d2a1fb982a78dcc09f77434ac459ad1b8`.
  The separate per-tensor conversion failure remains intact with report
  `c8284a16d02c7c2b50605a5d60ee6063534b2ab1205bac51cbc6df3c263671a0`.

## Full cosine on the two validation inventories

All seven arms measured the same 61 distinct input rows. Vector hashes,
widths, retained/omitted text evidence and ranked IDs stay in the raw
observations. The success columns count queries with a known grade ≥2
answer in the first three.

| Arm | Docs known-gain nDCG@5, 22 eligible | Docs success | Authored known-gain nDCG@5, 2 eligible | Authored success |
|---|---:|---:|---:|---:|
| Scratch initial | 0.254 | 4/22 | 0.534 | 1/2 |
| Scratch update 24 | 0.227 | 7/22 | 0.534 | 1/2 |
| Base PyTorch | 0.799 | 21/22 | 1.000 | 2/2 |
| Tuned PyTorch | 0.822 | 21/22 | 1.000 | 2/2 |
| Tuned float ONNX | 0.822 | 21/22 | 1.000 | 2/2 |
| Shipping q8 | 0.800 | 21/22 | 1.000 | 2/2 |
| Tuned per-channel q8 | 0.812 | 21/22 | 1.000 | 2/2 |

Documentation nDCG wins/ties/losses were 5/11/6 for scratch
initial→trained, 2/18/2 for base→tuned FP32, 0/22/0 for tuned
PyTorch→float ONNX and 2/19/1 for shipping→tuned q8. Every q8
known-match success result tied. The authored scratch arms swapped one
win and one loss at equal aggregate nDCG. All authored arms had 2/2
recall@5. At the predeclared raw cosine floor of .46, both scratch arms
and zero MiniLM arms returned an accepted passage on the one authored
no-answer query. Recall and the no-answer measure are unavailable on
the documentation inventory. Unknown grades remain unknown.

## Actual hybrid policies

The pinned route received all ordinary questions in source order through
Fastify injection. Limit 20, first page, no kind or tag filters, reference
excluded, exact and loose off. The shipped
`built-in:all-MiniLM-L6-v2-q8-245889ee` ID used Outpost's .46 unanchored
meaning-only floor. The tuned ID used its original zero unanchored floor.
Both kept the common .3 floor, eight meaning-only result cap, .6 extra
gate under its lexical conditions and keyword/semantic weights of 1. The
vector index uses an integer shortlist and rescores with stored float
vectors. The route groups passages into entities, applies its fusion and
collapses titles. The saved response includes its displayed passages,
word-match spans, source signals, reasons and final score. Per-source
numeric scores before fusion are unavailable in this response.

| Metric | Shipping | Tuned |
|---|---:|---:|
| Fixed known-gain nDCG@5 | 0.8794 over 129 | 0.9115 over 129 |
| Known-match success@3 | 118/127 | 122/127 |
| Empty results on positive fixed ideals | 3/129 | 1/129 |
| Explicit no-answer false positives | 1/4 | 1/4 |
| Nonsense rows with meaning-only results | 0/4 | 0/4 |
| Corpus recall@5 | Unavailable, 0 eligible | Unavailable, 0 eligible |
| CLI pattern nDCG@5 | 0.9786 over 124/137 | 0.9683 over 129/137 |

Both arms have 268 known grades over 12,118 candidate pairs and zero
exhaustively judged queries. The fixed nDCG comparison recorded 12 wins,
115 ties and two losses, including rows 156 and 157. One explicit
no-answer query returned results in both arms. Row 172 returned one
shipping result and four tuned results. Both arms followed a spelling
offer on four questions. Raw original/scored responses preserve the actual
query. The companion CLI pattern score uses each arm's own positive
returned ideal and excludes empty ideals. Its denominators differ.

| Resource | Shipping | Tuned |
|---|---:|---:|
| Successful/failed vectors | 237/0 | 237/0 |
| Index build including model load | 5.93 s | 5.98 s |
| SQLite database, WAL truncated | 1,896,448 bytes | 1,921,024 bytes |
| Model and tokeniser | 23,684,397 bytes | 59,171,096 bytes |
| Warm search p50/p95, 438 observations each | 6.94/9.86 ms | 7.05/10.14 ms |
| Cold original search | 301.05, 307.63, 303.86 ms | 341.24, 337.04, 338.40 ms |
| Index child peak RSS | 793,712 KiB | 921,760 KiB |
| Search children peak RSS range | 792,752–837,184 KiB | 930,128–986,704 KiB |

Controlled test and release work paused during timing. Normal Mac
background activity remained unmeasured. Each cold clock started after
the fresh app was ready and ended at the original response. File-system
caches may already have been warm. Warm latency includes any spelling
follow-up. The measured order matched three sequential rounds of 146
questions per arm. RSS includes the whole Node child, worker and
dependency verification. These observations provide no adoption gate.

## Reproduction

The [local example](../../../examples/embeddings/README.md#compare-frozen-development-retrieval)
sets up and runs the experiment. The first native app preflight needed
the pinned startup propagation manifest. The first index build needed
the pinned Outpost request headers. Both corrections came from the
pinned source. Two early encoder launch preflights then exposed a
metadata field and the optional import path. They were fixed before
the successful quiet run. No frozen thresholds, text, grades or models
changed after measurement.

The quiet output is
`/private/tmp/modellab-minilm-4e-quiet.V2QCvV/evidence/development-report.json`,
SHA-256 `78f542e22e6ebe75e32b7ec6a523d62c04ab5bbca1b84ee113d72d7c25a2c02e`.
The same directory holds seven vector collections and both indexing
receipts and six raw route trials under `hybrid-raw`. Hashes for its
18 evidence files are in the adjacent `verification-receipts.json`,
SHA-256 `bdc1985039f66126184607f9018a041377b8c8b9c34ba1585798f89f4b545e64`.
Both prior conversion reports remain outside this directory.

The bundled recorded example is byte-identical to the quiet report.
Its audit matched all query texts and result IDs against the frozen
public inputs, checked that every encoder input came from validation,
and found no excluded set markers, machine paths or credentials. The
server reads it only after **Open recorded example**. The browser opens
saved ranks and an illustrated question→match→rank→grade flow without
loading models. Managed reruns use the separate exact local tool setup.

## Verification

- Focused server evaluation, full real saved report API, Docs and Guides
  tests passed 34 cases. The recorded endpoint test first failed with
  HTTP 404, then passed with the exact bundled receipt and no work
  directory. Type checking passed.
- Worker validation, diagnostic and hybrid Node suites passed nine
  cases. Existing scratch/MiniLM web integration passed 19 tests.
- The bundled server asset opened on explicit keyboard activation with
  no optional runtime and no rerun request in Chromium. The exact
  final packaged-path check passed in 5.0 seconds. An independently
  configured test performed a genuine keyboard-triggered rerun in a
  disposable host, then reopened the new receipt. It passed in about
  one minute. Both servers closed cleanly.
- Light and dark 390/1440-pixel browser checks showed no horizontal
  page overflow. The actual selected-question flow screenshots are in
  `/private/tmp/modellab-minilm-4e-browser-published/`.
