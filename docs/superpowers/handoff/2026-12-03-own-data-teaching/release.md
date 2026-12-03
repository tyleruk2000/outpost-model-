# Own-data teaching release evidence

Base: `b15066a`. Scope and acceptance criteria are in the
[implementation plan](../../plans/2026-12-03-own-data-teaching.md).
This release improves three existing journeys; it does not complete the broader
all-state teaching audit or implement the separate Qwen fine-tuning product.

## Real exercises

| Journey | Observed evidence | What this does not prove |
| --- | --- | --- |
| Own-document embedding training | Four authored Markdown sources, two Train and two Final families; private immutable label import; two CPU updates. A held-back answer ranked first with cosine 0.9408893585; recomputing the 32-coordinate dot product gave 0.9408893248. Evaluate opened the exact pair and checkpoint in Inspect, with an explicit calculation action. | One question does not establish general search quality. Local text alone still does not supply training grades. |
| Notes to a RAG answer | Native GPT comparison used 94 model-only input tokens and 177 RAG input tokens. Search rank 1 stayed in the plain-search baseline but was not selected; rank 2 became reference `[1]`; ranks 3 and 4 were omitted for context. Both actual replies were `::::`. | Correct retrieval does not guarantee useful generation. This three-update GPT was not a capable question-answering model. |
| Training calculations | Follow selected a real saved training window, captured a temporary update, showed target probability, position loss and captured batch mean. Native checks verified the original step 0 was unchanged. Short training compared actual saves 0/12/24. | Recreating a batch is not historical capture. A lower batch average does not mean every position improved. |

All browser work used disposable data, no owner notes and no live Outpost
changes. Keyboard journeys and screenshots covered 390 and 1440 px in both
themes. Optional staged Outpost assets were absent; the native MiniLM vector
comparison used the already installed verified assets in the implementer's run.

## Independent review

- Training implementer reviewed the RAG patch independently: exact hashes,
  47 focused tests, types and two native browser journeys. Found a P2 distinction
  between prepared preview and confirmed model execution for failed/cancelled
  attempts. Corrected and independently re-reviewed with 50 focused tests,
  types and 13 backend provenance-contract checks. A further Changed Note
  correction binds confirmation to the exact preview digest so an earlier
  partial attempt cannot confirm a new plan. Its real Trial regression and
  fresh native Changed Note journey passed. No remaining P1/P2 findings.
- RAG implementer reviewed the training patch independently: 57 focused tests
  and native browser journeys. Identified zero-based recording position beside
  a one-based lesson position; the incremental correction uses consistent human
  numbering and preserves raw coordinates in technical evidence. Its separate
  native Follow re-review passed; the training patch was approved.
- Training reviewer also reviewed the own-document patch: all 14 file hashes,
  149 focused tests, types and a fresh native own-document journey. Verified
  eligibility rules, label-file identity, explicit consent/final gates,
  checkpoint revision rejection and no automatic inspection. Approved.
- Embedding implementer reviewed root-owned documentation independently.
  Corrected the location of the saved RAG route table, the separate Embeddings
  and Knowledge preparation routes, and individual versus mean loss wording.
  Verified both new screenshots and 23 documentation/guide checks. Approved.

Private implementation evidence is retained under
`/private/tmp/modellab-training-teaching.7qN8KnPf`,
`/private/tmp/modellab-rag-teaching.277OtMIz` and
`/private/tmp/modellab-own-docs.YWopK0`. Repository screenshots are actual browser
captures, not mock-ups. Temporary paths are implementation receipts, not required
runtime dependencies.

The final README RAG capture is a fresh native run focused on the comparison
region, excluding the app header and sidebar. That run recorded 94 and 178 input
tokens and the same actual `::::` outputs. It is distinct from the earlier
177-token fixture receipt above; neither measurement is substituted for the other.

## Remaining work

`lab-lf3.6` describes a browser editor for reviewed question/passage grades.
This batch exposes the existing JSONL import rather than building that editor.
The broader saved/error/empty/lesson audit remains `lab-sf8.13.10.2`; this batch
closes only its three explicit child journeys after joined verification.

## Joined verification

- Full server gate: **3,729 passed, 21 optional skips**, 513.61 s. One existing
  fork-in-multithreaded-process deprecation warning in the retention test.
- Full web gate: **1,708 passed across 145 files**, 31.57 s, after the first
  confirmation correction. The final Changed Note digest regression added one
  test; all **50 affected Knowledge tests** passed again on the final bytes.
- Final TypeScript and production build passed; final build 552 ms.
- Final documentation and guide gate: **23 passed**, 5.66 s.
- Joined native Chromium: **16 passed, 1 optional staged-Outpost skip**, 1.8 m.
  This included real MiniLM vectors using installed assets. Final digest fix
  rechecked through the native Changed Note journey: **1 passed**, 22.8 s.
- `git diff --check` passed. No backend runtime files changed. No tests used
  owner data or modified live Outpost.

Root logs are `/private/tmp/modellab-own-data-server-tests.log`,
`/private/tmp/modellab-own-data-web-final.log`,
`/private/tmp/modellab-own-data-knowledge-final.log`,
`/private/tmp/modellab-own-data-build-final.log`,
`/private/tmp/modellab-own-data-docs-release.log`,
`/private/tmp/modellab-own-data-browser.log` and
`/private/tmp/modellab-own-data-digest-browser.log`.

Deployment and data-preservation evidence are recorded separately after the
guarded restart. Passing these checks does not establish beginner comprehension;
the owner's hands-on feedback remains part of the wider teaching review.
