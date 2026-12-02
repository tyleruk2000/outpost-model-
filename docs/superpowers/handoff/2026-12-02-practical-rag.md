# Practical RAG patterns evidence

Lab-djc.2 adds one fixed fictional Knowledge exercise. The lesson follows
an exact question, search wording and source candidate through to the
selected context and actual reply.

## Frozen setup

- Eight authored notes and seven questions, with five known answers,
  one declared no-answer and one ambiguous subject. Input SHA-256
  `fef5127d4bdd18ee4361df4b1f722e83f536e71f9af0485e29caab062c561286`.
  Separate rubric SHA-256
  `b9fd92ea114ff506dee89161648104610056149982616c19659dce6ced9a8b5e`.
  Both files were set before inspecting ranks or replies.
- Base MiniLM revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`,
  actual 384-dimensional cosine and ordinary BM25 over the same eight
  chunks. Equal reciprocal-rank fusion with k=60. Deterministic
  adjacent-word-pair reorder on the first five, preserving fused order
  for ties and the exact same shortlist. Two selected passages per
  retrieval-conditioned reply.
- Exact existing Ollama 0.40.16 and Qwen3 0.6b manifest
  `6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f`.
  Each declared file was copied into the private model-only folder and
  rehashed. The temporary daemon used one parallel request, cloud off
  and a native loopback-only network guard. Generation used temperature
  0, seed 0, 1,024 requested context and 48 output tokens. The provider
  kept exact messages, settings, counters, termination and marker checks.
  Token positions and per-reply model memory are unavailable.
- The rule retains the exact question and earlier user message in each
  answer. It adds the prior explicit XR-71 identifier only to the search
  words when that earlier subject is unambiguous. The explicit KD-8
  question retained its current subject. The ambiguous case made no
  search or generation call. No owner data, downloads or live Outpost
  changes occurred.

## Actual outcomes

| Check | Measured result |
|---|---|
| Follow-up subject | First known BM25 support went from unranked to rank 3 when XR-71 was added to the search. Both ranked answers included a competing training-board passage. The reply cited the applicable relay note and still left the decision unresolved. |
| Paraphrase and rerank | Fused support moved from rank 1 to reordered rank 3. The separate fused-context reply gave ten minutes with the correct marker. Reordered-context Qwen received zero supporting passages among two and said it could not determine the time. |
| Generation error with evidence | The empty-word-match case still produced a wrong immediate-release claim in the reviewed-support control even though its exact correct passage reached Qwen. |
| Blind answer | The literal question-only reply invented a one-second wait. The fused, reranked and reviewed-support cases all gave ten minutes with a valid marker. |
| Explicit no answer | The near-name XR-17 spare-valve note appeared when XR-71 had no matching answer. The strict reply reported the missing XR-71 number. The no-answer denominator is one. |
| Top five | Word, vector, fused and reordered all hit on 5/5 eligible questions using resolved wording where applicable. Mean known-gain nDCG was 0.861, 0.934, 0.869 and 0.806 respectively. Fusion→reorder left the top-five inventory fixed and changed the answer context. |

There were 35 actual completed Qwen requests, with one unavailable
known-support arm and zero generation for the ambiguous case. Display the
provider output-limit status separately from completion of the request.
The bundled review grades the exact outputs against the frozen claims and
linked context. A valid numeric marker is a membership check. A local
rerun leaves claim-quality review to its reader.

The source for the raw report is
`/private/tmp/modellab-practical-rag.PdzcEa/actual-observations.json`,
SHA-256 `46774cc14446f8680adc8bef5b528f92317ebd0957a9860b24d22564c8aa9252`.
The published example digest
`76141ac1d3ebc18971b31122f4fe55abfab7d9fbce0e812b93a8c1c0087504b1`
preserves the original reply text and adds the rubric review. It omits
the disposable numeric loopback endpoint from preview provider metadata.
All timings are ordinary shared-host observations with no speed claim.

The [actual Outpost recorder acceptance](2026-11-30-recorder/task-5-report.md)
separately captured the lantern-locker source and real reply
`[1] TURQUOISE-731.` with the used citation recorded by Outpost. That
reviewed example demonstrates actual Outpost requests and terminal
evidence. The lab’s word-pair reranker is a separate teaching method.

## Verification

The pure/core tests went red before implementation. The actual server
routes then initially returned HTTP 404 and passed after registration.
The offline model/runtime observations were reproduced in the disposable
numeric-loopback environment. Initial focused server tests passed 40.
The first recorded browser test passed in 5.4 seconds with 390/1440 light
and dark captures and no horizontal scrolling. The [local command
sequence](../../real-world/rag.md#follow-a-real-comparison-in-the-lab)
opens the recorded report or repeats the preview and generation using
the same API.

Final rebased verification used the sixth release plus its deployment
record. The guarded server, CLI, workflow, Docs and Guides suite passed
47 tests. An earlier shell lacked permission to bind the three existing
local CLI fixtures. Those fixtures passed under the explicit localhost
guard. The focused web suite passed 35 tests with type checking. The
final Chromium run passed both tests in 10.4 seconds, including the
bundled example without a model call and a separate real local Qwen
case through reviewed requests, persistence, keyboard reopening and
a terminal read of the same receipt.

Chromium screenshots and logs are in
`/private/tmp/modellab-practical-rag.PdzcEa/browser-final/`. Both
disposable applications shut down. The bundled report audit matched
the branch scores, source notes, preview payloads, marker maps and all
35 completed replies against the raw observation. No private path or
provider endpoint is included in that public report.
