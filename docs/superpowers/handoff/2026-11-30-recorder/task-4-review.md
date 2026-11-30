# Task 4 independent review

Reviewer: review_recorder_ui (astra/high). Frozen37-file patch against
4d4f16d plus independently reviewed manual overlay; no Task4commit yet.
Spec compliance: issues found. Task quality: needs fixes.

## Strengths

- Session, turn, exchange, body kind and preview size have distinct query identities.
  A delayed-response test switches sessions with identical exchange IDs and excludes
  the old reply. `queries.ts:19`, `RecorderScreen.test.tsx:133`.
- Library questions require usable extracted text; the separately labelled empty
  library exercise leaves the actual outcome to Outpost. `RecorderQuestion.tsx:15,48`.
- The guide distinguishes retrieval, answer correctness and citation support, labels
  fixture observations, explains history omissions and compares fresh conversations.
  `docs/outpost-recorder.md:145,298,313`.
- Exact body downloads, parser/revision labels, timing/usage sources and bounded
  independent-result fallback are retained. `ExchangeEvidence.tsx:23,37,68`,
  `RecorderScreen.test.tsx:181`.

## Important findings

1. **A captured question can be labelled as delivered before it was sent.**
   `CaptureDetail.tsx:63` displays “Question sent to Outpost” for every captured turn.
   The service records the question at `service.py:553` and can finish it as
   cancelled at567, before the send at572. Use “Question submitted to the recorder”
   and describe delivery separately when saved evidence confirms it. Cover the
   cancellation-before-send case.
2. **The protocol-change warning misses the provider's actual discovery path and
   produces a misleading setup warning.** `CaptureDetail.tsx:25` filters the timeline
   before38 looks for an earlier native exchange. The pinned provider can choose
   compatibility generation after its `/api/version` probe fails. That GET is filed
   under setup, so the selected turn can contain only the compatibility POST.
   Conversely, the normal compatibility setup POST after native discovery can
   trigger “in this turn” at68. Detect observed generation protocol against relevant
   session evidence, identify setup traffic separately and avoid assigning a cause
   without proof. Cover normal mixed setup, native discovery followed by compatibility
   generation and a change across turns. Checked pinned Outpost `provider.ts:325,648`
   and `capture.py:367`.
3. **A partial final event suppresses complete earlier model text.** `evidence.ts:60`
   throws on an unfinished SSE event, and63 parses every native NDJSON line in one
   operation. One malformed trailing fragment sends the whole result to the catch
   at91. The cancellation exercise can say “No readable model reply” even when
   complete events precede the cut. Preserve projections from complete readable
   events, label the incomplete remainder and retain the exact raw attachment.
   Add native and compatibility cases with a valid text event followed by a cut
   event. The existing incomplete-event test at `evidence.test.ts:26` has no earlier
   complete event.
4. **The shared navigation gate is red.** The new entry at `nav.ts:17` is absent
   from the exact list at `Layout.test.tsx:118`. Controller reported994webpass and
   this one failure. Add the recorder to expected ordering/destination checks while
   preserving the full assertion.

## Minor findings deferred to final review

- `docs/outpost-recorder.md:521` raises immediately on a failed operation. A
  post-observation capture failure skips independent-result inspection at553, even
  when an answer survives. For an admitted turn that fails, print the operation
  error and inspect its exact saved turn/result when available.
- `e2e/recorder.spec.ts:124` directly focuses targets, verifying keyboard activation
  but skipping natural Tab order. Width checks134,165,182,202 skip Ask and supplied
  passages. Add a Tab-based form journey and width assertions on both views.

Reviewer checked focused test claims against the frozen diff without rerunning
suites. Four browser profiles use labelled protocol fixtures; actual local Ollama
inference and parity remain Task5acceptance work.
