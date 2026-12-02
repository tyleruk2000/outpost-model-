# Knowledge-base release review, 2 December 2026

An independent fresh-context reviewer examined `fa02805..a385451` read-only,
against the approved design and plan. No critical issue; five important issues
required fixes before deployment. The review confirmed split-scoped source
identity, reopening original answers without inference, and local Ollama tag
checks with honestly unverified internal context.

## Important findings and regression coverage

1. The assembled native prompt looked fully consumed even in rolling-window
   mode. The provider now saves the actual decoded first window. The UI separates
   assembled source, omitted/partial source bytes and the effective IDs/text.
   Real Character unknowns and byte-pair cuts inside UTF-8 characters are tested;
   old receipts without this decoded field remain readable without inventing it.
2. Changes within one provider, to output settings, or to selected passages
   left old answers insufficiently labelled. A local revision records changes
   since the selected attempt; published answers retain their original revision.
   Three UI regressions failed before the fix and now pass.
3. A late model-pin response could overwrite a newer question or provider.
   The picker ignores responses after unmount and uses the latest callback for
   a still-mounted picker. Deferred-response tests cover question edits and a
   return to word search. Neither case replaces saved evidence.
4. An interrupted initial journal write could leave an unreadable pending entry,
   blocking later deletion. Write/fsync in a private stage, then atomically
   rename the complete intent. A partial-write fault regression failed before
   the fix and passes afterwards, including deletion after restart.
5. A temporary failure to publish a cancelled receipt could lose its actual
   partial reply and recover an empty failed attempt. Retry publication once
   with the existing terminal evidence, without repeating inference. If both
   writes fail, recovery preserves an accepted Stop and explicitly says that
   only input was recovered. Fault tests cover one and two failed writes.

Full gates, final screenshots and deployment evidence are recorded in the
release ledger after these fixes; this report alone is not a deployment claim.

## Minor findings deferred

Tracked in **lab-djc.8**, with implementation locations and acceptance criteria:

- Empty Ollama top-k uses runtime defaults; the UI currently calls it “All
  candidates”, which is accurate only for the native provider. Exact submitted
  options remain inspectable. This label needs correction.
- Show preparation wall time and recorded input-preview wall time in the UI,
  explaining that preview time includes model checks. Do not imply CPU/GPU
  attribution or change immutable snapshot hashes to add a job measurement.

## Rulings on review boundaries

Production tenant isolation, automatic Notion synchronisation, pretrained
retrieval comparison and 3D maps remain outside this approved release. The
first is explained as deployment work, Notion synchronisation is cancelled,
and the remaining integrations retain their later tickets. Calling them
implemented would mislead a learner; no such claim is made.

Live deployment and post-review changes are checked by the release owner with
real browser journeys, regression tests and the data-preserving deployment
checks. The reviewer did not claim to inspect a live deployment.
