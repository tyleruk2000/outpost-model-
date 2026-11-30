# Task 1 independent review at 48bbdfc

Spec compliance: issues found. Task quality: needs fixes. The reviewer confirmed
strict route/model validation, actual wire parity and silent-upstream cancellation.
Five Important findings are Beads lab-5rj.5.1.1.1–.5:

1. GET discovery exchanges use null turn IDs but preflight/storage failures use the
   accepted connection's active owner. Setup failure can make an unrelated turn
   partial. Attribute before/after-exchange failures to actual route/exchange owner.
2. Admission need not leave room for finished_at/error/final result. Near the
   16 MiB manifest ceiling, finish/recover fail and delete refuses active state.
   Reserve terminal/recovery capacity or externalise large fields. A focused
   1,024-byte-cap public-method probe confirmed the dead-end.
3. os.replace publishes the manifest before directory fsync; if that sync raises,
   start_exchange rollback deletes bodies referenced by the published manifest,
   while memory retains the old manifest. Reconcile uncertain post-publication
   durability and preserve referenced files.
4. mkdir exposes a final session directory before its initial manifest. A crash
   there blocks list/recover for independent healthy sessions. Atomically publish
   the complete directory or explicitly isolate/recover incomplete creation.
5. If saving upstream status fails after forwarding, exchange failure can be saved
   without recording capture loss; finish complete then wrongly succeeds. Mark
   lost storage evidence for the generation owner, distinct from ordinary backend
   failure followed by successful retry.

References: capture.py85–113,126,148–171,199–205,228–248,263–300;
proxy.py175,225–229,246–259. Only the near-cap probe was executed by the reviewer;
reported focused/full gates otherwise stand. Runtime/isolation/live inference are
scheduled later. Original implementer resumed for round1, regressions required.
