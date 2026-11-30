# Task 3 independent review

Reviewer: review_recorder_service (astra/xhigh). Base e4338e3; frozen working
patch `/private/tmp/modellab-recorder-task3-review.diff`, verified against
`/private/tmp/modellab-recorder-task3-sha256.json`. No Task 3 commit yet.

**Spec compliance: Issues found. Task quality: Needs fixes.** Four findings
affect shutdown, evidence retention and reset safety.

1. **Important — Graceful shutdown can leave containers running.** Both the
   operation worker and cleanup thread are daemon threads. After three seconds,
   the app finishes shutdown even if the cleanup thread is still waiting for a
   Docker command. A normal process exit can terminate that thread before it
   stops the containers. The current test keeps the process alive and explicitly
   releases the worker after shutdown returns. Add a child-process exit test and
   keep cleanup alive through verified stop or an explicit failure.
   `service.py:645`, `test_recorder_service.py:725`.
2. **Important — A confirmed final Outpost answer can be lost.** If Send already
   returns a terminal assistant row, the service saves only its ID before making
   another GET. A failed GET discards the known answer. A second path loses the
   result when a terminal GET succeeds but capture settlement times out. Both
   paths stop the disposable runtime, and recovery retains the interrupted raw
   capture without the observed text, blocks or citations. Preserve the confirmed
   row independently before further fallible operations and retain the separate
   capture outcome. `service.py:475,503`, `capture.py:187`.
3. **Important — Reset can delete a configured model store or Outpost checkout.**
   The overlap check covers only `captures` and `recorder`. Reset also recursively
   deletes `datasets`, `runs`, `downloads` and the other allowlisted collections.
   A configured Ollama model directory resolving inside `data/datasets/models`,
   for example, passes the guard and is deleted. Compare each actual reset target
   against both protected locations before deletion. `service.py:137`,
   `reset_data.py:212`.
4. **Important — One immediate read can miss a late non-idempotent send.** After
   a lost Send receipt, the service reads the conversation once. If the read sees
   the unchanged history while the original request is still completing,
   `_new_reply` raises and the service destroys the disposable runtime. Poll
   unchanged history for a bounded interval, fail closed on conflicting rows,
   and retain the existing single-Send guarantee. The regression should return
   unchanged history first and the exact appended pair on a later read.
   `service.py:473`.

**Strengths.** The exact appended user/assistant pair is checked against the saved
history. Cancellation uses Outpost's stop operation and respects the terminal state
it reports. The loopback fixture exercises the fixed Node adapter's HTTP and
multipart requests.

**Verification limits.** Read-only review traced runtime command deadlines,
cleanup, recovery and capture settlement while the controller's full gate ran.
Real Ollama inference and process-exit shutdown were not independently verified.

## Fix round 1 scoped review

All four original findings **addressed**. Shutdown workers keep the Python process
alive through cleanup, backed by a natural child-process exit regression. Terminal
rows are atomically retained before reads/settlement. Reset checks every deletion
plan target before deleting. Uncertain Send polls unchanged history and accepts only
the exact appended pair without repeating the POST. All eight frozen hashes matched.
Reviewer read regressions; no tests rerun. No out-of-scope findings.

**New Important — Confirmed-result exports bypass the disk reserve.** The export
writes every saved result to the temporary ZIP before its first free-space check.
Each result can occupy about 4 MiB, and their combined size is independent of the
manifest limit. The export can consume the 256 MiB reserve or exhaust the disk before
reaching a raw body. With zero exchanges, it completes without checking space. Apply
the budget before writing ZIP members, including result files, and cover a low-space
export containing a confirmed result. `service.py:693`.

**New Minor — Contradictory saved identities can pass validation.** The result reader
validates a receipt's internal IDs. If a damaged receipt names a different valid
conversation, it can still be served and exported even when the durable turn binding
records the original conversation. Compare IDs against available bindings while
allowing the documented crash window where the assistant ID has yet to be saved.
`service.py:258`.

Verdict: one further Important fix needed for export space accounting. Minor
identity observation is carried to final review in the ledger.

## Fix round 2 scoped review

**ZIP export disk reserve — Addressed.** Each metadata file, confirmed result and
raw body is checked against the available budget before writing. The writer checks
every increase in archive size, including headers and final ZIP directory. This
covers zero-exchange sessions. Regressions cover refusal before each metadata
member, intact original evidence and the one-byte exact-archive boundary. Reviewer
confirmed all eight frozen file hashes and read tests without rerunning them.

**Round 2 approved. No new breakage in the fix diff.** The previously deferred
Minor remains for the final review; no new API or runtime changes were introduced.

## Fix round 3 scoped review

**Cancellation status race — Addressed.** Just-unlinked regular metadata is closed
without reading, then the same basename/directory is retried, at most four opens.
Symlinks, hardlinks, FIFOs and oversized files remain refused; raw-body/create
checks are unchanged. The deterministic cancellation regression covers the race.

**New Important — A directory at the manifest path leaks a file descriptor on every
status poll.** os.open succeeds on a directory, then os.fdopen raises before entering
the with block. The caller still owns the descriptor. Repeated polling of a damaged
session can exhaust the server's descriptors. CPython's own test explicitly closes
the descriptor after this failure. Give the reader ownership through a finally that
also covers stream construction and add a regression verifying closure.
`capture.py:62`; installed CPython3.15 test_io/test_fileio.py:262 is supporting evidence.

Round3 requires this descriptor-handling fix. All ten frozen hashes matched.
Reviewer did not rerun tests or probes during the full gate.

## Fix round 4 scoped review

**Descriptor leak addressed. Round4 approved.** The descriptor is owned by a finally
and borrowed by the stream through closefd=False. Construction, validation, read,
retry and successful return paths all close it exactly once. The regression checks
CaptureStore.list with a real directory and injected fdopen/fstat failures, then
verifies EBADF on the exact descriptor. All ten frozen hashes matched. No new
breakage; reviewer did not rerun the reported111 focused tests.
