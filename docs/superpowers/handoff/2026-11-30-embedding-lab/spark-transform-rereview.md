# Correction 1 independent rereview

**Spec verdict:** All three previous findings are resolved under the amended Task 1 ruling. The full worker still misses the single process-group requirement for supervised execution.

**Quality verdict:** The corrected publication and JVM shutdown paths pass review. One independently observed process-group issue requires a correction before Task 2 uses this worker.

| Original finding | Verdict and evidence |
| --- | --- |
| A public claim or cleanup could adopt a competing destination | Resolved. The worker builds inside a random 0700 workspace and uses pinned directory descriptors. A no-replace directory rename commits the complete result. Existing and competing public targets are preserved. The worker intentionally leaves the outer workspace for its owner. The tests cover a displaced workspace during cleanup, a competing empty target and a moved parent at commit. |
| The receipt could appear with a missing or changed split | Resolved. The worker checks both completed files and the result directory contents, then exposes the entire private result in one operation. The changed-split regression preserves the changed file and refuses publication. |
| A stalled Py4J call could block the JVM reaper | Resolved. The main thread owns the JVM and all bounded process waits. A separate thread makes Py4J calls. The supplied real-JVM SIGINT/SIGTERM tests cover suspension at attachment and shutdown. |

## Separate lifecycle finding for the Task 2 worker

**Important — PySpark creates a second process group for its Python workers.** The CLI's `Popen` at `examples/data_tools/spark/process.py:386` preserves the parent group for the launcher and JVM. The Spark configuration at lines 429–447 leaves the Python daemon enabled. Creating the typed DataFrame from Python rows also starts that daemon. The pinned package calls `os.setpgid(0, 0)` in `pyspark/daemon.py:107` before forking its workers.

An independent ordinary one-document CLI transform under the supplied loopback-only profile exited zero. The CLI and Java process shared group 76832. Python process 76848 moved into group 76848, and its two Python children 76849 and 76850 ran in that second group. This was a direct observation during the job. A supervisor that signals or checks only group 76832 cannot account for those three descendants. This probe did not show orphaned processes on ordinary exit. A separate group is sufficient to invalidate the supervision guarantee even though both groups remain in one session.

**Task 2 suitability:** Hold integration until the Spark runtime keeps its Python workers in the launcher-owned process group. Set the fixed local Spark option `spark.python.use.daemon=false` and verify subgroup membership during actual DataFrame work. Exercise cancellation with the workers active and check their termination before reclaiming the job directory.

## Evidence scope

I verified all five frozen file hashes and that both corrected patches reverse-check against the reviewed tree. The correction appendix explicitly supersedes the original report's publication contract. I reviewed the existing loopback-only record of 18 passing tests in 47.364 seconds and the literal README cleanup receipt. My additional runtime check was limited to the process-group question, used authored temporary input, and made no repository changes. Linux remains untested by this review.

## Correction 2 final verdict

**Spec verdict: pass. Quality verdict: pass. Task 2 worker interface: accepted.** This verdict supersedes the process-group hold in Correction 1. Its three other findings remain resolved.

The only production change sets `spark.python.use.daemon=false` in the fixed Spark configuration. The CLI passes that configuration to the launcher before the JVM starts. The JVM creates direct Python workers in the caller's process group. The new regression waits for active Java and at least two Python descendants, which distinguishes direct execution from the earlier daemon's brief initial membership in the launcher's group.

I verified the five frozen hashes, reverse-checked both patches and inspected the two raw runtime receipts. On ordinary completion the CLI, Java process and two Python workers all used group 77781. It exited 0 and published the receipt. The cancellation run observed all four in group 77812, sent SIGTERM to that group during work, exited 130 and published no receipt. In both runs all observed PIDs and the process group disappeared, and the private wrapper was empty. The supplied final suite log records 19 passes in 67.013 seconds under the loopback-only profile. I did not repeat that suite.

The Task 2 supervisor can own the single process group and launch the frozen CLI in it. It supplies the documented isolated interpreter and a private job parent, and it validates the receipt and splits before accepting a successful result. The CLI and installed Spark runtime inherit the supervisor-created group. The worker was exercised on macOS arm64 with the locked runtime. Linux, the Task 2 server supervisor, retry/publication decisions and the browser workflow require their own integration verification.
