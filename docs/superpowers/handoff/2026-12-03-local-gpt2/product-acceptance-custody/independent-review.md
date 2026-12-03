# Independent acceptance custody-evidence review

Candidate `/private/tmp/gpt2-acceptance-custody-evidence/tree`; patch `f27b3c453a7d49f6177c77c69b2ae963ae24635ec01bf7e8db342a4d14a5d66d`, runner `2099556bb33df721d247ab7c8e6df3db8be5dfa054fb9d1b7b31dbc6d84e2a27`. Reviewed both proof-only files and exact patch/hash bindings. No product source lock or policy changes. **Changes required** for the two concrete failure-path findings below; root accepted both for correction.

1. **P2 — abnormal server exit leaves the custody restart barrier unset.** Server.close clears self.process after wait, then raises on a nonzero return code before invoking the sampler or marking `_custody_unconfirmed`. Same Server object therefore passes the only new unresolved-custody gate in start(), despite no sampled-child/global-flock confirmation. Mark abnormal exits unresolved and retain a clear failure record; do not allow a caught close error to permit a fresh server. Probe uses a deterministic reaped-process stand-in, no process/app launch.

2. **P2 — sampler cleanup can replace the original execution failure.** The execute except surrounds `with Sampler(...)`; if the body raises an API/scenario error and Sampler.__exit__ also raises, the outer except records only the latter as execution_error. Probe's actual body ValueError('actual API failure') is replaced in result.json by RuntimeError('Evidence sampling failed'). Preserve the primary error and separate sampler cleanup failure, as this patch already intends for Server.close errors. Retain failure status; never suppress either into success.

Both reproduced RED in `/private/tmp/test_gpt2_sampler_review.py`, output `/private/tmp/gpt2-sampler-independent-probes.log`:2failed. No native/model/app/global-lock work. No root edits.

Supplied focused suite independently passed **27 tests,1 pre-existing opt-in app skip in1.20s**, with MODELLAB_ACCEPTANCE_TEST_INSTALLATION explicitly removed. Run outside the enclosing sandbox to permit inspection of the tests' harmless child PIDs. Log `/private/tmp/gpt2-custody-sampler-review-tests.log`. Tests use only owned harmless children, temporary flock files and disposable loopback listeners; no real app or global native lock probe was run.

Other reviewed boundaries are sound at this component scope: sampled PID/creation pairs remain separate from raw PID labels; union spans restarts; reused PID with changed birth time is distinguished; unknown identity inspection refuses; the nonblocking flock probe opens only an existing no-follow plain single-link current-user file, verifies current inode and closes on failure; sampler/confirmation lock orders do not acquire scheduler locks. The scope string correctly excludes unobserved short-lived processes and watchdog joins. It does not retrospectively upgrade earlier proof rounds. Main Sampler's optional Server hook does not activate for the separate fault-runner EvidenceSampler unless explicitly attached.

A final verdict awaits the narrow fix and rerun of these probes. No broader model proof is implied by a passing runner test suite.

## Fix1 scoped independent re-review — accepted

Verified full patch SHA-256 `973c51de7b0688bd765f90b73f701f27073f236026d530ca071a2a81e42a9f01`, incremental `f215faeb9707f3cf3ded8874f30028254f0ea878e74d96060f49fe57ddb45974`, and both candidate file hashes against the package manifest. Reviewed the exact incremental two-file change.

Both prior P2 findings are resolved. A nonzero reaped server exit marks custody unresolved before the exit receipt is written or the process reference is cleared, so a later start refuses. Sampler exit retains the original body exception, separately stores the underlying cleanup exception, and refuses a successful custody receipt when cleanup failed. `execute` records the primary execution error and separate sampler cleanup error; final server custody failure remains separately recorded.

Independent validation against the frozen fix1 tree: original two review probes (only candidate path changed), supplied sampler tests, and the fault harness dependency tests: **57 passed, 1 skipped in 5.65s**. The real-app opt-in environment variable was explicitly removed. Tests used harmless processes, private temporary locks, and disposable files; no app/model/native product job or global native-lock probe was run. `ResumedServer` retains base initialization and its separate fault sampler does not attach the main sampler hook. No further actionable finding in this scoped delta.

This accepts proof-harness robustness only. It does not establish actual model/API/browser acceptance or prove unobserved processes or watchdog joins; those evidence limits remain explicit in the harness.
