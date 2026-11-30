# Task 2 independent review at 95a6f54

Spec compliance: Issues found. Code quality: Needs fixes.

The runtime checks both namespaces before either public probe, then verifies the
relayed model digest. The Docker fixture exercises blocked HTTP, DNS and raw Ollama
paths (runtime.py:502, worker.py:195, test_recorder_runtime.py:89).

## Important findings, verbatim

1. A missing handle authorises operations. `_journal()` skips ownership verification
   when passed `None`. Public `stop`, `control`, `outpost` and `check` forward their
   argument directly. A service that has lost its handle can therefore stop or
   control the current session. Give recovery its own journal-access path and
   require a matching `RuntimeHandle` on every public operation.
   `server/modellab/recorder/runtime.py:287`.
2. Recovery can interrupt another runtime's live capture. Two state directories
   under one parent share the default capture root. A second runtime with no journal
   calls `CaptureStore.recover()` across that root. Cleanup also recovers the entire
   store after removing only its own containers. `CaptureStore.recover()` clears
   active turn reservations, so this can rewrite evidence while its owner is still
   recording. Enforce a durable store-to-runtime pairing or limit recovery to
   sessions whose writers have been excluded.
   `server/modellab/recorder/runtime.py:337,346`; `capture.py:187`.
3. The mount policy lacks an independent regression check. Container creation and
   verification derive expected mounts from the same `_layout()` method. Clearing
   the model bind's read-only flag there would pass both paths and the current Docker
   fixture. Assert the exact mounts, permissions and role identities against Docker's
   inspection output using expectations defined in the test.
   `server/modellab/recorder/runtime.py:437,479`; `test_recorder_runtime.py:89`.
4. The required fixture can hang during setup. Its Docker build inherits the normal
   credential and builder configuration and has no timeout. It also requires the
   exact Outpost image ID produced on the preparation machine, so another valid
   build of the pinned revision cannot run the check. Use bounded local preparation,
   verify the installed fixture base, and accept a configured Outpost image whose
   source provenance matches. `server/tests/test_recorder_runtime.py:70,74`.

Verification limit: the Docker evidence establishes protocol and isolation behaviour
on the reported ARM64 fixture. Real Ollama inference remains open for later
acceptance. Reviewer performed no additional Docker mutations or suite runs.

## Fix round 1 scoped review

All four original findings are addressed. Task quality still needs fixes for two
new regressions. Reviewer checked the frozen patch against 95a6f54, identified by
/private/tmp/modellab-recorder-task2-fix-sha256.json. Reviewed files are preserved
at /private/tmp/modellab-recorder-task2-round1-reviewed/.

1. Important: Interrupted first pairing blocks future starts. The reviewer
   reproduced a process exit immediately before the capture-root marker was
   renamed. The state identity survived, and the capture root contained only the
   temporary marker file. After restart, recover() returned successfully, but
   the next claim refused the store as nonempty. Use an identifiable, recoverable
   staging file for this pairing and cover interruption before publication.
   runtime.py:114,301,306.
2. Important: A failed negative startup assertion can leak the Docker runtime.
   If the missing-model start unexpectedly succeeds, pytest.raises exits before
   the runtime cleanup block. The outer fixture then attempts to remove an image
   still used by the Ollama container. Restore unconditional owned-runtime
   recovery around the entire fixture body, before image removal.
   test_recorder_runtime.py:88,186,228.

The interruption check used one child process and a temporary directory, with no
Docker resources or checkout files changed. Original fixes cover exact handles,
scoped recovery, independent mount expectations and bounded local fixture setup.

## Fix round 2 scoped review and controller acceptance

Approved: both new findings addressed, all four original findings remain resolved.
The runtime validates and resumes only its identifiable pairing stage. The fixture
registers recovery before preparation/start, with runtime cleanup before image
removal even after the deliberately failed startup assertion. No new defect found.
The scoped review was read-only while the full suite ran.

Final full gates: 1,994 server tests passed and five expected skips in 138.32 seconds
(139.83 seconds including startup). All 969 web tests, typecheck and build passed.
Logs /private/tmp/modellab-handoff-gates-7wel_gpk/. The 72-test focused run separately
covered actual Docker. Reviewed source/test hashes matched before commit. All six
runtime findings and lab-72k are closed. Actual Ollama inference remains Task 5.
