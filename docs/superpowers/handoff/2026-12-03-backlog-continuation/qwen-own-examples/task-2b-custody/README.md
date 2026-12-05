# Reviewed private Qwen preparation custody components

**Applied in December 2026.** The six patches (component3a, 3b1, 3b2, 3b3, 3b4a and
3b4b) were applied to the source tree in order and are in the Git history; the
`.patch` files were then removed. The code is not reachable from the app. The
reports, reviews and hash files here stay as the record of how each was reviewed.
The text below describes the position before they were applied.

These patches are preserved for later integration. They have **not** been applied
to application source while GPT-2 acceptance holds its backend freeze.

Apply only after checking dependencies and current source; the files are new
private-component deliveries, not a public feature activation. Component3a is
held input/output ownership and the tokeniser-only entrypoint;3b1 is strict
constructor metadata and concrete operation binding;3b2 is durable ledger I/O
and actual scheduler/composite no-launch custody. Exact patch hashes were checked
before archiving.

Component3b2 was independently accepted after correcting final-callback deadline
and canonical-byte/type checks.129 focused tests passed, including the original
reviewer regressions. It does not establish native process exit, guard execution,
source approval, numerical training or public readiness. The next checked
supervisor authority component is being developed privately under the approved
separate isolated preparation-acceptance design.

Component3b3 is now independently accepted and archived here: explicit isolated
preparation intent, held root/data identity, original asset verification and an
immutable launch plan. Its review fixes cover rebound paths, actual asset bytes,
retained ownership during failed construction and captured policy bytes. The
author's joined checks passed154 tests; the independent review passed25 scoped
checks, including its three original regressions. Actual native execution and
public readiness remain unmeasured.

The shared-hooks design audit identifies the later prior-job guard extension
and its dependency inventory. Those changes invalidate the frozen GPT-2 source
identity3907d24 and need fresh affected acceptance. Existing scheduler and
thread-host APIs can serve preparation unchanged. No archived patch has been
integrated during this freeze.

Component3b4a is the reviewed durable launch/supervisor schema. Its correction
joins persisted descriptor identities to the actual job, startup file and
input/output/model directories, including checks after the final callback.
The author recorded180 joined checks; independent review passed51 focused
checks and three further substitution probes. Actual process ownership and
native execution remain the next separate component; synthetic records do not
establish those outcomes.

Component3b4b is accepted only for retained parent construction and confirmed
cleanup before launch. Independent review passed23 focused checks and two
further scheduler probes. The positive command/output bridge is unexecuted;
canonical output parsing and dependency retention remain explicit requirements
before that path can be accepted. The supervisor and shared admission hook are
still absent, so this component grants no execution readiness.
