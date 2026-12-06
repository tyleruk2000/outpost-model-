# Own Qwen examples: continuation, 6 December 2026 (unreviewed)

Continues the custody chain after component 3b4b. Four slices, each committed
with its tests green. Nothing here is imported by the app: there are no routes,
no reset or task wiring and no screen. None of it has been independently
reviewed yet.

## What was built

| Commit | Slice |
|---|---|
| `0195f07` | Admission records and the shared prior-job guard (Patch B) |
| `0995c65` | Job service that admits, runs and settles (Patch A) |
| `9e69325` | The sandboxed native supervisor |
| `7d8fa16` | Role staging and the real-tokeniser path end to end |

**Patch B** (`fine_tuning/qwen_admission.py`). Three strict records beside the
constructor ledger: `queued.json` (published together with `operation.json` by
exclusive rename of a staged folder, after the ticket is issued),
`admission-closed.json` (written under the heavy lease, before any composite
allocation) and `no-composite-terminal.json` (built only from the scheduler's
real sealed `NoNativeWitness`). `chat_ownership.assert_jobs_settled` now walks
`qwen-prepare-work` with the same `_Budget` as the other layouts. Queued is the
only no-owner state; a closed admission needs either the zero-owner receipt or
a complete settled constructor ledger; anything else, including staging debris
and a leftover `outside-sentinel`, refuses. `read_ledger` validates the
admission pair apart from the constructor records (`require_admission` for the
guard), and `CompositeOwner` can only claim once the admission is closed.
`check_registered_preparation` requires the job service's registered admission
on the calling thread, the durable records, the composite as the ticket's only
owner and the native owner retained by one of its children.

**Patch A** (`fine_tuning/qwen_jobs.py`). `PreparationJobs` holds a separate
examples reader, issues the ticket, keeps a strong entry, publishes the queued
operation, then starts the thread through `retention_host.start_thread`. The
thread takes the heavy lease (guard first), binds, closes the admission,
registers the composite and runs a supplied body. Failure before a composite
publishes the zero-owner receipt; unconfirmed cleanup keeps the lease, ticket,
reader and thread in a bounded-wait loop and `close()` reports it.

**Supervisor** (`examples/standard_tools/qwen_examples/supervision.py`). Built
in the order the design asks: lock, profile, launch plan, sentinel, authority
check, durable launch marker (now carrying the plan and profile revisions),
authority check, Popen under `sandbox-exec` with the pinned interpreter and
`-I`, creation time, watchdog, probe. The watchdog enforces the whole-attempt
deadline, child RSS (with descendants) and the parent memory floor, and only
signals our own unreaped group. `finish` reaps, joins the watchdog, closes the
pipes, releases the lock and checks a fresh `flock` succeeds (no descendant
still holds it), checks the sentinel is byte- and stamp-identical, then writes
`supervisor.json`. `NativeOwner.finish_after_launch` and
`ChildOwner.finish_after_exit` publish the `child_exited` terminal before the
last ledger handles close. All supervisor imports are at module top, as the
loader requires.

**Positive path** (`fine_tuning/qwen_coordinator.py`). `stage_role` writes only
that role's rows and receipt (checked against the operation's input digests)
and copies the eight tokeniser files from the checked asset receipt, matched to
the manifest, never the weights. `run_role` always settles the child before
returning. `preparation_record` joins both roles in memory with the accepted
`build_preparation`.

## Deferred points resolved

1. `owned_io` keeps its `modellab.downloads.safefs` import (stdlib only). The
   child may read exactly the files listed in `CHILD_SOURCES` (each must be in
   the checked inventory), listings of their folders and the two import roots,
   the runtime, and its own job folder. A real sandboxed child starting with only
   that is tested.
2. The entrypoint's `cli()` and its probe now refuse unless the kernel reports
   the process sandboxed (`sandbox_check`). The probe only opens the sentinel
   (no create, truncate or write); the parent places the sentinel and checks it
   unchanged before removing it. A real unsandboxed launch exits 70 and touches
   nothing.

## Tests and how they ran

- Slice gate (`test_qwen_examples_*`, GPT-2 prepare/runtime, every file naming
  the ownership hook): 623 passed, 1 skipped; `test_docs.py` 22 passed; optional
  examples GPT-2 admission and Qwen tests 114 passed, 1 skipped.
- New: admission 18, jobs 8, supervision 9 (real sandboxed harmless children:
  the real entrypoint, and a script reusing it with a stand-in prepare that emits
  omissions; exit before reply; deadline kill (-9); a grandchild holding the
  inherited lock; a probe without refusals; memory floor before the marker; Popen
  failure after the marker stays unresolved), entrypoint guard 3.
- Real tokeniser, run once on this Mac (195 s) with
  `MODELLAB_TEST_QWEN_BUNDLE=/private/tmp/modellab-qwen-root-gate2/data/chat-tuning-assets/78c1…`
  (read only): job service, real acceptance and `checked_execution` over the
  verified bundle, both sandboxed tokeniser children, a completed custody ledger,
  then for all five authored rows: input IDs equal an independent unsandboxed
  re-tokenisation of the template, prompt IDs equal the generation prefix,
  labels equal the IDs over the answer and end marker and are ignored
  elsewhere, and after the one causal shift positions `start-1 … end-2` predict
  exactly the answer tokens, ending with the end marker.
- Mac-only tests skip with a stated reason through `prerequisites.py`
  (`needs_macos_sandbox`, `needs_qwen_tokeniser`).

## Locks

Changed locked files: `tuning/chat_ownership.py`, `gpt2_product/supervision.py`
(its `SOURCE_FILES`), and the lock file. Added members: `qwen_admission.py`,
`qwen_constructor.py`, `qwen_contracts.py`, `qwen_launch.py`,
`qwen_ledger_io.py` (every GPT-2 launch now runs these in the guard) and
`training/continue_confirmation.py`. The lock records execution components, not
the whole app (the Task 4 ruling), and it already holds the scheduler and guard
authority (`worker.py`, `auxiliary.py`, `custody.py`). Since `cf1fed1` the
private GPT-2 Continue consent is decided in `continue_confirmation.py`
(`require_consent` now gets `True`), so that rule left the lock; it is back in.
46 members; new GPT-2 source identity
`59ecfdc854f3d74ead370fa7a2f93118e6e7b3fc4586fb135fad6c53370c33ab`. The pinned
member test also gained `gpt2_comparison_authority.py`, which was in the lock
but missing from the test (it was failing before this work).

## Not run, and what the reviewer should attack

- The staged preparation store (3b5) does not exist. The real-tokeniser test
  completes the ledger with the in-memory record's revision; production must not
  return `completed` until the store and its terminal join exist.
- Known pre-Popen failure after the durable marker (for example a permission
  revoked in that window) is unrecoverable by design: no schema records it.
  A timed revocation can therefore block all heavy work until manual
  reconciliation. Same for a revocation between the two checks of a completed
  composite (existing 3b2 behaviour).
- `checked_execution` holds about 2,000 descriptors (ancestor chains for 204
  pinned files) and runs `binding.recheck()` per 64 KiB block of the 1.5 GB
  weights and per source file; each role takes about 90 s.
- The Qwen source closure includes the whole `TrainingWorker` import graph, so
  unrelated edits change its identity; two real runs failed for that reason
  while other agents edited retention modules.
- The model snapshot and staged inputs stay in each child folder (the restart
  reader requires the directories); nothing removes them yet.
- Code came before its tests in Patch A and parts of the supervisor; most tests
  passed on first run, so their red phase was not observed.
- Concurrency of `inspect_prepare_work` with a live writer; the sentinel's
  fixed name; the `_ADMITTED` registry's lifetime after a retained job.

## What wiring will need (Patch C)

Build `PreparationJobs` with the app's worker, `ExamplesService`, host and the
execution identity from a real acceptance; give it a body that sequences both
roles with the store (3b5); close it first at shutdown and reset; add
`qwen-prepare-work` to the reset catalogue and rebind after reset; routes and
task metadata with no text; then the preview screen. GPT-2 acceptance must be
re-run once for the new identity.

## Review fixes, 6 December 2026 (unreviewed)

An independent review judged the launch path and guard sound for safety and
found the points below. Each was checked in the code first (all held), then
fixed test-first; the reviewer's two probes became regression tests.

| Commit | Item |
|---|---|
| `4a23986` | M1: a launch marker with no Popen call settles as `marked_without_popen` |
| `9a6b1c9` | M2 and S7: settled operations move to `qwen-prepare-archive`; staged copies removed |
| `ea5d063` | S1: descendants are killed before the child is collected |
| `e9127b9` | S2: a failed lease release keeps the job retained; untested branches covered |
| `106d246` | S3: crash debris that provably never had an owner is reconciled |
| `696bdc8` | S5: the source identity binds the child, the checked loader and the data only |
| `d558c80` | S6: checked execution no longer hashes the weights |
| `682d1e4` | S4: the Qwen profile refuses exec and signals, and is passed inline |

**M1.** Every fallible check (authority re-hash, deadline, pinned profile and
plan) now runs before the durable marker. The marker write itself still
syncs the folder, rechecks the ledger folder's identity and reads the record
back after its rename (`qwen_ledger_io.LedgerFiles.write`), so a failure in
those steps leaves a durable marker whose outcome stays unknown. The M1
availability problem is therefore narrowed, not gone. The supervisor sets `popen_called` under its lifecycle lock
immediately before `Popen`. If the constructor fails with `popen_called` false
and the marker durable, `finish()` releases the lock, checks and removes the
sentinel and writes `supervisor.json` (`launch_attempted: true`,
`popen_called: false`, `child_exit_confirmed: false`, `return_code: null`); the
role terminal is `marked_without_popen`, accepted only with `<role>-launch.json`
present. Every supervisor receipt now carries `popen_called`. A `Popen` that
raises stays unknown, as does a marker whose own write failed, including a
failure in the sync, recheck or read-back after its rename. This matches the
GPT-2 product, whose in-memory marker sits directly before `Popen`
(`registered_without_launch` there means no marker; a raising `Popen` there is
also unsettled). With nothing between the marker and `Popen`, an expired
deadline now lets the child start; the watchdog and the probe then kill it at
once and the role settles as `child_exited` (-9), which is tested.

**M2 and S7: archive design.** `qwen_archive.archive_operation` runs under the
heavy prepare lease: inspect the operation with the guard's own reader (it must
be settled: zero-owner receipt, reconciled, or a complete settled ledger; or,
for the sweep, queued with no live job in this process); empty each child's
`input/`, `model/` and `cache/` (following no link); inspect again; rename the
folder exclusively into `data/qwen-prepare-archive/`; sync both parents; check
it is the same directory and still inspects the same, else rename it back. The
job service archives its own operation once settled, before confirming
teardown, and sweeps earlier settled or dead queued operations at the start of
each job. Crash analysis: before the rename the operation is settled in place
(emptying the three folders leaves every name and launch-plan identity the
ledger reader checks), so the guard accepts it and the next sweep finishes the
move; the rename is atomic, so afterwards it is wholly archived. A guard walk
running in the same instant may refuse once (a name vanished), which fails
closed. A failed move back raises `ArchiveUnconfirmed` and the job keeps its
lease. The archive keeps every ledger record, `startup.json` (the digest of
each staged file), `profile.sb`, `launch-plan.json`, `supervisor.json` and
`output/` (the derived preparation, which holds token IDs of private rows).
Reset lists `qwen-prepare-archive`; `qwen-prepare-work` is still Patch C's.
Inspection now counts each ledger name once. Test: four settled preparations
leave the guard's entry count at 0; a real sandboxed child's archive has empty
`input/`, `model/` and `cache/` and its ledger still validates.

**S1.** The watchdog observes exit with `waitid(WEXITED | WNOHANG | WNOWAIT)`
and records every descendant it sees (pid and creation time). `finish()` waits
for the exit without collecting, SIGKILLs the group (a zombie leader still lets
the signal reach the group; its ID cannot be reused while it is uncollected)
and each seen descendant on every path, and collects only once no live process
is in the group and no seen descendant is alive. On this Mac `getpgid` fails
for a zombie, so `_kill` no longer calls it (a session leader cannot change
group). Tested with real children: a grandchild lingering in the group and one
that calls `setsid()`, both without the lock.

**S2.** If the lease's exit raised, `_run` finished the ticket, closed the
reader and set `done`. It now retains the job. Tests cover each branch the
reviewer listed.

**S3.** The job service, when it starts and before each admission, clears only:
a `.staging-*` folder holding only `operation.json`, `queued.json` and
temporary records that `publish_operation` is not writing now; `.ledger-*`
temporaries beside a queued or closed admission with no constructor record;
and a closed admission with no constructor record, which gets
`reconciled-without-composite.json` (accepted only beside exactly the queued
and closed records). It runs under the worker's condition, only while this
worker has no heavy lease, queued run or registered admission.

**S5.** `source_paths` is now 21 files: the supervisor's `CHILD_SOURCES` (read
from its bytes), the four checked-loaded modules, `qwen_launch.py` with
`qwen_contracts.py` and its package initialiser, and the three data and policy
files. A test runs the real sandboxed child with an audit hook (startup; and a
real-tokeniser preparation when `MODELLAB_TEST_QWEN_BUNDLE` is set) and checks
every repository file it can open is pinned; cached `.pyc` files beside
repository sources are attempted by the import system but refused. Another
test checks every module-level import of the checked-loaded code is pinned.

**S6.** By default `checked_execution` binds the asset by the original
manifest's digest (equal to the accepted asset revision), every file's size and
each tokeniser file's hash; `weights=True` keeps the full per-block check for
any path that reads weights. Pins hash each file once; rechecks compare full
stat stamps; one full re-hash ends `checked_execution`. Measured with the real
tokeniser (`/private/tmp/modellab-qwen-root-gate2/data/chat-tuning-assets/78c18f…`,
read only): 94.5 s and 103.6 s per role before, 0.2 s each after (with S5);
the end-to-end test 210 s before, 9.3 s after.

**S4.** Qwen profile only: `(deny process-exec)` except the venv interpreter
link, the binary it resolves to and the framework's
`Resources/Python.app/Contents/MacOS/Python` (which the framework build
re-executes; without it the child cannot start), and `(deny signal)` except
`(target self)`. Writes were already limited to `job/output` and `job/cache`.
A real child shows exec, signalling its parent and writing in `job/` are
refused (EPERM) while signalling itself and writing in `cache/` work; the
real-tokeniser child still prepares. All three rules held. The profile is now
passed with `sandbox-exec -p`: the pinned-then-read race was real (a same-user
process could replace `profile.sb` after the parent's check). The GPT-2 and
chat pilots would need the same: the exec allow-list including the framework
app binary, signal to self only, and `-p` instead of `-f`. The GPT-2
supervisor's `_kill_group` also calls `process.poll()` before signalling, the
same pattern as S1.

### Manual reconciliation for the cases still refused

These remain fail-closed by design: a ledger missing a child or composite
terminal; a launch marker whose `Popen` raised (or whose own write failed); a
`.ledger-*` beside a durable claim; any unknown entry or leftover
`outside-sentinel`; an `ArchiveUnconfirmed` move. Procedure:

1. Stop the lab completely.
2. Confirm no child is alive: `ps -axo pid,pgid,command | grep qwen_examples`
   shows nothing, and `lsof "$TMPDIR/modellab-chat-native-$(id -u).lock"`
   shows no holder.
3. For `ArchiveUnconfirmed`, find the operation in `qwen-prepare-archive/` or
   `qwen-prepare-work/`; if it is in the archive, move it back to
   `qwen-prepare-work/` so the guard sees it.
4. Read `operation.json`, `<role>-launch.json`, any `supervisor.json` and
   `launch-plan.json` to record what happened. Never edit a record in place.
5. Move the whole operation folder out of the lab's data folder to a dated
   folder for inspection (it then leaves reset's scope; delete it by hand
   when done), then restart the lab. The guard should pass.

### Tests

Slice gate (as above plus the new archive, reconcile and source-boundary
files): 454 passed, 2 skipped (was 413 and 1). With the bundle opted in: the
real-tokeniser test and the source-boundary tests, 5 passed. `test_docs.py`,
`test_reset_data.py`, `test_gpt2_services.py`: 75 passed. Optional examples
Qwen tests: 57 passed. One slice-gate run of about fifteen had a single
unidentified failure that did not recur.

### Locks

Changed lock members: `qwen_constructor.py`, `qwen_admission.py`,
`qwen_ledger_io.py`. Membership is unchanged (46): the archive and reconcile
module is not on the guard's path. New GPT-2 source identity
`869cd936459e3377f4ce8c3ff3e6eafd15d431186db5e131f014464047592567`; GPT-2
acceptance must be re-run for it.

### What a reviewer should attack

- The archive hides an operation from the guard; its only proof is the
  inspection under the heavy lease. Look for a way to make a non-settled
  operation inspect as settled, or to change it between the inspection and
  the rename.
- `reconcile` holds the worker's condition during bounded disk I/O and
  assumes one lab process per data folder; `_LIVE` and `_STAGING` are
  per-process.
- S1's descendant record is sampled every 125 ms: a grandchild that forks,
  leaves the group with `setsid()` and drops the lock between samples, before
  the child exits, is still not found. It cannot exec or signal now and can
  write only `output/` and `cache/`; denying `process-fork` was not tried.
- The profile still allows mach lookups, so direct XPC to launchd is not
  refused (only the `launchctl` binary is).
- Runtime: site-packages `.pyc` files are readable and not pinned, and the
  framework app binary is not in the runtime inventory.
- Scrubbing `cache/` races any escaped descendant still writing there; a
  failure leaves the operation settled in place for the next sweep.

## Fix-check follow-ups, 6 December 2026 (unreviewed)

A fix check of `4a23986..ea1d7d1` found no must-fix. Its should-fix items:

- **A, profile quoting.** `json.dumps` wrote non-ASCII as `\uXXXX`, which the
  profile language does not decode, so a rule for `.../café` matched nothing.
  The Qwen profile now writes paths as UTF-8 and refuses NUL, control
  characters and undecodable bytes before anything launches. A real
  `sandbox-exec -p` test uses a path with a non-ASCII character, a double
  quote, a backslash, a space and parentheses. The GPT-2 product, GPT-2 tuning
  and chat (`tuning/chat_process.py`) profile builders have the same weakness;
  each is pinned by a source lock, so none was changed.
- **B, one process per folder.** The sweep never archives a queued operation;
  only its own job may. `PreparationJobs` holds an exclusive non-blocking
  `flock` on `data/qwen-prepare-work.lock` for its lifetime, taken before
  reconciliation. A second holder is refused with a clear error and reconciles
  or sweeps nothing. A retained job keeps the lock. A dead queued operation
  now stays in `qwen-prepare-work`: the guard accepts it, and it counts
  against the walk budget until it is reconciled by hand.
- **C, reset wording.** The reset preview says the archive holds token IDs
  made from your private examples, and counts archived preparations.
- `CheckedExecution.weights_verified` records the mode. Before the marker the
  supervisor refuses a job whose pinned policy reads weights with an
  unverified execution, and any execution with no recorded mode. The launch
  plan record gains no field, because its schema is in `qwen_launch.py`, which
  the GPT-2 source lock pins.

## Residual risk

The sandbox still allows the following. None of these was tested.

- `process-fork`: a grandchild can call `setsid()`, close the inherited lock
  and outlive the job if it does so between two watchdog samples (125 ms). It
  cannot exec or signal other processes and can write only `output/` and
  `cache/`.
- Mach lookups, so a child can reach launchd and other services over XPC
  directly (only exec of the `launchctl` binary is refused).
- Reading files outside the protected roots (`/Users`, `/Volumes`,
  `/private/var/root`, `/private/var/folders`, `/private/tmp`), for example
  system files under `/etc`, `/Library` and `/System`.
- Code that is not hash-pinned: the `.venv` site-packages (including `.pyc`
  files and `.pth` files, which run at interpreter start) and the standard
  library. A same-user process that changes them changes what the child runs.
