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
