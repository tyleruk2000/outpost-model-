# Own-Qwen shared preparation hooks: smallest root integration proposal

Read-only audit of existing scheduler/host/reset/prior-job code and private accepted3a/3b1/3b2 contracts under `/private/tmp/qwen-own-task2b`. No backend edits, tests/jobs or readiness claims. Current GPT2 source3907d24 remains frozen.

## Existing seams to reuse unchanged

- `TrainingWorker.pending_job_custody(**identity)` delegates to custody.issue. Existing kind='prepare' admits one owner; ticket generation is server-generated and registry-bound. work_status includes pending tickets and nonheavy readers; shutdown cancels tickets/leases and refuses unfinished ones.
- `worker.auxiliary_job(operation_id=...,kind='prepare',check_stop=...)` acquires the real heavy slot, preserving active/queued training priority. Its pre-yield guard already invokes assert_jobs_settled. Register the single concrete composite owner; do not raise prepare's cap or acquire an extra heavy slot for heldout.
- Task1 ExamplesService.operation uses a distinct actual nonheavy import lease and checks worker/root/operation identity. Retain its scope until the coordinator's terminal/publication rules permit closure.
- `retention_host.start_thread(thread,host=app_host)` reserves host work BEFORE Thread.start and retains it until actual target return. No retention feature activation or new thread registry is needed. For non-enrolled roots host=None still starts the real thread; scheduler tickets/service registry remain the owner.

## Patch A: new Qwen preparation admission/job service, no scheduler edits

Create a Qwen-specific job owner/service (qwen_jobs.py / qwen_services.py), initially unregistered. Admission order:
1. Explicit request/current consent; allocate distinct reader UUID and enter actual nonheavy scope. Read owned examples and exact asset/execution evidence. Derive role input receipts and the full strict qwen_constructor.validate_request object, including original operation UUID, reader UUID, job ID and all identities. Request_revision hashes THIS full internal request, excluding generated generation/revision; do not hash only the browser DTO.
2. Issue actual worker.pending_job_custody(kind='prepare', operation_id=original UUID, job_id=opaque job ID, request_digest=request_revision). Insert strong service job entry BEFORE persistence/thread dispatch. Derive immutable operation from validated request plus request_revision + ticket.generation; validate_operation checks derivation, OperationBinding later checks exact live objects. Never feed operation_revision back into ticket.request_digest or invent generation.
3. Persist checked queued admission/operation, then call the existing host start_thread with explicit app host. Reader scope/ExitStack transfers to the job owner rather than closing on HTTP return. Failure before dispatch still has an exact pending ticket and held reader; cleanup/terminal evidence must precede retiring it.
4. Thread obtains real heavy prepare lease; rechecks request/current permission/source/reader identity. Durably close queued admission before composite allocation. Retain/register composite before init; retain both serial children within it. Body and cleanup remain inside host-owned thread.
5. Failed cleanup cannot return from that thread and discard host ownership: preserve job/composite/lease/read scopes and remain in a bounded-wait retained-custody loop, analogous to existing GPT2 jobs. No destructor-based settlement, unsafe finally release, or re-closing poisoned numerical descriptors. Only confirmed composite settlement allows confirm_teardown/context exit, ticket seal/finish, service-entry removal and thread return.

No change to worker.py, auxiliary.py or training/custody.py is needed for this preparation-only path. A later ordinary qwen_examples training kind will require its own worker seams, separately reviewed.

## Patch B: strict Qwen admission + aggregate prior-job guard

Introduce a small dependency-light Qwen admission/guard adapter rather than passing custom records through GPT2 validators. Proposed exact extra records, outside the existing composite schema:
- queued.json: version/kind, operation_revision, request_revision, generation, job_id, issuer='modellab-qwen-prepare-admission-v1'. Immutable and exclusively written by job service after actual ticket issue. Exact queued state is permitted only with matching operation and no admission-closed marker, composite/native records or children.
- admission-closed.json: version/kind, queued_sha256, operation_revision, generation. Exclusive/durable AFTER heavy lease acquisition but BEFORE any composite allocation/native owner registration. From here, empty directories/status/absent claim no longer prove settlement.
- no-composite-terminal.json: an explicit separate Qwen zero-ever receipt for failure after admission closes but before composite registration. Writer consumes the REAL sealed PendingCustody NoNativeWitness and binds its exact original request_revision/generation plus operation_revision and queued/admission hashes. Use witness primitives, never GPT2 receipt parser or fabricated zero-owner dictionary. Any registered composite makes this impossible; then only accepted Qwen registration-failure/composite terminal rules apply. If publication or cleanup is uncertain, refuse startup/reset.

The current private qwen_ledger_io.reconcile treats every non-NAMES entry as a child directory. Therefore these three new admission records also require an explicit reviewed amendment to that Qwen reader: recognise and strictly validate exactly these wrapper records before passing the original constructor subset to validate_ledger. Do not broadly ignore unknown files or silently change the accepted pure constructor schema. This is a new Qwen-only dependency, not a change to GPT2 receipt parsing.

These names/schemas are a PROPOSED root delta, not already implemented/accepted. Their key safety invariant is a durable one-way barrier before any owner allocation. The queued exception is not a reusable bypass: any actual child/intent/claim overrides it and must have exact terminal coverage. No exclude_current.

Add `_qwen_prepare_jobs(data,budget)` to chat_ownership.assert_jobs_settled, sharing the SAME _Budget instance across fixed Qwen, GPT2 and own-Qwen. Walk only strict UUID operation directories under qwen-prepare-work, with bounded entry/record/aggregate bytes; exact allowed names, no symlink/hardlink/type/owner/mode surprises. Read canonical bytes through held descriptors and recheck descriptor/link/ancestor identity. Construct child identity+supervisor evidence from actual directory entries. Pass only the accepted constructor record subset to qwen_constructor.validate_ledger; validate admission wrappers separately. Unknown scratch/debris, contradictory zero-ever/child evidence, missing launch/terminal, foreign generation/role, duplicate identity or unexplained children refuse. No process killing/reconciliation or PID-absence inference.

Keep all held reads stable through final validation; fresh independent directory descriptions or explicit serialisation avoid the already confirmed shared scandir cursor race. Do not introduce a new concurrent shared-dir scan in Qwen ledger polling. Validate raw canonical bytes rather than normalising a malformed JSON document before the strict validator.

## Patch C: app, reset, task catalogue wiring

Only after A/B and supervisor/coordinator reviews: open Qwen service with explicit worker/bus/host and acceptance/review authority; register routes/passive task metadata. Close Qwen jobs first, then readers/assets, then ordinary worker. A timeout/error retains service/host/custody and surfaces failure; later cleanup must not destroy unknown owners. Add qwen-prepare-work, qwen-examples and applicable owned input/preparation roots to explicit reset catalogue; never original external paths. Root maintenance calls aggregate prior-job guard under existing quiescence/exclusion before deletion and again at barrier. Reset refuses live tickets/readers/jobs even before heavy launch; after safe reset rebind service/TaskBoard to the new physical root. Reuse existing thread prefix and event/task patterns with an explicit qwen-examples- writer prefix. No source text in catalogue/events.

No change to retention_host internals is proposed. It already retains admitted target lifetime. Service code must honour that lifetime; wrapping a short dispatcher that returns while untracked cleanup continues is insufficient.

## Required isolated verification before enablement

Barrier tests: pending ticket exists before persistence/Thread.start; thread-start exception before/after actual launch; queued guard before heavy lease yield; queued record cannot hide any child; running/admission-closed no-child requires genuine sealed witness; registered-empty composite cannot emit zero-ever; cancellation during queued reader validation; stale worker/root/generation/request; delayed watchdog/lock/FD close retains heavy+host+reset ownership; shutdown revocation still permits cleanup; shared aggregate budget spans every layout; metadata-only imports create no optional runtime/process; root replacement during guard read; reset/rebind refuses live work and refreshes correct root. Test real actual TrainingWorker/Host where applicable, not invented lease fields. Native/guard proof remains separately root scheduled.

## GPT2 source/release impact

Current 40-entry lock contains training/worker.py, training/auxiliary.py, training/custody.py and tuning/chat_ownership.py. Minimal preparation implementation reuses the first three WITHOUT editing them; chat_ownership.py MUST change for PatchB and therefore invalidates current GPT2 source approval.

New guard dependencies (at least Qwen admission/guard helper, qwen_constructor.py and qwen_contracts.py, plus any actual transitive helpers) must be added to the GPT2 execution-source closure because every GPT2 launch now traverses that guard. This requires changes to runtime/gpt2_product/source-hashes.json and the checked SOURCE_FILES inventory in examples/standard_tools/gpt2_product/supervision.py; the latter is itself locked. Do not merely rehash one shared file and omit its new imports.

app.py, reset_data.py, tasks.py and retention_host.py are NOT members of the present product40 lock (retention_host need not change). They remain separately release/whole-application-freeze bound. Adding new server modules also changes the acceptance collector's application Python inventory even before shared source locking. They must not be quietly merged into the already frozen round8 installation while its evidence is still being collected.

Recommended staging: finish current GPT2 fault/queue/browser/gates/release on its current freeze; keep own-Qwen patches private. Then serially integrate reviewed A/B/C, recompute exact shared/custom source closures and perform fresh affected GPT2 and own-Qwen acceptance. Preserve historical GPT2/fixed-Qwen evidence as evidence of their old exact bytes, never relabel it for new shared code. No immutable fixed authored Qwen policy/source file changes are proposed.
