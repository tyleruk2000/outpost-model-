# Round4 pre-spawn constructor custody audit

Read-only audit of disposable workspace `modellab-gpt2-acceptance-1dckr4m_`, operation `dce2e56d-6ffa-4647-9f65-1361eacd40d6`, child directory `gpt2-worker-17e488e517cf466d95f5742a8ffc0ec2`. Current 38-member source inventory exactly matches revision `28454383ed4525ffee94a8616daccc160547dda69996254dac6bc5a36ada3b67`; all current file hashes verified. No app/model/worker started, signals sent, or global lock acquired by this audit.

## Finding: in-process settlement is not durable guard settlement

The final supervisor receipt records return_code=null, child_exit_confirmed=false, stop_reason=InterruptedError, profile_revision=null, zero RSS samples, input_bytes=0, and wall_seconds=90.15783204114996. Only supervisor.json and stderr.log remain in this child directory; no launch/profile exists. Final job.json is failed/work_refused with no result; no zero-owner no-native receipt exists.

The frozen code explains these records. ProductWorker initialises process=None and lock_fd=None, creates the owned job, acquires the native lock, then runs copy_receipt before profile construction and Popen. A failure in that try calls abort: _finish has no process to reap, releases the lock, removes the model snapshot, writes this receipt, and marks closed; abort joins any watchdog and closes its anchor. construct_owned had already registered the concrete owner before __init__. Its finally clears the constructing flag; cleanup_owned confirms no process/lock/watchdog remains. The auxiliary predicate can therefore legitimately report settled, allowing confirm_teardown/release and PendingCustody.finish. A failed final job rather than cleanup_unconfirmed, together with clean server shutdown, is consistent with this path. This is a code-and-record inference, not a retained in-memory owner inspection.

The zero-ever contract remains correct: ever_registered is nonzero, so seal_no_native cannot issue a zero-owner witness. It must not be weakened to reclassify this constructor.

**Confirmed durable gap:** invoking the unchanged `assert_jobs_settled` against the actual workspace raises `LabError(code='chat_ownership_unresolved')`, caused by `ValueError('No confirmed child exit')`. The guard requires true child_exit_confirmed plus integer return_code for every native child directory. This receipt supplies neither. Thus current process ownership can be released correctly while subsequent guarded launches/reset remain blocked permanently by the recorded attempt. The final failed job status does not reconcile that contradiction.

## Independent cleanup evidence and limits

Existing server-3-exit.json records PID44691 exit0. Existing server-3-custody.json records all36 sampled PID/creation identities exited, no remaining/unknown identities, and a successful nonblocking native-flock acquisition. This audit did not reacquire that lock. A fresh read-only identity audit found all36 identities gone or reused, no same-identity live process and no inaccessible identity. Results: `/private/tmp/gpt2-round4-custody-readonly-audit.json`.

Frozen-before/after and original-fixture-before/after inventories compare equal. result.json remains acceptance_complete=false with the comparison work_refused execution error and no custody_error or sampler_cleanup_error. These observations establish the recorded sampled-process/lock outcomes, not an independent proof of every unobserved process or Python watchdog join.

## Narrow correction boundary

A future durable constructor-settlement receipt should distinguish a **registered owner whose launch was never attempted** from both zero-ever-owner evidence and a spawned child's exit. It needs an explicit irreversible launch-attempt state set immediately before Popen, and affirmative final process/lock/watchdog settlement before publication through the held job anchor; process=None or missing launch.json alone is insufficient, especially if process creation itself fails ambiguously. Bind the receipt to the exact operation/child/source identity and have the shared guard strictly validate that distinct terminal case. Any launch-attempt uncertainty must retain refusal. Preserve integer return-code/child-exit requirements for actually spawned children. Existing failed evidence should not be silently rewritten or inferred reconciled from file absence.

Tests should cover pre-Popen constructor failure after lock acquisition, failure before lock acquisition, Popen-boundary uncertainty, retained watchdog/lock refusal, no zero-ever witness after registration, strict contradictory/malformed receipts, and subsequent all-kind/reset guard behaviour. This audit proposes no production edit; the separate repeated-hash investigation owns the triggering latency defect.
