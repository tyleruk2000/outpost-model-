# Task5b parent run lifecycle — frozen for independent review

Baseline: db38f8a13864c8f4ec35e93ffbecae29d43cfd14, archived from root after its accepted preparation/metadata reader/PrepareRequest guard integration. Candidate: /private/tmp/gpt2-product-task5b/tree. No root edits, commits, owner data, acquisition, network, optional model jobs or activation were performed.

Patch: full.patch, SHA256 2038e3247cf117c73a3ded8984cff203aa1f4d27630735a89bf57cf23cf0d754. Seventeen owned files; exact before/after bytes are in owned-hashes.json and files/. `git apply --check` against the archived baseline passed. The accepted PrepareRequest change is already baseline; this patch adds only run-owned guard handling around it.

## Behaviour and seams

- Gpt2Kind is registered with no generic model-reading capabilities. Generic Start rejects the product marker. Dedicated POST /api/fine-tuning/gpt2/runs uses app.state.gpt2_runs. Existing POST /api/runs/{id}/continue selects strict ContinueRequest for GPT2 while preserving ordinary CarryOn validation/error shape. Root owns service/router registration and saved-read dispatch. Product actions bound validation/private/unexpected errors and add no-store headers.
- Gpt2RunService.start holds a current authorised asset/preparation receipt, validates bounded base shape and disk reservation, pins full prepared input bytes into the owned run, computes immutable lineage/run identity and inherited privacy floor, then uses ordinary create_runs. No tokeniser body enters run config. Start and Continue request identities are persisted in a bounded 256-entry intent ledger before launch; retries cannot change consent/preparation/controls or relaunch an uncertain attempt. Retry reads never replace execution grants. Durable identity is not private consent; current permissions are rechecked before saved bytes. Private queue work after restart needs fresh explicit acknowledgement.
- Exact run-owned Gpt2RunLease claims the ordinary `_starting` generation, transfers to `_run_id`, rejects stale or forced-revoked generations, registers the concrete worker before its constructor, retains all owners strongly (at most 41) and releases only after process, inherited lock, watchdog and parent cleanup are confirmed. Unknown cleanup keeps the owning thread and run/claim busy with cleanup_unconfirmed. Graceful Stop does not revoke an in-flight update/save. Forced shutdown does.
- One SessionBudget spans native validation, each fresh segment and pauses for an explicit Start/Continue attempt. Each later explicit Continue gets a new budget with the same original goal. Step zero and every later update are saved, child-close/reap confirmed, strict container inspected, and actual Task6 publication committed before events are emitted. Each segment has a stable UUID5 under its attempt UUID; session budget and run.json keep the attempt UUID.
- Continue reads the exact committed state, performs a real native restore in a fresh segment, closes/reaps it, then permits history rewind. Training restores again in another fresh segment under the same budget. Missing/pending committed history refuses; no random restart fallback.
- Checkpoint inspection is dependency-light: exact run/base/preparation/runtime/policy identity, named adapter/moment/counter/RNG shapes, strict JSON integer types, contiguous offsets, bounded header/payload and stream hash. Native restore remains responsible for numerical tensor/RNG validity. CPU RNG size 5056 is tied to the reviewed pinned runtime. Parent shape supports admitted development width up to 1024. Parent/native checkpoint budgets must match.
- Passive RunInfo uses Task6 recorded_steps metadata only; it never opens checkpoint bytes. Explicit saved reads use verified committed_steps after inherited/current private authorisation. Current raw run config and pinned preparation/shape are rechecked; JSON numeric aliases cannot substitute immutable identities.
- Strict gpt2-work/UUID/run.json has exactly version,kind,run_id,lineage_revision,operation_id,phase. Ambiguous job.json+run.json refuses. Actual children always need terminal evidence; non-queued no-child run records still refuse. No affirmative no-child exception or reconciliation is implemented here. Root's separately delegated pending-custody work must merge independently.

## Dependencies and source identity

Exact accepted Task6 fix3 publisher: 65380f0425952819d6c0b3fd3f194ba64eba74e40321da89a49e008588701698. Its test file and root checked_runtime/policy/supervisor/source-lock hashes are in dependency-hashes.json. Publisher and its tests are copied dependencies, excluded from this patch. Root integrates that independently accepted package coherently with this parent patch.

Source lock is intentionally NOT rewritten here. source-lock-proposal.json identifies changed existing members (worker and guard) and five proposed execution members: checkpoint, training, publication, run ownership, and kind driver. Root must preserve its full current union and match supervisor SOURCE_FILES, then derive a fresh identity/approval and run a fresh guarded proof. This candidate fails the old source lock rather than pretending old approval applies. Routes/RunStore/context/registry wiring remain separately reviewed release-commit-bound. Original proof files (13) and product policy are byte-identical; unchanged-proof-hashes.json records them. The original proof is not enabled.

## Verification

Final joined command, run from candidate/server using root's existing .venv interpreter with `-n 0`:

```
python -m pytest tests/test_gpt2_run_routes.py tests/test_gpt2_training.py tests/test_gpt2_segments.py tests/test_gpt2_checkpoint.py tests/test_gpt2_run_ownership.py tests/test_gpt2_run_guard.py tests/test_gpt2_publication.py tests/test_chat_ownership.py tests/test_queue.py tests/test_training_auxiliary.py tests/test_docs.py::test_every_public_function_and_class_in_the_teaching_code_has_a_docstring -q -n 0
```

234 passed in 14.20 seconds. frozen-joined-final.log copied here. Earlier db38 parent-only matrix: 172 passed. Passive import probe denied Popen and asserted no gpt2_product/gpt2_tuning/transformers/peft namespace: passed. No full server/browser gate or actual model/guarded runtime proof is claimed.

The segment tests use actual harmless Python children and real parent queue, custody, checkpoint inspection and publisher, but synthetic numerical replies and explicitly substituted readiness/runtime. They prove structural lifecycle only: fresh 0/1/2, safe Stop, restore-before-rewind Continue and durable retry, pause deadline, live-watchdog custody, failed constructor reaping/no fabricated receipt, malformed native budget/nonfinite-loss refusal, and passive no-weight-byte metadata. All test children and threads settle.

## Actual RED → GREEN evidence

Logs remain in /private/tmp/gpt2-product-task5b and are copied under evidence/ (all bounded). The key deliberate failures were constructor-before-custody, unconfirmed teardown, generic admission, guard run records, strict checkpoint schema, lineage/shape mismatch, missing committed index, current privacy floor, raw config numeric alias, idempotent request/grant mutation, same operation reused for later publication, native budget/loss mismatch, passive RunInfo opening weights, parent cleanup failure releasing the claim, and native Continue error shape. Each has its corresponding green combined/focused run. `segments-red-corrected.log` is the genuine operation conflict RED; the earlier segments-red.log was a fixture setup error. `lineage-shape-red-corrected.log` is the genuine shape RED; the first log also hit a test write-permission setup error. These are not presented as implementation failures.

Status: implementation frozen, independent Task5b review pending. The publisher was independently accepted separately. No approval to enable or publish the product is inferred.
