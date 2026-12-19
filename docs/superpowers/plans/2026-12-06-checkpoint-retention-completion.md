# Checkpoint retention: completion plan

Date: 6 December 2026. Tickets: lab-g3c.11.8, lab-g3c.11.2, lab-g3c.11.3, lab-g3c.11.9, then lab-g3c.11 and lab-g3c.
Steps 1 to 6 built (see "Built" below); steps 7 to 13 remain. Builds on `2026-12-01-checkpoint-retention.md` and the timeline-retention contract.

**Where things stand.** The app serves only the passive preview (`retention_preview_routes.py`). Retirement
(`retention_retire`), staging, confirmation (`retention_confirmation.propose/claim`) and the continuation proof
(`retention_continue.verify`) exist but have no caller. Commit `af1e11d` fixed the renewed-proof defect: a proof
now records the exact generation values its own read produced (`retention_sources.recording`), and
`_check_protections` accepts those and no others. That fix has since been independently reviewed (see step 1).

**Rules every step keeps.** Delete only what the person previewed and confirmed. Keep-all, an absent policy or a
malformed policy never deletes. Never loosen a guard. Lock order: worker guard (`storage_operation`) → `host.exclusive()`
→ `storage.transfer_lock`; never join a job or take a scheduler lock while holding the transfer lock. Tests use
disposable managed roots only. Nobody enrols or sets a policy on the owner's lab or `data/`.

## Owner decisions (decided on 6 December 2026)

- **D1: when retention runs.** Button only. Every removal follows a fresh preview and the person's confirmation,
  every time. A save never triggers removal. Automatic removal would need its own design.
- **D2: enrolment.** The owner enrols their own data folder by hand. No agent does it.
- **D3: finished runs.** A finished run can only lose snapshots; its full checkpoints are kept.
- **D4: interrupted removals at start-up.** An interrupted snapshot removal is completed at start-up. An interrupted
  full-checkpoint removal waits, with its file preserved, until the person presses "Finish the interrupted removal".
- **D5: accelerator runs.** A run that needs MPS or CUDA keeps all of its full checkpoints, because the continuation
  proof runs on the CPU only. Only its snapshots can be removed.

### How enrolment works (D2)

Enrolment is the existing managed-catalogue record: the files `.retention-enrolment` and `.retention-admission/`
at the top of a data folder, made by `modellab.retention_admission.enrol`. Nothing in the lab creates them, no route
can, and a lab without them refuses `check`, `propose`, `apply` and `settle` with `retention_not_enrolled` (the
read-only preview still works). Enrolment also turns on the managed Host's saved-source protection for that folder.
The owner, with the lab stopped, after release and from the written steps (step 13), runs:

```sh
cd server && uv run python -c "from pathlib import Path; from modellab.retention_admission import enrol; enrol(Path('../data').resolve())"
```

There is no way to un-enrol from the browser. Tests enrol temporary folders only.

### What the decisions removed from scope

- D1: no post-save retention pass, no browser-lease scheduling of automatic pruning, no "suspend automatic pruning"
  states, no retention call in `training/loop.py` or `training/worker.py` after a save. Step 9 shrinks to: a new
  save changes the evidence, so a pending proposal is refused.
- D3 and D5: the full-checkpoint path applies only to unfinished runs that train on the CPU. The rules and their
  codes are in one place, `training/retention_eligibility.py`: `retention_run_finished`,
  `retention_needs_accelerator`, `retention_run_active`, `retention_no_full_checkpoint`, and for any policy
  `retention_unsupported_kind`, `retention_training_lesson`, `retention_tiny_laboratory`, `retention_run_archived`,
  `retention_run_moving` and `retention_not_enrolled`.
- D4: start-up never runs a continuation proof.

## Steps

Each step is one reviewable commit series. An independent review must pass before the next step builds on it.

**1. Review the proof-accounting fix and the older-full extension.** No code. Review `af1e11d`
(`retention_sources.recording`, `_own_generations`, `_check_protections`), and settle the two questions the earlier
review left open (late resampling of proof inputs, and that the proof came from the native check). Tests:
`test_retention_recovery_proof.py` (renewal on the same Host and on a fresh Host, local and named; a foreign reader
during the proof, before recovery, or on the same thread at the unlink boundary). *Wrong deletion risk:* an own-generation
allowance that covers a foreign reader. *Prevented by:* only the values the scoped thread produced count, and only from
an issued, unexpired proof of the exact keeper on the same Host. Ticket: lab-g3c.11.8.

*Review of `af1e11d` (done).* An independent review found it safe: a foreign reader was still refused in every
interleaving tried. It found one liveness gap: a second renewed proof on the same Host (or a fresh Host) was refused
for ever, because a proof could account only for its own steps while the base stayed the approval's generation. That
happens whenever recovery must renew twice (an earlier renewed proof expired, or its recovery failed with
`retention_write_failed` and was retried later), and the pending intent then blocked retirements until a restart.
The follow-up closes it: `retention_continue.verify` adds each issued proof's own values to a ledger held per Host
and per exact keeper (`own_ledger`; entries go with the Host; at most 64 values per keeper and 16 keepers per Host,
and past either bound the keeper gets no allowance). `_own_generations` returns that ledger only after the presented
proof passes every existing check, and ignores the values carried on the proof itself. It also applies, deliberately,
to the first apply. Regression tests in `test_retention_recovery_proof.py`: a second renewal settles on both Hosts; a
reader spanning the proof start, a forged or rewritten proof, another keeper's proof, an exceeded bound and an expired
proof are all refused; a live reader of the keeper itself is documented as current behaviour. This follow-up
did not address the two open questions above.

**2. Policy writer.** New `training/retention_policy.py`: `write(local, policy, expected_sha256)` writes
`checkpoint-retention.json` atomically, only under a held claim. Writing Keep-all turns the policy off. Refuse
strict lessons, `tiny_laboratory`, unsupported kinds, archived or moving runs. Tests: round trip; a malformed or
duplicate-key file is reported and never deletes; an earlier policy plus a new Keep-all removes nothing; nothing is
written on start-up. *Risk:* a stale policy authorises removal. *Prevented by:* every retirement compares
`policy_sha256`. Ticket: lab-g3c.11.3.

**3. One-use apply under the real guards.** New `training/retention_apply.py: apply(worker, run_id, token, proof=None)`.
Inside `worker.storage_operation`, call `retention_confirmation.claim` (which takes `host.exclusive()` and
`transfer_lock`), write the policy, then take the confirmed removals one at a time. For each one: observe again; require
it is still a removal in the fresh plan with the same version; sample the generations; build an `Approval`; call
`retention_retire._retire`. Do not call `retire_snapshot`, which would take `exclusive()` a second time. Stop at the first
refusal. Return the files removed with their measured bytes, and the reason the rest were kept. Tests: snapshot-only
apply, local and named; a reused, expired or other-run token; a file changed or replaced after the preview; the policy
changed; a browser lease or operation added after the preview; training or Continue running (refused, try again);
`retention_retirement_pending` blocks a new apply; a partial stop keeps completed removals and names the rest.
*Risk:* replaying a stale list. *Prevented by:* the claim's evidence hash and a fresh plan before each file.
Ticket: lab-g3c.11.8.

**4. Routes.** In `retention_preview_routes.py`: `POST .../retention/propose` returns the preview and a 60-second
token; `POST .../retention/apply {token}`. Both no-store, with bounded bodies, no paths and no raw versions in
responses. Tests: the route tests from step 3, plus a preview that still writes nothing (existing tests). Ticket:
lab-g3c.11.3.

**5. Verified keeper (`usable_full`).** Today `retention_preview` builds the `Inventory` without `usable_full`, so every
full checkpoint is protected. The preview must stay passive: no subprocess, no change to the generation count.
So a separate, deliberate "Check continued training" action runs `retention_continue.verify`. The server holds the proof
for 60 s. Preview and propose take its id, supply `usable_full`, and bind the proof into the evidence hash. Apply
re-runs `proof.check()` at each destructive boundary, as retirement already does. Finished runs (D3) and runs that need
an accelerator (D5) are refused with a reason. Tests: a stopped run at 0/2/4 removes step 2 only after a check; an
expired proof is refused; after removal, Continue matches the uninterrupted control (as in
`test_retention_independent_review`). The "Keep starting save" and "Keep final" choices now change the plan. Update
`test_passive_preview_never_verifies_continuation_so_full_choices_change_nothing` so the check-free preview still
changes nothing. Ticket: lab-g3c.11.3.

**6. Start-up settlement.** Inside `retention_host.constructing(host)` in `app._build_app`, if `pending` is true,
call `retention_retire.recover` for a snapshot intent only (D4). This settles one sealed intent. It never scans for new
candidates and never applies a plan. Tests: a child process is killed with SIGKILL at each boundary (before the
intent, after the intent, after the move, after the receipt, after the unlink, after the ownership is settled), then
the app starts on that root. Expect exactly one file gone or none, with the stage either settled or kept. A changed
policy or protection at start-up keeps the staged bytes. Ticket: lab-g3c.11.8.

**7. Destination reservations. Not built: not needed under D1 (decided 6 December 2026, see below).**
`training/worker.py`: run a physical check before each write and hold an in-flight
reservation for the estimated bytes (`GPTKind.step_bytes`) while the file is published. The existing
`_checkpoint_reservation` and download headroom must not count those bytes twice. Planned removals never count as free
space. Tests: inject ENOSPC and EDQUOT before the write and at rename. Expect the existing low-disk stop, the earlier
state still recoverable, and no deletion. Ticket: lab-g3c.11.2.

*Why it is not built.* The step was written while a save could still trigger automatic pruning, which would have
measured free space and released bytes while a save was in flight; the reservation kept that accounting honest. With
D1 nothing removes files on the timer of a save, and an apply is refused while a run trains (`run_in_progress`), so
no retention code measures or frees space while a save is written. What remains is already in `worker.py`: the
low-disk guard warns below three checkpoints of free space and stops the run, with its own save, below two; downloads
keep three checkpoints of headroom through `checkpoint_bytes_ahead` and `_checkpoint_reservation`, counted once; and a
save that still meets ENOSPC or EDQUOT ends the run as stopped with `disk_low`, its partial file removed and the
earlier saves intact (`_ran_out_of_disk`, `remove_partial_saves`, tested in `test_initial_checkpoint.py`). A free-space
check before each write would only turn that clear stop into an earlier one, and `worker.py` is pinned by the GPT-2
product's source lock, so touching it costs a re-acceptance. If automatic removal is ever designed, this step comes
back with it.

**8. Publication invalidation.** After a committed removal: `retention_browser.invalidate`,
`registry.forget_adapters(run_id)`, and a `run.checkpoint_removed` bus event published after the critical section.
Asking for the removed identity returns unavailable and never falls back to another save. Tests: a stale Chat
receipt, adapter, projection, debugger, frequency and neuron index after removal. Ticket: lab-g3c.11.2.

**9. New saves and retention.** With D1 as "button only", a new save only invalidates any pending proposal (its
evidence changes). Tests: a save between propose and apply is refused; the saves of a running job are never touched.
Ticket: lab-g3c.11.2.

**10. Final-checkpoint eligibility.** The planner already protects the final save when "Keep final" is on, and the
latest full checkpoint always. Add tests: a final proof never authorises an older removal (`next_update` is None);
"Keep starting save" off lets step 0 go only once a keeper is verified. Ticket: lab-g3c.11.2.

*Decided 18 December 2026 (the coordinator, under the owner's delegation; the owner can reverse it). This replaces
the intent above that step 0 could go with a verified keeper.* The final integration review found that with "Keep
starting save" off and a passed check, the preview and the question named checkpoint 0, but
`retention_retire.Approval` refuses any `source.step <= 0`, so apply removed the rest and stopped at step 0. Rather
than loosen that guard, the starting save is always kept: lessons read it (the first-batch lesson retakes the first
update from it; before-and-after comparisons score it). `plan_retention` protects every step 0 save, checkpoint or
snapshot, as `initial` whatever `keep_initial` says; a policy file with `keep_initial: false` still loads and keeps
it. The planner now matches `Approval`'s static checks exactly: no step 0; never the publication; a full checkpoint
only below the verified keeper's step, with the keeper no newer than the publication. The screen's "Keep the
starting save" checkbox is gone; the form says in text that it is always kept. Tests in
`test_retention_final_eligibility.py`: the expected failure is now ordinary tests, the confirmation equals what apply
removes for every policy shape, and every removal the planner lists over the fixture combinations builds an `Approval`.

**11. Policy screen.** `web/src/features/storage/RetentionPreview.tsx`: the limit and keep choices, "Check continued
training", the preview table (step, kind, bytes, measured or recorded, why it is kept), the confirmation naming each file
and the total bytes, the result with the bytes actually removed, and "Turn off". Every control gets an `<Explained>`
entry in `web/src/content/controls/registry/` and a row in `docs/settings-inventory.md`. Every screen has loading,
empty and error states, keyboard use, no page scroll at 390 px, and tokens only. Tests: Vitest and a scoped Playwright
run against a disposable root. Ticket: lab-g3c.11.3.

**12. Crash, race and ENOSPC matrix.** The lab-g3c.11.8 acceptance list: same-step snapshot and full; source
replaced; cancellation; an active stream or claim or browser lease; a new publication; a policy change;
detach and reattach of a named location; archive, restore, rewind and reset during a proposal; ENOSPC; each crash
boundary (from step 6). Each test asserts the file inventory and SHA-256 before and after, and the lock is free
afterwards. Ticket: lab-g3c.11.8.

**13. Teaching and integration.** Glossary entries (retention policy, full checkpoint, snapshot, continuation
check), Guides, README and screenshots. A practice Terminal sequence on a disposable root, with file sizes before and
after. Then the D2 setup notes, the full server and web gates, and a whole-batch independent review. Tickets: lab-g3c.11.9,
then close lab-g3c.11 and lab-g3c.

## What this Mac cannot prove

- **Linux filesystems and POSIX ACLs** (`retention_staging` checks the ACL attributes). Run the retention suite in a
  Linux container or on a Linux machine, and record the kernel and filesystem.
- **A real accelerator.** The proof refuses anything but CPU. On a CUDA or MPS machine, check that the refusal is
  correct, and that a CPU run still proves.
- **An unplugged external drive.** Tests rename or detach a temporary named location. A real check is manual: a USB
  stick, remove it mid-preview and mid-apply, plug it back in, then settle.
- **Power loss.** SIGKILL of a child process is the nearest test. It does not prove that `fsync` survives power loss.
- **ENOSPC on a real volume.** Use error injection. As an optional manual check, use a small disk image
  (`hdiutil create -size 20m`), never the main drive.

## Built (6 December 2026, not yet independently reviewed)

- **Step 2.** `training/retention_policy.py: write(local, policy, expected_sha256)` writes
  `checkpoint-retention.json` atomically (exclusive temporary file, fsync, rename, directory fsync) only while
  `retention_confirmation.claim` is held for that run, and only if the file's SHA-256 is still the previewed one
  (`ObservedInventory.policy_sha256`, now part of the evidence hash). Tests: `test_retention_policy.py`.
- **Step 3.** `training/retention_apply.py: apply(worker, run_id, token)`. The preview now protects the run's
  newest save (`published`), which retirement requires anyway. Tests: `test_retention_apply.py`.
- **Step 4.** `POST /api/runs/{id}/retention/propose {policy, check?}` returns `{preview, token,
  expires_in_seconds}`; `POST .../retention/apply {token}` returns `{policy, removed: [{format, step, bytes}],
  removed_bytes, not_removed: [{format, step}], stopped: {code, message, hint} | null}`. Tests:
  `test_retention_routes.py`.
- **Step 5.** `training/retention_check.py` and `POST .../retention/check {confirm_private}` returning `{check, step,
  expires_in_seconds}`. Preview and propose take `check`; the proposal holds the proof, the claim re-runs
  `proof.check()`, and apply passes it to every retirement. Tests: `test_retention_check.py`.
- **Step 6.** `retention_retire.settle_at_startup(host)`, called from `create_app` inside
  `retention_host.constructing`, and `POST .../retention/settle {check?}` for "Finish the interrupted removal".
  The preview reports `interrupted_removal`. Tests: `test_retention_startup.py` (a crash simulated by raising a
  `BaseException` at each boundary, not by SIGKILL; step 12 should add the SIGKILL child-process version).


## Review of steps 2 to 6 (commits a343d5e..d7a9ca9), and the fixes

An independent review judged the path safe to leave reachable while a data folder is unenrolled. Its findings and
what was done (6 December 2026, not yet independently reviewed):

- **A damaged record stopped an enrolled lab from starting (must fix).** After an apply interrupted once its intent
  was written, a damaged `config.json` made `_target` raise `JSONDecodeError`, `KeyError` or `TypeError`, which
  `settle_at_startup` did not catch. Fixed: `_target` turns a record that is not JSON, lacks its fields or is not an
  object into the `retention_changed` refusal, and `settle_at_startup` catches every ordinary exception, logs it with
  its traceback, keeps the bytes and the record and returns "kept". Tests in `test_retention_startup.py`: the lab
  starts after each of three kinds of damage with the snapshot and the record kept; an unexpected exception is logged
  and kept.
- **D5 judged by today's machine, not the run's (must fix).** `retention_check._device` and
  `retention_continue._require_native_cpu` used `resolve_device` on the current machine, so an "auto" run of 1M to 2M
  parameters that trained on MPS counted as a CPU run in a process with only the CPU. Fixed:
  `retention_eligibility.recorded_device_refusal` / `trained_device_refusal` also require the run's own records to
  name only the CPU: the hardware summary's device (latest session), the device recorded at the latest launch
  (`status.json` `hardware_device`, written each time a session starts) and every machine sample in
  `hardware.jsonl` (each session's samples name the MPS or CUDA device they measured). At least one record must name
  the CPU; none may name anything else; a record that cannot be read refuses. Used by the check route and by the
  proof (on issue and at every recheck). The summary and launch device are overwritten by each session, so an earlier
  session on another device is seen only through its samples (taken every two seconds; a session shorter than that
  may leave none). A full save's own `training_rng.device` is still checked by the CPU worker for the keeper. Runs
  trained before the lab recorded hardware are refused. Tests in `test_retention_check.py`.
- **A crash between the move and the receipt left a snapshot stuck (should fix).** Recovery now puts the file back
  when the stage holds exactly the moved file and no receipt, nothing is at the original name, and the staged file's
  device, inode, length and modification time still match the intent (no content hash is recorded). The rename is
  exclusive; the record is cleared after the file is back, then the empty stage is removed. It runs at start-up for
  either format (it removes nothing, so D4 holds) and from `POST .../retention/settle`, which now returns
  `{settled, restored}`. For a named location the placed-weights record keeps the file's new change time, as its own
  publication does, so the lab can still open it. Tests: the `after_move` boundary now restores; local and named
  restore then a later apply works; a reappeared file and changed staged bytes keep everything; the settle route
  restores; a full checkpoint is restored at start-up.
- **Deleting a run with a pending intent blocked retention everywhere (should fix).** `RunStore.delete` and
  `RunStore.delete_snapshots` (in `training/runs.py`, under the transfer lock they already hold) now refuse with
  `retention_retirement_pending` while an intent names the run. `training/worker.py` was not changed. Test: both
  deletes are refused and change nothing; after settling, the run deletes.
- **`claim` used up a token sent for another run.** It now compares the run first and removes the token only on a
  match. Test in `test_retention_apply.py`; `test_retention_confirmation.py`, which had pinned the old behaviour
  (a wrong-run attempt used the token up), now checks that it does not and that the token still works only once.
- **Start-up order.** `access.check_data_directory` now runs in `create_app` before the start-up settlement, inside
  the same `constructing` block; it was the only caller, so this is a pure reordering.

What remains from this review:

- A local run's restored file keeps its old ownership receipt (which names the old change time), so it counts as
  unregistered and retention keeps it for good. *Decided 6 December 2026: it stays kept.* The receipt records the
  file's version (device, inode, length, modification and change times) and no content hash. A rename always changes
  the change time, and the change time is what shows that a same-user process did not rewrite the bytes and reset the
  modification time; the staging folder is private, but another process with the lab's own credentials is outside
  that guarantee. So after a restore nothing on record proves the bytes are the ones the lab saved, and
  re-registering would infer authorship from the file, which `retention_publication` never does. Keeping it errs
  towards never deleting; the person can still delete the run. Recording a content hash before the move would
  allow re-registration, at the cost of reading the whole file in the removal path; not built.
- A crash inside the restore, after the file is back but before the record is cleared, leaves a record that no longer
  matches the file's change time: it is kept for inspection and blocks later removals until cleared by hand. Nothing
  is lost. A safe way out (clear a record whose file is back with only its change time different) is not built.
- A damaged intent record refuses every run deletion in the lab, because it cannot say which run it names.
- The SIGKILL child-process version of the crash tests (step 12).

## Built: steps 8 to 13 (6 December 2026, not yet independently reviewed)

Step 7 (destination reservations) was not built: it needs `training/worker.py`, which the GPT-2 product's
source lock pins (re-accepted today). It needs, in `worker.py`: a physical free-space check before each save
write and an in-flight reservation of `GPTKind.step_bytes` for that save while it is published, counted once
with `_checkpoint_reservation` and the download headroom; plus ENOSPC/EDQUOT injection tests before the write
and at rename. Nothing in steps 8 to 13 depends on it, because no removal is ever triggered by a save (D1).

- **Step 8.** `retention_apply.announce` runs after `worker.storage_operation` returns (outside every storage
  lock), for an apply and for a settled "Finish the interrupted removal": `retention_browser.invalidate(...,
  sources={(format, step)})` revokes receipts and leases for exactly the removed files,
  `registry.forget_adapters(run_id)` drops cached models and runs the debugger, projection, token-frequency and
  neuron hooks, and a `run.checkpoint_removed` event (`{run_id, removed: [{format, step}]}`) refreshes the
  browser's run queries. Tests: `test_retention_invalidation.py` (a stale Chat check-point returns
  `chat_checkpoint_changed`, `/api/inspect` and `load_adapter` return `checkpoint_not_found`, kept steps still
  open, a receipt for a removed file is revoked and another kept); the settle case in `test_retention_startup.py`.
- **Step 9.** `test_retention_new_saves.py`: a real Continue between propose and apply makes apply refuse with
  `retention_confirmation_changed`; while a job trains, apply is refused with `run_in_progress` and no file or
  policy changes, and the same token is refused afterwards.
- **Step 10.** `test_retention_final_eligibility.py`: a proof with no next update is refused by the check, the
  proposal and `_check_full_proof`; the final and latest full checkpoints are kept whatever "Keep final" says;
  "Keep starting save" off removes step 0 only with a verified keeper (planner and routes). *Superseded 18 December
  2026:* step 0 is always kept (see step 10).
- **Step 11.** The Storage panel "Saved files and their limit" (`RetentionPreview.tsx`, `SavedStepsPicture.tsx`,
  `retention.ts`); the preview response has `enrolled`. Vitest `RetentionPreview.test.tsx`; the managed e2e
  spec now removes exactly the confirmed snapshots.
- **Step 12.** `test_retention_sigkill.py`: SIGKILL in a child process at seven boundaries plus a full
  checkpoint's intent. Found: a kill after the staging directory is made but before the intent is written leaves
  an empty `.retire-*` directory. *Decided 6 December 2026 and built:* start-up
  (`retention_retire.remove_abandoned_stages`, after `settle_at_startup`) removes such a folder only when it is
  exactly `.retire-<32 hex>`, directly in `runs/<run id>/` of the enrolled data folder, a private 0700 directory of
  the lab's user (not a link or a file), empty, and not the one a removal record names; an unreadable record keeps
  every folder, and named locations are not scanned. It uses `rmdir` on the held handle (`rmdir_opened`), which
  cannot remove a non-empty folder. Tests: `test_retention_abandoned_stage.py`; the SIGKILL matrix now ends clean.
  A file put back after `after_move` stays unregistered (decided above).
- **Step 13.** `docs/saved-file-limits.md` (registered in Guides), glossary entries, the enrolment set-up notes.
  Remaining: the whole-batch independent review and the full gates.
