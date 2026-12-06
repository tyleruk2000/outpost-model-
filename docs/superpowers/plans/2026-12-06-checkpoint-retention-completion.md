# Checkpoint retention: completion plan

Date: 6 December 2026. Tickets: lab-g3c.11.8, lab-g3c.11.2, lab-g3c.11.3, lab-g3c.11.9, then lab-g3c.11 and lab-g3c.
Not yet built. Builds on `2026-12-01-checkpoint-retention.md` and the timeline-retention contract.

**Where things stand.** The app serves only the passive preview (`retention_preview_routes.py`). Retirement
(`retention_retire`), staging, confirmation (`retention_confirmation.propose/claim`) and the continuation proof
(`retention_continue.verify`) exist but have no caller. Commit `af1e11d` fixed the renewed-proof defect: a proof
now records the exact generation values its own read produced (`retention_sources.recording`), and
`_check_protections` accepts those and no others. That fix has since been independently reviewed (see step 1).

**Rules every step keeps.** Delete only what the person previewed and confirmed. Keep-all, an absent policy or a
malformed policy never deletes. Never loosen a guard. Lock order: worker guard (`storage_operation`) → `host.exclusive()`
→ `storage.transfer_lock`; never join a job or take a scheduler lock while holding the transfer lock. Tests use
disposable managed roots only. Nobody enrols or sets a policy on the owner's lab or `data/`.

## Owner decisions (needed before the step named)

- **D1 (step 9): when retention runs.** Recommendation: **button only**. Every removal follows a fresh preview and
  confirmation; a save never triggers removal. That follows the owner's rule, and it removes the automatic post-save
  path, the browser-lease scheduling and most save-time races from scope. If the owner wants automatic removal
  later, it needs its own design.
- **D2 (step 13): enrolment.** Retention works only on an enrolled catalogue (one with a managed Host). Who enrols the
  owner's root, and when? Recommendation: the owner does it, by hand, after release, from written steps. No agent does it.
- **D3 (step 5): finished runs.** The proof of a final save has no next update, so under the contract it cannot
  authorise removing an older full checkpoint. For a finished run, only snapshots can be removed.
  Recommendation: accept this and say so on screen.
- **D4 (step 6): interrupted full-checkpoint removal at start-up.** Settling one needs a fresh CPU proof, which can take
  up to 20 s. Recommendation: settle snapshot intents at start-up. Leave a full-checkpoint intent pending until the
  person presses "Finish the interrupted removal".
- **D5 (step 5): accelerator runs.** The proof is CPU-only (`_require_native_cpu`), so older full checkpoints from runs
  that need MPS or CUDA stay protected. Recommendation: accept this and say so on screen.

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

**7. Destination reservations.** `training/worker.py`: run a physical check before each write and hold an in-flight
reservation for the estimated bytes (`GPTKind.step_bytes`) while the file is published. The existing
`_checkpoint_reservation` and download headroom must not count those bytes twice. Planned removals never count as free
space. Tests: inject ENOSPC and EDQUOT before the write and at rename. Expect the existing low-disk stop, the earlier
state still recoverable, and no deletion. Ticket: lab-g3c.11.2.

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
