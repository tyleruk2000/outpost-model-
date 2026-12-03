# Independent older-full retirement review

Verdict: **request changes** for the archived older-full extension. Two formerly unresolved questions are now reproduced defects. A narrow correction is provided only as an unapproved candidate; this reviewer does not approve its own corrections. No main source, owner catalogue, live policy or Outpost changed.

## Reconstructed scope

Private source: `/private/tmp/modellab-retention-independent-42lmam0l`.
Base: current main `551c2931ac993ef046c04f3d8293ebae66fd0294` via git archive.
Applied sequentially with git apply --check:

- A-r4 snapshot-retirement.patch: `9c1d490f22240122b4105fb72a786ae492005614a67ad0c826df6de78fc708ca`
- B confirmation.patch: `729f4f906f7fa1a10c8ffd204150d3a01c345c63591de7d24045124cac16d4c8`
- C-r3 continuation-proof.patch: `27deb7843daef1b7240299fe21d5251d1af6dd79e6325c75feed71984faa456f`
- older-full-unreviewed.patch: `6f39eecd75bfe5b42dab7aaa64fd8c5d2c0cecf7539636da7428768d5fa244ea`

Patch archive: repository `docs/superpowers/handoff/2026-12-02-retention-candidates/`. Every patch hash verified; current source matched existing-file predecessors for A/B/C. Runtime is Darwin CPU, PyTorch 2.15.0, Python 3.15.2. All training/files were pytest-created disposable data.

## Findings

### P1: Constructed proof bypasses native continuation verification

`server/modellab/training/retention_retire.py:365` checks isinstance, source and next_update, then invokes caller-supplied `proof.check()`. `retention_continue.py:71` exposes a frozen dataclass accepting arbitrary revision, expiry and `_recheck` callback. No issuance identity binds it to successful native verification.

Reproduction: produce genuine owned native checkpoints at 0/2/4; mark current tokeniser failed; assert genuine `retention_continue.verify` refuses; construct the correct-source proof with a zero revision and no-op callback; call retirement with actual worker storage guard, host exclusive admission and transfer lock. The older full is deleted in BOTH local and named placement. This is an internal contract defect, not a claim of a remotely exposed HTTP exploit; the feature is still inert. Integrating its boundary as written would permit a caller error or substituted proof to bypass the last usable continuation check.

Correction candidate: identity-based weak issuance registry populated only after successful verify; exact proof type at retirement boundary; check refuses any unissued object. `eq=False` is essential so field-equivalent clones do not inherit admission. Subclasses overriding check must be refused as well. This is a cooperating in-process protocol, not a Python hostile-code sandbox.

### P1: Late changed proof input passes irreversible unlink

`retention_retire.py:395` checks native proof BEFORE `_target`, intent/publication checks, source ownership and rebind filesystem work. Original `current_protections` at line 402 then checks generations and expiry only. `retention_staging.py:272` calls this final callback immediately before unlink. It does not recheck training inputs.

Reproduction: obtain a genuine CPU proof; inject one tokeniser-ready-state change after `_check_source_owner` returns during the unlink authority callback. This models a relevant input changing during the intervening authority work. The proof now fails when independently checked, but both local and named retirement delete the old full and its staged inode. No canonical/staged recovery bytes remain. Same fixture and proper worker/host/storage guards as above.

Correction candidate: run `_check_full_proof` again in the final move/unlink protection callback, BEFORE resampling browser/operation protections, so slow proof checks cannot hide browser expiry. Existing expiry check remains last. This narrows the identified callback-ordering hole; it is not a claim of atomicity against arbitrary same-user writes after the final check.

## Independent evidence

Probe file: `/private/tmp/modellab-retention-independent-42lmam0l/server/tests/test_retention_independent_review.py`.
Original candidate log: `/private/tmp/modellab-retention-review-tests.log`: **4 failed, 4 passed in 20.60s**. Four failures are both findings in both placements. Passing controls are the two existing full staging/recovery cases and two new actual Continue parity cases.

The actual Continue test retires owned full step 2, retains full step 4, then calls ordinary `/api/runs/{id}/continue` at step 4. It compares the final step 6 against an uninterrupted run with the same configuration and real dropout. Model tensors, AdamW groups and every slot, batch RNG and CPU dropout RNG all match exactly, local and named. This proves the happy-path post-retirement parity missing from the previous handoff; it does not excuse the adversarial failures.

Reproduction command (from private `server` directory):

```sh
PYTHONPATH=/private/tmp/modellab-retention-independent-42lmam0l/server MODELLAB_THREADS=1 /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest -q -n 2 tests/test_retention_independent_review.py tests/test_retention_full.py
```

Candidate correction and manifest: `/private/tmp/modellab-retention-review-correction.patch` and `/private/tmp/modellab-retention-review-correction.sha256.json`. They apply AFTER the four archived patches, never directly to main. Only two runtime files and the independent probe test change. Final correction gate is recorded below; no full repository gate was run for this private technical-review candidate.

## Remaining integration contracts

- Another independent reviewer must review correction and boundary probes before older-full acceptance.
- One-use confirmation integration is still unbuilt; tests use the existing internal Approval helper, not a UI claim.
- Fresh-host full-stage recovery and competing external-reader proof remain outstanding; existing same-host recovery passes.
- Per-device reservations, worker policy scheduling, publication-generation invalidation, startup settlement and public mutation UI remain separate unbuilt work. No live activation is authorised by this report.
- Final-state proof has `next_update=None`; current older-full boundary requires keeper.step+1. Therefore final-checkpoint-backed retirement remains conservatively unsupported and needs an explicit contract before claiming general retention completion.
- Linux and actual accelerator behaviour remain unverified. This runtime reports MPS built but unavailable and no CUDA device.

## Final frozen correction evidence

Final patch SHA-256: `f1d093c97edf48b5ad85fbae69bcb54f4ab53923fe95bf8f4714ca69cc49a8b4`. Forward check against exact predecessor files and reverse check against candidate both passed. Final six-file focused gate: **60 passed in 41.29s**, log `/private/tmp/modellab-retention-review-correction-final.log`. This includes the four original failure probes, two additional subclass-bypass controls, actual Continue parity in both layouts, and existing continuation/retirement/staging/confirmation suites. Candidate remains unapproved pending another independent reviewer.
