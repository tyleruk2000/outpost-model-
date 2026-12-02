# Checkpoint publication ownership candidate

2 December 2026 · lab-g3c.11.5 · Isolated Darwin validation

The candidate establishes per-save publication ownership for newly authored ordinary local GPT checkpoints and snapshots. It preserves keep-all behaviour and gives later retention work an exact, passive ownership lookup. It contains neither runtime admission attachment nor a cleanup policy. The shared working tree and live files were untouched.

## Source and verdict

The frozen publication correction was reconstructed from base `e8adfad32b0ac2880b3dc3fb92207f36d5ddeda5` and its archived corrected-source tree. The archived SHA-256 manifest matched all two admission files, 14 original publication files, 16 correction proof files and 330 frozen source files. The original eight-file Darwin gate reproduced 244 passed with three skips.

The added checks then exposed six failures on that freeze. A named writer's real `ENOSPC` was masked by a changed owner, location, stage or payload directory in five cases. An unfinished local step also entered the recursive archive inventory. Both failed behaviours were corrected in the private port.

The review copy is `candidate/server`, with the working-source baseline in `baseline/server`. The ten-path patch is `publication-candidate.patch`. Its source and patch hashes are in `publication-candidate.sha256.json`. Forward apply with whitespace errors enabled and reverse apply against the candidate both passed. The patch bundles the two byte-identical approved admission prerequisite paths because the current source tree lacks them. It adds no CLI or host hook.

## Exact authority

| Boundary | Checked behaviour |
| --- | --- |
| Ordinary local save | Opens the real catalogue and run without following their managed components. It checks the same filesystem, current bounded run configuration, archive state and private staging inode. A staged write remains outside the payload tree. The final install is exclusive. |
| Finished programmatic rerun | Requires the stored run to be finished, an unenrolled catalogue and the exact prior receipt. It exchanges the two names atomically. If an unrelated prior occupant was displaced and the name still holds the new writer's bytes, it restores that occupant. If the canonical name also changed, it leaves both unexpected occupants at their current locations. No receipt is granted on refusal. |
| Durability and settlement | The new payload is synced before install. Eligible registration requires actual directory sync after shell, owner seal, pending, receipt and acknowledgement boundaries. A matching pending marker bars passive ownership. One offline reconciliation verifies the same payload and receipt under owner and exclusive reader admission. Failure of optional registration leaves the published payload usable by the ordinary reader. |
| Storage capability and placement | Open device, directory and file versions bind the rights. Copied or changed entries, user-linked authority roots, cross-device components and incomplete proof are ineligible. A positively unsupported, unenrolled volume with descriptor and exclusive-rename capability preserves Path-shaped keep-all writes and issues no receipts. Capability loss with either enrolment marker refuses fallback. The existing descriptor-free legacy path remains outside ownership. |
| Named destination | The writer reopens canonical owner, location, catalogue and payload evidence before allocation, after its callback, and before error cleanup. The current stage, pending operation and descriptor identities must agree. An original quota or disk-full error reaches the worker even when secondary cleanup conservatively preserves evidence. Stale discard refuses an independently published replacement. |

A settled receipt is scoped to one run, native format and integer step. Its `folder` records device and inode. Its `version` records device, inode, actual byte count, modification time and change time in nanoseconds. The per-run owner seal binds the catalogue, runs folder, run, metadata and receipt directories. The digest allows the three receipt records to be matched. It is finite settlement evidence under the cooperating-writer protocol, not a signature for arbitrary same-user file edits.

```
ordinary GPT writer
    |
    v
run/.publish-UUID/incoming [open inode, write, sync]
    |
    v
checkpoints/step_N.pt or snapshots/step_N.pt [exclusive install, sync]
    |
    v
run/.checkpoint-retention/receipts [pending, receipt, settled, retire pending]
    |
    v
passive exact match [recorded identity or unavailable]

archive and restore copy checkpoint and snapshot trees only
```

## Compatibility and verification

- Tiny still uses its separate stamped, bounded journal. A real Tiny captured update remains without a publication receipt. The ten-path diff leaves its training branch and its `cpu_rng` policy in place. The Tiny suite also exercises request replay and the Whole-word recipe.
- Ordinary mature CPU checkpoints retain the `training_rng` and `cpu_rng` writer and restore behaviour. The integrated scope includes the native measured dropout parity, exact capture and archive Continue tests. The One step teaching fixture now actually stops at the selected full checkpoint, as real Continue requires no later full to occupy the future save name.
- Run inspection keeps the bounded `get_for_inspection` and `open_inspection_step` paths. The new writer shares the checked metadata read for admission. Passive receipt observation does not settle journals or attach ownership to an archive, restored copy, changed save or old file. The archive-during-write case transfers a settled checkpoint, restores its bytes into a new inode, then refuses the now-stale publication. Archive engine interruption tests and the exact placed Continue fixture passed in the scoped run.
- The finite durability tests inject failure after payload, owner, pending, receipt and settled transitions and at pending retirement. Immediate and reopened passive reads refuse uncertain receipts. Offline reconciliation refuses a changed receipt and settles only its matching original published file. Named initial journal faults show both a pre-journal reclamation and recovery of the already-recorded stage. Named final directory-sync failure preserves complete bytes and the pending record.
- Native guide, initial, snapshot and ordinary full save tests exercise both Path and stream writing. Focused partial-write tests check `ENOSPC` and `EDQUOT` for each. The existing hardware checks inject a write-time quota error into the actual serializer. No disk was filled.

The scoped 16-file gate passed 443 tests with three skips in 112.00 seconds. The final publication, admission and teaching docstring run passed 72 tests in 11.76 seconds after adding pending-registration and retirement checks. The three scoped skips and Linux implementation were not exercised on this Darwin runtime. Cross-device and known-unsupported cases are injected; fresh supported APFS, archive transfers and actual native saves were exercised. The independent review and any later integrated gate are separate from this private run.

No retention decision consumes these receipts in this increment. The existing snapshot-promotion and explicit reset/archive operations keep their lifecycle. Future pruning still requires exact active-reader protection, host admission, policy, guarded deletion and reviewed UI. Owner catalogue aliases were not granted authority. The passive inspection path retains its existing configured-alias behaviour.

## Independent review correction

A later source replacement after the first successful payload directory sync initially refused publication but had already removed the previous authored inode. A disposable regression reproduced the loss. The revised install leaves the verified prior inode in its private staging directory through all syncs and optional registration. Any retirement reopens and compares the named run and staging directories, then checks the final canonical file against the still-open replacement descriptor immediately before removing the unchanged prior entry. The rollback branch also rechecks the open replacement before a second exchange.

The reviewer independently exercised substitution after payload sync and after completion of receipt registration. Both refusals preserved the unexpected canonical inode, the externally moved new bytes and the authored prior in private staging. Neither substitution acquired ownership. Both barriers are now checked by parametrised regressions. The revised writer and affected native save, location and dropout suites passed 140 tests in 23.72 seconds before adding the second permanent barrier parameter.

The final hashed publication, admission and teaching docstring suite passed 74 tests in 10.52 seconds, including both replacement boundaries. Production integration remains deferred until the external reader and host lifetime work have passed their reviews.
