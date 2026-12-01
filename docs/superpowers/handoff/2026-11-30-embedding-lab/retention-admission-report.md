# Checkpoint retention admission foundation

Two new files await independent review. The repository already has a storage.py module. Root approved placing the new production module beside it. The checkout is on main. No application, reset route, writer, reader, owner setting or checkpoint was changed. The only production-module import is in the new test file.

## API and protocol

- `enrol(root: Path)` explicitly prepares an existing canonical catalogue directory on a recognised local volume. It creates a private `.retention-admission` directory and two permanent single-link files, `host-owner` and `external-readers`. Only the process that exclusively created the directory can create the files. A second enrolment only verifies the existing pair. Failed or interrupted enrolment can leave an incomplete directory. All subsequent attachments and enrol attempts then refuse until independently resolved.
- The owner file records the device and inode identities of the catalogue, metadata directory and both lock files. Opening compares this bounded record with the actual open descriptors. Named anchors are checked through descriptor-based directory walks before admission and again after flock. Each active lease pins its directories and both file descriptions. Replacing an individual lock with a regular copy of its original contents fails verification, including on a fresh attachment.
- `owner(root)` and `reader(root)` acquire immediately and return explicitly closeable context managers. Each caller obtains independent open file descriptions. A writable owner holds an exclusive host-owner flock. Each external reader holds a shared external-readers flock. `owner_handle.exclusive()` tries once for an exclusive external-readers flock on a new description. A probe also duplicates the elected host's descriptor so that closing the owner during a probe leaves election protection in force until the probe closes.
- All flock operations are nonblocking. `AdmissionBusy` reports an actual conflicting lock. `AdmissionUnavailable` reports missing, incomplete or changed metadata, unsupported capability, or an inherited/closed handle. Neither successful nor failed admission performs a checkpoint operation. Using a missing or refused managed reader as a signal to proceed unguarded would violate the protocol.
- Nested scopes on the same handle retain the outer lease. Independent handles cannot release each other's admissions. Explicit close is idempotent. Release closes descriptors and leaves the persistent names in place. A process-wide mutex serialises descriptor setup/teardown with fork. The live-resource registry exists only for closing child copies. It does not coalesce clients or share open file descriptions for conflicting roles. The child closes inherited resources without an explicit unlock and inherited handles reject use. Descriptors are close-on-exec.
- Local capability admission currently recognises Darwin APFS/HFS local disk devices and Linux ext2/3/4, XFS, Btrfs and tmpfs via the mount table. An unknown volume is refused. Darwin APFS is the actual test platform. The Linux branch and Darwin HFS have not been exercised here. The protocol assumes one host, a shared catalogue identity, cooperative participation and trusted authority for explicit first enrolment. Metadata loss, a newly created catalogue at a reused pathname or a changed mount identity requires a separate administrative decision. The receipt provides consistency evidence and is not authenticated against a same-user actor able to rewrite the entire catalogue. NFS/SMB, arbitrary concurrent namespace edits and crash-durable checkpoint publication are outside this proof.

## Verification

On arm64 macOS 15.6.1 / Darwin 24.6.0, the checkout focused suite reported **23 passed in 5.61 s**. The frozen copy independently reported **23 passed in 5.43 s**. Both commands used the checkout interpreter. Each child process sets an explicit PYTHONPATH from the tested production module's location.

Checkout command, from server:

```sh
PYTHONPATH=. .venv/bin/python -m pytest -o addopts= -q tests/test_retention_admission.py
```

Frozen command, from the frozen server directory:

```sh
PYTHONPATH=/private/tmp/modellab-retention-admission-source-bd35qyaj/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest -q -n 0 tests/test_retention_admission.py
```

The cases cover two independent reader processes, a competing owner, both admission directions, separate and re-entered same-process scopes, failures preserving existing locks, normal and abrupt exit, transient and abandoned first enrolment, a changed root or metadata directory, replaced/hard-linked/symlinked/special files, replacement during flock, aliases, refusal on missing/unsupported capabilities, descriptor counts across repeated failure and close, a live forked child and explicit close after descriptor reuse, exec with close_fds=False, stable lock names outside reset collections, and an unchanged disposable checkpoint. The tests use bounded coordination and kill/reap helper processes. The fork case covers all three lease roles. Missing module, failing nested-scope lifetime and missing-flock capability were observed during test-first development. Root is coordinating the separate broad gates. This candidate ran only the requested focused verification.

## Frozen evidence

- Frozen source with required server dependencies and test fixtures: `/private/tmp/modellab-retention-admission-source-bd35qyaj`
- Applicable two-new-file patch: `/private/tmp/modellab-retention-admission-review.patch` (SHA-256 `852d46e2eceb1332c6554dc21c15721b477f2661e1476ecf0c5eb525ab58ea77`). Applied to an empty disposable tree and matched both frozen source hashes.
- `server/modellab/retention_admission.py`: `bd82ff9359dadd9e2786ecd2acd0b2bddc24522f7a3742c8b67ac26ed21640c9`
- `server/tests/test_retention_admission.py`: `b54dbd86768e9aad8b22bbaab2d46aba1584ec980d7ed60b142df8dffa93367a`
- Manifest: `/private/tmp/modellab-retention-admission-sha256.txt`. Test output: `/private/tmp/modellab-retention-admission-frozen-test.log`.

Runtime attachment, source registration and lease coverage, host construction and shutdown settlement, publication, archive/recovery and reset ordering still need their separate reviews and gates. No deletion policy is enabled.

## Correction 1 after independent review

The first review requested two changes. Both regression cases failed against the prior production implementation and fork helper. A fresh process reported `enrolled` after the occupied catalogue's lock directory moved aside. A child stalled in an at-fork hook before the ready handshake, and the helper exceeded the external 15-second deadline. The regression runner had its own isolated process group to terminate the disposable family on this baseline failure. The red run recorded **2 failed, 23 deselected** in `/private/tmp/modellab-retention-admission-fix1-red.log`.

**Enrolment.** An independent, permanent, single-link file named `.retention-enrolment` now sits directly inside the catalogue root. Only its exclusive creator, after checking that the lock directory is absent, can create the lock directory and its two lock files. The bounded identity record has moved from the owner lock to this independent file. It includes the identity of the record itself as well as the catalogue, lock directory and both lock files. The creator flushes the directory entries and syncs the record. All admissions require the record and the original matching pair. Both metadata names sit outside ordinary reset collections. Losing either the directory or the root record alone, replacing a record with a byte-for-byte copy, and interruption after creating only the record all refuse fresh admission. Restoring the original directory while the original independent reader is still live makes a subsequent owner probe report busy. This revises the earlier two-file description of the coordination metadata. The scoped source change still consists of two files.

As with whole-catalogue rewrites, removal of *both* independently named pieces of evidence makes an explicitly initiated first enrolment indistinguishable from enrolment of a genuinely new catalogue. The cooperating-client contract requires preserving the permanent root record. Future runtime attachment must establish authority separately before requesting first enrolment on a previously used or offline catalogue. This correction does not introduce automatic enrolment or repair at any application entry point.

**Fork harness.** The helper parent owns the ready deadline and a bounded child wait. During unwind it kills and waits for any still-live child, including a child blocked in an at-fork hook. An outer watchdog starts the helper in a separate session and can terminate its entire group. The new stalled-hook case records the real child's PID, blocks before the child can send a ready byte, and verifies that this PID is gone after the helper returns.

**Verification.** On Darwin arm64, all **28 tests passed in 6.96 s** in the checkout and **28 passed in 6.86 s** from the frozen correction. Linux remains unexecuted. The normal gates on the separately frozen integrated candidate remain owned by root. No production caller, owner data or checkpoint changed.

Checkout used the same focused command as above. From the corrected frozen server directory:

```sh
PYTHONPATH=/private/tmp/modellab-retention-admission-fix1-source-3bc2b_6d/server /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest -q -n 0 tests/test_retention_admission.py
```

- Frozen correction: `/private/tmp/modellab-retention-admission-fix1-source-3bc2b_6d`
- Correction-only patch against the exact original freeze: `/private/tmp/modellab-retention-admission-fix1.patch`, SHA-256 `59d71a96f71f2cb496804220a5b182814583b6fac0fef0cb7f7ff1bda846684c`. Strict forward apply reproduced both corrected hashes. Reverse apply check succeeded on the corrected freeze.
- `server/modellab/retention_admission.py` SHA-256 `47c0849d092e44ad098e19d8ddc407311d1c75b75ecac1f3d093e3cf4903eb50`
- `server/tests/test_retention_admission.py` SHA-256 `6a983fb7c0e56af2f6c2b0474b7f703595a3280af23b72d15f212a0b72d74bce`
- Evidence: `/private/tmp/modellab-retention-admission-fix1-sha256.txt`, `/private/tmp/modellab-retention-admission-fix1-checkout.log`, `/private/tmp/modellab-retention-admission-fix1-frozen.log`.

Independent re-review remains outstanding.
