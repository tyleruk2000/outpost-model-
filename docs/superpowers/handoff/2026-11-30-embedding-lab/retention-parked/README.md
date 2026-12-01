# Retention work parked at the teaching release

The owner explicitly stopped storage implementation on 1 December 2026.
Nothing in this folder is approved for application, pruning or deployment.
Resume only with fresh owner authorisation. The running teaching app retains
its existing keep-all behaviour; no owner folder was enrolled or policy enabled.

## Resume map

- lab-g3c.11.5: Review and settle genuine checkpoint publication ownership.
- lab-g3c.11.6: Make managed external readers strictly passive and lifetime-safe.
- lab-g3c.11.7: Finish managed host ownership and actual service lifetimes.
- lab-g3c.11.8: Protect checkpoint sources and implement guarded retention backend.
- lab-g3c.11.9: Complete retained-history teaching and final integration review.

Existing lab-g3c.11.3 covers the policy preview/confirmation UI and teaching.
lab-g3c.11.2 remains the backend umbrella. All are explicitly deferred. The final
integration ticket depends on both backend and UI. Each ticket contains exact
findings, source locations, prerequisites and acceptance cases.

## Evidence which survives temporary-folder cleanup

- HANDOFF.md records each source baseline, independent finding, completed run,
  unfinished boundary, process status and the exact resumption order.
- Five portable patches and patches.sha256 preserve the approved but unused
  admission foundation, original publication, its unreviewed correction1,
  original CLI, and partial host work. None is active application code.
- publication-review.md and cli-review.md are unresolved independent reviews.
  Publication correction1 has244passing/3skipped tests but awaits review.
  CLI correction1 was not started. The host has only four focused cases and
  no independent review. Read reports before using any claimed protection.
- Complete local server source copies, before/after proof packages and logs are
  preserved under .superpowers/parked/2026-12-01-retention in this checkout.
  That directory is intentionally git-ignored; SHA256.json records its files.
  Do not rely only on the older /private/tmp paths quoted in the historical
  handoff. The tracked patches and this repository's commits are the portable
  recovery path if the ignored archive is unavailable.

## Baselines and ordering

The original backend starts at e8adfad plus the admission foundation and the
seven independently reviewed private/passive files now in the teaching release.
Their exact list/hashes are in the private/passive package/report. Use the
recorded teaching-release commit to recover those files, rather than arbitrary
future HEAD versions. Create a separate checkout or disposable source before
applying any work-in-progress patch. Never apply these to the running source.

publication-original.patch follows that baseline. publication-correction1.patch
follows the original publication, and is NOT already present in the CLI/host
copies. cli-original.patch follows the original publication. host-partial.patch
follows the original CLI; its lab.py is consequently different from the plain
publication baseline. Correct and review publication and CLI independently,
then deliberately merge their shared training/runs.py before reconciling host
work. Do not replace whole files from one snapshot over another.

The unused admission source was removed from the teaching release after archival.
Its28Darwin tests were included in the successful combined3227-test run; the
remaining teaching application had3199passing tests in that same run. Directory
sync, file locks and fault proofs were tested on Darwin, not Linux or remote
filesystems. Named cross-device mismatch in the correction was injected.

## Rules still required before cleanup exists

Existing legacy catalogues require explicitly offline enrolment and a one-time
managed-host restart. New-root automatic enrolment needs proven exclusive creation.
Unknown, legacy, offline, unresolved and protected saves remain ineligible.
Actual reader/job/claim/cancellation/worker lifetimes, usable continuation proof,
publication generations, single-intent recovery and source-bound preview/apply
must pass independent review before a deletion surface is added. No owner-data
mutation, actual disk filling or live Outpost changes in implementation or QA.
