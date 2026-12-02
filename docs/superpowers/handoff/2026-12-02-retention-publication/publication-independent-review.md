# Independent review of checkpoint publication ownership

Reviewed candidate patch SHA-256 `6d8462f979f3d839089581caf8c7dd06972ee86d0c9d0c06108bec51e43d9586`. Review used its private candidate and disposable lab fixtures. The first candidate failed the post-exchange boundary below. The corrected private increment is approved for the next dependency.

## Finding

**P1 · Preserve the previous checkpoint if the canonical file changes after the exchange.** `candidate/server/modellab/training/retention_publication.py:273–290` checks the exchanged files before syncing the directories. It then unlinks the displaced authored checkpoint. The caller verifies the new canonical filename after that unlink. A canonical replacement during the successful directory sync therefore makes the caller refuse only after the original checkpoint has been removed.

A disposable probe in `/private/tmp/modellab-publication-after-sync-review.py` replaced the new canonical file immediately after the first successful payload-directory sync. The caller reported “step_2.pt changed during publication”. The new outsider and independently moved incoming file survived. The preceding checkpoint's bytes were absent from the run, including private staging. The final lookup correctly granted no ownership.

Retain the displaced checkpoint until the exact, synced canonical file has been rechecked. Preserve both files when the recheck fails. The existing exchange fault tests replace the target before the initial post-exchange check. The new regression needs the later sync boundary.

## Scope reviewed

- Exclusive first publication and explicit finished, unenrolled, previously authored rerun have separate admission. The late failure above keeps the original acceptance condition open.
- Positive directory sync and the pending, receipt and settled records make uncertain writes ineligible. The fault cases test immediate and reopened passive observations, plus reconciliation of just the authored matching receipt.
- Local ownership is anchored to the real root, runs, payload and receipt directories on the same device. Managed capability loss refuses the legacy fallback. The unsupported keep-all case uses the Path-shaped writer and earns no receipt.
- Named publication takes the exact current owner, location, operation and directory identities before allocation and after the callback. Failure cleanup preserves unrelated stage evidence and the original writer error. The independent stale-discard case checks retained replacement files.
- The ordinary writer keeps full and snapshot formats. Tiny keeps its stamped journal, and the ordinary CPU RNG receipt stays in the native payload. The bounded saved-run inspection entry points stay separate. Archive avoids private staging, and restore never inherits a former local payload's ownership. These scenarios were covered by the implementer's candidate tests.
- Reviewed candidate reports 443 scoped tests passed with three skips and 72 focused foundation tests passed. I independently executed the fault probe above. Darwin ran supported-path tests, with cross-device and unsupported paths injected.
- Runtime, reader, CLI admission and guarded deletion are separate dependencies. This review did not enable enrolment, pruning, a policy, or a change to any owner catalogue.

## Correction approved

Verified corrected patch SHA-256 `2023f89d5351b41752f5f95289724108f2db23b3ef102bd154539422aef94f02`, all ten candidate source hashes, and forward and reverse apply checks with whitespace errors enabled. The corrected source keeps the previous inode in private staging through the payload and receipt syncs. It verifies the current run, placement, staging directory and exact synced replacement descriptor before removing the previous file.

Both independent disposable probes passed. One changed the canonical target after payload sync. The other changed it immediately after receipt registration. Both refused the changed target, preserved the replacement, the independently moved new bytes and the previously authored inode in staging, and returned no registered ownership for the outsider. The permanent regression tests both timings. The final foundation gate passed 74 tests. The broader 443-test candidate gate and 140 affected-test rerun support the other reviewed behaviours. This approval applies to the private publication increment. The separate reader and host acceptance still governs production integration.
