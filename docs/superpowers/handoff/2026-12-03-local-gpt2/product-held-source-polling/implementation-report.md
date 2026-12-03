# Comparison held-source polling fix

Frozen candidate: `/private/tmp/gpt2-comparison-checks/tree`, baseline root `c1165cd0c2539bd7108097a991366054d75ef300`. Full patch and exact before/after SHA-256 in this directory. No root edits, model runs, optional imports, downloads or policy/deadline changes. Tests use the existing genuine scheduler plus harmless child fixture. Independent review and joined source refresh/native acceptance remain required.

## Diagnosis and boundaries

`ProductWorker.__init__ -> copy_receipt -> ProductAssetReceipt.copy_to` invokes the caller directly and through descriptor checks for each 1 MiB chunk. Old comparison callback rehashed the whole execution source inventory and both saved checkpoints repeatedly; each source-member callback reread current run/access metadata. **It did not rehash the 497 MB base**: ProductAssetReceipt.recheck and native InputFile.recheck are identity/stat checks. Streaming base bytes retain their existing SHA/length checks. Repetition scales with base chunks and checkpoint/source size.

Comparison now holds `CheckedRuntime.polling()` for the whole operation. This context first verifies full current runtime, obtains exact checked source bytes, and opens every source plus source-hashes.json through deduplicated HeldDirectory parents and no-follow descriptors. It compares captured source bytes to verified snapshot bytes, inventory canonical digest to the frozen identity, and requires fstat/linked-stamp stability around each read. Entry ends with another full runtime check plus pin check. Failed capture and normal/exceptional exit close all descriptors; retained callbacks refuse after close.

Frequent callbacks check cancellation, exact real lease/verifier/custody, original session budget, current private/source/run authority, base/preparation descriptor identities, held checkpoint index/file identities, output identities and every held source/inventory/policy descriptor and linked stamp. Normal approval is reread each time. Isolated approval derives from the pinned verified execution identity while checking the exact startup marker and scheduler data root each time; it deliberately avoids the isolated executor._approval's hidden full _snapshot. No approval is fabricated or cached across operations.

Full runtime content and checkpoint hash checks remain before AND after each arm and in the final publication callback. Existing streamed copy hash checks, staged input capture and native source verification remain unchanged. OpenCheckpoint.check_identity extracts the existing checked-index/file/stop checks for polling; full recheck still hashes and now finishes with an identity check.

## Launch gap / integration dependency

Current supervisor verifies checked_sources before copying; worker verifies sources at startup and before every command/model use. Inspection found no final parent check between staged-input/profile/launch-file preparation and Popen. Root's custody author owns supervisor and is adding a final checked_sources()==self.source_revision plus self.check_stop barrier immediately before Popen, with launch-state tests. **This package alone must not be claimed to close that pre-Popen gap.** Join that reviewed change before actual acceptance.

Custody author also changes construct_owned to consume `runtime_authority=runtime`; merge that keyword into the comparison call when their API lands. This package intentionally uses the current accepted constructor seam so its standalone tests bind real existing APIs. No supervisor or assets edits here.

## RED / GREEN and measurements

- `../red.log`: counted copy polling failed (32 whole saved rechecks in 16 polls); mutation test passed.
- `../runtime-red.log`: nine new polling tests failed for missing context API before implementation (after refreshing private manifest to remove unrelated stale-source failure).
- `../identity-red.log`: saved mutation immediately before copy polling passed the old callback and failed the deliberate test; fixed with explicit checked-reader identity seam.
- Final `../joined-green.log`: **161 passed in 19.06s**. Includes runtime, comparison, publication, activation/rechecks and JobService comparison regressions. Source/lock/policy mutation, identical-byte inode replacement, ancestor replacement, approval/cancel/lease revocation, isolated marker replacement, capture-time mutation and descriptor closure, same-step publication mutation, second-arm refusal, copy-poll saved mutation, callback no-source-rehash and no-saved-rehash tests.

Command from candidate/server:
`/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest tests/test_gpt2_runtime.py tests/test_gpt2_comparison.py tests/test_gpt2_publication.py tests/test_gpt2_activation.py tests/test_gpt2_activation_rechecks.py tests/test_gpt2_comparison_jobs.py -q -n 0`

`../measure.py` and `../measurement.json`: disposable 8 MiB actual ProductAssetReceipt copy, real source _snapshot and bounded read-only run-config callback, two actual read-only saved files (1,796,288 bytes each). 118 polls, 4,602 source callbacks. Old 1.492s and 423,923,968 saved hash bytes; narrow checkpoint-only fix 1.289s. This proved source fan-out still dominated.

`../measure-pinned.py` and `../measurement-pinned.json`: same actual disposable copy with concrete CheckedRuntime polling, approval-file checks, full held-source stamps, base receipt checks and bounded actual run-config authority reads. 118 polls / 1,180 authority callbacks; 0.281s initially and 0.213s on the final frozen-source rerun (recorded in JSON). No model/process/server invocation or global native lock acquisition. It does not instantiate full live permission services or held saved-reader checks, so timing is a bounded diagnostic, not full-size acceptance or exact end-to-end speedup proof.

Private source lock refresh changes only comparison/runtime/publication entry hashes; all members remain present, no policy or original proof changes. Root must regenerate the union with custody changes and obtain fresh actual execution evidence. Existing round4 failure is preserved, not reclassified as success.
