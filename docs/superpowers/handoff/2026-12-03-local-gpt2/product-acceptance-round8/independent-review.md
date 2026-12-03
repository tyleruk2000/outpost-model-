# Round 8 independent actual API evidence audit

Accepted the retained **main API scenarios** at source `3907d24ab05d413f03f5da2b7345852051413b02dcc7f963cc160ad3a75259f1`. This is not whole-product acceptance: the result correctly records api_scenarios_complete=true and acceptance_complete=false; browser and remaining fault scenarios require their own evidence.

Workspace: `/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/modellab-gpt2-acceptance-4_va_xsf`. Reviewer used read-only bounded metadata/raw tensor/vector/hash checks, no model imports, model recomputation, server startup, process signalling or native flock acquisition. Product settlement validation was called read-only separately from the independent raw auditor.

## Saved numerical evidence

The full standalone numerical auditor completed successfully. Development uninterrupted `1c2ffafeff60` and resumed `dd35029b443c`, and standard uninterrupted `9bc14111258d` and resumed `c038bfdc6665`, match at all steps 0–3: every raw adapter, optimiser and RNG tensor hash and normalised metadata matches. Only run ID and lineage revision are normalised. Standard maximum run `df5289e3dd6c` is finished at 40 and has all 41 ordered, canonical-receipted, hash/length-verified states; the saved API's step/revision references agree exactly.

For every audited run, step 0 has exactly zero LoRA B and no optimiser tensors. First-update AdamW consistency was independently reconstructed from saved moments, counters, parameters and recorded learning rate: development 128 scalars with max absolute error 1.4953315252697053e-08; standard 147456 scalars with max error 2.1573156108734004e-09 (rtol 1e-5/atol 2e-7). This verifies saved-moment update arithmetic, not independently measured gradients or backpropagation. Authored random fixtures demonstrate mechanics, not pretrained language quality.

Both originals-before/after inventories match. Fresh streaming hashes of authorised authored originals, workspace source copies and owned bases match those receipts for both sizes. No original/base change was found.

## Retained comparisons

All three completed jobs were checked against their requested selected revision, actual saved publication receipts, exact restore checkpoint SHA/length, original prompt, and final arm's pinned prompt IDs. Six retained little-endian float32 vectors were bounded-read, independently SHA256 hashed, checked finite/in-range and mass within 1e-6. Each published table contains exactly the union of the two vectors' top eight IDs; every published probability equals its raw vector value. Each source profile and selected step agrees; both arms retain the expected model observation mode. Vector details and hashes are in the records audit JSON.

Recorded target-weighted mean losses (not independently recomputed model inference):

| Run | Final step | Targets | Zero loss | Final loss |
| --- | ---: | ---: | ---: | ---: |
| Development dd35029b443c | 3 | 518 | 5.561012436524321 | 5.560510105147785 |
| Standard c038bfdc6665 | 3 | 390 | 10.913000930883946 | 8.027837910713293 |
| Standard df5289e3dd6c | 40 | 390 | 10.913000930883946 | 5.663523026422048 |

The raw vectors substantiate displayed probability arithmetic; they do not independently establish the model's logits, decoded token pieces or held-out forward-pass loss. Those remain measured product outputs under the reviewed code and receipts.

## Settlement, guard and resources

Independent raw constructor auditing validates 16 operations, 69 registered child-exited owners and zero registered-without-launch owners, including all 41 owners in the fresh maximum training attempt. Claim/binding/terminal/supervisor digests, source/request/run lineage, generations, child inode and complete owner coverage pass. Every retained supervisor reports confirmed exit 0 without a stop reason. The product's read-only assert_jobs_settled also passes.

All three recorded server exits are 0. Their custody receipts cover 14, 32 and 83 sampled identities, record no remaining/unknown identities, and show successful nonblocking acquisition of the actual native lock after shutdown. A fresh read-only PID/creation-time check finds all 83 distinct sampled identities gone. These records do not independently observe historical Python watchdog joins or unseen short-lived processes; terminal thread/lock claims remain issuer records.

Every supervisor source and profile digest matches its launch/profile bytes. Frozen before/after receipts match, all 40 current source entries match, and current recorded application Python, immutable numerical Python/runtime and policy files agree with the freeze. No new sandbox-denial experiment was run; profile-byte agreement and retained execution records are not a new independent OS policy challenge.

All recorded stages stay within their declared caps, and operation session budgets record the same 900-second interval. Admission launches have no operation session budget by design. Maximum recorded child RSS is 2452619264 bytes (below 4 GiB); sampled per-child job bytes 504568025; whole-attempt job bytes 647108290 (below 2 GiB); whole-attempt temporary bytes 576385379 (below 1 GiB). These are recorded sampled peaks, not continuous upper-bound measurements. Across 3871 independent sampler rows, peak parent RSS is 387186688, summed child RSS 2469003264 and minimum available memory 8843067392 bytes. No inference of continuously absent transient peaks is made.

## Private evidence

- `/private/tmp/gpt2-round8-numerical-audit.json`: complete tensor hashes, checkpoint metadata/receipts and scalar reconstruction results.
- `/private/tmp/gpt2-round8-constructor-audit.json`: independent raw owner coverage and receipt digest checks.
- `/private/tmp/gpt2-round8-records-audit.json`: raw vector hashes/arithmetic, supervisor resources, source, process and custody checks.
- `/private/tmp/audit_gpt2_round8_records.py`: read-only records auditor; helpers `/private/tmp/audit_gpt2_numerics.py` and `/private/tmp/audit_gpt2_constructor_evidence.py`.

The first records-auditor attempts encountered schema differences (preflight maps to open; admission has no operation session budget), corrected only in the private auditor before the successful run. No product evidence or source was changed.
