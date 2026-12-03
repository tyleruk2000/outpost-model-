# Task 3 supervised authored-GPT2 proof — awaiting independent review

This is the private implementation/evidence handoff for the separately approved supervised stage. No root/app/API/UI changes, downloads, owner data, commits or full server/web suite were performed. Exact authored v3 is the sole input. The previously reviewed default 64 MiB / 16M admission policy and prior inputs/recipe/checkpoint/probe sources remain unchanged. `available` stays false: this is not product readiness or a generic pretrained-model importer.

## Frozen scope and runtime

The new `fullsize.py` path requires the explicit `gpt2-authored-v3-supervised-proof-v1` selector and frozen exact fixture manifest. Parent AssetReceipt retains five open file descriptors, lengths, stamps and SHA-256; hashing/copying uses 1 MiB chunks. It never creates a 500 MB BaseReceipt or imports torch/Transformers. Only the guarded child opens the retained full-size bytes and model. Existing default inspect_base still refuses the fixture before tensor inspection.

The 124,439,808 unique-parameter, 148-tensor, 497,774,176-byte weights fixture and 50,257-ID original reachable dictionary are unchanged from the accepted structural stage. Full bundle: 500,914,762 bytes. The matching dictionary is locally authored, not the pretrained GPT-2 dictionary. Exact immutable fixture provenance remains `/private/tmp/gpt2-fullsize-authored-v3/provenance.json`.

Final locked source revision: `47302001e46e21b1ed816e0f6c4954f47b33fdf202919a95f07d9447b399fc81` (path independent). Runtime: Python 3.13.5, torch 2.15.0, Transformers 4.57.6, tokenizers 0.22.2, PEFT 0.18.1, safetensors 0.8.0, NumPy 2.5.5 and psutil 7.2.2. The child checks the frozen runtime before preparation/model imports. Hardware/guard gate is exactly Darwin arm64, macOS 15.6.1, Apple M2 Max, fixed installed optional interpreter and Seatbelt. Other environments refuse; no fallback guard is used.

Qwen's accepted lifetime supervision semantics were copied into a separate GPT-2 supervisor: independent source/policy/asset contract, clean environment, denied network and outside read/write probes, continuous watchdog across idle gaps, per-stage/total deadlines, sampled RSS/parent-pressure checks, serial protocol, bounded telemetry, owned group identity checks, confirmed teardown and inherited heavy-model slot. The lock filename remains the shared `modellab-chat-native-<uid>.lock`, preventing concurrent GPT-2/Qwen model ownership. Qwen sources and identity were never modified or relabelled. The GPT-2 environment and execution use one CPU thread.

## Caps frozen and approved before model execution

| Control | Frozen cap |
|---|---:|
| Source verification/copy | 90 s |
| Probe / preparation | 30 s each |
| Open / restore | 120 s each |
| Each update | 90 s |
| Comparison | 120 s |
| Save | 45 s |
| Close | 15 s |
| Total owned lifetime | 900 s |
| Sampled child RSS refusal | 4 GiB |
| Parent available memory at admission and before open/restore dispatch | at least 8 GiB |
| Parent pressure stop threshold | below 4 GiB |
| Free disk at admission | at least 6 GiB |
| Job bytes / simultaneous temporary-write allowance | 2 GiB / 1 GiB |
| Sampling / retained samples | 125 ms / 15,000 |
| Frame / request / stderr / checkpoint | 256 KiB / 8 KiB / 64 KiB / 16 MiB |

No cap was raised. Runtime version binding and publication cancellation checking were tightened after an initial successful quartet; the complete quartet was then rerun with the final source revision. Initial v1 evidence is preserved, not relabelled as final.

Parent copy checks byte counts, free-space reserve and cancellation/deadline at chunk boundaries. The child checks current bytes plus bounded checkpoint staging allowance before each write; the checkpoint library independently bounds serialized bytes. Parent publication also bounds every copied artifact. The watchdog additionally samples job/temporary bytes and rejects unexpected links/entry counts or output-root replacement. Hard checked-byte allowances are different from sampled occupancy observations. The copied read-only model snapshot is accounted in input/job bytes; sampled temporary bytes specifically count pending dotfiles and cache files. Its initial streaming copy's cumulative bytes are recorded as input bytes, not falsely called a sampled temporary peak.

External sampled child CPU, child-reported operation CPU, wall time, file bytes and sampled child RSS remain separate. RSS sampling is a backstop, not an allocator quota or exact peak. No unsupported hard memory/power-loss claim is made.

## Actual final-source jobs

| Job | Wall s | Peak sampled child RSS B | Observed child CPU s | Sampled peak job B | Sampled pending/cache B |
|---|---:|---:|---:|---:|---:|
| full | 9.643 | 2,396,831,744 | 8.660 | 506,908,295 | 0 |
| resumed | 8.987 | 2,490,122,240 | 7.917 | 506,303,387 | 0 |
| zero-comparison | 7.529 | 1,986,117,632 | 6.840 | 501,522,763 | 0 |
| final-comparison | 7.453 | 1,951,809,536 | 6.828 | 502,713,039 | 0 |

All four exited zero and were confirmed reaped. Each has a fresh path-specific guard/profile identity and its own actual supervisor receipt. Full run saved steps 0/1/2/3. Fresh child restored step 1 and completed steps 2/3. A checkpoint-only independent verifier compared every named tensor: **98/98 bitwise equal at both steps 2 and 3**, including adapters, optimiser moments/counters, CPU RNG and sampler state. Complete checkpoint manifests match exactly. Subsequent update receipts match exactly after excluding independently measured operation timing.

The actual first update scored 232 targets (sampled windows 3,2,1,0), loss 10.93646240234375. One real lora_B coordinate changed from 0 to -0.0049996995367109776 with gradient 0.00016677322855684906 and initially empty moments. Independent AdamW reconstruction error is 6.73e-10. First target ID 2063 has probability 1.1682862350426149e-05 and loss 11.35738754272461; the independent negative-log identity error is 3.61e-9. Model attention/residual/embedding dropout remains 0.1; LoRA dropout remains the reviewed 0.0.

Separate zero/final processes scored the same **63 held-out targets**, preparation `178d441ab8c5991476dfdb7efa434b3383f9e83c317b8a268517dc6184d6e233`, fixed prompt IDs `[50256]`. Zero loss: 10.909350168137323. Step-2 loss: 8.829932716157701. Next-token argmax ID/probability changed from 5220 / 0.0001445635425625369 to 220 / 0.0029011957813054323. No text was generated. These are observations from randomly authored weights and short authored text, not a pretrained-quality/generalisation claim or a guarantee for user data. Available base-training overlap stays unknown.

An additional reserved owned-copy reopen moved the original v3 input directory out of the way, restored the saved step-2 child using only the owned copy, and produced exactly the same comparison. The child exited zero and was reaped. The original directory path was restored in `finally`, and every original file hash was rechecked unchanged. Its receipt is `source-moved-comparison/result.json` beneath the final evidence root. No model updates were run during relocation.

## Publication and recovery boundary

OwnedPublication opens and retains a plain directory descriptor plus dev/inode, journals a unique operation and identity, copies/verifies bounded artifact bytes, then exclusively links within that held directory. It rechecks the path identity and cancellation before publication and completion recording. Existing destinations are never replaced. Worker failure/unconfirmed exit refuses publication even if a checkpoint reply exists. Recovery accepts only matching complete operation/identity/directory evidence, a confirmed zero exit and exact artifact length/hash. Missing/partial journal, mismatched identity, changed bytes or an uncertain previous operation refuse; they are not overwritten or silently retried.

Tests exercise output-directory replacement, interruption at fsync/link/completion-record stages, existing destination preservation, failed/unconfirmed worker refusal, cancellation before linking, and complete-output recovery plus corrupt-output refusal. Actual saved steps were published and independently recovered after confirmed child exits. The worker watchdog also detects replacement of its output directory and kills/reaps the child. This is explicit process-interruption recovery; it is not a guarantee against arbitrary hostile same-user edits to every trusted file or platform power-loss recovery.

## Verification and package

- Initial parent/protocol/publication test RED: six missing-module failures; later guard staging exposed Codex's outer sysctl denial. Authorised execution outside that outer sandbox used the actual Seatbelt guard, never a fallback.
- Publication boolean-exit regression RED then fixed; cancellation and missing frozen-runtime contract RED then fixed. Final runtime dictionary uses actually observed installed versions (a provisional test expectation was corrected from tool output before freezing the policy).
- Fix1 review regression: restore originally dispatched with only 6 GiB available, while open refused; RED 1 failed / 3 passed. One-line fix applies the unchanged 8 GiB check to both commands before writing. At 6 GiB both now refuse without child stdin writes and are reaped; at 8 GiB both dispatch and close. The independent 4 GiB running-pressure threshold remains unchanged.
- Final-source guarded invocation: **32 tests passed in 3.13 seconds**, including both real guarded cases, all prior lifetime/publication regressions and the four new allocation-admission cases. Parent-only invocation: **30 passed, 2 skipped** before that guarded run.
- Final structural/default-refusal suite: **14 passed**, including all 50,000 merged-piece reachability checks and unchanged source hashes after relocation.
- Final-source full-size quartet and explicit relocation job completed; independent tensor/state/maths verification passed. Prior inputs/recipe/checkpoint/probe hashes remain exactly reviewed.

Evidence root: `/private/tmp/gpt2-supervised-proof-fix1/`. Key records: `summary.json`, `independent-parity.json`, `measurement-summary.json`, each job's `result.json` and actual `supervisor.json`, `source-moved-comparison/result.json`, actual published checkpoints and `proposed-browser-json.json`. Historical quartets remain `/private/tmp/gpt2-supervised-proof-v1/` and `/private/tmp/gpt2-supervised-proof-v2/`; neither is relabelled with the fix1 revision.

The proposed browser JSON is a bounded mapping of actual proof records, not implemented API availability. It has opaque IDs and effective privacy `false` only for these authored fixtures. Product admission/permission/privacy propagation, user text inputs, queue integration, ordinary Stop/Continue, reset/delete races, UI and deployment remain root-owned subsequent work. See `subsequent-product-plan.md`. Independent review gates integration of this proof. Do not close the combined own-model product ticket on this evidence.

Fix round 1 also reran the entire exact-source quartet and relocation because the combined source manifest includes the changed parent supervisor. Caps, fixture, recipe and numerical code remain unchanged. See `/private/tmp/gpt2-task3-fix1-report.md` for the preserved original review and incremental/full replacement package.
