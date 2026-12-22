# Independent review of local GPT-2 and chat export, 22 December 2026

**Verdict — confirmed with limits.** I found no blocking defect in the reviewed changes or the acceptance evidence for lab-0ha and lab-52o item 2 at `a7f710da07cc019d0b8b427d1130ac3d7c0ab22d`. This review supports the three relocks in `13d19494`. It grants no activation or approval for the owner’s lab.

I did not build or run the acceptance. I wrote the checks in `.evidence/independent-2026-12-22/` in worktree `agent-a8078bf9732e69b50`. They read the checkout, Git objects and retained files locally, without calling the acceptance or audit functions. I used the server environment for Parquet and the examples environment for NumPy. I did not start new native jobs, repeat the acceptance or run repository gates.

## Evidence and correction

- The reviewed report is `observations.md` in `.evidence/gpt2-acceptance-2026-12-22/`, SHA-256 `17d02255d3a2bfe372d4475ffb4dc00b136a3ed1c43dc94ff79a48fd49c31c7c`. The input diff hashes to `91c4eb4b8189d6a220b8842145e01cf98d59bc80ea4046babc5704f03ccaf6b2`.
- I found one numerical reporting error. The merged reader’s maximum absolute logit difference was 0.03680419921875. At six decimal places this is **0.036804**. The coordinator corrected 0.036805 in the report before the hash above was taken.
- `man.py` verified all 24,820 distinct entries of `MEASUREMENTS.sha256` (SHA-256 `afc11c1419a27b3a2846f4ac004ce748bebf4325a4a45e3ce843757eb2c1a1ea`). `check.py` separately verified that all seven original listings equal their archive listings, that all 19,278 files are present with the recorded bytes and that the archives have no extra files or symbolic links. The five standard and ten development weight files matched their respective authored weights. These checks establish contents. They cannot establish an archive’s original inode, allocation or copy method.
- The one-update trial’s 92 seconds include setup through completion of training. The outer stage lasted 94 seconds including teardown. All 16 GPT-2 condition logs and three Qwen logs ended with qualifying readings. The highest GPT-2 one-minute load was 4.4253. The smallest qualifying GPT-2 memory and disk readings were 13,886,242,816 and 9,871,097,856 bytes. I checked the records of starts, not continuous machine conditions.

## Source and code review

I hashed each member of all eight locks both on disk and from the commit and checked the lock files themselves. The GPT-2 product, GPT-2 tuning and chat export inventories contain 46, 13 and 10 members. The three sorted, compact JSON digests and the independently derived GPT-2 policy, runtime and guard agree with the report. All 452 application Python entries in each start inventory matched the checkout. Every retained pair of before and after inventories agreed.

| Identity | SHA-256 |
|---|---|
| GPT-2 product | 8d1176b40f31cd4924d9db96164564dc509ebc9d49ae511e61b94e704f9ffb45 |
| GPT-2 tuning | 2ea3d4fd7fa1b89af742036ab100f7dc2110a16aa03671862a41ee089efee338 |
| Chat export | 6c6ef72e44c8cb6213581e09669ee03c948d405007683d8e8f4f8bed0a0f6367 |
| Policy | 630f9100b647de084c1af70ceb086f9ea29cc89401e35f97aeac7cc593f9d9fe |
| Runtime | 39a9ed0a39d7cdfb5958d1a80c5fe2cab7ecff856e3aab5bed8053a757e568e3 |
| Guard | 5e12bed3048870445df22fbc2ca009884dfa822088a69f04cb824a73981e02fa |

The relock changes nine hashes across seven files. The example changes concern wording about tokens. The substantive product changes accept the new row rule in preparation and check Hub lesson jobs before starting other work. The dataset builder records the row rule in the fingerprint and cuts between rows. The knowledge reader groups consecutive rows within each part to bound its record count. GPT-2 reconstructs one document per entry, checks row order, offsets, split membership, split digests and bounds after reinserting separators. Its page catches fewer than two entries. Two entries alone cannot guarantee distinct usable text. The backend still decides that.

I reviewed `ab600df6` separately. The active-work checks now give `reset_busy` first. On the idle path `assert_jobs_settled` still runs inside the reset barrier, both before closing the download scheduler and before deletion. The two Hub tests distinguish an owned running job from an idle lab with an unresolved launch. The coordinator’s targeted test log records 154 passes. The locked caller uses the existing bounded, descriptor-based readers. The separately maintained Hub helper `hub_lesson/jobs.py` itself remains outside the GPT-2 source lock. This is a limit on transferring the measurement to a later installation. It is already an owner decision in lab-cb9.

## GPT-2 recomputation

`g.py` parsed the raw safetensors headers, named arrays, checkpoint indices, completion records, metrics, profiles, launches and supervisor files.

- All 114 committed states across 11 runs name recipe v2, clip norm 1.0 and constant rate. All initial B matrices are zero and step 0 has no optimiser entries. Each state has the expected file length and digest, a version 2 exit with the three guard refusals, confirmed exit, released lock and joined watchdog, linked by digest to a zero-exit supervisor.
- Stop at 1 and Continue to 3 matched the uninterrupted four states and losses for both sizes. Development `0166be7ecda6` matched `f4d1ae67d4ed`. Standard `0caf29ab9091` matched `8a970286212b`. The 41 states of `e9e4ea4ff96e` and two of `90c569dfe49b` matched their prefixes of `6a228369b587`. I compared names, dtypes, shapes and tensor bytes including moments, counters and randomness, and parsed metadata excluding only run ID and lineage revision across runs.
- The 40 replayed states match with **no** metadata exclusions and 40 exact recorded losses. Only 24 files are byte-identical. Equality concerns named content.
- I reconstructed AdamW from the stored moments in float64 with bias correction and decoupled decay. Maximum first-update errors were 2.158 × 10⁻⁹ or less for standard and 1.496 × 10⁻⁸ or less for development. Across all 5,898,240 control parameter updates the maximum was below 1.597 × 10⁻⁸.
- For each control update I recovered gradients as ten times the difference between the new first moment and 0.9 times the previous moment. The norms agree with the replay’s pre-clip norm multiplied by the smaller of 1 and its reciprocal after adding 10⁻⁶, within 2.361 × 10⁻⁷. Second moments independently give agreement within 2.905 × 10⁻⁷. Updates 2, 3, 5, 24, 29, 33, 35 and 37 needed clipping. Pre-clip measurements come from the product replay. I did not recompute backpropagation.
- `loss.py` uses my NumPy forward pass with the owned weights and adapters. On 390 standard held-back targets I get 10.913001 at zero, 8.032474 at 3 and 5.424791 at 40. On 518 development targets I get 5.561012 at zero and 5.560510 at 3. All six means are within 1.4 × 10⁻⁷ of the HTTP results. All six raw probability vectors are finite, within bounds and sum to one within 5.72 × 10⁻⁹. The listed values are exact and include the top eight.
- Launch, supervisor and profile sets matched in all five labs that launched GPT-2 children. Of 141 exits, 139 were zero, one was the deliberate −9 and one the single-entry refusal. The main lab had 114 zero exits and the −9. Every recorded profile hash matched and had the expected default, network, interpreter-only exec and self-only signal rules. I found no exec or signal denial in the captured log. Peak main child RSS was 2,483,519,488 bytes. Across 8,942 main and fault samples with a child present, minimum available memory was 11,834,654,720 bytes.

## Faults, browser and Hub

`stages.py` checked all 78 fault journal links and the recorded prefixes against the final files. I also read the HTTP exchanges.

- The 900-second deadline was observed about 0.34 seconds after expiry at step 0. The later pad took 1,073,741,825 logical bytes with zero recorded allocation. The product stopped at step 1 with its working-file limit. The operation recorded no new job or owner after placement.
- I compared the changed base with the restored file byte by byte. Only offset 14,944 changed, from 0 to 1. Continue returned 409. The staged incomplete save refused Finish and Continue. The recoverable save refused Continue and accepted Finish. The archived original index hashes to `c1749ddb323ffca768199564e74e4648588b152c97cab69bdf646f549b8ff49a`. Its two records match the eventual index. Exact equality immediately after Finish is recorded by the harness. The intermediate live index is no longer present.
- The forced exit records a delivered signal and −9 after probe and inspect. The journal places the interruption during restore and records the process group gone and the native lock available. The earlier-copy lab listed `older_copy`, deleted and readmitted, then returned two `training_busy` and two `deletion_in_use` refusals. The spare preparation was deleted. The old input listings agree.
- The Chromium log shows one passing comparison spec in 35.3 seconds. The API records establish Stop and Continue. I inspected both additional Hub screenshots and the browser script. At 390 and 1280 px the reason is visible with consent checked. Browser records show no overflow or errors. The script also required Prepare to become enabled for the mixed dataset.
- Reading the four Parquet shards independently, each dataset has 18 Hub rows in training and two in validation. The concatenated texts match the split hashes and the 20 rows join to the exact first GPT-2 document in the mixed set of 11. Its windows give 2,078 training and 450 validation targets. Run `8c130c386ad1` finished at 3.
- The one-entry preparation launched a child and received a confirmed exit 1. The separate mixed preparation blocked by the staged Hub marker had no launch for its operation. Both API jobs returned generic `work_refused`. The direct guard recorded 409 `chat_ownership_unresolved`. The staged receipt then allowed preparation. The two earlier failed setups have no GPT-2 launches. Their retained logs support a loopback refusal and a second fixture server during dataset building. The repaired setup uses loopback and guards the entry point. No failed GPT-2 acceptance was retried here.

## Own-example Qwen and chat export

`q.py` checked the nine input hashes against the pre-copy inventory, verified bundle and merge receipt, checked the step-12 adapter digest, and found all 12 update records. All eight supervisor receipts confirm zero exits, including the three sandboxed export steps. The retained reader hash agrees with its build record. The local llama.cpp clone is clean at `1579b02545274244eb159d204218d8dfab37baf0`. The real test log shows one pass in 219.47 seconds.

The two sets of case files have identical prompt and reference IDs. Mean reference negative log likelihood falls from 0.8000 to 0.2268, 0.6265 to 0.2678 and 1.5186 to 0.3671. Neither arm reports any literal match.

I read the BF16, adapter and FP32 arrays directly. All 56 affected projections equal the base plus twice the product of the two adapter matrices in float32. Other stored weights match the base. My independent GGUF parser checked names, shapes, template and **all 596,049,920 values per file** against the FP32 exports rounded to the corresponding storage type. Both files contain 310 tensors, occupy 1,198,182,240 bytes and match the conversion and reference receipts.

| File | SHA-256 |
|---|---|
| Base | 73dca7f588a9cc4dc711658bc6a5b987078766877c000b5806fd207f84f0e9d7 |
| Merged | 30df848809b3c1113c1b33037ca35c2e1d3226f912a7b6935c410355a3f3b438 |

The six prompts total 338 positions. Conversion records show 16 passes each. Merge and reference receipts report zero top-ID differences against their respective comparators. Their maximum logit differences are 0.000290871 for merge, 0.038928509 for base GGUF and 0.036804199 for merged GGUF. Raw logit arrays were not retained for independent recomputation.

## Limits

The retained run used isolated acceptance, local Hub fixtures and authored random GPT-2 weights. It establishes neither pretrained model quality nor activation through an owner receipt. The publication interruption and Hub folder states were staged. No live parent crash, physical resource exhaustion, comparison resource refusal, unconfirmed real probe, live Hub kill or Ollama import was demonstrated. Sampling and retained records cannot exclude every transient event. The GPT-2 tuning pilot was source-checked. The new GPT-2 measurements exercise the product path. No prior numerical approval transfers automatically to a changed source identity.
