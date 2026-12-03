# Task7 native comparison candidate

Implementer /root/gpt2_ui_review. Private tree /private/tmp/gpt2-product-task7-native, archived from root f4f41c5a98df69f7442011b0ed03b0211c0cfd68. Six owned delivery files; exact copies under files/. Root and immutable gpt2_tuning namespace are unchanged. No guarded, full-size or owner-model work, no acquisition or optional environment changes.

Patch SHA256: **76031a486145143e6abd45913ec41956a8ee5a265c2bf2f07ea4149a9ebe51be**. Per-file hashes: hashes.json. Candidate is ready for independent review, not accepted or activated.

## Behaviour

New product comparison.py validates numerical preparation, exact saved receipt/bytes/manifest/tensors and fixed prompt before allocating one model. It accepts selected states from zero through the completed original goal for observation only. Training.restore remains unchanged and refuses completed-goal continuation. The comparison worker mode cannot open training, restore training, update or save. It observes once per segment and returns no generated text.

Each arm tokenises its bounded prompt once with the unchanged original tokenizer; second-arm pinned IDs must exactly match re-tokenisation. Empty text, >256 UTF-8 bytes, empty IDs, invalid IDs and prompts exceeding min(64, original context) refuse, never truncate. Prompt SHA256 binds exact UTF-8 bytes. Held-back windows are evaluated in eval/inference mode, summing per-target negative log probabilities in float64 and dividing by the exact count. All logits, losses and probabilities must be finite; probability mass must equal one within 1e-6. Observations neither run the sampler nor update model parameters; global RNG is preserved.

The top eight IDs/pieces are sorted by descending observed probability with ID tie-break. Pieces over the DTO's 1024 UTF-8 byte bound refuse, not truncate. Full probabilities are encoded explicitly little-endian float32, at most vocab_size*4 <=262144 bytes, and written exclusively as output/probabilities.f32. Output ancestor identities and directory descriptor are checked, job/disk budgets enforced, and file writes fsynced. JSON contains only a bounded sidecar receipt and top IDs/pieces, not the full vector. Parent must confirm actual clean child exit/cleanup, then independently read/check the sidecar; two arms' top-eight union supplies at most16 matching IDs without another model load.

ProductWorker.command now rechecks the owned asset receipt before writing a compare command, as it already does for model-open commands. A no-process regression confirms revoked ownership prevents any write. The model admission/resource check and existing120-second compare stage remain in force.

## Exact parent seam

Compare operation has existing version1 keys version, mode='compare', asset_id, asset_revision, base_digest, files, training, restore_step; comparison alone also requires observation={prompt,prompt_ids}. observation is forbidden for train/prepare. training is the existing complete identity. restore_step is an integer0..goal and cannot be null. files has exactly preparation={name:'preparation.json',length,sha256} and restore={name:'restore.safetensors',length,sha256}. observation.prompt_ids is null for first arm or1..64 pinned integer IDs for second.

Commands: inspect{}, compare{}, close{}. Compare payload accepts no fields. Compare twice or training commands in compare mode refuse. Receipt keys:

- run_id, lineage_revision, step, base_digest
- preparation_revision, product_preparation_revision, numerical_preparation_revision, tokeniser_revision
- source_revision, runtime_revision, guard_revision, policy_revision
- heldout_revision, heldout_target_count, mean_loss
- prompt_sha256, prompt_ids, top_tokens:[{id,piece}]
- probability_vector:{name:'probabilities.f32',length,sha256,vocab_size,dtype:'float32-le'}
- available:false, operation_cpu_seconds, operation_wall_seconds

heldout_revision is SHA256 of canonical {version:1,windows:[asdict(w) for validation windows in exact order],targets:count,numerical_preparation_revision:numerical.digest}. Canonical encoding uses existing execution.digest: sorted compact UTF-8 JSON, ensure_ascii=False, no NaN. Parent must compare all exact arm identities, target/window identity, pinned prompt, selected publication revisions, both vector bounds/hash/finite/mass checks and same union pieces. Nothing in this child-side receipt replaces parent saved revision/privacy/lease authority.

## Source integration

supervision.py patch has only comparison SOURCE_FILES addition and compare pre-command receipt recheck. Root must merge these narrow hunks with its concurrent changes. SOURCE_FILES-union.json and source-hashes-candidate.json are the complete consistent **private27-file** inventory used for the final tests. source-lock-additions.json lists this candidate's four product-module digests. Root must union its newer accepted parent paths and regenerate all hashes after merge; do not overwrite the current root lock with this baseline-specific candidate. The source-hashes candidate is packaged separately from the six-file patch.

## Tests

Final bounded command (existing optional interpreter):

    python -m pytest examples/standard_tools/tests/test_gpt2_product_comparison.py examples/standard_tools/tests/test_gpt2_product_training.py examples/standard_tools/tests/test_gpt2_product_execution.py examples/standard_tools/tests/test_gpt2_product_preparation.py examples/standard_tools/tests/test_gpt2_product_admission.py -q

**139 passed,1 skipped in15.86s**. Skip is the explicit external local-source test because no source location was supplied; no acquisition attempted. There are31 comparison tests. Coverage includes independent cross-entropy and softmax agreement, exact saved zero/final and unchanged repeated observations, worse loss preservation, completed state observe-only, checkpoint corruption before allocation, unchanged caller RNG/base/sampler, fresh-process exact parity, strict prompt/ID/UTF-8/context handling, vector finite/mass/byte bounds, actual worker.main response/timing/sidecar shape, exclusive output, path refusal, forbidden commands and supervisor pre-command ownership refusal.

TDD logs retain initial missing-module failures, comparison launch/output failures, decoded-piece/output-ancestor failures and a guard-mutation failure. Early numerical fixtures mistakenly used a ten-token prompt in the authored eight-position model and an overbroad tokenizer stub; tests were corrected to use a valid four-token prompt and real over-context encoding. Early broad run exposed stale source inventory, then missing comparison path in its test expectation; final consistent inventory and expanded expectation pass. No unresolved failures in final scoped run. No actual guarded supervisor or full-size acceptance is claimed; actualworker.main was exercised in-process and fresh harmless numerical Python processes used authored tiny fixtures only.

## Remaining acceptance

Separate independent review required. Root-owned parent ComparisonJobs/routes must implement sequential clean settlement, private acknowledgement/revalidation, selected publication revision binding, verified binary loading and matched union output. Source-lock union, integrated repository gates and real product API/browser/resource acceptance remain root tasks. This candidate does not claim end-to-end Task7 acceptance.
